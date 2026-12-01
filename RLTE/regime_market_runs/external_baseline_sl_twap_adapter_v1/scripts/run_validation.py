
"""Bounded SL/TWAP certification with native reference tapes and paired replay."""
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
import csv
import fcntl
import gzip
import io
import json
import logging
import multiprocessing
import os
import sys
import traceback
import unittest

from preservation import DIAG, MAN, OWNER, ROOT, RUNS, now, read, seal, sha

sys.path[0:0] = [str(OWNER / "src"), str(ROOT), str(OWNER / "tests")]
from compatibility_adapter import CLOCK, HORIZON, LOTS, NATIVE_STRATEGIES, SCENARIOS, CompatibleMarket, make_market
from sl_twap_trace import Trace, check, encoded, fingerprint, reference_market, replay_tape
from validation_checks import exact_pair, negative_pair, verify_strategy, verify_timing, warmup
import test_native_strategy_equivalence as fixtures

TAPES = DIAG / "tapes"
STARTS = DIAG / "episode_start_ledger"
CAP = 512


@dataclass(frozen=True)
class Job:
    policy: str
    lots: int
    scenario: str
    seed: int
    role: str

    @property
    def key(self):
        return f"{self.role}_{self.policy}_{self.lots}_{self.scenario}_{self.seed}"

    @property
    def diagnostic_seed(self):
        return self.seed == read(MAN / "validation_seed_manifest.json")["seeds"][0]


def jobs_for(seeds):
    cells = [(policy,lots,scenario) for policy in NATIVE_STRATEGIES for lots in LOTS for scenario in SCENARIOS]
    controls = [("G15",lots,scenario) for lots in LOTS for scenario in SCENARIOS]

    def selected(cells, subset, role):
        return [Job(*cell,s,role) for cell in cells for s in subset]

    return dict(primary=selected(cells,seeds,"primary"),
                replay=selected(cells,seeds,"replay"),
                held=selected(cells,seeds[:2],"held"),
                negative=selected([("SL",l,s) for _,l,s in controls],seeds[:1],"negative"),
                g_reference=selected(controls,seeds[:2],"g_reference"),
                g_compatible=selected(controls,seeds[:2],"g_compatible"))


def units():
    stream = io.StringIO()
    suite = unittest.defaultTestLoader.loadTestsFromModule(fixtures)
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    data = dict(status="PASS" if result.wasSuccessful() else "FAIL", tests=result.testsRun,
                failures=len(result.failures), errors=len(result.errors), full_simulator_episodes=0,
                console=stream.getvalue(), checked_at=now())
    seal(DIAG / "native_strategy_equivalence.json", data)
    print(data["console"], flush=True)
    check(result.wasSuccessful(), "A controlled unit fixture failed.")


def tape_path(job):
    return TAPES / f"{job.key}.json.gz"


def load_tape(job):
    with gzip.open(tape_path(job), "rb") as stream:
        row = json.load(stream)
    check(row["job"] == asdict(job) and row["tape_sha256"] == fingerprint(row["tape"]),
          f"The diagnostic tape failed readback: {job.key}")
    return row


def primary_job(job):
    return Job(job.policy,job.lots,job.scenario,job.seed,"primary")


def record_failure(job, error, trace):
    facts = dict(job=asdict(job), error=str(error), traceback=traceback.format_exc())
    if trace is not None:
        facts["prefix"] = dict(events=trace.events, observations=trace.observations, orders=trace.order_batches,
                           calls=trace.exec_calls, fills=trace.fills, steps=trace.steps, turns=trace.turns)
    path = TAPES / f"{job.key}.failed.json"
    with path.open("xb") as stream:
        stream.write(encoded(facts)+b"\n")


def execute(job, experts=None, held_input=None):
    # Admission is fixed by the sealed plan. Exclusive creation counts attempts
    # including prefix probes and failures and prevents any silent duplicate.
    with (STARTS / f"{job.key}.json").open("xb") as stream:
        stream.write(encoded(dict(job=asdict(job),pid=os.getpid(),started_at=now()))+b"\n")
    trace = None
    try:
        if job.role in ("held","g_reference"):
            env = reference_market(job.lots,job.scenario,job.seed)
            if job.role == "held":
                reference = held_input or primary_job(job)
                replay_tape(env,job.policy,load_tape(reference)["tape"]["execution_calls"])
        elif job.role == "g_compatible":
            env = CompatibleMarket(job.lots,job.scenario,job.seed,"rl_agent")
        else:
            env = make_market(job.policy,job.lots,job.scenario,job.seed)
        trace = Trace(env,job.role)
        observation,info = env.reset()
        check(info["time"]==0 and info["volume"]==job.lots and not info["terminated"],
              "Reset did not stop before the first execution action.")
        if job.policy == "SL" and job.diagnostic_seed and job.role in ("primary","replay","negative"):
            trace.diagnostic_end = trace.detached_noise()
        if job.role != "negative":
            done = False
            for _ in range(10):
                action = experts.expert_action(job.lots,"G",observation) if experts is not None else None
                observation,_,done,truncated,_ = env.step(action)
                check(not truncated, "Unexpected truncation of a native execution episode.")
                if done:
                    break
            check(done, "A native episode failed to complete on the 150-second grid.")
        tape = trace.finish()
        verify_timing(job.scenario,tape)
        if job.policy in NATIVE_STRATEGIES and job.role != "negative":
            verify_strategy(job.policy,job.lots,tape)
        row = dict(job=asdict(job), pid=os.getpid(), tape_sha256=fingerprint(tape), tape=tape)
        with tape_path(job).open("xb") as stream:
            stream.write(gzip.compress(encoded(row),compresslevel=4,mtime=0))
        env.close()
        return job.key
    except Exception as error:
        record_failure(job,error,trace)
        raise


def validate_configuration(seed):
    from pilot_config import pressure
    from simulation.market_gym import Market
    sealed = read(MAN / "configuration_manifest.json")["native_pressure"]
    configurations = {}
    for lots in LOTS:
        for scenario,schedule in SCENARIOS.items():
            original = reference_market(lots,scenario,seed)
            observed = pressure(original)
            check(observed["market"] == sealed, "Live native pressure differs from the sealed benchmark.")
            clock = observed["clock"]
            check((clock["decision_interval_s"],clock["horizon_s"],clock["first_decision_s"],
                   clock["warmup_s"],clock["observation_dimension"],clock["decision_capacity"]) == (15,150,0,15,27+2*lots,10),
                  "Live reference clock or observation schema differs.")
            for name in NATIVE_STRATEGIES:
                candidate = make_market(name,lots,scenario,seed)
                for key in ("initial_agent","noise_agent","observation_agent","strategic_agent"):
                    a,b = candidate.agents[key],original.agents[key]
                    check(type(a) is type(b), f"Background class {key} changed.")
                    if key == "strategic_agent" and schedule:
                        check(a.plan.record() == b.plan.record(), "Native Strategic schedules differ.")
                    check(fingerprint({k:v for k,v in vars(a).items() if k!="plan"}) ==
                          fingerprint({k:v for k,v in vars(b).items() if k!="plan"}), f"Background agent {key} differs.")
                actor = candidate.agents[candidate.execution_agent_id]
                check(actor.initial_volume == lots and actor.terminal_time == HORIZON and actor.start_time == 0
                      and actor.priority == 0 and not candidate.transform_action,
                      "Heuristic account timing, volume or priority differs.")
                native = original.agents[original.execution_agent_id]
                check(native.start_at_best_price and native.observation_book_levels == candidate.depth_effect.levels == 5
                      and native.initial_shape.tobytes() == candidate.depth_effect.initial_shape.tobytes()
                      and candidate.transition.__func__ is CompatibleMarket.transition
                      and original.transition.__func__ is Market.transition,
                      "Compatibility requires the sealed depth normalization configuration.")
                candidate.close()
            configurations[f"{lots}/{scenario}"] = dict(clock=clock, native_reversals=list(schedule))
            original.close()
    seal(DIAG/"live_configuration.json",dict(status="PASS",cells=configurations,native_pressure=sealed))


def compare(plan):
    main, replay, held, negative, g_reference, g_compatible = (plan[name] for name in
            ("primary","replay","held","negative","g_reference","g_compatible"))
    rows = {job.key: load_tape(job) for group in plan.values() for job in group}
    for group in plan.values():
        for job in group:
            tape = rows[job.key]["tape"]
            verify_timing(job.scenario,tape)
            if job.policy in NATIVE_STRATEGIES and job.role != "negative":
                verify_strategy(job.policy,job.lots,tape)

    checksums = {}
    for job in held:
        base = rows[primary_job(job).key]["tape"]
        model = rows[job.key]["tape"]
        checksums[job.key] = exact_pair(base,model,job.key,held=True)
    seal(DIAG/"market_transition_parity.json",dict(status="PASS", matched_full_trajectories=len(held), tape_checksums=checksums,
            compared=["observation effects and timestamps","market orders, prices and realized fill messages", "event order",
                      "book and observation-boundary queue", "noise inputs, RNG and waiting times", "reversals","native reward"],
            handwritten_action_encoding=False, identity_normalization="only execution account id canonicalized",
            native_observation_vector="read by the original RL callback; the heuristic receives no vector"))
    def tape(job):
        return rows[job.key]["tape"]

    omission = {}
    for job in negative:
        baseline = tape(primary_job(job))
        omission[job.key] = negative_pair(baseline,tape(job))
    check(any(row["waiting_time_changed"] for row in omission.values()),
          "The detached NoiseAgent negative control did not detect altered sampling.")
    obs_count = sum(len(tape(j)["observations"]) for j in main)
    terminal = sum(tape(j)["observations"][-1]["terminating_event"] != "observation_agent" for j in main)
    seal(DIAG/"observation_parity.json",dict(status="PASS", primary_callbacks=obs_count, primary_terminal_callbacks=terminal,
        held_order_comparisons=len(held), held_order_callback_pairs=sum(len(tape(j)["observations"]) for j in held),
        omitted_prefixes=len(negative), negative_details=omission,
        negative_changed_order=sum(v["drawn_order_changed"] for v in omission.values()),
        negative_changed_wait=sum(v["waiting_time_changed"] for v in omission.values()),
        negative_scope="Omit only the t=0 depth mutation. Draw from a detached copy of NoiseAgent with the same RNG and next "
                       "noise timestamp, while holding the observed book state. No claim is made that this is the next realized market event.",
        aliasing="First five columns of live current rows on both sides. No alias between sides or successive rows.",
        other_state="Book, queue, account, RNG, waiting time and all remaining depth columns unchanged at callback."))

    # Each seed has the same causal reset state across both inventories, all
    # schedules and both heuristic strategies, with owned account lots excluded.
    reset_groups = {}
    for job in main:
        reset_groups.setdefault(job.seed, {})[job.key] = fingerprint(warmup(tape(job),cross_inventory=True))
    check(all(len(set(d.values()))==1 and len(d)==16 for d in reset_groups.values()),
          "Matching seeds do not reproduce the same warmup and pre-action market.")
    seal(DIAG/"reset_parity.json",dict(status="PASS", seed_groups=len(reset_groups), comparisons=len(main),
        checked_same_seed_across=["inventory","policy","scenario"], warmup_hashes=reset_groups,
        starting_reference_bid={job.key:tape(job)["reference_price_ticks"] for job in main}))

    g_pairs = {}
    for left,right in zip(g_reference,g_compatible,strict=True):
        g_pairs[left.key] = exact_pair(tape(left),tape(right),left.key)
    seal(DIAG/"existing_control_regression.json",dict(status="PASS", matched_live_G15_pairs=len(g_pairs), sim_episodes=2*len(g_pairs),
         checksums=g_pairs, comparison_scope="Live original Market reference versus compatibility factory RL passthrough; "
         "same frozen G CUDA actions, exact original 67D/147D observations, queue/event/fill tapes and rewards.",
         historical_episode_trace_limit="Diagnostic seeds are disjoint from both sealed final cohorts. Archived configurations, "
         "checkpoint identities and archive schemas were authenticated. No historical reward or trace rows were replayed."))

    replay_hash = {}
    workers = {rows[job.key]["pid"] for job in main}
    single = {rows[job.key]["pid"] for job in replay}
    check(len(workers)==8 and len(single)==1 and not workers.intersection(single),
          "Replay did not use exactly one versus eight isolated workers.")
    for job in replay:
        original = primary_job(job)
        replay_hash[job.key] = exact_pair(tape(original),tape(job),job.key)
    seal(DIAG/"deterministic_replay.json",dict(status="PASS", pairs=len(replay_hash), one_worker=sorted(single),
         eight_workers=sorted(workers), exact_checksums=replay_hash,
         detached_probes_exact=all(tape(primary_job(j))["detached_noise"]==tape(j)["detached_noise"] for j in replay)))

    by_cell = {}
    summary_rows = []
    for job in [j for group in plan.values() for j in group]:
        result = tape(job)
        events = result["executed_reversals"]
        if job in main:
            key = f"{job.policy}/{job.lots}/{job.scenario}"
            reversal = by_cell.setdefault(key, Counter(episodes=0, scheduled=0, executed=0, censored=0,
                                                        tied_execution_observations=0, remaining_orders_on_reversal=0))
            expected = len(SCENARIOS[job.scenario])
            reversal.update(episodes=1,scheduled=expected,executed=len(events),censored=expected-len(events),
                            tied_execution_observations=sum(r["effective_strategic_event_time"]%CLOCK==0 for r in events),
                            remaining_orders_on_reversal=sum(r["preserved_state"]["account"][1]>0 for r in events))
        summary_rows.append(dict(**asdict(job), starting_direction=result["events"][0][3], completed=result["done"],
                    settled_t=result["settled_t"], reward=result["reward"], native_parent_lots_filled=result["filled_lots"],
                    terminal_market_lots=result["terminal_lots"], realized_parent_fill_legs=len(result["priced_parent_fills"]),
                    native_reference_bid=result["reference_price_ticks"], market_events=len(result["events"]),
                    observation_callbacks=len(result["observations"]), planned_switches=len(SCENARIOS[job.scenario]),
                    processed_reversals=len(events), tape_sha256=rows[job.key]["tape_sha256"]))

    check(sum(r["censored"] for r in by_cell.values()) > 0 and sum(r["tied_execution_observations"] for r in by_cell.values()) > 0,
          "The primary cohort did not exercise tied reversals and natural censoring.")
    seal(DIAG/"dynamic_reversal_parity.json",dict(status="PASS", primary_cells=by_cell,
         checked="actual Strategic event indices, usual priority at timestamp ties, direction before observation and order "
                 "processing, and unchanged state/RNG/orders before applying the native Strategic child batch"))

    completed = [r for r in summary_rows if r["completed"]]
    check(len(completed)==len(rows)-len(negative), "A registered episode failed to finish.")
    check(all(r["native_parent_lots_filled"]==r["lots"] for r in completed), "An episode oversold or retained inventory.")
    partial = {name:sum(f["mode"]=="limit" and f["partially_filled_resting_order"] for j in main if j.policy==name
                        for f in tape(j)["priced_parent_fills"]) for name in NATIVE_STRATEGIES}
    early = {name:sum(tape(j)["settled_t"]<HORIZON for j in main if j.policy==name) for name in NATIVE_STRATEGIES}
    liquidated = {name:sum(tape(j)["terminal_lots"]>0 for j in main if j.policy==name) for name in NATIVE_STRATEGIES}
    check(all(v>0 for v in partial.values()) and all(v>0 for v in liquidated.values()) and early["SL"]>0,
          "The required native partial-fill, liquidation or early-completion path was unobserved.")
    seal(DIAG/"execution_accounting.json",dict(status="PASS", complete_validation_episodes=len(completed),
        primary_parent_fill_legs=sum(len(tape(j)["priced_parent_fills"]) for j in main), primary_partial_fill_legs=partial,
        primary_early_completion_episodes=early, primary_terminal_liquidations=liquidated,
        terminal_or_natural_zero_inventory=True, unique_fill_leg_key=["order_batch_index","message_index","match_leg_index"],
        price_rule="Realized cash from matched priced legs; sum[(price - native reference bid) * sold lots] / parent lots.",
        absolute_reward_tolerance=1e-12))
    with (DIAG/"validation_episode_summary.csv").open("x",encoding="utf-8",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)


def run():
    logging.getLogger().setLevel(logging.WARNING)
    for path in (TAPES,STARTS):
        path.mkdir(exist_ok=True)
        check(not any(path.iterdir()), "An earlier validation attempt exists. Do not duplicate its episodes.")
    validation = read(MAN/"validation_seed_manifest.json")
    config = read(MAN/"configuration_manifest.json")
    check(validation["status"]=="PASS" and validation["known_local_overlap"]==0 and len(validation["seeds"])==8
          and validation["global_history"]=="unverified" and config["validation_cap"]==CAP,
          "Missing sealed seed and episode budget authority.")
    check(read(DIAG/"native_strategy_equivalence.json")["status"]=="PASS", "First pass the isolated fixtures.")
    plan = jobs_for(validation["seeds"])
    all_jobs = [job for group in plan.values() for job in group]
    check(len(all_jobs)==len({j.key for j in all_jobs})==config["planned_starts"]<=CAP and len(plan["primary"])==128,
          "Invalid admission list or validation budget.")
    for resource in ("source_identity.json", "git_provenance_start.json","scientific_before.json"):
        check(read(MAN/resource).get("status","PASS")=="PASS", f"Unverified entry artifact: {resource}")
    seal(MAN/"admitted_jobs.json",dict(status="LOCKED",cap=CAP,known_cohort_sha256=sha(MAN/"validation_seed_manifest.json"),
         grouped_jobs={name:[asdict(job) for job in jobs] for name,jobs in plan.items()}, starts=len(all_jobs)))
    seed = validation["seeds"][0]
    configured = fixtures.globals_state()
    validate_configuration(seed)
    check(fixtures.globals_state()==configured,"Construction changed a protected imported configuration.")
    print("[validation] Checking native transition equivalence in a Stationary SL and Dynamic TWAP pair",flush=True)
    anchors = (plan["held"][0],plan["held"][-1])
    anchor_replays = set()
    for held in anchors:
        replay = Job(held.policy,held.lots,held.scenario,held.seed,"replay")
        execute(replay)
        execute(held,held_input=replay)
        exact_pair(load_tape(replay)["tape"],load_tape(held)["tape"],held.key,held=True)
        anchor_replays.add(replay)
    print("[validation] Initial held-order parity passed. Starting the remaining one-worker native tapes",flush=True)
    # The same fixed set runs serially in reverse order to expose order-dependent state.
    for i,job in enumerate(reversed(plan["replay"]),1):
        if job not in anchor_replays:
            execute(job)
        if i==1:
            print(f"[validation] First complete native episode verified ({job.key})",flush=True)
        if i%32==0:
            print(f"[validation] Serial replay {i}/128",flush=True)

    print("[validation] Starting eight-worker native tapes",flush=True)
    with multiprocessing.get_context("fork").Pool(8) as pool:
        for i,_ in enumerate(pool.imap_unordered(execute,plan["primary"],chunksize=1),1):
            if i%32==0:
                print(f"[validation] Eight-worker primary {i}/128",flush=True)
    for job in plan["held"]:
        if job not in anchors:
            execute(job)
        exact_pair(load_tape(primary_job(job))["tape"],load_tape(job)["tape"],job.key,held=True)
    for job in plan["negative"]:
        execute(job)
        negative_pair(load_tape(primary_job(job))["tape"],load_tape(job)["tape"])
    print("[validation] Held orders and omitted-callback probes verified",flush=True)
    check(fixtures.globals_state()==configured, "Heuristic validation changed a protected module configuration.")
    finish_with_controls(plan)


def resume_controls():
    """Resume after an interrupted model-loader setup using the unchanged native tapes."""
    registered = read(MAN/"admitted_jobs.json")
    seeds = read(MAN/"validation_seed_manifest.json")
    plan = jobs_for(seeds["seeds"])
    check(registered["status"]=="LOCKED" and registered["cap"]==CAP and registered["starts"]<=CAP and
          registered["grouped_jobs"]=={k:[asdict(j) for j in v] for k,v in plan.items()} and
          registered["known_cohort_sha256"]==sha(MAN/"validation_seed_manifest.json"),
          "The sealed validation plan changed during the interruption.")
    finished = [j for name in ("primary","replay","held","negative") for j in plan[name]]
    keys = {j.key for j in finished}
    check(set(p.stem for p in STARTS.glob("*.json"))==keys and not list(TAPES.glob("*.failed.json")) and
          {p.name.removesuffix(".json.gz") for p in TAPES.glob("*.json.gz")}==keys,
          "Recovery requires verified tapes for each of the 296 recorded starts and untouched G15 controls.")
    for job in finished:
        row = load_tape(job)
        start = json.loads((STARTS/f"{job.key}.json").read_bytes())
        check(start["job"]==row["job"] and start["pid"]==row["pid"] and
              row["tape"]["done"]==(job.role!="negative"), "An earlier validation tape is incomplete.")
    print(f"[validation] Verified all {len(finished)} recorded starts and resumed the untouched G15 controls",flush=True)
    finish_with_controls(plan)


def finish_with_controls(plan):
    from dc_models import guard, load_frozen

    configured = fixtures.globals_state()
    experts,models,identity = load_frozen()
    relevant = read(RUNS/"dynamic_dual_clock_final_10k_v1/manifests/frozen_model_identity.json")
    check(fingerprint(identity)==fingerprint(relevant),"The live G model bank differs from the sealed record.")
    pre = guard(experts,models,identity)
    for left,right in zip(plan["g_reference"],plan["g_compatible"],strict=True):
        execute(left,experts)
        execute(right,experts)
        exact_pair(load_tape(left)["tape"],load_tape(right)["tape"],left.key)
    post = guard(experts,models,identity)
    check(pre==post and fixtures.globals_state()==configured, "Frozen in-memory model or module configuration changed.")
    seal(DIAG/"frozen_runtime_identity.json",dict(status="PASS",before=pre,after=post,
         model_manifest_sha256=sha(RUNS/"dynamic_dual_clock_final_10k_v1/manifests/frozen_model_identity.json"),
         inference_identity=identity["expert_model"]))
    seal(DIAG/"cross_episode_isolation.json",dict(status="PASS",configuration_names=[n for n,_,_ in configured],
         config_fingerprints_before_after={n:h for n,_,h in configured}, constructor_fixture="test_private_configuration_in_interleaved_constructors",
         seeded_rollout_replay_pairs=len(plan["replay"]), sequence="Serial reverse cell order versus eight workers with cell-blocked order."))
    compare(plan)
    started = len(list(STARTS.glob("*.json")))
    check(started==sum(map(len,plan.values()))<=CAP and len(list(TAPES.glob("*.json.gz")))==started,
          "Start ledger and tapes disagree.")
    seal(DIAG/"validation_run.json",dict(status="PASS",starts=started,completed=started-len(plan["negative"]),
         reset_only_prefixes=len(plan["negative"]),count_by_role={k:len(v) for k,v in plan.items()},cap=CAP,
         units=read(DIAG/"native_strategy_equivalence.json")["tests"],published_final_evaluation_episodes=0,
         timestamp=now()))
    print(f"[validation] All gates passed for {started} starts ({started-len(plan['negative'])} complete episodes)",flush=True)


if __name__ == "__main__":
    check(sys.dont_write_bytecode and len(sys.argv)==2, "Use Python -B and select units or run.")
    if sys.argv[1]=="units":
        units()
    elif sys.argv[1] in ("run","resume-controls"):
        with (OWNER/"runtime/validation.lock").open("ab") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            {"run":run,"resume-controls":resume_controls}[sys.argv[1]]()
    else:
        raise ValueError("Unknown validation stage.")

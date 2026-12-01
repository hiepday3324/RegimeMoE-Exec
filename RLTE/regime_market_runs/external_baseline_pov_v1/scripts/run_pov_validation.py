
"""Bounded qualification of the POV ledger, orders, market and replay."""
from collections import Counter
from dataclasses import asdict, dataclass
import csv
import fcntl
import gzip
import io
import json
import multiprocessing
import os
import sys
import traceback
import unittest

from pov_integrity import DIAG, MAN, OWNER, RUNS, now, read, seal, sha
from pov_inputs import guard_runtime_sources
from pov_rollout import play, pov_settlement
from pov_environment import LOTS, SCENARIOS, make_pov_market
from pov_verify_tapes import check_common_prefix, normalize_ledger, reconcile, reset_digest
from compatibility_adapter import CONFIG_NAMES, Market, make_market
from sl_twap_trace import Trace, check, encoded, fingerprint, reference_market, replay_tape
from validation_checks import exact_pair, verify_strategy, verify_timing

sys.path.insert(0,str(OWNER/"tests"))
import test_pov_fixtures as fixtures

TAPES = DIAG/"tapes"
STARTS = DIAG/"episode_start_ledger"
VALIDATION_RATES = (5,40)
LIMIT = 512


@dataclass(frozen=True)
class ValidationJob:
    role: str
    policy: str
    lots: int
    scenario: str
    seed: int
    rate: int

    @property
    def key(self):
        return f"{self.role}_{self.policy}_{self.lots}_{self.scenario}_{self.seed}_{self.rate}"


def roster(seeds):
    def pov(role,chosen):
        return [ValidationJob(role,"POV",l,s,seed,rate) for l in LOTS for s in SCENARIOS
                for rate in VALIDATION_RATES for seed in chosen]

    def regression(role):
        return [ValidationJob(role,policy,l,s,seeds[0],0) for l in LOTS for s in SCENARIOS for policy in ("SL","TWAP")]

    return dict(primary=pov("primary",seeds),serial=pov("serial",seeds),held=pov("held",seeds[:2]),
                before=regression("before"),after=regression("after"))


def as_role(job,role):
    return ValidationJob(role,job.policy,job.lots,job.scenario,job.seed,job.rate)


def read_tape(job):
    with gzip.open(TAPES/f"{job.key}.json.gz","rb") as stream:
        data = json.load(stream)
    check(data["job"]==asdict(job) and data["digest"]==fingerprint(data["record"]),f"Invalid saved validation tape: {job.key}")
    return data


def native_globals():
    original = Market.__init__.__globals__
    return {key:(id(original[key]),fingerprint(original[key])) for key in CONFIG_NAMES}


def run_fixtures():
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream,verbosity=2).run(
              unittest.defaultTestLoader.loadTestsFromModule(fixtures))
    log = stream.getvalue()
    seal(DIAG/"unit_fixtures.json",dict(status="PASS" if result.wasSuccessful() else "FAIL",
          test_count=result.testsRun, failures=len(result.failures), errors=len(result.errors),
          simulator_starts=0, transcript=log))
    print(log,flush=True)
    check(result.wasSuccessful(), "A ledger or strategy fixture failed.")


def exercise(job,held_role="primary"):
    pid = os.getpid()
    with (STARTS/f"{job.key}.json").open("xb") as f:
        f.write(encoded(dict(job=asdict(job),pid=pid,started_at=now()))+b"\n")
    trace = None
    try:
        if job.role=="held":
            env = reference_market(job.lots,job.scenario,job.seed)
            prior = read_tape(as_role(job,held_role))["record"]["tape"]
            replay_tape(env,"POV",prior["execution_calls"])
        elif job.policy=="POV":
            env = make_pov_market(job.lots,job.scenario,job.seed,job.rate)
        else:
            env = make_market(job.policy,job.lots,job.scenario,job.seed)
            if job.role=="after":
                # Construct different inventory/schedule and POV state while
                # the sealed SL/TWAP instance is alive but still unreset.
                interleaved = make_pov_market(80-job.lots,"S5" if job.scenario=="Stationary" else "Stationary",
                                              job.seed,40)
                check(env.execution_agent_id!=interleaved.execution_agent_id and
                      env.agents["noise_agent"].np_random is not interleaved.agents["noise_agent"].np_random,
                      "Interleaved heuristic instances share state.")
                interleaved.close()

        trace = Trace(env,job.role)
        info,direction = play(env)
        tape = trace.finish()
        verify_timing(job.scenario,tape)
        record = dict(tape=tape)
        if job.policy=="POV" and job.role!="held":
            actor = env.agents[env.execution_agent_id]
            record["ledger"] = normalize_ledger(actor)
            record["decisions"] = [asdict(d) for d in actor.decisions]
            record["reconciliation"] = reconcile(tape,record["decisions"],record["ledger"],total_percent=job.rate,parent=job.lots)
            record["settlement"] = pov_settlement(env,info,direction)
        elif job.policy!="POV":
            verify_strategy(job.policy,job.lots,tape)
        row = dict(job=asdict(job),pid=pid,digest=fingerprint(record),record=record)
        data = gzip.compress(encoded(row),compresslevel=3,mtime=0)
        with (TAPES/f"{job.key}.json.gz").open("xb") as f:
            f.write(data)
        env.close()
        return job.key
    except Exception as exc:
        evidence = dict(job=asdict(job),error=str(exc),traceback=traceback.format_exc())
        if trace is not None:
            evidence["observed_prefix"] = dict(events=trace.events,batches=trace.order_batches,observations=trace.observations,
                                                execution_calls=trace.exec_calls,steps=trace.steps)
        with (TAPES/f"{job.key}.failed.json").open("xb") as f:
            f.write(encoded(evidence)+b"\n")
        raise


def live_configuration(seed):
    sys.path.append(str(RUNS/"dynamic_horizon_persistence_pilot_v1"/"code"))
    from pilot_config import pressure

    sealed = read(MAN/"configuration_manifest.json")["native_pressure"]
    for l in LOTS:
        for s,turns in SCENARIOS.items():
            control = reference_market(l,s,seed)
            candidate = make_pov_market(l,s,seed,5)
            check(pressure(control)["market"]==sealed and candidate.execution_agent_id=="pov_agent" and
                  len(candidate.agents)==len(control.agents)==5, "Native sealed market pressure or account count differs.")
            for key in ("initial_agent","noise_agent","strategic_agent","observation_agent"):
                a,b = candidate.agents[key],control.agents[key]
                check(type(a) is type(b) and
                      fingerprint({k:v for k,v in vars(a).items() if k!="plan"})==
                      fingerprint({k:v for k,v in vars(b).items() if k!="plan"}),f"Background configuration differs: {key}")
            for env in (control,candidate):
                strat = env.agents["strategic_agent"]
                check(getattr(getattr(strat,"plan",None),"effective_times",())==turns,"Native reversals moved.")
                env.close()
    seal(DIAG/"live_configuration.json",dict(status="PASS",markets_checked=8,native_pressure=sealed))


def results(plan):
    all_jobs = [j for jobs in plan.values() for j in jobs]
    rows = {j:read_tape(j) for j in all_jobs}
    check(len(rows)==320 and len(list(STARTS.glob("*.json")))==320 and len(list(TAPES.glob("*.json.gz")))==320,
          "Validation tape coverage or start ledger is incomplete.")
    prim = plan["primary"]
    counts, pairs, controls, regression, futures, reset = Counter(), {}, {}, {}, {}, {}
    workers = {rows[j]["pid"] for j in prim}
    serial = {rows[j]["pid"] for j in plan["serial"]}
    check(len(workers)==8 and len(serial)==1 and not workers.intersection(serial),"Required one-/eight-worker runs were not observed.")

    for job in prim:
        row = rows[job]
        run = row["record"]
        different_worker = rows[as_role(job,"serial")]
        check(row["digest"]==different_worker["digest"],f"The serial and parallel POV replay diverged: {job.key}")
        pairs[job.key] = row["digest"]
        if job.scenario!="Stationary":
            last = ValidationJob("primary","POV",job.lots,"Stationary",job.seed,job.rate)
            futures[job.key] = check_common_prefix(run,rows[last]["record"])
        root = reset_digest(run)
        reset.setdefault(job.seed,set()).add(root)
        counts.update(tape_legs=run["reconciliation"]["native_trade_legs"],decisions=len(run["decisions"]),
              no_trade_decisions=sum(d["requested_lots"]==0 for d in run["decisions"]),
              early=run["settlement"]["natural_completion"],liquidations=run["tape"]["terminal_lots"]>0,
              reversal_execution_ties=sum(t["effective_strategic_event_time"]%15==0 for t in run["tape"]["executed_reversals"]),
              warmup_legs=run["settlement"]["warmup_trade_legs"],
              executed_reversals=len(run["tape"]["executed_reversals"]))
    check(all(len(digests)==1 for digests in reset.values()),"The same seed did not produce the same warmed market.")
    check(counts["early"]>0 and counts["liquidations"]>0 and counts["reversal_execution_ties"]>0
          and counts["warmup_legs"]>0, "The cohort did not exercise required completion or causal event paths.")
    for job in plan["held"]:
        controls[job.key] = exact_pair(rows[as_role(job,"primary")]["record"]["tape"],rows[job]["record"]["tape"],job.key,held=True)
    for job in plan["after"]:
        regression[job.key] = exact_pair(rows[as_role(job,"before")]["record"]["tape"],rows[job]["record"]["tape"],job.key)
    fixture = read(DIAG/"unit_fixtures.json")
    seal(DIAG/"ledger_correctness.json",dict(status="PASS",native_trade_legs_reconciled=counts["tape_legs"],
         primary_episodes=len(prim),fixture_tests=6, source="Independently recorded original native matcher messages, each price/FIFO leg checked."))
    seal(DIAG/"policy_correctness.json",dict(status="PASS",opening_no_ops=len(prim),causal_decisions=counts["decisions"],
         no_order_decisions=counts["no_trade_decisions"],fixture_tests=4,natural_completions=counts["early"],
         native_terminal_liquidations=counts["liquidations"]))
    seal(DIAG/"causality_validation.json",dict(status="PASS",future_schedule_prefix_pairs=len(futures),prefix_sha256=futures,
         matched_reset_seed_groups={str(k):next(iter(v)) for k,v in reset.items()},warmup_legs_excluded=counts["warmup_legs"],
         actual_reversals=counts["executed_reversals"],reversal_execution_ties=counts["reversal_execution_ties"],
         cutoff="Native queue sequence before each execution event, with no post-decision or warmup trades."))
    seal(DIAG/"market_transition_parity.json",dict(status="PASS",same_order_reference_pairs=len(controls),tapes=controls,
         equality="Original native RL observer vs inherited compatible observer. Same ordered submissions, filled legs, event queue, "
                  "noise drawings, initial book, reversal state, and cumulative reward. Canonical execution-account name only."))
    seal(DIAG/"execution_accounting.json",dict(status="PASS",episodes=len(rows),native_fill_cash_reconciled=True,
         unique_fill_legs=True,nonnegative_inventory=True,reward_tolerance=1e-12,exact_replay_reward=True))
    seal(DIAG/"regression_isolation.json",dict(status="PASS",sealed_SL_TWAP_pairs=len(regression),tapes=regression,
         reset_isolation_fixture="test_isolated_construction_and_actor_reset"))
    seal(DIAG/"deterministic_replay.json",dict(status="PASS",pairs=len(pairs),one_worker=sorted(serial),eight_workers=sorted(workers),
         native_ledger_decisions_fills_and_reward_sha256=pairs))
    with (DIAG/"validation_episode_summary.csv").open("x",encoding="utf-8",newline="") as stream:
        columns = [*asdict(all_jobs[0]),"reward","settled_t","filled_lots","terminal_lots","native_events","tape_sha256"]
        writer = csv.DictWriter(stream,fieldnames=columns)
        writer.writeheader()
        for job,row in rows.items():
            tape = row["record"]["tape"]
            writer.writerow(dict(**asdict(job),reward=tape["reward"],settled_t=tape["settled_t"],filled_lots=tape["filled_lots"],
                    terminal_lots=tape["terminal_lots"],native_events=len(tape["events"]),tape_sha256=row["digest"]))

    gates = ("unit_fixtures.json","ledger_correctness.json","policy_correctness.json","causality_validation.json",
             "live_configuration.json","market_transition_parity.json","execution_accounting.json","regression_isolation.json",
             "deterministic_replay.json","validation_episode_summary.csv")
    seedbook = MAN/"validation_seed_manifest.json"
    sources = {p.relative_to(OWNER).as_posix():sha(p) for p in sorted((OWNER/"src").glob("*.py"))}
    seal(DIAG/"validation_receipt.json",dict(status="PASS",starts=len(rows),completed=len(rows),cap=LIMIT,
         counts={k:len(v) for k,v in plan.items()},unit_tests=fixture["test_count"],
         validation_seeds_sha256=sha(seedbook),evidence_sha256={k:sha(DIAG/k) for k in gates},
         qualified_source_sha256=sources, registered_jobs_sha256=sha(MAN/"validation_jobs.json"), checked_at=now()))
    print(f"[validation] PASS {len(rows)} starts; {len(controls)} held-order pairs, {len(pairs)} serial/parallel pairs",flush=True)


def run():
    guard_runtime_sources()
    seeds = read(MAN/"validation_seed_manifest.json")
    study = read(MAN/"configuration_manifest.json")
    check(seeds["status"]=="PASS" and seeds["role"]=="validation" and len(seeds["seeds"])==study["validation_seeds_per_cell"]==8 and
          read(DIAG/"unit_fixtures.json")["status"]=="PASS" and read(MAN/"source_identity.json")["status"]=="PASS" and
          read(MAN/"git_provenance_start.json")["status"]=="PASS",
          "Validation seeds, fixtures or source integrity are not authenticated.")
    groups = roster(seeds["seeds"])
    jobs = [j for group in groups.values() for j in group]
    check(len(jobs)==study["validation_planned_starts"]==320 and len({j.key for j in jobs})==len(jobs)<=LIMIT==study["validation_cap"],
          "Validation exceeds its predeclared budget.")
    for path in (STARTS,TAPES):
        path.mkdir(exist_ok=True)
        check(not any(path.iterdir()),"Existing validation start records must be preserved.")
    seal(MAN/"validation_jobs.json",dict(status="LOCKED",starts=len(jobs),cap=LIMIT,
         registered={k:[asdict(j) for j in v] for k,v in groups.items()}))
    snapshot = native_globals()
    live_configuration(seeds["seeds"][0])

    for job in groups["before"]:
        exercise(job)
    anchors = (groups["held"][0],groups["held"][-1])
    tested_serial = {as_role(j,"serial") for j in anchors}
    for ref in anchors:
        base = as_role(ref,"serial")
        exercise(base)
        exercise(ref,held_role="serial")
        exact_pair(read_tape(base)["record"]["tape"],read_tape(ref)["record"]["tape"],ref.key,held=True)
    print("[validation] Stationary and Dynamic native held-order anchors matched",flush=True)
    with multiprocessing.get_context("fork").Pool(8) as pool:
        for i,_ in enumerate(pool.imap_unordered(exercise,groups["primary"],chunksize=1),1):
            if i%32==0:
                print(f"[validation] Eight-worker primary {i}/128",flush=True)
    for i,job in enumerate(reversed(groups["serial"]),1):
        if job not in tested_serial:
            exercise(job)
        if i%32==0:
            print(f"[validation] One-worker replay {i}/128",flush=True)
    for ref in groups["held"]:
        if ref not in anchors:
            exercise(ref)
        exact_pair(read_tape(as_role(ref,"primary"))["record"]["tape"],read_tape(ref)["record"]["tape"],ref.key,held=True)
    for job in groups["after"]:
        exercise(job)
    check(native_globals()==snapshot,"A protected imported native configuration changed during construction or execution.")
    results(groups)


if __name__=="__main__":
    check(sys.dont_write_bytecode and len(sys.argv)==2,"Use Python -B and select units or run.")
    if sys.argv[1]=="units":
        run_fixtures()
    elif sys.argv[1]=="run":
        with (OWNER/"runtime/validation.lock").open("ab") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run()
    else:
        raise ValueError("Unknown validation stage.")

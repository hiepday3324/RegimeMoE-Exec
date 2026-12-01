"""Pre-register the audit, run isolated parity gates, and archive the exact factorial cohort."""
from contextlib import contextmanager
import csv
import fcntl
import itertools
import json
import signal
import subprocess
import sys
import traceback

import numpy as np

from audit_io import (ANALYSIS, BOOTSTRAPS, BOOT_SEED, CONDITIONS, CONFIG, DIAG, EFFECTS, HORIZON,
    LOTS, MANIFESTS, MARKET_END, MATCHES, MODELS, OWNER, PARITY, PARITY_CONDITIONS, POLICIES, PREFLIGHT,
    PROTOCOL, REWARD, REVERSAL, ROOT, SEEDS, SOURCES, TOTAL, WARMUP, WORKERS, now, read, require, seal, sha)
from audit_models import ExpertBank
from audit_native import ALL, Pool, environment, jobs, pack, rollout
from audit_store import ARRAYS, MatchedReset, atomic, entries, episode_parts, load, publish, same_path, validate
from oracle_native import replay_fingerprint
from pilot_config import pressure
from seed_coverage import OUT as NESTED_SEEDS

NATIVE_ROLLOUTS=MANIFESTS/"native_rollouts_complete.json"
REGISTRATION=MANIFESTS/"statistical_registration.json"
SOURCE_SMOKE=DIAG/"smoke_same_market_logits_actions.csv"
CODES=("audit_io.py","audit_inputs.py","audit_models.py","audit_native.py","audit_store.py","run_audit.py",
       "market_probe.py","seed_coverage.py")
PHASE_PAIRS=(("E1","E3"),("E2","E4"),("E5","E6"))


@contextmanager
def lock():
    with (OWNER/"runtime/native.lock").open("ab") as file:
        fcntl.flock(file,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


def table(path,rows):
    require(rows and all(set(x)==set(rows[0]) for x in rows),f"Empty or inconsistent table schema for {path}.")
    with atomic(path,text=True) as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def register():
    rows=[]
    def add(group,lot,name,terms,regime="ALL"):
        rows.append(dict(group=group,inventory=lot,contrast=name,terms=terms,initial_regime=regime))
    for lot in LOTS:
        for key in POLICIES:
            for tag,coeff in EFFECTS.items():
                add("factorial",lot,tag,[[env,key,w] for env,w in zip(CONDITIONS,coeff) if w])
        for reg,specialist in (("BUY","F"),("SELL","A")):
            for env in ("E1","E2","E5"):
                add("specialization",lot,f"{specialist}−G",[[env,specialist,1],[env,"G",-1]],reg)
            for tag in ("E2−E1","E5−E2","E5−E1","E4−E3","E6−E4","E6−E3"):
                add("specialist_clock_or_restoration",lot,tag,
                    [[env,specialist,w] for env,w in zip(CONDITIONS,EFFECTS[tag]) if w],reg)
        for env in CONDITIONS:
            add("oracle_advantage",lot,"Oracle−G",[[env,POLICIES[3],1],[env,"G",-1]])
        for tag,coeff in EFFECTS.items():
            add("oracle_advantage_change",lot,tag,
                [[env,key,w*sign] for env,w in zip(CONDITIONS,coeff) if w
                 for key,sign in ((POLICIES[3],1),("G",-1))])
    rows=[dict(id=i+1,**x) for i,x in enumerate(rows)]
    registration=dict(status="FROZEN",rows=rows,family_size=len(rows),bootstrap_replicates=BOOTSTRAPS,
        random_seed=BOOT_SEED,interval="centered max standardized statistic across the prespecified family, two-sided 95%",
        independent_unit="initialization seed",
        shared_resample="one global vector of 512 matched seed indices per replicate across conditions and inventories; filter for the registered true initial regime within each draw",
        zero_variance="all-identical empirical contrast is degenerate and contributes zero standardized deviations",
        exploratory="Other initial strata, phase decompositions and reward components use point estimates or marginal seed intervals without simultaneous inference.",
        froze_before_main_outcomes=True)
    if REGISTRATION.exists():
        require(read(REGISTRATION)==registration,"Primary statistical registration changed.")
    else:
        seal(REGISTRATION,registration)


def source_configuration(seed):
    prior=read(SOURCES)
    old_config=read(OWNER.parent/"dynamic_horizon_persistence_pilot_v1/manifests/stationary_dynamic_config_comparison.json")
    current={}
    for lot in LOTS:
        current[str(lot)]={}
        for sc,(interval,switch,width) in ALL.items():
            job=jobs(lot,sc,[seed])[0]
            env=environment(job)
            try:
                observed=pressure(env)
                require(observed["market"]==old_config["per_inventory"][str(lot)]["pressure"]
                        and interval==observed["clock"]["decision_interval_s"]
                        and observed["clock"]["horizon_s"]==HORIZON and observed["clock"]["warmup_s"]==WARMUP
                        and observed["clock"]["observation_dimension"]==27+2*lot
                        and job.plan.effective_times==((REVERSAL,) if switch else ()),
                        f"Realized native environment differs for {lot}/{sc}.")
                current[str(lot)][sc]=dict(observed["clock"],schedule=[REVERSAL] if switch else [],
                    expert_lookback_s=width,strategic_class=type(env.agents["strategic_agent"]).__name__)
            finally:
                env.close()
    if not CONFIG.exists():
        seal(CONFIG,dict(status="PASS",market=old_config["per_inventory"]["20"]["pressure"],cells=current,
            same_across_inventories=True,source_hashes=prior["live_native_sources"],
            paper_parity=prior["paper_source_audit"],placement=old_config["strategic_placement"],
            controlled_differences=[
                "The 150s horizon, warmup and market pressure are fixed. Dynamic replaces only the StrategicAgent direction at the scheduled native event.",
                "The clock changes both RL order review/cancellation opportunities and ObservationAgent timestamps. It also changes four directly clock-dependent features.",
                "RLAgent.get_observation normalizes view slices of the latest stored depth in place. NoiseAgent reads this log. An observation can affect later market events even when the execution action submits no orders.",
                "The four-coordinate restoration does not call a second live observation or alter background timing. It uses only events already processed at the native observation.",
            ],action_orders="Same native generate_order logic, rounding, active-volume constraints, cancel/replace, passive price levels and terminal sell.",
            event_tie="Observation −1, RL 0, Noise 1, Strategic 2. At 75s observation and possible execution/fills precede the Strategic turn.",
            actual_counterfactual_warning="Initialization agreement does not imply same post-action order histories or background RNG consumption."))
    if not REWARD.exists():
        seal(REWARD,dict(status="PASS",source={p:sha(ROOT/p) for p in
             ("simulation/agents.py","simulation/market_gym.py","limit_order_book/limit_order_book.py")},
             direction="SELL",reference="best bid sampled by the native pre-action RLAgent at t=0 after warmup",
             formula="sum over priced fill legs [lots * (fill_price − reference_bid)] / initial parent-order lots",
             exact_unit="integer (lots × quote ticks), divided by parent order; no monetary P&L interpretation",
             market_and_passive="Use the native market-match messages, expand active sell matches by their passive counterparty legs, and retain each execution-agent passive ASK match.",
             event_order="Immediately before the native Strategic event at 75s, including any earlier-ordered fills at the same timestamp.",
             liquidation="Native remaining SELL at t=150. Terminal active legs singled out; same price-reference formula.",
             time_series="Remaining quantity inclusive of priced fills through timestamp is marked settled; the t=75 phase cutoff follows native event order instead of a time-only split.",
             midpoint_split="lots × (pre-match midpoint − reference) / parent plus lots × (fill price − pre-match midpoint) / parent. Quote is before the whole incoming market order; missing quotes are kept separate.",
             caveat="Market-relative components and incoming inventory are endogenous to each policy."))


def verify_cell_pair(parts):
    n=len(POLICIES)
    firsts=parts["E1"]["episodes"][::n]
    for i,baseline in enumerate(firsts):
        for a,b in PHASE_PAIRS:
            for j in range(n):
                same_path(episode_parts(parts[a],i*n+j),episode_parts(parts[b],i*n+j),prefix=True)
        own=1 if baseline["initial_buy"] else 2
        for sc in ("E1","E2","E5"):
            same_path(episode_parts(parts[sc],i*n+own),episode_parts(parts[sc],i*n+3),prefix=False)
        for a,b in (("E1","E5"),("E3","E6")):
            for j in range(n):
                left,right=(episode_parts(parts[c],i*n+j) for c in (a,b))
                require(left["observations"][0].tobytes()==right["observations"][0].tobytes()
                        and left["decisions"]["action"][0].tobytes()==right["decisions"]["action"][0].tobytes(),
                        "Restored reset does not exactly match native 15s features and decoded action.")


def key_plots(lot,sc,data,bank):
    for i in range(0,len(data["episodes"]),len(POLICIES)):
        part=episode_parts(data,i)
        for t,obs,windows in zip(part["decisions"]["time"],part["native_observations"],part["lookbacks"]):
            if t%15:
                continue
            a,b=obs.copy(),obs.copy()
            a[-4:],b[-4:]=windows
            for id in "GFA":
                logits=[bank.logits(lot,id,x) for x in (a,b)]
                actions=[bank.expert_action(lot,id,x) for x in (a,b)]
                one_field=[]
                for coordinate in range(-4,0):
                    replacement=a.copy()
                    replacement[coordinate]=b[coordinate]
                    changed=bank.expert_action(lot,id,replacement)
                    one_field.append(float(np.abs(changed-actions[0]).sum()))
                yield dict(inventory=lot,condition=sc,seed=int(part["episode"]["seed"]),carrier_policy="G",
                           native_pre_action_seconds=int(t),evaluated_expert=id,
                           observation_fields=len(obs),lookback_features_changed=int(np.count_nonzero(a!=b)),
                           raw_5s="|".join(map(str,map(float,a[-4:]))),raw_15s="|".join(map(str,map(float,b[-4:]))),
                           logit_5s="|".join(map(str,map(float,logits[0]))),logit_15s="|".join(map(str,map(float,logits[1]))),
                           action_5s="|".join(map(str,map(float,actions[0]))),action_15s="|".join(map(str,map(float,actions[1]))),
                           one_field_5s_to_15s_action_l1="|".join(map(str,one_field)),
                           logit_maxabs=float(np.max(np.abs(logits[1]-logits[0]))),
                           action_l1=float(np.abs(actions[1]-actions[0]).sum()),
                           action_maxabs=float(np.abs(actions[1]-actions[0]).max()))


def preflight():
    register()
    require(read(MANIFESTS/"git_provenance_start.json")["status"]=="PASS","Initial scoped Git policy is not verified.")
    require(all(read(p)["status"]=="PASS" for p in (SOURCES,SEEDS,NESTED_SEEDS)),
            "Historical or seed artifact gate failed.")
    smoke=read(SEEDS)["seed_blocks"]["smoke"]["seeds"]
    source_configuration(smoke[0])
    check=subprocess.run([sys.executable,"-B","-m","unittest","discover","-s",str(OWNER/"tests"),"-v"],
                         cwd=ROOT,capture_output=True,text=True)
    print(check.stderr,flush=True)
    require(check.returncode==0,"Isolated semantic tests failed.")
    bank=ExpertBank()
    identity=bank.identity()
    if MODELS.exists():
        require(read(MODELS)==identity,"Frozen model identity changed across invocations.")
    else:
        seal(MODELS,identity)
    print("[preflight] Native constructors and frozen expert identities verified",flush=True)
    cross,replays,comparisons,inputs=MatchedReset(),[],[],[]
    archived_jobs=0
    replayed_jobs=0
    companion_jobs=0
    try:
        with Pool(1,inspect=True) as one, Pool(WORKERS,inspect=True) as eight:
            for lot in LOTS:
                by={}
                for sc in CONDITIONS:
                    cohort=jobs(lot,sc,smoke)
                    first=rollout(one,bank,cohort,inspect=True,cache=False)
                    archived_jobs+=len(first)
                    second=rollout(eight,bank,cohort,inspect=True,cache=True)
                    replayed_jobs+=len(second)
                    fingerprints=[replay_fingerprint(x) for x in first]
                    require(fingerprints==[replay_fingerprint(x) for x in second],
                            f"One/eight native rewards, actions, observations or fills differ for {lot}/{sc}.")
                    d=pack(lot,second,smoke)
                    meta=dict(lots=lot,condition=sc,seeds=smoke,policies=list(POLICIES),
                              purpose="one-vs-eight smoke",sha256_registration=sha(REGISTRATION))
                    validate(meta,d)
                    smoke_artifact=DIAG/f"smoke_{lot}_{sc}.npz"
                    if smoke_artifact.exists():
                        saved=load(smoke_artifact,meta)
                        require(all(saved[key].tobytes()==d[key].tobytes() for key in d),"Preserved smoke bytes changed.")
                    else:
                        publish(smoke_artifact,meta,d)
                    by[sc]=d
                    cross.update(meta,d)
                    replays.append(dict(lots=lot,condition=sc,episodes=len(second),
                                        detached_getter_parity_on_calls=sum(x["terminal"]["checked_observations"] for x in second),
                                        sha256=sha(smoke_artifact),fingerprints=fingerprints))
                    if sc in ("E2","E4"):
                        inputs.extend(key_plots(lot,sc,d,bank))
                    print(f"[replay] {lot}/{sc} exact for {len(second)} one-vs-eight pairs",flush=True)
                verify_cell_pair(by)
                for sc,stationary in zip(PARITY_CONDITIONS,("E1","E2")):
                    outputs=rollout(eight,bank,jobs(lot,sc,smoke),inspect=True)
                    companion_jobs+=len(outputs)
                    alt=pack(lot,outputs,smoke)
                    meta=dict(lots=lot,condition=sc,seeds=smoke)
                    validate(meta,alt)
                    for i in range(len(outputs)):
                        same_path(episode_parts(by[stationary],i),episode_parts(alt,i),prefix=False)
                    comparisons.append(dict(lots=lot,stationary=stationary,dynamic_no_reversal_factory=sc,
                        episodes=len(outputs),exact_reset=True,exact_full_trajectory=True,
                        replay_fingerprints=[replay_fingerprint(x) for x in outputs]))
    except BaseException:
        attempt=OWNER/"attempts"/f"preflight_failure_{len(list((OWNER/'attempts').glob('preflight_failure_*.json')))+1:02d}.json"
        seal(attempt,dict(status="FAIL",completed_single_worker=archived_jobs,completed_replay_eight_workers=replayed_jobs,
             completed_dynamic_no_reversal=companion_jobs,cause=traceback.format_exc(),updated=now()))
        raise
    if not SOURCE_SMOKE.exists():
        table(SOURCE_SMOKE,inputs)
    require(bank.guard()==identity["tensor_hashes"] and len(cross.by_lot)==len(LOTS)*len(smoke),
            "Frozen tensors or paired reset coverage changed in preflight.")
    if not PARITY.exists():
        seal(PARITY,dict(status="PASS",dynamic_no_reversal=comparisons,matched_reset_seeds=smoke,
             matrices_through_exact_75_before_regime_change=True,stationary_oracle_equals_true_specialist=True,
             restored_reset_exact_expert_input_and_action=True,matched_market_warmup_and_rng=True,
             restored_15s_shadow_native_getter_exact=True,replays=replays,
             native_time_zero_before_first_order=True,same_market_state_inference_sha256=sha(SOURCE_SMOKE)))
    if not PREFLIGHT.exists():
        seal(PREFLIGHT,dict(status="PASS",single_worker_episodes=archived_jobs,exact_eight_worker_replays=replayed_jobs,
             dynamic_no_reversal_episodes=companion_jobs,total_smoke_episodes=archived_jobs+replayed_jobs+companion_jobs,
             seeds=smoke,unit_test_output=check.stderr,parity_sha256=sha(PARITY),at=now()))
    print(f"[preflight] PASS | {archived_jobs+replayed_jobs+companion_jobs} native smoke episodes, separate from main",flush=True)


def protocol():
    inputs=(SEEDS,NESTED_SEEDS,SOURCES,CONFIG,REWARD,MODELS,PARITY,PREFLIGHT,REGISTRATION,
            MANIFESTS/"scientific_preflight.json")
    require(all(read(p)["status"] in ("PASS","FROZEN") for p in inputs),"Mandatory native preflight or integrity did not pass.")
    evidence=dict(status="LOCKED",conditions={sc:dict(execution_interval_s=val[0],reversal=[REVERSAL] if val[1] else [],
        expert_lookback_s=val[2]) for sc,val in CONDITIONS.items()},native_policies=list(POLICIES),inventories=list(LOTS),
        initial_order_side="SELL",horizon_seconds=HORIZON,warmup_seconds=WARMUP,market_only_final_pre_action=MARKET_END,
        cuda_inference=True,workers=WORKERS,matched_seeds=MATCHES,planned_native_episodes=TOTAL,
        native_episodes_unit="one independently reset native rollout for each inventory, condition, seed and policy",
        reuse="Within the new audit prospective pairing only, with distinct preflight and market-only seed groups.",
        inputs={p.relative_to(OWNER).as_posix():sha(p) for p in inputs},
        source={p.relative_to(OWNER).as_posix():sha(p) for p in
                [*(OWNER/"code"/name for name in CODES),*(OWNER/"tests").glob("test_*.py")]},
        archive={k: v.descr if v.names else v.str for k,v in ARRAYS.items()})
    if not PROTOCOL.exists():
        seal(PROTOCOL,evidence)
    require(read(PROTOCOL)==json.loads(json.dumps(evidence)),"Experiment protocol or source drifted.")


def execute():
    protocol()
    if NATIVE_ROLLOUTS.exists():
        require(read(NATIVE_ROLLOUTS)["main_native_episodes"]==TOTAL,"Existing native completion is inconsistent.")
        return
    bank=ExpertBank()
    require(bank.identity()==read(MODELS),"Current frozen model identity changed, main execution suspended.")
    cross=MatchedReset()
    counts={f"{lot}/{sc}":0 for lot in LOTS for sc in CONDITIONS}
    catalog={}
    current=None
    stop=False
    def end(signum,frame):
        nonlocal stop
        stop=True
    previous={s:signal.signal(s,end) for s in (signal.SIGINT,signal.SIGTERM)}
    committed=0
    try:
        with Pool(WORKERS) as pool:
            for (lot,offset), grouped in itertools.groupby(
                    sorted(entries(),key=lambda a:(a[0]["lots"],a[0]["offset"],a[0]["condition"])),
                    key=lambda a:(a[0]["lots"],a[0]["offset"])):
                local={}
                for head,path in grouped:
                    sc,seeds=head["condition"],head["seeds"]
                    current=f"{lot}/{sc}/{offset}"
                    if path.exists():
                        data=load(path,head)
                    elif stop:
                        break
                    else:
                        out=rollout(pool,bank,jobs(lot,sc,seeds))
                        data=pack(lot,out,seeds)
                        publish(path,head,data)
                        del out
                    cross.update(head,data)
                    local[sc]=data
                    n=len(data["episodes"])
                    committed+=n
                    counts[f"{lot}/{sc}"]+=n
                    catalog[path.relative_to(OWNER).as_posix()]=sha(path)
                    print(f"[native] {committed:,}/{TOTAL:,} episodes verified | Strategic{lot} {sc} offset {offset}",flush=True)
                if len(local)==len(CONDITIONS):
                    verify_cell_pair(local)
                if stop:
                    break
        require(bank.guard()==read(MODELS)["tensor_hashes"],"Frozen expert after-state differs.")
        if committed==TOTAL:
            require(set(counts.values())=={MATCHES*len(POLICIES)} and len(cross.physical)==MATCHES
                 and len(cross.by_lot)==MATCHES*len(LOTS),"Native coverage incomplete.")
            seal(NATIVE_ROLLOUTS,dict(status="PASS",main_native_episodes=committed,counts=counts,
                archived_shard_sha256=catalog,complete_phase_prefix_parity=True,stationary_oracle_parity=True,
                restored_reset_parity=True,frozen_tensor_hashes=bank.guard(),isolated_smoke=read(PREFLIGHT)["total_smoke_episodes"],
                native_protocol_sha256=sha(PROTOCOL),failure_jobs=0,at=now()))
        else:
            record_progress("INTERRUPTED",committed,current,None)
    except BaseException:
        record_progress("HOLD",committed,current,traceback.format_exc())
        raise
    finally:
        for s,handler in previous.items():
            signal.signal(s,handler)


def record_progress(status,n,current,error):
    count=len(list((OWNER/"attempts").glob("native_attempt_*.json")))
    seal(OWNER/"attempts"/f"native_attempt_{count+1:02d}.json",
         dict(status=status,verified_shard_episodes=n,active_or_failed_partition=current,details=error,at=now()))


if __name__=="__main__":
    require(sys.dont_write_bytecode and len(sys.argv)==2 and not (OWNER/"complete.json").exists(),
        "Use Python -B with a stage in this open isolated audit.")
    with lock():
        {"register":register,"preflight":preflight,"execute":execute}[sys.argv[1]]()


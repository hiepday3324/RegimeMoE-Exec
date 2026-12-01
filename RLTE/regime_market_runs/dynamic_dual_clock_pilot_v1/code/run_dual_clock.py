"""Preflight and resumable execution of all seven predefined native policies."""
from contextlib import contextmanager
import fcntl
import json
import signal
import subprocess
import sys
import traceback

import numpy as np

from dc_io import (B15, B5, CADENCE, CLOCK, CONFIG, DIAG, DUAL, G15, HORIZON, HORIZON_PILOT, LOTS, MANIFESTS,
    MATCHES, MODELS, NATIVE_COMPLETE, NESTED, O15, OWNER, PARITY, POLICIES, PREFLIGHT, PROTOCOL, RECOGNITION,
    REGISTRY, ROOT, SCENARIOS, SEEDS, SOURCE, TIMING, TOTAL, WARMUP, WORKERS, now, read, require, seal, sha)
from dc_models import guard,load_frozen
from dc_native import Pool,environment,fingerprint,jobs,rollout
from dc_store import ARRAYS,MatchedReset,entries,load,pack,validate,write
from pilot_config import pressure
from reward10k_protocol import hash_value

CODES=("dc_io.py","dc_inputs.py","dc_models.py","dc_features.py","dc_native.py","dc_store.py","run_dual_clock.py")
SCI=MANIFESTS/"scientific_preflight.json"


@contextmanager
def lock():
    with (OWNER/"runtime/native.lock").open("ab") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


def check_market(seed):
    baseline=read(HORIZON_PILOT/"manifests/stationary_dynamic_config_comparison.json")
    evidence={}
    for lot in LOTS:
        for sc in SCENARIOS:
            for policy in (G15,"G5"):
                job=jobs(lot,sc,[seed],(policy,))[0]
                env=environment(job)
                try:
                    native=pressure(env)
                    rt=native["clock"]
                    require(native["market"]==baseline["per_inventory"][str(lot)]["pressure"]
                            and (rt["horizon_s"],rt["decision_interval_s"],rt["warmup_s"],rt["first_decision_s"],
                                 rt["observation_dimension"])==(HORIZON,CLOCK[policy],WARMUP,0,27+2*lot)
                            and env.agents["strategic_agent"].time_delta==CADENCE
                            and job.plan.effective_times==SCENARIOS[sc],
                            f"Market pressure or original environment differs in {lot}/{sc}/{policy}.")
                    evidence[f"{lot}/{sc}/{policy}"]=dict(rt,strategic_schedule=list(job.plan.effective_times))
                finally:
                    env.close()
    return dict(status="PASS",market=baseline["per_inventory"]["20"]["pressure"],cells=evidence,
         native_action_and_reward="Same native SELL account, position constraints, cancel/replace, order matching, reference bid and terminal liquidation.",
         venue_provenance=sha(HORIZON_PILOT/"manifests/stationary_dynamic_config_comparison.json"),
         dynamic_turn_only="Strategic cadence and sizes unchanged. Direction flips only at actual native events.",
         native_observation_caveat="Native expert observations retain their original clock-dependent in-place logged-depth normalization. The virtual 5s branch leaves live depth untouched.")


def unit_tests():
    a=subprocess.run([sys.executable,"-B","-m","unittest","discover","-s",str(OWNER/"tests"),"-v"],
                     cwd=ROOT,text=True,capture_output=True)
    print(a.stderr,flush=True)
    require(a.returncode==0 and "Ran 9 tests" in a.stderr,"Isolated semantic tests failed.")
    return a.stderr


def preflight():
    gates=(SEEDS,NESTED,SOURCE,SCI,MANIFESTS/"git_provenance_start.json")
    require(all(read(p)["status"]=="PASS" for p in gates) and read(REGISTRY)["status"]=="LOCKED",
            "Protected source, seed allocation or statistical preregistration did not pass.")
    require(not PREFLIGHT.exists() and not PROTOCOL.exists(),"Preflight already sealed.")
    smoke_seeds=read(SEEDS)["seed_blocks"]["smoke"]["seeds"]
    configuration=check_market(smoke_seeds[0])
    if not CONFIG.exists():
        seal(CONFIG,configuration)
    else:
        require(read(CONFIG)==configuration,"Preflight native configuration differs from its existing evidence.")
    unit=unit_tests()
    experts,models,identity=load_frozen()
    if not MODELS.exists():
        seal(MODELS,identity)
    else:
        require(hash_value(read(MODELS))==hash_value(identity),"Frozen model verification differs from the earlier attempt.")
    cross=MatchedReset()
    replay=[]
    paras=[]
    clocks=[]
    verified1=verified8=verifiedprobe=0
    shadowcount=virtualcount=0
    try:
        print("[preflight] Frozen model, native market and unit-test gates passed",flush=True)
        with Pool(1,models,inspect=True) as one, Pool(WORKERS,models,inspect=True) as eight:
            for lot in LOTS:
                for sc in SCENARIOS:
                    cohort=jobs(lot,sc,smoke_seeds)
                    a=rollout(one,experts,cohort,inspect=True,cache=False)
                    verified1+=len(a)
                    b=rollout(eight,experts,cohort,inspect=True,cache=True)
                    verified8+=len(b)
                    original={out["job"].key:fingerprint(out) for out in a}
                    require(original=={out["job"].key:fingerprint(out) for out in b},
                            f"Native one-worker and eight-worker replays differ at Strategic{lot}/{sc}.")
                    validation=dict(inventory=lot,scenario=sc,seeds=smoke_seeds,purpose="isolated deterministic replay")
                    archive=pack(lot,sc,b,smoke_seeds)
                    validate(validation,archive)
                    cross.update(validation,archive)
                    path=DIAG/f"smoke_{lot}_{sc}.npz"
                    if path.exists():
                        past=load(path,validation)
                        require(all(past[k].tobytes()==archive[k].tobytes() for k in past),"Partial smoke archive no longer matches.")
                    else:
                        write(path,validation,archive)
                    probes=rollout(eight,experts,jobs(lot,sc,smoke_seeds,(G15,O15),probe=True),inspect=True)
                    verifiedprobe+=len(probes)
                    matched={out["job"].key:fingerprint(out,native_only=True) for out in b if out["job"].source in (G15,O15)}
                    for probe in probes:
                        j=probe["job"]
                        normal=j.key.removesuffix("/probe")
                        match=fingerprint(probe,native_only=True)
                        require(match==matched.pop(normal),f"Extra observations changed the exact {normal} path.")
                        paras.append(dict(inventory=lot,scenario=sc,seed=j.seed,policy=j.source,
                            native_fingerprint=match,unchanged_reward=probe["terminal"]["reward"],
                            native_decisions=len(probe["steps"]),native_end_seconds=probe["terminal"]["terminal_time"],
                            checked_intermediate_probes=probe["terminal"]["checked_pure"]))
                    require(not matched,"Missing native trajectory parity proof.")
                    for outcome in (*b,*probes):
                        j=outcome["job"]
                        if j.source!=DUAL and not j.probe:
                            continue
                        term=outcome["terminal"]
                        router=[r for f in [*(x["frame"] for x in outcome["steps"]),term] for r in f["router_ticks"]]
                        times=[r[0] for r in router]
                        exec_times=[p["frame"]["native_time"] for p in outcome["steps"]]
                        require([r[0] for r in router if r[1]]==exec_times and
                                all(not r[1] and 0<r[0]-r[6]<15 for r in router if r[0]%15)
                                and term["checked_shadow"]==len(router) and term["checked_pure"]==sum(t%15!=0 for t in times),
                                "Read-only snapshot did not verify every scheduled intermediate sample.")
                        clocks.append(dict(job=j.key,prediction_timestamps=times,native_action_timestamps=exec_times,
                             terminal_time=term["terminal_time"],forced_liquidation=term["liquidation"],
                             actual_reversals=term["transitions"],verified_detached_full_5s_fields=term["checked_shadow"]))
                        shadowcount+=term["checked_shadow"]
                        virtualcount+=term["checked_pure"]
                    replay.append(dict(inventory=lot,scenario=sc,one_vs_eight_exact=len(b),
                        plain_control_equals_probed_control=len(probes),artifact_sha256=sha(path),fingerprints=original))
                    print(f"[replay] Strategic{lot}/{sc} | {len(b)} worker pairs and {len(probes)} exact G15/Oracle15 probe pairs",flush=True)
    except BaseException:
        count=len(list((OWNER/"attempts").glob("preflight_*.json")))
        seal(OWNER/"attempts"/f"preflight_{count+1:02d}.json",dict(status="HOLD",one_worker_completed=verified1,
             eight_worker_completed=verified8,probed_control_completed=verifiedprobe,error=traceback.format_exc(),at=now()))
        raise
    require(verified1==verified8==168 and verifiedprobe==48 and len(paras)==48 and virtualcount>0
            and len(cross.physical)==len(smoke_seeds) and len(cross.inventory)==len(LOTS)*len(smoke_seeds),
            "Mandatory parity matrix or matched reset coverage is incomplete.")
    preserved=guard(experts,models,identity)
    seal(PARITY,dict(status="PASS",same_G15_and_Oracle15_trajectories=paras,
        native_fields_compared="Byte-exact warmed market, native RNG, market and execution logs, full causal expert observations, native account, actions, prices and reward including terminal; extra router records ignored for the equality.",
        verified_intermediate_state_guards=virtualcount,exact_compact_vs_detached_native5_calls=shadowcount,
        no_intermediate_native_get_observation=True,no_intermediate_orders_or_cancellations=True,verified_at=now()))
    seal(TIMING,dict(status="PASS",recognition_intervals=RECOGNITION,execution_intervals=CLOCK,warmup_seconds=WARMUP,horizon_seconds=HORIZON,
        schedule_order="Virtual ticks observe the queue head before any native event at that timestamp. Native boundary observes before both execution and a simultaneous Strategic turn.",
        queue_semantics="Peeking and observation from the existing tape. No native queue insertion, no extra get_observation, no expert inference or order submission at a virtual tick.",
        action_rule="Every execution boundary uses the same-timestamp nomination. Only the causal history is carried forward from other router ticks.",
        actual_time_examples=clocks,verified_at=now()))
    seal(PREFLIGHT,dict(status="PASS",unit_tests=9,unit_tests_log=unit,one_vs_eight_pairs=verified8,smoke_episodes=verified1+verified8+verifiedprobe,
        extra_observer_probe_episodes=verifiedprobe,frozen_guard=preserved,native_replays=replay,
        timing_sha256=sha(TIMING),parity_sha256=sha(PARITY),verified_at=now()))
    print(f"[preflight] All gates passed | {verified1+verified8+verifiedprobe} separate native smoke episodes",flush=True)


def protocol():
    sources=[*(OWNER/"code"/name for name in CODES),*(OWNER/"tests").glob("test_*.py")]
    gates=(SEEDS,NESTED,SOURCE,SCI,CONFIG,MODELS,TIMING,PARITY,PREFLIGHT)
    require(all(read(x)["status"]=="PASS" for x in gates) and read(REGISTRY)["status"]=="LOCKED","Mandatory preflight outputs missing.")
    record=dict(status="LOCKED",policies=list(POLICIES),recognition_intervals=RECOGNITION,execution_intervals=CLOCK,
        lots=list(LOTS),scenarios=SCENARIOS,horizon=HORIZON,warmup=WARMUP,strategic_cadence=CADENCE,threshold=.5,
        oracle_privilege="true current pre-action regime only, BUY→F and SELL→A",matching="same initialization seeds across all cells and policies",
        device="deterministic CUDA batch-one native expert inference",workers=WORKERS,independent_native_trading_episodes=TOTAL,
        source={p.relative_to(OWNER).as_posix():sha(p) for p in sources},
        verified_inputs={p.relative_to(OWNER).as_posix():sha(p) for p in (*gates,REGISTRY)},
        array_schema={k:(d.descr if d.names else d.str) for k,d in ARRAYS.items()})
    if not PROTOCOL.exists():
        seal(PROTOCOL,record)
    require(read(PROTOCOL)==json.loads(json.dumps(record)),"Locked pilot scope or code changed.")


def execute():
    protocol()
    require(not NATIVE_COMPLETE.exists(),"Native execution already complete.")
    experts,model,identity=load_frozen()
    require(hash_value(identity)==hash_value(read(MODELS)),"Initial frozen identity differs before full execution.")
    cross=MatchedReset()
    catalog={}
    counts={f"{l}/{s}":0 for l in LOTS for s in SCENARIOS}
    done=0
    todo=None
    halt=False

    def stop(signum,frame):
        nonlocal halt
        halt=True
    old={s:signal.signal(s,stop) for s in (signal.SIGTERM,signal.SIGINT)}
    try:
        with Pool(WORKERS,model) as pool:
            for meta,path in entries():
                lot,sc,offset,seeds=(meta[k] for k in ("inventory","scenario","offset","seeds"))
                todo=f"{lot}/{sc}/{offset}"
                if path.exists():
                    data=load(path,meta)
                elif halt:
                    break
                else:
                    all_out=rollout(pool,experts,jobs(lot,sc,seeds))
                    data=pack(lot,sc,all_out,seeds)
                    write(path,meta,data)
                    del all_out
                cross.update(meta,data)
                n=len(data["episodes"])
                counts[f"{lot}/{sc}"]+=n
                done+=n
                catalog[path.relative_to(OWNER).as_posix()]=sha(path)
                print(f"[pilot] {done:,}/{TOTAL:,} native episodes verified | Strategic{lot} {sc} offset {offset}",flush=True)
                if halt:
                    break
        final=guard(experts,model,identity)
        if done==TOTAL:
            require(set(counts.values())=={MATCHES*len(POLICIES)} and len(cross.physical)==MATCHES
                    and len(cross.inventory)==len(LOTS)*MATCHES,"Subset passed but the full matched matrix is incomplete.")
            seal(NATIVE_COMPLETE,dict(status="PASS",main_episodes=done,by_cell=counts,partitions_sha256=catalog,
                  final_frozen_guard=final,protocol_sha256=sha(PROTOCOL),failed_or_missing_main_rollouts=0,verified_at=now()))
        else:
            progress("INTERRUPTED",done,todo,None)
    except BaseException:
        progress("HOLD",done,todo,traceback.format_exc())
        raise
    finally:
        for s,h in old.items():
            signal.signal(s,h)


def progress(status,n,shard,error):
    count=len(list((OWNER/"attempts").glob("native_*.json")))
    seal(OWNER/"attempts"/f"native_{count+1:02d}.json",dict(status=status,verified_episodes=n,active_shard=shard,error=error,at=now()))


if __name__=="__main__":
    require(sys.dont_write_bytecode and len(sys.argv)==2 and not (OWNER/"complete.json").exists(),"Use Python -B on the open isolated owner.")
    with lock():
        {"preflight":preflight,"execute":execute}[sys.argv[1]]()


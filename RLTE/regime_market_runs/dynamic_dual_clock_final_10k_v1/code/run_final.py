"""Bounded preflight and restart-safe execution of the 300,000 native episodes."""
from collections import deque
from contextlib import contextmanager
import fcntl
import json
import signal
import subprocess
import sys
import time
import traceback

import numpy as np

from df_io import (A, CADENCE, CELLS, CLOCK, CONFIG, DIAG, DUAL, F, G, HORIZON, LOTS, MAN, MATCHES, MODELS, NATIVE, NESTED,
                   O, OWNER, P, PILOT, PREFLIGHT, PROTOCOL, REGISTRY, ROOT, SCENARIOS, SEEDS, SMOKE_N, SOURCE, TOTAL,
                   WARMUP, WORKERS, bind, now, read, require, seal, sha)
from df_native import Pool,environment,fingerprint,jobs,rollout
from df_store import ARRAYS,MatchedReset,entries,load,pack,validate,write
from dc_models import guard,load_frozen
from pilot_config import pressure
from reward10k_protocol import hash_value

SCIENTIFIC=MAN/"scientific_preflight.json"
TIMING=DIAG/"boundary_only_parity.json"
STARTED=MAN/"native_started.json"
LOCKED_CODE=("df_io.py","df_inputs.py","df_native.py","df_store.py","run_final.py")


@contextmanager
def lock():
    with (OWNER/"runtime/benchmark.lock").open("ab") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


def check_configuration(seed):
    original=read(SOURCE)["original_pressure"]
    records={}
    for lot,sc in CELLS:
        j=jobs(lot,sc,[seed],(G,))[0]
        env=environment(j)
        try:
            state=pressure(env)
            t=state["clock"]
            require(state["market"]==original
                    and (t["horizon_s"],t["decision_interval_s"],t["warmup_s"],t["first_decision_s"],
                         t["decision_capacity"],t["observation_dimension"])==(150,15,15,0,10,27+2*lot)
                    and j.plan.effective_times==SCENARIOS[sc],
                    f"Native venue or account differs for Strategic{lot}/{sc}.")
            records[f"{lot}/{sc}"]=dict(t,schedule=list(j.plan.effective_times),max_execution_decisions=10)
        finally:
            env.close()
    return dict(status="PASS",native_pressure=original,cells=records,policies=list(P),
                strategic_cadence_s=CADENCE,horizon_s=HORIZON,warmup_s=WARMUP,expert_execution_s=CLOCK,
                static_reset_lookback_s=15,temporal_observation_interval_s=5,temporal_inference_interval_s=15,
                side="SELL",threshold=.5,hysteresis=False,generalist_abstention=False,
                source_of_expert_observations="native unmodified 15s observations at execution boundaries",
                scheduled_and_executed="Only processed Strategic events define labels. At an exact tie observation/execution precede reversal.",
                initialization="native warmed order book and actual seeded BUY/SELL direction; same matched seed across inventories and scenarios",
                native_reward="sum of priced SELL fill quantity times (price minus the native reset best bid), divided by parent order",
                closed_pilot_config_sha256=read(SOURCE)["pilot_config_sha256"])


def model_bank():
    experts,model,identity=load_frozen()
    original=read(PILOT/"diagnostics/frozen_model_identity.json")
    require(hash_value(original)==hash_value(identity),"Native model/classifier/scaler identities differ from the pilot.")
    if MODELS.exists():
        require(hash_value(read(MODELS))==hash_value(identity),"Confirmed frozen identities differ from the preregistered manifest.")
    else:
        seal(MODELS,identity)
    return experts,model,identity


def router_rows(x):
    frames=[*(r["frame"] for r in x["steps"]),x["terminal"]]
    return [row for f in frames for row in f["router_ticks"]]


def check_boundary_equivalence(a,b):
    require(a["job"].seed==b["job"].seed and a["reset"]["reset_features"]==b["reset"]["reset_features"]
            and fingerprint(a,native_only=True)==fingerprint(b,native_only=True),
            "Skipping intermediate probability calls changed the market, action or policy reward.")
    fast=router_rows(a)
    slow=router_rows(b)
    require(len(fast)==len(slow),"Boundary-only scoring changed the independent history scope.")
    skipped=later=0
    for row,z in zip(fast,slow,strict=True):
        require(all(row[k]==z[k] for k in (0,1,2,3,5,6,7,8)) and
                row[10].tobytes()==z[10].tobytes() and row[11].tobytes()==z[11].tobytes(),
                "The continuous reference has a different causal observation or history.")
        if row[1]:
            require(row[4]==z[4] and np.float64(row[9]).tobytes()==np.float64(z[9]).tobytes(),
                    "The frozen boundary probability or nominated specialist differs.")
            later+=int(row[0]>0)
        else:
            require(row[4]==-1 and np.isnan(row[9]) and np.isfinite(z[9]),
                    "An unregistered intermediate inference call or nomination was recorded.")
            skipped+=1
    return later,skipped


def record_attempt(stage,details):
    dest=OWNER/"attempts"
    count=len(list(dest.glob(stage+"*.json")))
    seal(dest/f"{stage}_{count+1:02d}.json",dict(details,observed_at=now()))


def preflight():
    require(not PREFLIGHT.exists() and not PROTOCOL.exists(),"Preflight is already sealed.")
    inputs=(SEEDS,NESTED,SOURCE,SCIENTIFIC,MAN/"git_provenance_start.json")
    require(all(read(x)["status"]=="PASS" for x in inputs) and read(REGISTRY)["status"]=="LOCKED",
            "Missing seed reservation, original source validation or integrity gate.")
    smoke=read(SEEDS)["seed_blocks"]["smoke"]["seeds"]
    configuration=check_configuration(smoke[0])
    if CONFIG.exists():
        require(read(CONFIG)==configuration,"Run configuration differs from the preserved earlier check.")
    else:
        seal(CONFIG,configuration)
    tests=subprocess.run([sys.executable,"-B","-m","unittest","discover","-s",str(OWNER/"tests"),"-v"],
                       cwd=ROOT,capture_output=True,text=True)
    print(tests.stderr,flush=True)
    require(tests.returncode==0 and "Ran 6 tests" in tests.stderr,"An isolated preflight test failed.")
    experts,model,identity=model_bank()
    print("[preflight] market, deterministic CUDA experts, classifiers and normalizers match the sealed pilot",flush=True)
    cross=MatchedReset()
    results=[]
    n1=n8=ncontrol=nreference=exact=saved=shadow=readonly=0
    try:
        with Pool(1,model,inspect=True) as one, Pool(WORKERS,model,inspect=True) as eight:
            for lot,sc in CELLS:
                cohort=jobs(lot,sc,smoke)
                a=rollout(one,experts,cohort,inspect=True,cache=False)
                n1+=len(a)
                b=rollout(eight,experts,cohort,inspect=True,cache=True)
                n8+=len(b)
                fingerprint1={o["job"].key:fingerprint(o) for o in a}
                require(fingerprint1=={o["job"].key:fingerprint(o) for o in b},
                        f"One-vs-eight replay failed at Strategic{lot}/{sc}.")
                head=dict(inventory=lot,scenario=sc,seeds=smoke,purpose="preflight native replay")
                data=pack(lot,sc,b,smoke)
                validate(head,data)
                cross.update(head,data)
                file=DIAG/f"smoke_{lot}_{sc}.npz"
                if file.exists():
                    prior=load(file,head)
                    require(all(prior[x].tobytes()==data[x].tobytes() for x in data),"Partial smoke tape differs.")
                else:
                    write(file,head,data)
                extra=jobs(lot,sc,smoke,(G,O),probe=True)+jobs(lot,sc,smoke,(DUAL,),reference=True)
                proofs=rollout(eight,experts,extra,inspect=True,cache=True)
                normal={(o["job"].seed,o["job"].source):o for o in b}
                cell=dict(inventory=lot,scenario=sc,worker_pairs=len(a),smoke_archive_sha256=sha(file),
                          native_worker_fingerprints=fingerprint1,control_probe_pairs=[],continuous_dual_references=[])
                for out in proofs:
                    job=out["job"]
                    reference=normal[job.seed,job.source]
                    end=out["terminal"]
                    shadow+=end["checked_shadow"]
                    readonly+=end["checked_pure"]
                    if job.probe:
                        ncontrol+=1
                        key=fingerprint(out,native_only=True)
                        require(key==fingerprint(reference,native_only=True),
                                "An intermediate observer altered G15 or Oracle15 events, RNG, actions, fills or reward.")
                        cell["control_probe_pairs"].append(dict(seed=job.seed,policy=job.source,identical_native_sha256=key,
                            checked_readonly_intermediate_observations=end["checked_pure"]))
                    else:
                        nreference+=1
                        p,q=check_boundary_equivalence(reference,out)
                        exact+=p
                        saved+=q
                        cell["continuous_dual_references"].append(dict(seed=job.seed,exact_later_boundary_probabilities_and_actions=p,
                                                                  skipped_intermediate_score_calls=q))
                for out in b:
                    shadow+=out["terminal"]["checked_shadow"]
                    readonly+=out["terminal"]["checked_pure"]
                results.append(cell)
                print(f"[replay] Strategic{lot}/{sc} | {len(a)} exact worker pairs and {len(proofs)} bounded equivalence probes",flush=True)
    except BaseException:
        record_attempt("preflight",dict(status="HOLD",one_worker_episodes=n1,eight_worker_episodes=n8,
            probed_control_episodes=ncontrol,continuous_dual_reference_episodes=nreference,error=traceback.format_exc()))
        raise
    require(n1==n8==len(CELLS)*SMOKE_N*len(P) and ncontrol==len(CELLS)*SMOKE_N*2
            and nreference==len(CELLS)*SMOKE_N and len(cross.physical)==SMOKE_N
            and len(cross.inventory)==len(LOTS)*SMOKE_N and exact>0 and saved>0,
            "Required bounded parity or matched native reset coverage is incomplete.")
    after=guard(experts,model,identity)
    seal(TIMING,dict(status="PASS",true_pre_action_regime_only=True,boundary_only_bitwise_identical=True,
        checked_later_probabilities_nominations_actions=exact,skipped_intermediate_probability_calls=saved,
        zero_intermediate_order_requests_and_mutations=True,checked_intermediate_state_guards=readonly,
        exact_compact_fields_vs_detached_native5_calls=shadow,probe_details=results,verified_at=now()))
    seal(PREFLIGHT,dict(status="PASS",unit_tests=6,unit_output=tests.stderr,
        worker_pairs=n8,probed_control_pairs=ncontrol,continuous_scoring_parity_pairs=nreference,
        completed_native_smoke_episodes=n1+n8+ncontrol+nreference,boundary_parity_sha256=sha(TIMING),
        frozen_guard=after,completed_at=now()))
    print(f"[preflight] PASS | {n1+n8+ncontrol+nreference} separate native smoke episodes; {exact} exact later boundary decisions",flush=True)


def protocol():
    checks=(SEEDS,NESTED,SOURCE,SCIENTIFIC,CONFIG,MODELS,PREFLIGHT,TIMING,MAN/"git_provenance_start.json")
    require(all(read(x)["status"]=="PASS" for x in checks) and read(REGISTRY)["status"]=="LOCKED","Preflight gate missing.")
    paths=[*(OWNER/"code"/p for p in LOCKED_CODE),*(OWNER/"tests").glob("test_*.py")]
    doc=dict(status="LOCKED",native_main_episodes=TOTAL,cells=[list(a) for a in CELLS],
        seeds_per_cell=MATCHES,policies=list(P),execution_interval_s=CLOCK,history_interval_s=5,
        probability_inference_interval_s=15,threshold=.5,working_orders_persist_at_intermediate_ticks=True,
        scheduler="same sealed pilot virtual read-only observation adapter; original native 15s execution and orders",
        native_experts="original inventory-specific deterministic CUDA batch-one checkpoints",workers=WORKERS,
        array_schema={k:v.descr if v.names else v.str for k,v in ARRAYS.items()},
        source={x.relative_to(OWNER).as_posix():sha(x) for x in paths},
        pinned_inputs={x.relative_to(OWNER).as_posix():sha(x) for x in (*checks,REGISTRY)})
    if not PROTOCOL.exists():
        seal(PROTOCOL,doc)
    require(read(PROTOCOL)==json.loads(json.dumps(doc)),"Registered protocol or isolated execution code changed.")
    if STARTED.exists():
        require(read(STARTED)["protocol_sha256"]==sha(PROTOCOL),"Existing run-start receipt differs.")
    else:
        seal(STARTED,dict(status="ACTIVE",protocol_sha256=sha(PROTOCOL),planned_native_episodes=TOTAL,started_at=now()))


def execute():
    protocol()
    require(not NATIVE.exists(),"The fixed main matrix is already sealed.")
    experts,model,identity=model_bank()
    cross=MatchedReset()
    counts={f"{lot}/{sc}":0 for lot,sc in CELLS}
    by_policy={p:0 for p in P}
    catalog={}
    n=0
    current=None
    interrupt=False
    rate=deque(maxlen=12)

    def stop(signum,frame):
        nonlocal interrupt
        interrupt=True
    handlers={sig:signal.signal(sig,stop) for sig in (signal.SIGINT,signal.SIGTERM)}
    try:
        with Pool(WORKERS,model) as pool:
            for meta,path in entries():
                lot,sc,block,seeds=(meta[k] for k in ("inventory","scenario","offset","seeds"))
                current=f"{lot}/{sc}/{block}"
                if path.exists():
                    data=load(path,meta)
                    restored=True
                elif interrupt:
                    break
                else:
                    old=time.monotonic()
                    d=rollout(pool,experts,jobs(lot,sc,seeds),inspect=False,cache=True)
                    data=pack(lot,sc,d,seeds)
                    write(path,meta,data)
                    del d
                    restored=False
                    rate.append((len(data["episodes"]),time.monotonic()-old))
                cross.update(meta,data)
                added=len(data["episodes"])
                n+=added
                for p in by_policy:
                    by_policy[p]+=len(seeds)
                counts[f"{lot}/{sc}"]+=added
                catalog[path.relative_to(OWNER).as_posix()]=sha(path)
                if restored:
                    progress="archive resumed"
                else:
                    nrows=sum(k[0] for k in rate)
                    seconds=sum(k[1] for k in rate)
                    speed=nrows/seconds
                    progress=f"{speed:.1f} episodes/s over {len(rate)} recent shards"
                print(f"[final native] {n:,}/{TOTAL:,} verified | Strategic{lot} {sc} offset {block:,} | {progress}",flush=True)
                if interrupt:
                    break
        after=guard(experts,model,identity)
        if n==TOTAL:
            require(set(counts.values())=={MATCHES*len(P)} and set(by_policy.values())=={60000}
                and len(cross.physical)==MATCHES and len(cross.inventory)==len(LOTS)*MATCHES and len(catalog)==600,
                "Main native matrix is missing a matched cell, policy or initialization.")
            seal(NATIVE,dict(status="PASS",episodes=n,episodes_by_cell=counts,episodes_by_policy=by_policy,
                matched_seed_resets=MATCHES,partitions_sha256=catalog,protocol_sha256=sha(PROTOCOL),
                failed_or_missing_main_jobs=0,final_frozen_guard=after,finished_at=now()))
        else:
            record_attempt("native",dict(status="INTERRUPTED",complete_shard_episodes=n,active_shard=current))
    except BaseException:
        record_attempt("native",dict(status="HOLD",complete_shard_episodes=n,active_shard=current,error=traceback.format_exc()))
        raise
    finally:
        for s,h in handlers.items():
            signal.signal(s,h)


if __name__=="__main__":
    require(sys.dont_write_bytecode and len(sys.argv)==2 and not (OWNER/"complete.json").exists(),
            "Use Python -B against the open isolated experiment.")
    with lock():
        {"preflight":preflight,"execute":execute}[sys.argv[1]]()


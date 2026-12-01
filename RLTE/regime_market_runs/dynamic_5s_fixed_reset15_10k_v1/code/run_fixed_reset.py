
"""Preflight and resume the predeclared two-policy FixedReset native benchmark."""
import argparse
from contextlib import contextmanager
import fcntl
import os
import signal
import subprocess
import sys
import time
from uuid import uuid4

import numpy as np

from fixed_io import (AUDIT, BATCH, BENCHMARK, BOOT_SEED, BOOTSTRAPS, CELLS, CONTRASTS, CONTROLS, DIAG,
                      MANIFESTS, MODELS, NEW, OWNER, PER_CELL, POLICIES, PREFLIGHT, PROTOCOL, SCHEDULES,
                      SEEDS, TOTAL, WORKERS, now, provenance, read, require, seal, sha)
from fixed_native import FixedPool, fixed_rollout, original, packed, replay_fingerprint
from fixed_storage import controls, entries, load, publish, validate
from reset_static_models import load_models
from validate_fixed_reset import INDEPENDENT, PARITY
from binary_native import native_models
from run_binary import verify_classifier_meaning
from run_oracle import confirm_expert_architecture

CORE=("code/fixed_io.py","code/fixed_inputs.py","code/fixed_native.py","code/fixed_storage.py","code/run_fixed_reset.py",
      "code/validate_fixed_reset.py","tests/test_fixed_reset.py")
START=MANIFESTS/"execution_started.json"


@contextmanager
def lock():
    path=OWNER/".fixed_reset.lock"
    require(not path.is_symlink(),"Experiment lock cannot be an alias.")
    try:
        handle=path.open("xb")
    except FileExistsError:
        handle=path.open("rb")
    with handle:
        fcntl.flock(handle.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


def pins():
    return {path:sha(OWNER/path) for path in CORE}


def plan():
    return dict(schema="native-dynamic-5s-restored-static-reset-v1",native=dict(inventory=[20,60],
        market="Native Dynamic Strategic",execution_side="SELL",warmup_seconds=15,interval_seconds=5,horizon_seconds=150,
        strategic_cadence_seconds=3,schedules={n:list(v) for n,v in SCHEDULES.items()},inference="original deterministic CUDA batch-one",
        native_workers=WORKERS,reward="unchanged",observation_width={"20":67,"60":147},action_width=7),
        source_benchmark_receipt_sha256=sha(BENCHMARK/"complete.json"),source_root_cause_sha256=sha(AUDIT/"complete.json"),
        archived_policies=list(CONTROLS),new_policies=list(NEW),native_episodes=TOTAL,matched_seeds_per_cell=PER_CELL,
        batch_seeds=BATCH,reset=dict(lookback_seconds=15,phase="first pre-action native t=0",model="Static-Old",
            features=["native requested market-order imbalance","short midpoint drift in native price units","cumulative midpoint drift"],
            history="already processed inclusive [-15,0], earliest actual midpoint row at or after left bound",
            sidecar_only=True,cutoffs={"Hybrid":{"A_lte":.20,"F_gte":.60},"Binary":{"F_gte":.5}},
            positive_class="BUY"),temporal=dict(model="Temporal-5s",native_observation_and_history="original 5s, including first entry",
            thresholds="unchanged per stack",confirmations={NEW[0]:2,NEW[1]:1},experts="unchanged feed-forward deterministic G/F/A",
            leak_free_inputs="native causal observation and a reset-only 3-feature projection, no direction or schedule"),
        analysis=dict(contrasts=[[POLICIES[i],POLICIES[j]] for i,j in CONTRASTS],primary_cells=6,family_size=36,
            bootstrap_reps=BOOTSTRAPS,bootstrap_seed=BOOT_SEED,seed_unit="whole matched seed vector with shared draws per cell",
            complete_population=True,simultaneous_intervals="95% max absolute centered standardized bootstrap mean over 36 primary contrasts",
            subgroup_intervals="raw 95% percentile paired bootstrap exploratory BUY / SELL",
            oracle_gap_recovery="ratio of paired means, 95% joint whole-seed percentile using the same main-cell draws; no clipping",
            reward_units="unchanged native RLTE units",tail="worst 5% mean, empirical 5th percentile and minimum",
            retained_prior_families=[24,30,36],early_settlement="completed prior native intervals carried forward at 5/10/15s; first reversal clock uses actual events",
            post_reversal="strictly after event and before next reversal, eligible decisions and same-epoch exposed time; endogenous paths",
            interpretation="full restoration of old static model and input, not a lookback-only reward intervention",global_history="unverified"))


def check_independence():
    a,b=read(PARITY),read(INDEPENDENT)
    require(a["status"]==b["status"]=="PASS" and a["archived_reset_checks"]==512
            and b["seed_manifest_sha256"]==sha(SEEDS)
            and b["native_reset_only"]==2000 and b["full_episodes"]==b["execution_orders"]==0,
            "Reset-only temporal or input-integrity measurements are incomplete.")


def smoke(experts,fitted,statics):
    cohort=read(SEEDS)["diagnostic_seed_blocks"]
    jobs=[j for lot,sc in CELLS for j in original.jobs_for(lot,sc,cohort[f"{lot}/{sc}/smoke"]["seeds"],NEW)]
    with FixedPool(1,True) as one:
        a=fixed_rollout(one,experts,fitted,statics,jobs,inspect=True,cache=False)
    with FixedPool(WORKERS,True) as eight:
        b=fixed_rollout(eight,experts,fitted,statics,jobs[1:]+jobs[:1],inspect=True,cache=True)
    compare={o["job"].key:replay_fingerprint(o) for o in b}
    hashes={}
    checked=0
    directions=set()
    effective=set()
    executions_with_early_end=0
    price_count=0
    for ep in a:
        job=ep["job"]
        raw=replay_fingerprint(ep)
        require(raw==compare.pop(job.key),f"One-versus-eight-worker or cache replay changed: {job.key}.")
        hashes[job.key]=raw
        directions.add(ep["reset"]["initial_regime_label"])
        executions_with_early_end+=int(ep["terminal"]["terminal_time"]<150)
        for event in ep["terminal"]["transitions"]:
            effective.add(event["effective_strategic_event_time"])
        # For the same native path, the unchanged Temporal model and warm-start history
        # must give the original probability at every later decision.
        original_temporal=original.frozen5.Hybrid5(job.lots,*fitted[job.lots])
        for j,step in enumerate(ep["steps"]):
            obs=step["frame"]["observation"]
            route=step["decision"]
            candidate=original_temporal.decide(obs)
            if j==0:
                features=route["restored_static_features"]
                private=obs.copy()
                private[-4]=np.float32(features[0])
                private[-1]=np.float32(features[1]/10)
                old_frozen=experts.old_static[job.lots].decide(private)
                require(private[0]==obs[0]==0 and abs(old_frozen.probability_buy-route["probability_buy"])<2e-15,
                        f"Private classifier-only parity differs at {job.key}.")
            else:
                require(candidate["probability_buy"]==route["probability_buy"]
                        and candidate["classifier_source"]==route["classifier_source"]
                        and "restored_static_features" not in route,
                        f"FixedReset altered the frozen Temporal input or probability at {job.key}/{j}.")
                checked+=1
    require(not compare and directions=={"buy","sell"} and effective and executions_with_early_end>0 and checked,
            "Smoke cohort lacked both regimes or verified early-termination and Temporal paths.")
    for lot,sc in CELLS:
        subset=[ep for ep in a if (ep["job"].lots,ep["job"].scenario)==(lot,sc)]
        seeds=cohort[f"{lot}/{sc}/smoke"]["seeds"]
        d=packed(lot,subset,seeds)
        validate(dict(lots=lot,scenario=sc,seeds=seeds),d,statics=statics)
        price_count+=len(d["fills"])
    return dict(one_vs_eight_matches=len(hashes),unique_native_smoke_jobs=len(hashes),
         smoke_episodes=2*len(hashes),first_temporal_history_is_native_5s=True,exact_frozen_later_probabilities=checked,
         native_fill_legs=price_count,initial_regimes=sorted(directions),executed_reversal_ticks=sorted(effective),
         early_termination_jobs=executions_with_early_end,replays=hashes)


def preflight():
    require(not any(x.exists() for x in (PROTOCOL,PREFLIGHT,MODELS,START)),"Preflight is already sealed or interrupted after publication.")
    require(read(MANIFESTS/"verified_inputs.json")["status"]=="PASS" and read(SEEDS)["status"]=="PASS"
            and read(MANIFESTS/"git_provenance_start.json")["status"]=="PASS","Verified source and seed provenance are required.")
    check_independence()
    current=pins()
    test=subprocess.run([sys.executable,"-B",str(OWNER/"tests/test_fixed_reset.py")],capture_output=True,text=True,check=False)
    require(test.returncode==0 and "Ran 11 tests" in test.stderr,f"Isolated tests failed:\n{test.stderr}")
    experts,fitted,identity=native_models()
    statics=load_models()
    architecture=confirm_expert_architecture(experts)
    classifiers=verify_classifier_meaning(fitted)
    checks=smoke(experts,fitted,statics)
    require(original.guard_models(experts,fitted)==identity["in_memory"] and pins()==current,"Frozen checkpoints or runner changed.")
    provenance("preflight")
    seal(MODELS,dict(identity=identity,architecture=architecture,classifiers=classifiers,
                    old_and_new_static={f"{k[0]}/{k[1]}":v.identity for k,v in statics.items()}))
    seal(PREFLIGHT,dict(status="PASS",unit_tests=11,unit_log=test.stderr,**checks,
          parity_sha256=sha(PARITY),independent_reset_validation_sha256=sha(INDEPENDENT),verified_at=now()))
    seal(PROTOCOL,dict(protocol=plan(),source_sha256=current,preflight_sha256=sha(PREFLIGHT),
                      model_identity_sha256=sha(MODELS),seed_manifest_sha256=sha(SEEDS),registered_at=now()))
    print(f"[preflight] 11 tests, {checks['one_vs_eight_matches']} exact worker replays, {checks['exact_frozen_later_probabilities']} unchanged later probabilities; protocol sealed",flush=True)


def registered():
    p=read(PROTOCOL)
    require(p["protocol"]==plan() and p["preflight_sha256"]==sha(PREFLIGHT) and read(PREFLIGHT)["status"]=="PASS"
            and p["model_identity_sha256"]==sha(MODELS) and p["seed_manifest_sha256"]==sha(SEEDS)
            and p["source_sha256"]==pins(),"Frozen registered run changed.")
    return p


def execute():
    registered()
    reflect=read(MANIFESTS/"scientific_preflight.json")
    require(reflect["status"]=="PASS" and reflect["baseline_sha256"]==sha(MANIFESTS/"scientific_before.json"),
            "Successful post-preflight integrity check is required before reward episodes.")
    attempt=uuid4().hex
    receipt=OWNER/"attempts"/f"execution_{attempt}.json"
    committed=0
    status=dict(status="incomplete",protocol_sha256=sha(PROTOCOL),expected=TOTAL)
    stop=False
    def interrupted(*unused):
        nonlocal stop
        stop=True
        print("[execution] stopping after the current complete partition is sealed",flush=True)
    for sig in (signal.SIGINT,signal.SIGTERM):
        signal.signal(sig,interrupted)
    try:
        plan_entries=list(entries())
        expected={f.name for _,f in plan_entries}
        require({f.name for f in (OWNER/"decisions").glob("*.npz")}<=expected,"Unknown fixed-reset outputs in decisions.")
        if START.exists():
            require(read(START)["protocol_sha256"]==sha(PROTOCOL),"Resume cannot change the registered protocol.")
        else:
            require(not any(f.exists() for _,f in plan_entries),"Unexpected partition before execution began.")
            seal(START,dict(protocol_sha256=sha(PROTOCOL),expected=TOTAL,started_at=now()))
        models,fitted,identity=native_models()
        statics=load_models()
        frozen=read(MODELS)
        require(original.hash_value(identity)==original.hash_value(frozen["identity"])
                and {f"{k[0]}/{k[1]}":v.identity for k,v in statics.items()}==frozen["old_and_new_static"],
                "Frozen model or deterministic runtime changed since smoke.")
        pending=[]
        for h,path in plan_entries:
            if path.exists():
                ref=controls(h["lots"],h["scenario"],h["index"],h["seeds"])
                committed+=len(load(path,h,ref,statics)["episodes"])
            else:
                pending.append((h,path))
        print(f"[execution] {committed:,}/{TOTAL:,} sealed native episodes; {len(pending)} partitions remaining",flush=True)
        began=time.monotonic()
        before=committed
        if pending:
            with FixedPool(WORKERS,False) as pool:
                for j,(h,path) in enumerate(pending,1):
                    if stop:
                        break
                    lot,sc,seeds=h["lots"],h["scenario"],h["seeds"]
                    ref=controls(lot,sc,h["index"],seeds)
                    outputs=fixed_rollout(pool,models,fitted,statics,original.jobs_for(lot,sc,seeds,NEW))
                    data=packed(lot,outputs,seeds)
                    publish(path,h,data,ref,statics)
                    committed+=len(data["episodes"])
                    if j==1 or j%5==0 or committed==TOTAL:
                        rate=(committed-before)/max(time.monotonic()-began,.001)
                        print(f"[execution] {committed:,}/{TOTAL:,} sealed | {lot}/{sc} | {rate:.1f} episodes/s",flush=True)
                    if j%40==0:
                        require(original.guard_models(models,fitted)==identity["in_memory"],"Frozen parameters changed during execution.")
        require(original.guard_models(models,fitted)==identity["in_memory"],"Frozen parameters changed in memory.")
        status.update(status="rollouts_complete" if committed==TOTAL else "interrupted",frozen_after=identity["in_memory"])
    except BaseException as fault:
        status.update(status="FAIL",error=f"{type(fault).__name__}: {fault}")
        raise
    finally:
        seal(receipt,dict(status,committed_native_episodes=committed,finished_at=now()))


if __name__=="__main__":
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("stage",choices=("preflight","execute"))
    opt=args.parse_args()
    require(sys.dont_write_bytecode and os.environ.get("CUBLAS_WORKSPACE_CONFIG")==":4096:8"
            and OWNER.is_dir() and not OWNER.is_symlink() and not (OWNER/"complete.json").exists(),
            "Use the pinned WSL/CUDA environment with -B and an unused completion destination.")
    with lock():
        if opt.stage=="preflight":
            try:
                preflight()
            except BaseException as error:
                seal(OWNER/"attempts"/f"preflight_failure_{uuid4().hex}.json",
                     dict(status="FAIL",error=f"{type(error).__name__}: {error}",at=now()))
                raise
        else:
            execute()

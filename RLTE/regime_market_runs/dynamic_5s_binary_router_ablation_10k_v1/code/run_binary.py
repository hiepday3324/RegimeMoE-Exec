
"""Preflight and resume the exact two-policy Binary native experiment."""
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

from binary_io import (BATCH, BENCHMARK, BOOTSTRAPS, BOOT_SEED, CELLS, CONTRASTS, CONTROLS, MANIFESTS, MODELS, NEW, ORACLES,
                       ORACLE_SHA, OWNER, POLICIES, PREFLIGHT, PROTOCOL, SCHEDULES, SEEDS, TOTAL, TRAINING, WORKERS, audit_git,
                       now, read, require, seal, sha)
from binary_native import PricePool, binary_rollout, native_models, original, packed
from binary_storage import entries, load, publish, source_population, validate
from oracle_native import replay_fingerprint
from reward10k_protocol import hash_value
from run_oracle import compare_archived_controls, confirm_expert_architecture

START=MANIFESTS/"binary_execution_started.json"
FILES=("code/binary_io.py","code/binary_policy.py","code/binary_native.py","code/binary_storage.py",
       "code/run_binary.py","tests/test_binary.py")


@contextmanager
def lock():
    path=OWNER/".binary.lock"
    require(not path.is_symlink(),"The experiment lock cannot be a symlink.")
    try:
        file=path.open("xb")
    except FileExistsError:
        file=path.open("rb")
    with file:
        fcntl.flock(file.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


def pins():
    return {path:sha(OWNER/path) for path in FILES}


def plan():
    return dict(schema="native-dynamic-5s-binary-routing-ablation-v1",native=dict(inventory=[20,60],
        market="Native Dynamic Strategic",execution_side="SELL",warmup_seconds=15,interval_seconds=5,horizon_seconds=150,
        strategic_cadence_seconds=3,schedules={name:list(val) for name,val in SCHEDULES.items()},
        inference="original deterministic frozen lot-specific CUDA batch-one",native_workers=8,reward="unchanged",
        observation_width={"20":67,"60":147},action_width=7), archived_policies=["G","Hybrid-5s","Oracle-Hysteresis","Oracle-Immediate"],
        new_policies=list(NEW),oracle_receipt_sha256=ORACLE_SHA,native_episodes=TOTAL,matched_seeds_per_cell=10000,batch_seeds=BATCH,
        seed_role="same sealed previously inspected evaluation population, no new registrations",
        binary=dict(cutoff=.5,buy_includes_equality=True,classes={"sell":0,"buy":1},mapping={"buy":"F","sell":"A"},
                    reset="frozen Static-5s",later="frozen Temporal-5s",abstention=False,confirmation={NEW[0]:2,NEW[1]:1},
                    inputs="native causal observation only"),
        fill_prices="actual execution prices from native MarketOrderFill passive match legs; mode 0 active, 1 passive",
        inference_plan=dict(contrasts=[[POLICIES[a],POLICIES[b]] for a,b in CONTRASTS],family_size=36,population="all matched seeds",
            bootstrap_reps=BOOTSTRAPS,bootstrap_seed=BOOT_SEED,
            bootstrap="PCG64 complete matched seed vectors, shared draws within a cell; independent draws across disjoint cells",
            intervals="two-sided 95% max absolute centered bootstrap mean divided by observed SE across all 36 contrasts",
            raw_intervals="percentile paired whole-seed bootstrap",conditional="BUY/SELL start are exploratory subgroup intervals",
            archived_families="retain prior 24 and 30 separately, no adjustment with these 36",
            exact_bridges="native integer ticks and exact rational differences of recorded binary64 rewards",
            lower_tail="mean of smallest ceil(.05*n); also minimum and empirical fifth percentile",
            post_reversal="effective event strictly precedes decision; rule-specific and common two-observation opportunities; censoring separate",
            uncertainty="old neutral zone 0.20 < p_buy < 0.60 as descriptive nominated-only decision stratum"))


def verify_classifier_meaning(fitted):
    facts={}
    for lots in (20,60):
        for i,kind in enumerate(("static","temporal")):
            folder=TRAINING/"models"/f"{kind}{lots}"
            cfg=read(folder/"classifier.json")
            norm=read(folder/"normalizer.json")
            model=fitted[lots][i]
            require(cfg["classes"]=={"sell":0,"buy":1} and sha(folder/"normalizer.json")==cfg["normalizer_sha256"]
                    and cfg["feature_names"]==norm["feature_names"] and model.window==cfg["window"],
                    f"Frozen positive class, preprocessing or window is incompatible: {lots}/{kind}")
            mean,scale,coef=map(np.asarray,(model.mean,model.scale,model.coefficient))
            features=np.stack((mean,mean+scale*coef,mean-scale*coef))
            p=model.probability(features)
            logits=((features-mean)/scale*coef).sum(axis=1)+model.intercept
            direct=np.exp(-np.logaddexp(0.,-logits))
            require(np.array_equal(p,direct) and (p[1]>=p[0]>=p[2]) and np.array_equal(p>=.5,logits>=0),
                    "Stored model probabilities do not have the expected positive-class interpretation.")
            facts[f"{lots}/{kind}"]=dict(classes=cfg["classes"],feature_names=cfg["feature_names"],window=model.window,
                classifier_sha256=sha(folder/"classifier.json"),normalizer_sha256=sha(folder/"normalizer.json"),
                raw_logistic_probability=True,meaning="P(BUY); 0.5 is the fixed equal-posterior decision boundary",
                calibration="original train-only logistic probabilities; no additional calibration or reward-based threshold fit")
    return facts


def smoke(models,fitted,roster):
    jobs=[]; controls=[]
    for lot,scenario in CELLS:
        cell=f"{lot}/{scenario}"
        jobs.extend(original.jobs_for(lot,scenario,roster["smoke"][cell],NEW))
        controls.extend(original.jobs_for(lot,scenario,roster["evaluation"][cell][:2],CONTROLS))
    with PricePool(1,True) as one:
        a=binary_rollout(one,models,fitted,jobs,inspect=True,cache=False)
    with PricePool(WORKERS,True) as eight:
        b=binary_rollout(eight,models,fitted,jobs[1:]+jobs[:1],inspect=True,cache=True)
        anchor=binary_rollout(eight,models,fitted,controls,inspect=True)
    matched={o["job"].key:replay_fingerprint(o) for o in b}
    exact={}
    probes=dict(initial_buy=0,initial_sell=0,observed_aligned_reversals=0,observed_off_grid_reversals=0,
                terminal_horizon=0,early_termination=0,reproduced_probabilities=0,fill_legs=0)
    for out in a:
        job=out["job"]
        key=job.key
        raw=replay_fingerprint(out)
        require(raw==matched.pop(key),f"Exact one/eight-worker replay differs: {key}")
        exact[key]=raw
        probes["initial_"+out["reset"]["initial_regime_label"]]+=1
        term=out["terminal"]
        probes["terminal_horizon"]+=int(term["liquidation"])
        probes["early_termination"]+=int(not term["liquidation"])
        ordinary=original.policy_route(job.lots,"Hybrid-5s",models,fitted)
        steps=out["steps"]
        for step in steps:
            frame=step["frame"]
            decision=ordinary(frame["observation"])
            require(decision["probability_buy"]==step["decision"]["probability_buy"]
                    and decision["classifier_source"]==step["decision"]["classifier_source"],
                    f"Frozen probability/preprocessing changed on the same observation: {key}")
            probes["reproduced_probabilities"]+=1
        for e in term["transitions"]:
            t=e["effective_strategic_event_time"]
            if any(step["frame"]["native_time"]>t for step in steps):
                probes["observed_aligned_reversals" if t%5==0 else "observed_off_grid_reversals"]+=1
    for lot,scenario in CELLS:
        subset=[o for o in a if (o["job"].lots,o["job"].scenario)==(lot,scenario)]
        seeds=roster["smoke"][f"{lot}/{scenario}"]
        data=packed(lot,subset,seeds)
        validate(dict(lots=lot,scenario=scenario,seeds=seeds),data,data["episodes"].reshape(-1,2))
        probes["fill_legs"]+=len(data["fills"])
    require(not matched and all(probes[k]>0 for k in ("initial_buy","initial_sell","early_termination","observed_aligned_reversals","fill_legs")),
            "The smoke population did not exercise the required native paths.")
    archived=compare_archived_controls(anchor,roster)
    return exact,archived,probes


def preflight():
    require(not any(path.exists() for path in (PREFLIGHT,MODELS,PROTOCOL,START)),"Preflight is already sealed or interrupted after publication.")
    require(all(read(MANIFESTS/path)["status"]=="PASS" for path in
                ("binary_input_verification.json","scientific_preflight.json","git_provenance_start.json")),
            "Historical or scientific preflight is missing.")
    frozen_code=pins()
    unit=subprocess.run([sys.executable,"-B",str(OWNER/"tests/test_binary.py")],capture_output=True,text=True)
    require(unit.returncode==0 and "Ran 15 tests" in unit.stderr,f"Unit tests failed:\n{unit.stderr}")
    models,fitted,identity=native_models()
    architecture=confirm_expert_architecture(models)
    probabilities=verify_classifier_meaning(fitted)
    *_, verified=source_population()
    print("[preflight] all archived Oracle and Hybrid gaps reproduced; starting exact native worker and fill-price checks",flush=True)
    replay,history,probes=smoke(models,fitted,read(SEEDS))
    require(original.guard_models(models,fitted)==identity["in_memory"] and frozen_code==pins(),
            "Frozen model or new runner changed during preflight.")
    audit_git("preflight")
    seal(MODELS,dict(identity=identity,architecture=architecture,probabilities=probabilities,
        raw_frozen_benchmark_identity_sha256=sha(BENCHMARK/"input_identity.json"),
        frozen_oracle_identity_sha256=sha(ORACLES/"manifests/model_identity_manifest.json")))
    seal(PREFLIGHT,dict(status="PASS",unit_tests=15,unit_log=unit.stderr,oracle_and_hybrid_archive_gaps=verified,
        one_vs_eight_matches=len(replay),replays=replay,successful_binary_smoke_rollouts=2*len(replay),
        archived_control_replays=len(history),exact_archived_control_trace_rows=sum(history.values()),control_trace_counts=history,
        probes=probes,passive_and_active_fill_evidence=True,scientific_sha256=sha(MANIFESTS/"scientific_preflight.json"),validated_at=now()))
    seal(PROTOCOL,dict(protocol=plan(),source_sha256=frozen_code,preflight_sha256=sha(PREFLIGHT),model_identity_sha256=sha(MODELS),
                     seed_manifest_sha256=sha(SEEDS),registered_at=now()))
    print(f"[preflight] 15 tests, {len(replay)} exact one/eight-worker replays, {len(history)} exact archived controls; "
          f"{probes['reproduced_probabilities']} original probabilities and {probes['fill_legs']} native priced fill legs reconciled",flush=True)


def registered():
    p=read(PROTOCOL)
    require(p["protocol"]==plan() and p["preflight_sha256"]==sha(PREFLIGHT) and read(PREFLIGHT)["status"]=="PASS"
            and p["model_identity_sha256"]==sha(MODELS) and p["seed_manifest_sha256"]==sha(SEEDS)
            and p["source_sha256"]==pins(),"Binary registration or immutable sources changed.")
    return p


def execute():
    registered()
    attempt=uuid4().hex
    receipt=OWNER/"attempts"/f"execution_{attempt}.json"
    committed=0
    status=dict(status="incomplete",protocol_sha256=sha(PROTOCOL),expected=TOTAL)
    stop=False

    def stop_after_partition(*args):
        nonlocal stop
        stop=True
        print("[execution] stop requested, sealing current complete matched partition",flush=True)

    for sig in (signal.SIGINT,signal.SIGTERM):
        signal.signal(sig,stop_after_partition)
    try:
        reference,*_=source_population()
        jobs=list(entries())
        known={path.name for _,path in jobs}
        require({p.name for p in (OWNER/"decisions").glob("*.npz")}<=known,"Unregistered binary partitions exist.")
        if START.exists():
            require(read(START)["protocol_sha256"]==sha(PROTOCOL),"Resume cannot change the frozen run.")
        else:
            require(not any(path.exists() for _,path in jobs),"Native outputs precede sealed execution authorization.")
            seal(START,dict(protocol_sha256=sha(PROTOCOL),expected=TOTAL,started_at=now()))
        audit_git(f"execute_{attempt}")
        models,fitted,identity=native_models()
        require(hash_value(identity)==hash_value(read(MODELS)["identity"]),"Frozen model lineage or runtime moved since preflight.")
        pending=[]
        for h,path in jobs:
            i=h["index"]; n=len(h["seeds"])
            refs=reference[f"{h['lots']}/{h['scenario']}"][i:i+n]
            if path.exists():
                committed+=len(load(path,h,refs)["episodes"])
            else:
                pending.append((h,path,refs))
        print(f"[execution] {committed:,}/{TOTAL:,} sealed native Binary episodes, {len(pending)} partitions remaining",flush=True)
        began=time.monotonic()
        baseline=committed
        if pending:
            with PricePool(WORKERS,False) as pool:
                for j,(h,path,refs) in enumerate(pending,1):
                    if stop:
                        break
                    lot,scenario,seeds=(h[k] for k in ("lots","scenario","seeds"))
                    outputs=binary_rollout(pool,models,fitted,original.jobs_for(lot,scenario,seeds,NEW))
                    data=packed(lot,outputs,seeds)
                    publish(path,h,data,refs)
                    committed+=len(data["episodes"])
                    if j==1 or j%4==0 or committed==TOTAL:
                        rate=(committed-baseline)/max(time.monotonic()-began,.001)
                        print(f"[execution] {committed:,}/{TOTAL:,} sealed | {lot}/{scenario} | {rate:.1f} episodes/s",flush=True)
                    if j%40==0:
                        require(original.guard_models(models,fitted)==identity["in_memory"],"In-memory frozen tensors or coefficients changed.")
        require(original.guard_models(models,fitted)==identity["in_memory"],"Frozen model state changed.")
        status.update(status="rollouts_complete" if committed==TOTAL else "interrupted",frozen_after=identity["in_memory"])
    except BaseException as error:
        status.update(status="FAIL",error=f"{type(error).__name__}: {error}")
        raise
    finally:
        seal(receipt,dict(status,committed_native_episodes=committed,finished_at=now()))
    return committed


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("preflight","execute","run"))
    args=cli.parse_args()
    require(sys.dont_write_bytecode and os.environ.get("CUBLAS_WORKSPACE_CONFIG")==":4096:8"
            and OWNER.is_dir() and not OWNER.is_symlink() and not (OWNER/"complete.json").exists(),
            "Use the pinned WSL/CUDA environment with Python -B and an incomplete experiment owner.")
    with lock():
        if args.stage=="preflight" or args.stage=="run" and not PROTOCOL.exists():
            try:
                preflight()
            except BaseException as error:
                seal(OWNER/"attempts"/f"preflight_failure_{uuid4().hex}.json",
                     dict(status="FAIL",error=f"{type(error).__name__}: {error}",at=now()))
                raise
        if args.stage!="preflight":
            execute()

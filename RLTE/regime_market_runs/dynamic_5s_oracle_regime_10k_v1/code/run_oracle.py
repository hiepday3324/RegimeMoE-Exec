
"""Preflight and independently execute the two registered native Oracle policies."""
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

from oracle_io import (BATCH, BENCHMARK, BOOTSTRAPS, BOOT_SEED, CELLS, CONTRASTS, CONTROLS, MANIFESTS, MODELS, NEW, OWNER,
                       POLICIES, PREFLIGHT, PROTOCOL, SCHEDULES, SEEDS, SOURCE_PINS, TOTAL, WORKERS, audit_git, now, read,
                       require, seal, sha)
from oracle_native import models_from_source, original, packed, replay_fingerprint, rollout
from oracle_storage import ARCHIVED, baselines, historical_read, load, publish, shard_entries, validate
import reward10k_protocol as archived

START=MANIFESTS/"oracle_execution_started.json"
RUN_SOURCES=("code/oracle_io.py","code/oracle_native.py","code/oracle_policy.py","code/oracle_storage.py","code/run_oracle.py",
             "tests/test_oracle.py")


@contextmanager
def lock_owner():
    path=OWNER/".oracle.lock"
    require(not path.is_symlink(),"Refuse a symlinked output lock.")
    try:
        file=path.open("xb")
    except FileExistsError:
        file=path.open("rb")
    with file:
        fcntl.flock(file.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


def pins():
    return {name:sha(OWNER/name) for name in RUN_SOURCES}


def plan():
    return dict(schema="oracle-native-matched-dynamic-strategic-5s-v1",
        estimand="controlled follow-up on previously inspected matched cohort; complete policy outcomes",
        source_benchmark_receipt_sha256=SOURCE_PINS[BENCHMARK],
        run_seed_registration="exact sealed source evaluation seeds; no new reservation",
        native=dict(execution_direction="SELL",interval_seconds=5,horizon_seconds=150,warmup_seconds=15,
             strategic_event_cadence_seconds=3,inventory=[20,60],observation_dimensions=[67,147],action_dimension=7,
             schedules={key:list(value) for key,value in SCHEDULES.items()},workers=WORKERS,
             inference="unchanged deterministic frozen lot-specific CUDA batch-one",
             reward="native terminal reward; all scheduled-but-censored seeds retained"),
        matched_seeds_per_cell=10000,new_expected_episodes=TOTAL,archive_batch_seeds=BATCH,
        archived_controls=list(CONTROLS),new_policies=list(NEW),nomination="actual current native pre-action regime only",
        mapping={"buy":"F","sell":"A"},first_decision="always use matching specialist",
        later={"Oracle-Immediate":1,"Oracle-Hysteresis":2},
        oracle_abstention=False,oracle_probabilities=False,privileged_controls="diagnostic only",
        primary=["Oracle-Immediate","G"],contrast_family=[[POLICIES[a],POLICIES[b]] for a,b in CONTRASTS],
        analysis=dict(population="ALL paired seeds per cell",family_size=30,bootstrap_replicates=BOOTSTRAPS,bootstrap_seed=BOOT_SEED,
           rng="numpy PCG64 by cell/population",
           method="resample matched seed vectors, independently by cell and shared over its five contrasts",
           raw_ci="2.5 and 97.5 percentiles of paired means",
           simultaneous_ci="two-sided familywise .95 max absolute centered bootstrap mean over observed SE, across all 30 contrasts",
           subgroup="initial BUY and SELL, descriptive unadjusted intervals",
           tails="mean of lowest ceil(.05*n), additionally minimum and fifth percentile",
           historical_comparison="published Hybrid-5s minus G raw and original simultaneous uncertainty, excluded from new family",
           switch_metrics="actual executed events; record separately observed, target needed, rule-specific eligibility and common two-observation eligibility",
           exposure_duration="previous action held to next observation or closure, split at actual Strategic event times",
           elapsed_inventory="known at start of each exact native decision; compare active survivors separately and use zero only for confirmed completed inventory",
           paired_equalities="conserve exact binary64 rational values and native integer reward ticks"))


def compare_archived_controls(outputs,roster):
    checked={}
    for lot,scenario in CELLS:
        key=f"{lot}/{scenario}"
        seeds=roster["evaluation"][key][:2]
        selected=[r for r in outputs if (r["job"].lots,r["job"].scenario)==(lot,scenario)]
        trial=packed(lot,selected,seeds,CONTROLS)
        full_seeds=roster["evaluation"][key][:archived.BATCH]
        ref=historical_read(lot,scenario,0,full_seeds,("episodes","decisions","observations"))
        for pos,current in enumerate(trial["episodes"]):
            j,pol=divmod(pos,len(CONTROLS))
            known=ref["episodes"][j*len(archived.POLICIES)+ARCHIVED[pol]]
            for name in current.dtype.names:
                if name not in ("policy","first_decision"):
                    require(current[name].tobytes()==known[name].tobytes(),
                            f"Historical control {key}/{current['seed']}/{CONTROLS[pol]} diverged in {name}.")
            a,b,n=int(current["first_decision"]),int(known["first_decision"]),int(known["decisions"])
            for name in ("decisions","observations"):
                x=trial[name][a:a+n]
                y=ref[name][b:b+n]
                require(x.tobytes()==y.tobytes(),f"Historical control {key}/{current['seed']}/{CONTROLS[pol]} diverged in {name}.")
            checked[f"{key}/{current['seed']}/{CONTROLS[pol]}"]=n
    return checked


def smoke_native_and_controls(models,fitted,roster):
    jobs=[]
    checks=[]
    for lot,scenario in CELLS:
        key=f"{lot}/{scenario}"
        jobs.extend(original.jobs_for(lot,scenario,roster["smoke"][key],NEW))
        checks.extend(original.jobs_for(lot,scenario,roster["evaluation"][key][:2],CONTROLS))
    with original.Pool(1,True) as one:
        left=rollout(one,models,fitted,jobs,inspect=True,cache=False)
    with original.Pool(WORKERS,True) as eight:
        right=rollout(eight,models,fitted,jobs[1:]+jobs[:1],inspect=True,cache=True)
        controls=rollout(eight,models,fitted,checks,inspect=True)
    matched={r["job"].key:replay_fingerprint(r) for r in right}
    result={}
    exercised={"aligned":0,"off_decision_grid":0,"early":0,"liquidation":0,"buy":0,"sell":0,
               "observed_buy_to_sell":0,"observed_sell_to_buy":0}
    for item in left:
        job=item["job"]
        key=job.key
        fingerprint=replay_fingerprint(item)
        require(fingerprint==matched.pop(key),f"Exact Oracle one-vs-eight-worker replay diverged: {key}")
        term=item["terminal"]
        times=[int(x["frame"]["native_time"]) for x in item["steps"]]
        events=[int(x["effective_strategic_event_time"]) for x in term["transitions"]]
        exercised[item["reset"]["initial_regime_label"]]+=1
        exercised["early"]+=int(term["terminal_time"]<150)
        exercised["liquidation"]+=int(term["liquidation"])
        before_after=[]
        for t in term["transitions"]:
            stamp=t["effective_strategic_event_time"]
            after=[x for x in item["steps"] if x["frame"]["native_time"]>stamp]
            if after and stamp%5==0:
                exercised["aligned"]+=1
            if after and stamp%5!=0:
                exercised["off_decision_grid"]+=1
            if after:
                field="observed_buy_to_sell" if t["direction_before"]=="buy" else "observed_sell_to_buy"
                exercised[field]+=1
            at=[x["frame"]["current_true_regime_label"] for x in item["steps"] if x["frame"]["native_time"]==stamp]
            if at:
                require(at==[t["direction_before"]],f"Same-clock action anticipated reversal: {key}/{stamp}")
            before_after.append(dict(event=stamp,same_time_label=at,first_later_label=after[0]["frame"]["current_true_regime_label"] if after else None))
        result[key]=dict(exact_fingerprint=fingerprint,observations=times,executed=events,
                     initial=item["reset"]["initial_regime_label"],completion=term["terminal_time"],
                     liquidation=term["liquidation"],timing=before_after)
    for lot,scenario in CELLS:
        cell=f"{lot}/{scenario}"
        selected=[r for r in left if (r["job"].lots,r["job"].scenario)==(lot,scenario)]
        seeds=roster["smoke"][cell]
        data=packed(lot,selected,seeds)
        validate(dict(lots=lot,scenario=scenario,seeds=seeds),data,data["episodes"].reshape(-1,2))
    require(not matched and all(exercised[k] for k in ("aligned","off_decision_grid","early","buy","sell","observed_buy_to_sell",
            "observed_sell_to_buy")),"Registered smoke cohort failed to exercise the expected native timing paths.")
    controls_exact=compare_archived_controls(controls,roster)
    return result,controls_exact,exercised


def confirm_expert_architecture(models):
    from torch.nn.modules.rnn import RNNBase, RNNCellBase
    groups={20:models.g20.inputs.experts,60:models.g60.models}
    for lot,group in groups.items():
        require(len(group)==3 and all(not expert.training for expert in group.values()),f"Non-frozen expert set: {lot}")
        for expert in group.values():
            require(not any(isinstance(module,(RNNBase,RNNCellBase)) for module in expert.modules())
                    and all(not v.requires_grad and v.grad is None for v in expert.parameters()),
                    f"Unexpected recurrent or trainable expert state: {lot}")
    return dict(policy_type="deterministic feed-forward Logistic-Normal expert",
                recurrent_state="none; no shared or per-expert recurrent state, no inactive expert update",
                inference="reuse exact original FrozenStack.expert_action; route state is episode-local only")


def preflight():
    require(not any(x.exists() for x in (PREFLIGHT,MODELS,PROTOCOL,START)),"Preflight already sealed or only partially published.")
    require(read(MANIFESTS/"oracle_input_verification.json")["status"]=="PASS"
            and read(MANIFESTS/"scientific_preflight.json")["status"]=="PASS"
            and read(MANIFESTS/"git_provenance_start.json")["status"]=="PASS","Input or integrity preflight is missing.")
    unit=subprocess.run([sys.executable,"-B",str(OWNER/"tests/test_oracle.py")],capture_output=True,text=True)
    require(unit.returncode==0 and "Ran 12 tests" in unit.stderr,f"Unit tests failed:\n{unit.stderr}")
    snapshots=pins()
    models,fitted,identity=models_from_source()
    architecture=confirm_expert_architecture(models)
    prior,_=baselines()
    archived_means={cell:float(np.mean(e["reward"][:,1]-e["reward"][:,0])) for cell,e in prior.items()}
    print("[preflight] All six archive-based Hybrid−G means reproduced; testing native Oracle replays",flush=True)
    roster=read(SEEDS)
    replay,controls,exercise=smoke_native_and_controls(models,fitted,roster)
    require(original.guard_models(models,fitted)==identity["in_memory"] and snapshots==pins(),
            "Frozen inputs or source changed during native preflight.")
    audit_git("preflight")
    seal(MODELS,dict(identity=identity,architecture=architecture,source_identity_sha256=sha(BENCHMARK/"input_identity.json")))
    seal(PREFLIGHT,dict(status="PASS",unit_tests=12,unit_log=unit.stderr,one_vs_eight_matches=len(replay),
        oracle_smoke_native_episodes=2*len(replay),archived_control_replay_episodes=len(controls),
        archived_control_trace_rows=sum(controls.values()),controls=controls,worker_replays=replay,timing=exercise,
        historical_hybrid_minus_g=archived_means,preflight_integrity_sha256=sha(MANIFESTS/"scientific_preflight.json"),
        unchanged_models=True,checked_at=now()))
    seal(PROTOCOL,dict(protocol=plan(),source_sha256=snapshots,preflight_sha256=sha(PREFLIGHT),model_manifest_sha256=sha(MODELS),
                     seed_manifest_sha256=sha(SEEDS),registered_at=now()))
    print(f"[preflight] 12 unit tests, {len(replay)} exact one/eight-worker matches, "
          f"{len(controls)} exact archived G/Hybrid controls, no native model changes",flush=True)


def registration():
    reg=read(PROTOCOL)
    require(reg["protocol"]==plan() and reg["source_sha256"]==pins() and reg["preflight_sha256"]==sha(PREFLIGHT)
            and reg["model_manifest_sha256"]==sha(MODELS) and reg["seed_manifest_sha256"]==sha(SEEDS)
            and read(PREFLIGHT)["status"]=="PASS","Sealed Oracle protocol, tests, inputs or source changed.")
    return reg


def execute():
    registration()
    attempt=uuid4().hex
    receipt=OWNER/"attempts"/f"execution_{attempt}.json"
    committed=0
    payload=dict(status="incomplete",registered_protocol_sha256=sha(PROTOCOL),expected=TOTAL)
    stop=False
    def request_stop(*args):
        nonlocal stop
        stop=True
        print("[execution] stop requested; sealing only the current native batch",flush=True)
    for sig in (signal.SIGINT,signal.SIGTERM):
        signal.signal(sig,request_stop)
    try:
        prior,_=baselines()
        entries=list(shard_entries())
        known={path.name for _,path in entries}
        require({p.name for p in (OWNER/"decisions").glob("*.npz")}<=known,"Unregistered native partitions in the isolated owner.")
        if START.exists():
            require(read(START)["protocol_sha256"]==sha(PROTOCOL),"Resume changes the registered protocol.")
        else:
            require(not any(path.exists() for _,path in entries),"Native partitions exist without an execution receipt.")
            seal(START,dict(protocol_sha256=sha(PROTOCOL),expected=TOTAL,started_at=now()))
        audit_git(f"execute_{attempt}")
        models,fitted,identity=models_from_source()
        require(archived.hash_value(identity)==archived.hash_value(read(MODELS)["identity"]),"Model runtime differs from preflight.")
        todo=[]
        for header,path in entries:
            i=header["index"]
            population=prior[f"{header['lots']}/{header['scenario']}"]
            archived_rows=population[i:i+len(header["seeds"])]
            if path.exists():
                data=load(path,header,archived_rows)
                committed+=len(data["episodes"])
            else:
                todo.append((header,path,archived_rows))
        print(f"[execution] {committed:,}/{TOTAL:,} sealed native Oracle episodes, {len(todo)} partitions remaining",flush=True)
        started=time.monotonic()
        initial=committed
        if todo:
            with original.Pool(WORKERS,False) as pool:
                for j,(header,path,archived_rows) in enumerate(todo,1):
                    if stop:
                        break
                    lot,scenario,seeds=(header[k] for k in ("lots","scenario","seeds"))
                    jobs=original.jobs_for(lot,scenario,seeds,NEW)
                    data=packed(lot,rollout(pool,models,fitted,jobs),seeds)
                    publish(path,header,data,archived_rows)
                    committed+=len(data["episodes"])
                    if j==1 or j%4==0 or committed==TOTAL:
                        rate=(committed-initial)/max(time.monotonic()-started,.001)
                        print(f"[execution] {committed:,}/{TOTAL:,} sealed | {lot}/{scenario} | {rate:.1f} episodes/s",flush=True)
                    if j%40==0:
                        require(original.guard_models(models,fitted)==identity["in_memory"],"In-memory frozen model state changed.")
        require(original.guard_models(models,fitted)==identity["in_memory"],"In-memory frozen model state changed.")
        payload.update(status="rollouts_complete" if committed==TOTAL else "interrupted",frozen_after=identity["in_memory"])
    except BaseException as error:
        payload.update(status="FAIL",error=f"{type(error).__name__}: {error}")
        raise
    finally:
        seal(receipt,dict(payload,committed_native_episodes=committed,ended_at=now()))
    return committed


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["preflight","execute","run"])
    args=parser.parse_args()
    require(sys.dont_write_bytecode and os.environ.get("CUBLAS_WORKSPACE_CONFIG")==":4096:8"
            and not (OWNER/"complete.json").exists() and OWNER.is_dir() and not OWNER.is_symlink(),
            "Use the registered Python -B WSL/CUDA runtime and an incomplete isolated output owner.")
    with lock_owner():
        if args.stage=="preflight" or args.stage=="run" and not PROTOCOL.exists():
            try:
                preflight()
            except BaseException as error:
                seal(OWNER/"attempts"/f"preflight_failure_{uuid4().hex}.json",
                     dict(status="FAIL",error=f"{type(error).__name__}: {error}",at=now()))
                raise
        if args.stage!="preflight":
            execute()


if __name__=="__main__":
    main()

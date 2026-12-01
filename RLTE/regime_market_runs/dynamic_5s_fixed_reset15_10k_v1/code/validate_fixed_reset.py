
"""Reconstruct audited resets and validate the frozen representation on independent warmups only."""
from collections import defaultdict
import gzip
import json
import sys

import numpy as np

from fixed_io import AUDIT, MANIFESTS, OWNER, SCHEDULES, SEEDS, now, read, require, seal, sha
from fixed_native import original, restore_features, warmup_columns
from reset_static_models import classify, csv_rows, csv_write, features, load_models, metrics

VAL=OWNER/"reset_validation"
PARITY=VAL/"reset_feature_parity.json"
INDEPENDENT=VAL/"independent_complete.json"


def audited_parity(models):
    snapshot=AUDIT/"diagnostics/native_reset_snapshots.jsonl.gz"
    reference=read(AUDIT/"diagnostics/probe_complete.json")
    require(sha(snapshot)==reference["reset_snapshots_sha256"],"Verified probe archive changed.")
    expected={(int(v["inventory"]),int(v["seed"])):v for v in csv_rows(AUDIT/"tables/classifier_input_comparison.csv")
              if v["model"]=="Static-Old" and v["representation"]=="15s"}
    legacy={(int(x["inventory"]),int(x["seed"])):x for x in read(AUDIT/"manifests/matched_seed_manifest.json")["records"]}
    max_delta=defaultdict(float)
    exact=defaultdict(int)
    count=defaultdict(int)
    checks=[]
    with gzip.open(snapshot,"rt",encoding="utf-8") as f:
        for r in map(json.loads,f):
            lots,seed=r["inventory"],r["seed"]
            versions=r["variants"]
            native=r["common_market_state"]
            history=native["history"]
            h=original.hash_value(history)
            def arr(record):
                z=record["native_observation"]
                return np.frombuffer(bytes.fromhex(z["bytes_hex"]),dtype=np.dtype(z["dtype"])).reshape(z["shape"])
            v5=arr(versions["dynamic5"])
            a15=arr(versions["dynamic15"])
            raw=restore_features(history,v5)
            direct=features(a15)
            model=models[lots,"Static-Old"]
            norm,logit,p=model.predict(raw)
            proof=expected.pop((lots,seed))
            archive=legacy[lots,seed]["archive15"]
            delta=abs(float(p)-archive["probability"])
            require(np.array_equal(np.asarray(raw,np.float32),direct) and tuple(archive["features"])==raw
                    and np.array_equal(norm,np.asarray(archive["normalized"])) and delta<2e-15
                    and abs(float(p)-float(proof["probability_buy"]))<2e-15
                    and np.array_equal(v5,arr(versions["stationary5"]))
                    and len(history["time_stamps"])>0 and max(history["time_stamps"])<0
                    and restore_features(history,v5)==raw and original.hash_value(history)==h,
                    "Restored 15s representation disagrees with historical reset parity.")
            count[lots]+=1
            exact[lots]+=int(delta==0)
            max_delta[lots]=max(max_delta[lots],delta)
            checks.append(dict(inventory=lots,seed=seed,scenario=r["scenario"],native_t=0,matched_lookback=15,
                               observation_clock=5,raw_15s_exact=True,normalized_15s_exact=True,
                               reconstructed_p_buy=float(p),archived_p_buy=archive["probability"],probability_abs_error=delta,
                               native_5s_observation_sha256=versions["dynamic5"]["archive_observation_sha256"],
                               classifier_sha256=model.classifier,normalizer_sha256=model.normalizer))
    require(not expected and count=={20:256,60:256},"Did not account for exactly 512 archived reset comparisons.")
    csv_write(VAL/"audited_reset_pair_parity.csv",checks)
    seal(PARITY,dict(status="PASS",archived_reset_checks=512,raw_15s_exact=512,normalized_15s_exact=512,
         score_equals_archived_bits=dict(exact),max_abs_prob_diff=dict(max_delta),tolerance=2e-15,
         native_5s_observation_retained=True,source_probe_archive_sha256=sha(snapshot),checked_at=now()))
    print("[reset parity] 512 archived lookbacks and frozen inputs match exactly; probability tolerance passed",flush=True)


def independent(models):
    require(read(PARITY)["status"]=="PASS" and not INDEPENDENT.exists(),"Verify reset parity before new reset diagnostics.")
    roster=read(SEEDS)
    require(roster["registered_reset_seeds"]==2000,"New reset seeds lack the required local audit.")
    native=original.native5
    trace=native.native.trace
    rows,results,calibrations,matrices=[],[],[],{}
    windows=(("Static-Old",5),("Static-Old",15),("Static-5s",5))
    for lots in (20,60):
        seeds=roster["diagnostic_seed_blocks"][f"{lots}/reset"]["seeds"]
        require(len(seeds)==len(set(seeds))==1000,"Independent reset cohort is not exactly 1,000 seeds.")
        by_window=defaultdict(list)
        y=[]
        for i,seed in enumerate(seeds):
            name=tuple(SCHEDULES)[i%3]
            cfg=native.dynamic.RegimeConfig(mode="fixed",switch_times_seconds=SCHEDULES[name])
            plan=native.dynamic.materialize_schedule(seed,cfg)
            env=native.make_environment(lots,plan)
            try:
                obs,info=env.reset()
                book=trace.native_snapshot(env)
                queue=env.pq.queue[0]
                agent=env.agents[native.dynamic.STRATEGIC_ID]
                log=env.lob.data
                require(info["time"]==obs[0]==0 and info["volume"]==lots and obs[1]==1
                        and queue==(0,0,"rl_agent") and not agent.transitions and not book["execution_order_log"]
                        and log.time_stamps[0]==-15 and log.time_stamps[-1]<0,"Independent reset reached a trading decision or differed in warmup.")
                x5=features(obs)
                v=restore_features(warmup_columns(log),obs)
                direction=trace.canonical_native_direction(agent.direction)
                truth=direction=="buy"
                y.append(truth)
                integrity=trace.native_snapshot(env)
                require(integrity==book and np.array_equal(x5,features(obs))
                        and restore_features(warmup_columns(log),obs)==v,
                        "Repeated independent reset extraction modified the native state.")
                seedmeta=dict(inventory=lots,scenario=name,seed=seed,initial_regime=direction,native_observation_t=0,
                      lookback_5=','.join(map(str,x5)),lookback_15=','.join(map(str,v)),
                      native_5s_observation_sha256=original.native5.c60.array_hash(obs),
                      native_warmup_order_sequence_sha256=book["native_order_sequence_sha256"])
                for model,clock in windows:
                    m=models[lots,model]
                    z,l,p=m.predict(v if clock==15 else x5)
                    prob=float(p)
                    by_window[model,clock].append(prob)
                    rows.append(dict(seedmeta,model=model,lookback_s=clock,probability_buy=prob,
                       prediction="BUY" if prob>=.5 else "SELL",hybrid_reset_assignment=str(classify(prob)),score=float(l),
                       normalized=','.join(map(str,z)),classifier_sha256=m.classifier,normalizer_sha256=m.normalizer))
            finally:
                env.close()
        for model,clock in windows:
            m=models[lots,model]
            met,cal=metrics(y,by_window[model,clock])
            key=f"{lots}/{model}/{clock}"
            meta=dict(inventory=lots,cohort="independent diagnostic resets",model=model,lookback_s=clock,
                      classifier_sha256=m.classifier,normalizer_sha256=m.normalizer,native_t=0)
            results.append(dict(meta,**met,false_buy_rate=met["sell_as_buy"]/met["sell"],
                                false_sell_rate=met["buy_as_sell"]/met["buy"]))
            calibrations.extend(dict(meta,**b) for b in cal)
            matrices[key]=dict(true_BUY=[met["buy_as_buy"],met["buy_as_sell"]],true_SELL=[met["sell_as_buy"],met["sell_as_sell"]],
              columns=["predicted BUY","predicted SELL"],correct_specialist=met["correct_specialist"],
              wrong_specialist=met["wrong_specialist"],generalist=met["abstain"])
        print(f"[reset validation] Strategic{lots}: 1,000 independently seed-audited warmups; zero submitted orders",flush=True)
    csv_write(VAL/"independent_reset_validation.csv",results)
    csv_write(VAL/"independent_reset_predictions.csv",rows)
    csv_write(VAL/"independent_reset_calibration.csv",calibrations)
    seal(VAL/"reset_confusion_matrices.json",dict(binary_threshold=.5,ternary_thresholds=[.20,.60],matrices=matrices))
    seal(INDEPENDENT,dict(status="PASS",native_reset_only=2000,execution_agent_steps=0,execution_orders=0,
         full_episodes=0,metrics=results,seed_manifest_sha256=sha(SEEDS),checked_at=now()))
    

if __name__=="__main__":
    require(sys.dont_write_bytecode,"Use -B for reset-only validation.")
    frozen=load_models()
    if not PARITY.exists():
        audited_parity(frozen)
    independent(frozen)

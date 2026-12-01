
"""Offline analysis of all complete FixedReset shards against their sealed matched controls."""
from collections import Counter
from contextlib import ExitStack
import csv
import gzip
from hashlib import file_digest
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import numpy as np

from fixed_io import (BENCHMARK, BINARY, BOOT_SEED, BOOTSTRAPS, CELLS, CONTRASTS, DIAG, MANIFESTS, NEW, ORACLES, OWNER,
                      POLICIES, PROTOCOL, SCHEDULES, SEEDS, TOTAL, now, read, require, seal, sha)
from fixed_analysis_inputs import archived_events, bank, verify_prior_contrasts
from fixed_diagnostics import EVENT_COLUMNS, ROUTE_LABEL, SEQUENCE_COLUMNS, Predictions, RouteTrack, rate
from fixed_profiles import CLOCKS, PROFILE_FIELDS, PROFILE_POLICIES, PROFILE_SLOTS, initial_rows, member, snapshot_episode
from fixed_statistics import contrasts, reward_summary, simultaneous, subgroup_associations
from fixed_storage import entries, load, original
from reset_static_models import csv_write, load_models, metrics
from run_fixed_reset import lock, registered

ANALYSIS=MANIFESTS/"analysis_complete.json"
TERRITORY={1:2,2:1,3:2,4:1,5:2,6:1}
PRACTICAL=(1,2,5,6)
ARCHIVE_COLUMNS=("inventory","scenario","seed","policy","initial_regime","final_regime","completion_time","decisions",
                 "requested_reversals","executed_reversals","terminal_inventory","native_terminal_liquidation",
                 "termination_reason","native_reward","native_passive_share","market_fill_lots","passive_fill_lots",
                 "forced_liquidation_lots","forced_liquidation_reward","absolute_fill_vwap","native_reset_bid",
                 "reset_observation_sha256","schedule_sha256","full_archive_partition")
RESET_COLUMNS=("inventory","scenario","seed","true_regime","old_static5_p_buy","restored_static_old15_p_buy",
               "old_binary_expert","new_binary_expert","old_hybrid_expert","new_hybrid_expert","old_binary_correct",
               "new_binary_correct","new_mof","new_short_drift","new_cumulative_drift","correction_group",
               "old_binary_reward","new_binary_reward","oracle_immediate_reward","reset_observation_sha256")
BRIDGE_COLUMNS=("inventory","scenario","seed","oracle_immediate_minus_binary","fixed_binary_minus_binary",
                "oracle_immediate_minus_fixed_binary","exact_native_identity")


def write_compressed(stage,which,fields,open_files):
    f=open_files.enter_context(gzip.open(stage/(which+".csv.gz"),"xt",encoding="utf-8",newline="",compresslevel=3))
    w=csv.writer(f)
    w.writerow(fields)
    return w


def episodes_meta(stage):
    return dict(
        episodes=("episodes","fixed_reset_episode_results",ARCHIVE_COLUMNS),
        reset=("reset_validation","matched_reward_reset_records",RESET_COLUMNS),
        reversals=("routing","actual_reversal_adaptation_events",EVENT_COLUMNS),
        sequences=("routing","fixed_reset_temporal_error_sequences",SEQUENCE_COLUMNS),
        bridge=("statistics","oracle_gap_by_seed",BRIDGE_COLUMNS))


def compare_reset(meta,cells,arrays,statics,writers):
    y=cells["initial_buy"][:,0]
    old=arrays["probabilities"][:,1]
    restored=arrays["probabilities"][:,5]
    n=len(y)
    old_ok=(old>=.5)==y
    new_ok=(restored>=.5)==y
    groups=np.select((~old_ok&new_ok,old_ok&~new_ok,old_ok&new_ok),
                     ("wrong→correct","correct→wrong","both correct"),default="both wrong")
    corrected={"wrong became correct":int((~old_ok&new_ok).sum()),"correct became wrong":int((old_ok&~new_ok).sum()),
               "both correct":int((old_ok&new_ok).sum()),"both wrong":int((~old_ok&~new_ok).sum())}
    require(sum(corrected.values())==n,"Reset transition classes did not partition the population.")
    raw=arrays["reset_features"]
    act=arrays["expert"]
    reward=cells["reward"]
    for i,e in enumerate(cells):
        seed=int(e["seed"][0])
        writers["reset"].writerow((meta["inventory"],meta["scenario"],seed,"BUY" if y[i] else "SELL",old[i],restored[i],
            ROUTE_LABEL[act[i,2]],ROUTE_LABEL[act[i,6]],ROUTE_LABEL[act[i,1]],ROUTE_LABEL[act[i,5]],
            int(old_ok[i]),int(new_ok[i]),*raw[i],groups[i],reward[i,2],reward[i,6],reward[i,4],e["reset_sha256"][0].decode()))
    result=[]
    matrices={}
    pl=[]
    for col,label in ((1,"Static-5s"),(5,"Static-Old")):
        model=statics[meta["inventory"],label]
        p=arrays["probabilities"][:,col]
        stat,cal=metrics(y,p)
        cols=(1,2) if col==1 else (5,6)
        require(stat["wrong_specialist"]==int(((act[:,cols[0]]!=0)&(act[:,cols[0]]!=np.where(y,1,2))).sum()),
                "Actual Hybrid reset assignment disagrees with routed probability metrics.")
        for j in cols:
            pp=act[:,j]
            target=np.where(y,1,2)
            result.append(dict(meta,model=label,clock_seconds=5,reset_lookback_s=5 if col==1 else 15,
                 policy=POLICIES[j],classifier_sha256=model.classifier,normalizer_sha256=model.normalizer,
                 **{k:v for k,v in stat.items() if k not in ("correct_specialist","wrong_specialist","abstain")},
                 correct_specialist=int((pp==target).sum()),wrong_specialist=int(((pp!=target)&(pp!=0)).sum()),
                 abstain=int((pp==0).sum()),f_on_true_sell=int(((pp==1)&~y).sum()),a_on_true_buy=int(((pp==2)&y).sum()),
                 false_buy_rate=rate(stat["sell_as_buy"],stat["sell"]),false_sell_rate=rate(stat["buy_as_sell"],stat["buy"])))
        for binary in (True,False):
            val=y==binary
            bins=np.minimum(np.floor(p[val]*20).astype(int),19)
            for k in range(20):
                pl.append(dict(meta,model=label,representation_seconds=5 if col==1 else 15,true_regime="BUY" if binary else "SELL",
                             p_left=k/20,p_right=(k+1)/20,observations=int((bins==k).sum()),class_seeds=int(val.sum())))
        matrices[label]=dict(totals=stat,binary_confusion={"BUY":[stat["buy_as_buy"],stat["buy_as_sell"]],
                         "SELL":[stat["sell_as_buy"],stat["sell_as_sell"]]},prediction_columns=["BUY","SELL"],calibration=cal)
    return result,pl,dict(meta,matched_seeds=n,paired_correctness=corrected,models=matrices)


def check_first_execution(meta,arrays):
    action=arrays["actions"]
    expert=arrays["expert"]
    flags=[]
    for a,b in ((6,4),(6,2),(5,1)):
        known=(expert[:,a]==expert[:,b])
        require(action[known,a].tobytes()==action[known,b].tobytes(),
                "Re-read original archive contains a same-expert first action discrepancy.")
        flags.append(dict(meta,new_policy=POLICIES[a],control=POLICIES[b],matched_seeds=len(known),
                         same_first_expert=int(known.sum()),exact_initial_action_matches=int(known.sum()),
                         differing_first_expert=int((~known).sum())))
    return flags


def outcome_rows(meta,z):
    y=z["initial_buy"][:,0]
    out=[]
    for j,policy in enumerate(POLICIES):
        for label,mask in (("ALL",np.ones(len(y),bool)),("BUY",y),("SELL",~y)):
            e=z[mask,j]
            out.append(dict(meta,policy=policy,initial_regime=label,source="new native" if policy in NEW else "sealed archived",
                **reward_summary(e["reward"]),mean_completion_seconds=float(e["completion_seconds"].mean()),
                mean_passive_fill_share=float(e["passive_fill_share"].mean()),forced_liquidation=int(e["native_terminal_liquidation"].sum()),
                executed_reversals=int(e["executed_reversals"].sum()),mean_decisions=float(e["decisions"].mean()),
                terminal_inventory_nonzero=int(np.count_nonzero(e["terminal_inventory"]))))
    return out


def episode_rows(e,steps,turns,fill,bid,head,policy,path,writer):
    legs=int(fill["quantity"].sum())
    require(legs==head["inventory"] and int(e["terminal_inventory"])==0,
            "Native fill-lot count did not conserve inventory.")
    passive=int(fill["quantity"][fill["mode"]==1].sum())
    liq=fill["native_terminal_liquidation"]
    proceeds=float(np.dot(fill["quantity"],fill["execution_price"]))
    liquid_px=fill["execution_price"][liq]
    liquid_vol=fill["quantity"][liq]
    liq_reward=float(np.dot(liquid_vol,liquid_px-bid)/head["inventory"])
    writer.writerow((head["inventory"],head["scenario"],int(e["seed"]),policy,
        "BUY" if e["initial_buy"] else "SELL","BUY" if e["final_buy"] else "SELL",
        e["completion_seconds"],len(steps),len(SCHEDULES[head["scenario"]]),len(turns),int(e["terminal_inventory"]),
        int(e["native_terminal_liquidation"]),"horizon liquidation" if e["native_terminal_liquidation"] else "completed by native fills",
        float(e["reward"]),float(e["passive_fill_share"]),legs-passive,passive,int(liquid_vol.sum()),liq_reward,
        proceeds/legs,bid,e["reset_sha256"].decode(),e["schedule_sha256"].decode(),path))


def populate(meta,blocks,events,statics,writers,stage):
    lot,sc=meta["inventory"],meta["scenario"]
    count=10000
    n=len(POLICIES)
    e_matrix=np.empty((count,n),dtype=original.EPISODE)
    arrays={"probabilities":np.empty((count,n)), "expert":np.empty((count,n),dtype=np.int8),
            "actions":np.empty((count,n,7),dtype=np.float32),"reset_features":np.empty((count,3),dtype=np.float32)}
    windows=np.empty((count,len(PROFILE_POLICIES),len(CLOCKS),len(PROFILE_FIELDS)))
    exposed=np.empty((count,3),dtype=np.int16)
    temporal_wrong=np.empty(count,dtype=bool)
    complete_equal=np.empty(count,dtype=bool)
    route={p:RouteTrack(meta,POLICIES[p],need,SCHEDULES[sc]) for p,need in TERRITORY.items()}
    prediction={j:Predictions(meta,POLICIES[j]) for j in PRACTICAL}
    proof=Counter()
    hashes={}
    for h,path in blocks:
        i=h["index"]
        base,(archived_eps,archived_steps)=bank(lot,sc,i,h["seeds"],events)
        live=load(path,h,(archived_eps,archived_steps),statics)
        new_eps,steps,turns=(live[k] for k in ("episodes","decisions","events"))
        fs,refs=live["fills"],live["reference_bid"]
        hashes[path.relative_to(OWNER).as_posix()]=sha(path)
        proof.update(seeds=len(base),decisions=len(steps),native_fill_legs=len(fs),native_actual_reversals=len(turns))
        for j,records in enumerate(base):
            index=i+j
            complete=[*records,*(member(new_eps,steps,turns,j*2+k,fs,refs) for k in range(2))]
            e_matrix[index]=[a[0] for a in complete]
            arrays["probabilities"][index]=[a[1][0]["probability_buy"] for a in complete]
            arrays["expert"][index]=[a[1][0]["expert"] for a in complete]
            arrays["actions"][index]=[a[1][0]["action"] for a in complete]
            arrays["reset_features"][index]=live["reset_features"][j*2+1]
            fixed_actual=complete[6][2]
            anchor=fixed_actual[0] if fixed_actual else None
            for k,p in enumerate(PROFILE_SLOTS):
                windows[index,k]=snapshot_episode(complete[p],lot,anchor)
            for p,(e,d,native_events,tape,bid) in enumerate(complete):
                if p in route:
                    x=route[p].episode(e,d,native_events,writers["reversals"] if p>=5 else None,writers["sequences"] if p>=5 else None)
                    if p==6:
                        exposed[index]=x
                        temporal_wrong[index]=bool(((d["probability_buy"][1:]>=.5)!=d["buy"][1:]).any())
                        previous=complete[4][1]
                        fields=("time","expert","action","volume_before","volume_after","reward","next_time")
                        complete_equal[index]=all(np.array_equal(d[k],previous[k]) for k in fields)
                        if not ((d["probability_buy"]>=.5)!=d["buy"]).any():
                            require(complete_equal[index],"Perfect observed corrected binary path diverges from Immediate Oracle.")
                if p in prediction:
                    prediction[p].add(d)
                if p>=5:
                    episode_rows(e,d,native_events,tape,bid,meta,POLICIES[p],path.name,writers["episodes"])
            g,h0,b,oh,o,hf,bf=(float(q[0]["reward"]) for q in complete)
            seed=int(complete[0][0]["seed"])
            writers["bridge"].writerow((lot,sc,seed,o-b,bf-b,o-bf,1))
    require(proof["seeds"]==count,"Missing matched fixed-reset seed/policy combinations.")
    # Retain the exact matched timing and price arrays with per-episode source keys.
    with (stage/f"execution_windows_{lot}_{sc}.npz").open("xb") as f:
        np.savez_compressed(f,seeds=e_matrix["seed"][:,0],policy=np.asarray(PROFILE_POLICIES),window=np.asarray(CLOCKS),
                           field=np.asarray(PROFILE_FIELDS),values=windows,first_action=arrays["actions"][:,PROFILE_SLOTS])
    y=e_matrix["initial_buy"][:,0]
    prob=arrays["probabilities"]
    good=(prob[:,6]>=.5)==y
    verify_prior_contrasts(meta,e_matrix["reward"],y)
    routing,adaptation=[],[]
    for tracker in route.values():
        a,b=tracker.summaries()
        routing.extend(a)
        adaptation.extend(b)
    table,distribution,reset_proof=compare_reset(meta,e_matrix,arrays,statics,writers)
    candidate_groups={"incorrect reset":~good,"correct reset with later errors":good&temporal_wrong,
                      "perfect observed Binary predictions":good&~temporal_wrong,
                      "perfect observed and ≥2 decisions in an executed post-reversal epoch":good&~temporal_wrong&(exposed[:,1]>0),
                      "three or more consecutive post-reversal errors":exposed[:,2]>=3}
    proof["perfect_observed_exact_oracle"]=int((good&~temporal_wrong&complete_equal).sum())
    checks=check_first_execution(meta,arrays)
    data=dict(policy_reward_means=outcome_rows(meta,e_matrix),initial_execution_comparison=initial_rows(meta,windows,
                   e_matrix[:,PROFILE_SLOTS],y,prob[:,2],prob[:,6],arrays["expert"][:,4],arrays["expert"][:,6]),
              initial_action_parity=checks,routing_fidelity_by_condition=routing,post_reversal_diagnostics=adaptation,
              temporal_classification=[r for member in prediction.values() for r in member.rows()],reset_classification=table,
              reset_probability_by_regime=distribution)
    return data,e_matrix,candidate_groups,exposed,reset_proof,dict(proof),hashes


def publish_tables(tables,work):
    for name,q in tables.items():
        csv_write(work/(name+".csv"),q)


def main():
    registered()
    require(not ANALYSIS.exists(),"The complete offline analysis is already sealed.")
    attempts=[read(f) for f in (OWNER/"attempts").glob("execution_*.json")]
    require(any(a["status"]=="rollouts_complete" and a["committed_native_episodes"]==TOTAL
                and a["protocol_sha256"]==sha(PROTOCOL) for a in attempts),"The authorized 120K native run is incomplete.")
    paths=list(entries())
    require(all(f.is_file() and not f.is_symlink() for _,f in paths),"Missing native archive partition.")
    events=archived_events()
    statics=load_models()
    tables={}
    maxima=[]
    conf={}
    proof={}
    hashes={}
    with TemporaryDirectory(dir=OWNER/"attempts",prefix="analysis_in_progress_") as temp:
        work=Path(temp)
        targets={}
        with ExitStack() as files:
            writers={}
            for role,(dest,filename,fields) in episodes_meta(work).items():
                writers[role]=write_compressed(work,filename,fields,files)
                targets[filename+".csv.gz"]=dest
            for cell_index,(lot,sc) in enumerate(CELLS):
                name=f"{lot}/{sc}"
                meta=dict(inventory=lot,scenario=sc,condition=name)
                blocks=[(h,f) for h,f in paths if (h["lots"],h["scenario"])==(lot,sc)]
                a,bank,groups,exposed,reset,count,checksum=populate(meta,blocks,events,statics,writers,work)
                y=bank["initial_buy"][:,0]
                all_rows,ratio,maxi=contrasts(meta,bank["reward"],y,cell_index)
                a["all_contrasts"]=all_rows
                a["oracle_gap_recovery"]=[ratio]
                a["classification_error_reward_associations"]=subgroup_associations(meta,groups,exposed,bank["reward"],cell_index)
                for k,q in a.items():
                    tables.setdefault(k,[]).extend(q)
                maxima.append(maxi)
                conf[name]=reset
                proof[name]=count
                hashes.update(checksum)
                targets[f"execution_windows_{lot}_{sc}.npz"]="episodes"
                print(f"[analysis] {name}: 10,000 matched seed groups and native diagnostics checked",flush=True)
        critical=simultaneous(tables["all_contrasts"],maxima)
        all_pairs=tables.pop("all_contrasts")
        tables["reward_comparisons"]=[r for r in all_pairs if r["initial_regime"]=="ALL"]
        tables["reward_by_initial_regime"]=[r for r in all_pairs if r["initial_regime"]!="ALL"]
        require(len(tables["reward_comparisons"])==36 and len(tables["reward_by_initial_regime"])==72,"Paired inference family changed.")
        publish_tables(tables,work)
        seal(work/"matched_reward_reset_confusion_matrices.json",dict(threshold=.5,hybrid=[.20,.60],per_cell=conf))
        targets["matched_reward_reset_confusion_matrices.json"]="reset_validation"
        seal(work/"bootstrap_intervals.json",dict(replicates=BOOTSTRAPS,seed=BOOT_SEED,primary_family_size=36,
            simultaneous_95_critical=critical,contrasts=list(CONTRASTS),rows=all_pairs,
            oracle_gap_recovery=tables["oracle_gap_recovery"],earlier_published_families_untouched=True))
        targets["bootstrap_intervals.json"]="statistics"
        for f in sorted(work.iterdir()):
            rel=Path(targets.get(f.name,"statistics"))/f.name
            target=OWNER/rel
            expected=sha(f)
            if target.exists():
                require(target.is_file() and not target.is_symlink(),f"Unexpected existing analysis path: {rel}")
                digest=sha(target)
                same=digest==expected
                if not same and f.suffix==".gz":
                    # A retry can have a different gzip header timestamp.
                    with gzip.open(f,"rb") as source,gzip.open(target,"rb") as saved:
                        same=file_digest(source,"sha256").digest()==file_digest(saved,"sha256").digest()
                require(same,f"Previously published analysis content differs: {rel}")
            else:
                with target.open("xb") as out,f.open("rb") as src:
                    shutil.copyfileobj(src,out,length=2**20)
                    out.flush()
                    os.fsync(out.fileno())
                digest=sha(target)
                require(digest==expected,f"Published analysis file checksum differs: {rel}")
            hashes[rel.as_posix()]=digest
        seal(ANALYSIS,dict(status="PASS",native_episodes=TOTAL,proof=proof,bootstrap_critical=critical,
             exact_coverage_by_policy={name:60000 for name in NEW},artifact_sha256=hashes,recorded_at=now()))
    print(f"[analysis] 120,000 new native episodes, all matched archived controls, and 36 paired primary comparisons verified",flush=True)


if __name__=="__main__":
    require(sys.dont_write_bytecode,"Archived-only analysis expects -B.")
    with lock():
        main()

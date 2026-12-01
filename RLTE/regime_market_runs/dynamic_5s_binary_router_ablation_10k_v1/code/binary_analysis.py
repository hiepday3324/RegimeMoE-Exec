
"""Reconcile all paired outcomes and publish the registered 36-contrast analysis."""
from collections import Counter
from contextlib import ExitStack
import csv
from uuid import uuid4

import numpy as np

from binary_io import (ANALYSIS, BOOTSTRAPS, BOOT_SEED, CELLS, MANIFESTS, MODELS, NEW, ORACLES, OWNER, POLICIES, PROTOCOL,
                       SCHEDULES, SEEDS, TOTAL, bind, code_pins, now, read, require, seal, sha)
from binary_diagnostics import (EVENT_FIELDS, BinaryRouting, PredictionSummary, add_precision, control_routes, profile_rows, store_profile)
from binary_statistics import bridges, comparisons, reward_summary, simultaneous
from binary_storage import atomic, entries, load, oracle_read, source_population
from oracle_analysis import csv_table as old_csv, csv_zip_writer as old_gzip
from oracle_storage import ARCHIVED, historical_read
from reward10k_protocol import BATCH as OLD_BATCH, POLICIES as OLD_POLICIES
from run_binary import lock, registered

csv_table=bind(old_csv,dict(old_csv.__globals__,atomic=atomic))
csv_zip_writer=bind(old_gzip,dict(old_gzip.__globals__,atomic=atomic))
EP_FIELDS=("inventory","scenario","seed","policy","initial_regime","terminal_regime","reward","decisions","completion_seconds",
           "executed_reversals","strategic_events","executed_lots","active_filled_lots","passive_filled_lots","native_horizon_liquidation",
           "terminal_liquidation_lots","terminal_inventory","termination_reason","mean_matched_execution_price","native_reference_bid",
           "settled_fill_legs","reset_sha256","schedule_sha256","terminal_observation_sha256")


def read_profiles(lot,scenario,seeds,archived,oracle,records,profile,hybrid):
    n=len(OLD_POLICIES)
    for start in range(0,len(seeds),OLD_BATCH):
        group=seeds[start:start+OLD_BATCH]
        npz=historical_read(lot,scenario,start,group,("episodes","decisions"))
        for i in range(len(group)):
            for j,key in enumerate(ARCHIVED):
                e=npz["episodes"][i*n+key]
                require(e.tobytes()==archived[start+i,j].tobytes(),"The sealed benchmark control changed within analysis.")
                a=int(e["first_decision"])
                steps=npz["decisions"][a:a+int(e["decisions"])]
                store_profile(profile,start+i,j,e,steps)
                if j==1:
                    hybrid.add(steps)
    size=records[2]
    for start in range(0,len(seeds),size):
        group=seeds[start:start+size]
        npz=oracle_read(lot,scenario,start,group,records,("episodes","decisions"))
        for i in range(len(group)):
            for j in (0,1):
                e=npz["episodes"][2*i+j]
                require(e.tobytes()==oracle[start+i,j].tobytes(),"The sealed Oracle control changed within analysis.")
                a=int(e["first_decision"])
                steps=npz["decisions"][a:a+int(e["decisions"])]
                store_profile(profile,start+i,j+4,e,steps)


def reward_outcomes(lot,scenario,e,matched_prices,terminal_lots):
    truth=e["initial_buy"][:,0]
    rows=[]
    for group,mask in (("ALL",np.ones(len(e),dtype=bool)),("BUY",truth),("SELL",~truth)):
        for i,name in enumerate(POLICIES):
            sub=e[mask,i]
            horizons=sub["native_terminal_liquidation"]
            prices=matched_prices[mask,i]
            liq=terminal_lots[mask,i]
            observed=name in NEW
            rows.append(dict(condition=f"{lot}/{scenario}",inventory=lot,scenario=scenario,policy=name,initial_regime=group,
                source="new independent native Binary" if observed else "sealed archive",
                **reward_summary(sub["reward"]),mean_completion_seconds=float(sub["completion_seconds"].mean()),
                median_completion_seconds=float(np.median(sub["completion_seconds"])),
                mean_passive_fill_share=float(sub["passive_fill_share"].mean()),mean_native_decisions=float(sub["decisions"].mean()),
                mean_actual_reversals=float(sub["executed_reversals"].mean()),horizon_liquidation_episodes=int(horizons.sum()),
                horizon_liquidation_fraction=float(horizons.mean()),filled_lots=lot*len(sub)-int(sub["terminal_inventory"].sum()),
                terminal_liquidation_lots=int(liq.sum()) if observed else None,
                mean_residual_lots_given_liquidation=float(liq[horizons].mean()) if observed and horizons.any() else None,
                mean_matched_execution_price=float(prices.mean()) if observed else None))
    return rows


def process_cell(lot,scenario,seeds,archived,oracle,records,shards,ep_writer,event_writer):
    cell=f"{lot}/{scenario}"
    track={p:BinaryRouting(lot,scenario,p,SCHEDULES[scenario]) for p in NEW}
    diagnosis={p:PredictionSummary(lot,scenario,p) for p in ("Hybrid-5s",*NEW)}
    n=len(seeds)
    profile=dict(inventory=np.zeros((n,6,31),dtype=np.uint8),settled=np.zeros((n,6,31),dtype=float),
                 observed=np.zeros((n,6,31),dtype=bool))
    read_profiles(lot,scenario,seeds,archived,oracle,records,profile,diagnosis["Hybrid-5s"])
    prices=np.zeros((n,6),dtype=float)
    terminal=np.zeros((n,6),dtype=int)
    keep=[]
    locks=Counter()
    executed=n_events=n_steps=n_legs=0
    for header,path in shards:
        start,amount=header["index"],len(header["seeds"])
        require(start==executed//2 and seeds[start:start+amount]==header["seeds"],"Binary shard order or matched coverage changed.")
        arrays=load(path,header,archived[start:start+amount])
        e,d,r,f,reference=(arrays[k] for k in ("episodes","decisions","events","fills","reference_bid"))
        keep.append(e.reshape(-1,2))
        executed+=len(e); n_steps+=len(d); n_legs+=len(f); n_events+=len(r)
        w=len(e)
        vol=np.bincount(f["episode"],weights=f["quantity"],minlength=w)
        gross=np.bincount(f["episode"],weights=f["quantity"]*f["execution_price"],minlength=w)
        passive=np.bincount(f["episode"],weights=f["quantity"]*(f["mode"]==1),minlength=w)
        liquid=np.bincount(f["episode"],weights=f["quantity"]*f["native_terminal_liquidation"],minlength=w)
        count=np.bincount(f["episode"],minlength=w)
        require((vol==lot).all() and np.array_equal(liquid>0,e["native_terminal_liquidation"]),"Per-episode native priced fills are incomplete.")
        rend=np.cumsum(e["executed_reversals"],dtype=np.int64)
        rstart=rend-e["executed_reversals"]
        for j,episode in enumerate(e):
            slot,policy=divmod(j,2)
            p=NEW[policy]
            index=start+slot
            a=int(episode["first_decision"])
            steps=d[a:a+int(episode["decisions"])]
            store_profile(profile,index,policy+2,episode,steps)
            track[p].episode(episode,steps,r[rstart[j]:rend[j]],event_writer)
            diagnosis[p].add(steps)
            prices[index,policy+2]=gross[j]/vol[j]
            terminal[index,policy+2]=int(liquid[j])
            locks[p]+=1
            early=not bool(episode["native_terminal_liquidation"])
            ep_writer.writerow((lot,scenario,int(episode["seed"]),p,"BUY" if episode["initial_buy"] else "SELL",
                "BUY" if episode["final_buy"] else "SELL",float(episode["reward"]),len(steps),float(episode["completion_seconds"]),
                int(episode["executed_reversals"]),int(episode["strategic_events"]),int(vol[j]),int(vol[j]-passive[j]),int(passive[j]),
                int(not early),int(liquid[j]),int(episode["terminal_inventory"]),
                "native early full completion" if early else "native horizon liquidation",
                prices[index,policy+2],float(reference[j]),int(count[j]),
                *(episode[k].decode("ascii") for k in ("reset_sha256","schedule_sha256","terminal_observation_sha256"))))
    rows=np.concatenate((archived,np.concatenate(keep,axis=0),oracle),axis=1)
    initial=rows["initial_buy"][:,0]
    require(executed==2*n and locks==Counter({p:n for p in NEW})
            and (rows["seed"]==np.asarray(seeds)[:,None]).all() and (rows["initial_buy"]==initial[:,None]).all(),
            "Six-policy matched population is incomplete.")
    routes=[r for p in NEW for r in track[p].routing_rows()]
    switches=[r for p in NEW for r in track[p].switching_rows()]
    predictors=[row for obj in diagnosis.values() for row in obj.rows()]
    for r in routes:
        check=[p for p in predictors if (p["policy"],p["phase"],p["true_regime"],p["probability_range"])==
               (r["policy"],"ALL",r["actual_regime"],"ALL")]
        require(len(check)==1 and r["decisions"]==check[0]["decisions"] and r["correct_decisions"]==check[0]["active_matching"],
                "Classification and activated routing views disagree.")
    return dict(cohort=rows,inventory=profile_rows(lot,scenario,profile,initial),
                rewards=reward_outcomes(lot,scenario,rows,prices,terminal),routing=routes,switches=switches,prediction=predictors,
                episodes=executed,decision_rows=n_steps,actual_reversals=n_events,fill_legs=n_legs,policy_counts=dict(locks))


def analyze():
    require(not ANALYSIS.exists(),"The Binary analysis is already sealed.")
    protocol=registered()
    all_parts=list(entries())
    require(all(path.is_file() and not path.is_symlink() for _,path in all_parts),"Complete native matched cohorts are required.")
    successful=[]
    for path in (OWNER/"attempts").glob("execution_*.json"):
        r=read(path)
        if r["status"]=="rollouts_complete":
            successful.append(r)
    require(successful and all(r["committed_native_episodes"]==TOTAL and r["protocol_sha256"]==sha(PROTOCOL)
         and r["frozen_after"]==read(MODELS)["identity"]["in_memory"] for r in successful),"Missing frozen-model execution receipt.")
    key=uuid4().hex
    output={name:OWNER/name/f"analysis_{key}" for name in ("episodes","routing","statistics")}
    for p in output.values():
        p.mkdir(exist_ok=False)
    preread=MANIFESTS/f"binary_analysis_registration_{key}.json"
    seal(preread,dict(protocol_sha256=sha(PROTOCOL),source_sha256=code_pins(),sealed_family=protocol["protocol"]["inference_plan"],
          declared_at=now()))
    control,oracle,hybrid,records,source_means=source_population()
    fr,sw=control_routes()
    routes=[add_precision(x) for x in fr]
    switches=list(sw)
    paired=[]; maxs=[]; proofs={}; cohort={}
    pred=[]; rewards=[]; inventory=[]
    with ExitStack() as stack:
        file=stack.enter_context(atomic(output["episodes"]/"binary_episode_results.csv",text=True))
        episode=csv.writer(file,lineterminator="\n")
        episode.writerow(EP_FIELDS)
        events=csv_zip_writer(stack,output["routing"]/"executed_reversal_ledger.csv.gz",EVENT_FIELDS)
        for j,(lot,scenario) in enumerate(CELLS):
            cell=f"{lot}/{scenario}"
            paths=[(h,p) for h,p in all_parts if (h["lots"],h["scenario"])==(lot,scenario)]
            result=process_cell(lot,scenario,read(SEEDS)["evaluation"][cell],control[cell],oracle[cell],records,paths,episode,events)
            all_rewards=result["cohort"]["reward"]
            local,tops=comparisons(lot,scenario,all_rewards,result["cohort"]["initial_buy"][:,0],hybrid[cell],j)
            paired.extend(local); maxs.append(tops)
            proofs[cell]=bridges(all_rewards,lot)
            pred.extend(result["prediction"]); rewards.extend(result["rewards"]); inventory.extend(result["inventory"])
            routes.extend(result["routing"]); switches.extend(result["switches"])
            cohort[cell]={k:result[k] for k in ("episodes","decision_rows","actual_reversals","fill_legs","policy_counts")}
            print(f"[analysis] {cell}: {result['episodes']:,} new episodes and {result['fill_legs']:,} exact matched price legs",flush=True)
    require(sum(r["episodes"] for r in cohort.values())==TOTAL and len(cohort)==6,"Binary analysis is incomplete.")
    critical=simultaneous(paired,maxs)
    stats=output["statistics"]
    csv_table(stats/"reward_comparisons.csv",paired)
    csv_table(stats/"reward_by_initial_regime.csv",rewards)
    csv_table(stats/"reward_inventory_diagnostics.csv",inventory)
    csv_table(stats/"archived_oracle_comparisons.csv",records[3]["comparisons"])
    csv_table(output["routing"]/"routing_fidelity_by_condition.csv",routes)
    csv_table(output["routing"]/"post_reversal_adaptation.csv",switches)
    csv_table(output["routing"]/"binary_prediction_diagnostics.csv",pred)
    oracle_metrics=[dict(condition=r["condition"],inventory=r["inventory"],scenario=r["scenario"],policy=r["policy"],
                         actual_regime=r["actual_regime"],decisions=r["decisions"],direction_accuracy=1.,
                         evidence="privileged actual pre-action regime, no estimated probability")
                   for r in fr if r["policy"]!="Hybrid-5s" and int(r["decisions"])>0]
    csv_table(output["routing"]/"oracle_regime_information.csv",oracle_metrics)
    seal(stats/"bootstrap_intervals.json",dict(replicates=BOOTSTRAPS,seed=BOOT_SEED,familywise=.95,family_size=36,
       maximum_statistic_critical_value=critical,registered_family=protocol["protocol"]["inference_plan"],
       exact_paired_bridges=proofs,archived_oracle_original_family=30,archived_hybrid_original_family=24,
       resample_unit="matched episode seed",rows=paired))
    file_list=sorted(p for root in output.values() for p in root.iterdir() if p.is_file())
    seal(ANALYSIS,dict(status="PASS",native_episodes=TOTAL,partitions=len(all_parts),conditions=cohort,
        native_decisions=sum(x["decision_rows"] for x in cohort.values()),actual_reversals=sum(x["actual_reversals"] for x in cohort.values()),
        priced_fill_legs=sum(x["fill_legs"] for x in cohort.values()),historical_controls=240000,source_means_verified=source_means,
        bootstrap_critical=critical,protocol_sha256=sha(PROTOCOL),analysis_registration=preread.relative_to(OWNER).as_posix(),
        analysis_registration_sha256=sha(preread),analysis_id=key,artifacts_sha256={p.relative_to(OWNER).as_posix():sha(p) for p in file_list},
        native_partition_sha256={p.relative_to(OWNER).as_posix():sha(p) for _,p in all_parts},completed_at=now()))
    print(f"[analysis] 120,000 new native episodes, 36 simultaneous intervals, all historical controls reproduced",flush=True)


if __name__=="__main__":
    with lock():
        analyze()

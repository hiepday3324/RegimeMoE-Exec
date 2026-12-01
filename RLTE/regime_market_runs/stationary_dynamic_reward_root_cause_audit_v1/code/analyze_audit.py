"""Independently rebuild economic and feature results from completed native partitions."""
import csv
from itertools import groupby, product
from pathlib import Path
import sys

import numpy as np

from audit_io import ANALYSIS, BOOTSTRAPS, CONDITIONS, DIAG, LOTS, MANIFESTS, MATCHES, OWNER, POLICIES, PROTOCOL, STATS, TOTAL
from audit_io import now, read, require, seal, sha
from audit_metrics import FeatureTally, GRID, P, native_phase_and_paths, write_metrics
from audit_statistics import Bootstrap, stats
from audit_store import MatchedReset, entries, load
from audit_native import STATE_FIELDS
from market_probe import NOISE, PAIRS, PATHS, RECEIPT as MARKET
from run_audit import NATIVE_ROLLOUTS, SOURCE_SMOKE, table, verify_cell_pair


def rows(path):
    with path.open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def main_records():
    cert=read(NATIVE_ROLLOUTS)
    require(cert["status"]=="PASS" and cert["main_native_episodes"]==TOTAL and
            cert["native_protocol_sha256"]==sha(PROTOCOL) and cert["failure_jobs"]==0,
            "Missing primary rollout evidence.")
    shapes=(dict(),dict(),dict(),dict(),dict(),dict())
    for output in shapes:
        output.update({lot:{sc:[] for sc in CONDITIONS} for lot in LOTS})
    tally=FeatureTally()
    cross=MatchedReset()
    file_catalog={}
    summaries=[]
    records=dict(native_decisions=0,priced_fill_legs=0,execution_order_requests=0,actual_reversals=0)
    n=len(POLICIES)
    for (lot,offset),group in groupby(sorted(entries(),key=lambda x:(x[0]["lots"],x[0]["offset"],x[0]["condition"])),
            key=lambda x:(x[0]["lots"],x[0]["offset"])):
        sets={}
        locations={}
        for meta,path in group:
            key=path.relative_to(OWNER).as_posix()
            digest=sha(path)
            require(cert["archived_shard_sha256"][key]==digest,"Native partition changed between computation and analysis.")
            file_catalog[key]=digest
            sc=meta["condition"]
            chunk=load(path,meta)
            cross.update(meta,chunk)
            sets[sc]=chunk
            e,d=chunk["episodes"],chunk["decisions"]
            m=len(meta["seeds"])
            phase,paths,loc=native_phase_and_paths(lot,chunk)
            locations[sc]=loc
            c=chunk["cut"]
            turn_lots=np.zeros(len(e),dtype=np.uint8)
            turn_lots[c["episode"]]=c["remaining_before"]
            require(np.array_equal(turn_lots,phase[:,1,P["entry_lots"]]),"Cutoff inventory does not reconcile in independent read.")
            for output,value in zip(shapes,(e,phase,paths,d["action"][loc[:,0]],chunk["reference_bid"],turn_lots),strict=True):
                output[lot][sc].append(value.reshape(m,n,*value.shape[1:]))
            records["native_decisions"]+=len(d)
            records["priced_fill_legs"]+=len(chunk["fills"])
            records["execution_order_requests"]+=len(chunk["orders"])
            records["actual_reversals"]+=len(chunk["events"])
            for i,ep in enumerate(e):
                summaries.append(dict(inventory=lot,condition=sc,seed=int(ep["seed"]),policy=POLICIES[ep["policy"]],
                                      initial_regime="BUY" if ep["initial_buy"] else "SELL",
                                      native_reward=ep["reward"],completion_s=ep["completion_seconds"],
                                      observed_decisions=int(ep["decisions"]),initial_reference_bid=chunk["reference_bid"][i],
                                      passive_fill_share=ep["passive_fill_share"],terminal_inventory=int(ep["terminal_inventory"]),
                                      liquidation=bool(ep["native_terminal_liquidation"]),executed_reversals=int(ep["executed_reversals"]),
                                      native_inventory_before_75s_turn=int(turn_lots[i]),archive=key,archive_row=i))
        require(set(sets)==set(CONDITIONS),"Native matched block incomplete.")
        verify_cell_pair(sets)
        tally.chunk(lot,sets,locations)
    require(len(cross.physical)==MATCHES and len(cross.by_lot)==MATCHES*len(LOTS) and len(summaries)==TOTAL and
            file_catalog==cert["archived_shard_sha256"],"Independent join changed population or denominator.")
    for output in shapes:
        for lot,sc in product(LOTS,CONDITIONS):
            output[lot][sc]=np.concatenate(output[lot][sc])
            require(output[lot][sc].shape[:2]==(MATCHES,n),"Missing condition/seed/policy in result cube.")
    print(f"[analysis] Reconciled {records['priced_fill_legs']:,} actual priced legs and {TOTAL:,} native episode rows",flush=True)
    return shapes,tally,summaries,records


def market_statistics():
    evidence=read(MARKET)
    require(evidence["status"]=="PASS" and evidence["submitted_execution_orders"]==0 and evidence["probe_paths"]==512,
            "Missing order-free market diagnostic.")
    for path,digest in evidence["sha256"].items():
        require(sha(OWNER/path)==digest,"Order-free market artifact differs.")
    x=rows(PATHS)
    z=rows(PAIRS)
    copied=rows(NOISE)
    times=sorted({int(r["native_pre_action_seconds"]) for r in x})
    require(times==list(GRID) and len(x)==512*len(times),"Market-only path coverage altered.")
    start={(r["inventory"],r["condition"],r["seed"]):float(r["mid"]) for r in x if r["native_pre_action_seconds"]=="0"}
    groups={}
    index={}
    for r in x:
        lot,sc,seed,t=int(r["inventory"]),r["condition"],int(r["seed"]),int(r["native_pre_action_seconds"])
        b=start[(str(lot),sc,str(seed))]
        reg=r["initial_regime"]
        value=np.array([float(r[k]) for k in ("bid","ask","mid","bid_depth_5","ask_depth_5")])
        value=np.r_[value,value[2]-b]
        index[lot,sc,seed,t]=value
        for subgroup in (reg,"ALL"):
            groups.setdefault((lot,sc,subgroup,t),[]).append(value)
    market=[]
    for (lot,sc,reg,t),values in groups.items():
        q=np.asarray(values,dtype=float)
        market.append(dict(inventory=lot,condition=sc,initial_regime=reg,native_pre_action_seconds=t,seed_paths=len(q),
            mean_bid=q[:,0].mean(),mean_ask=q[:,1].mean(),mean_mid=q[:,2].mean(),mean_bid_top5=q[:,3].mean(),
            mean_ask_top5=q[:,4].mean(),mean_mid_change_from_own_reset=q[:,5].mean(),
            sample_sd_mid_change=q[:,5].std(ddof=1),time_scope="ordinary native observation schedule with an inactive account; terminal sell never invoked"))
    table(STATS/"market_only_price_paths.csv",market)
    # The same 64 seeds are reused for every no-order comparison.
    seeds=sorted({k[2] for k in index})
    require(len(seeds)==64,"Unexpected market-only resampling frame.")
    initial={(int(r["inventory"]),int(r["seed"])):r["initial_regime"] for r in x if r["condition"]=="E1"}
    rng=np.random.default_rng(84702)
    weights=np.zeros((BOOTSTRAPS,len(seeds)),dtype=float)
    draws=rng.integers(0,len(seeds),size=(BOOTSTRAPS,len(seeds)))
    np.add.at(weights,(np.arange(BOOTSTRAPS)[:,None],draws),1)
    comparisons=[]
    for lot in LOTS:
        for a,b in (("E1","E2"),("E1","E3"),("E3","E4"),("E2","E4")):
            events=[r for r in z if r["inventory"]==str(lot) and r["earlier_condition"]==a and r["later_condition"]==b]
            for reg in ("ALL","BUY","SELL"):
                keep=np.array([reg in ("ALL",initial[lot,seed]) for seed in seeds])
                local=weights[:,keep]
                denom=local.sum(axis=1)
                valid=denom>0
                for t in times:
                    diff=np.array([index[lot,b,seed,t][2]-index[lot,a,seed,t][2] for i,seed in enumerate(seeds) if keep[i]])
                    boot=local[valid]@diff/denom[valid]
                    e=[r for r in events if reg in ("ALL",r["initial_regime"])]
                    changes=sum(r["first_distinct_noise_event_index"]!="" for r in e)
                    comparisons.append(dict(inventory=lot,baseline=a,comparison=b,initial_regime=reg,native_pre_action_seconds=t,
                         seed_paths=int(keep.sum()),mean_paired_midpoint_change=diff.mean(),paired_sd=diff.std(ddof=1),
                         ci95_low=np.quantile(boot,.025),ci95_high=np.quantile(boot,.975),
                         paired_paths_with_distinct_noise_stream_by_probe_end=changes,
                         inference="exploratory 20000 matched market-only seed resamples, marginal CI"))
    table(STATS/"market_only_paired_prices.csv",comparisons)
    require(len(copied)==evidence["noise_calls_on_an_observation_modified_depth_row"]
            and sum(r["changed_order"]=="True" for r in copied)==evidence["calls_with_changed_noise_order"]
            and sum(r["changed_wait_seconds"]=="True" for r in copied)==evidence["calls_with_changed_noise_wait"],
            "Detached native NoiseAgent call counts do not agree.")
    return evidence


def validate_same_state_inference():
    smoke=rows(SOURCE_SMOKE)
    fields=("market_order_flow","limit_order_flow","cancellation_flow","short_midpoint_drift")
    grouped={}
    for rec in smoke:
        lot,key,time=int(rec["inventory"]),rec["evaluated_expert"],int(rec["native_pre_action_seconds"])
        group=(lot,key,"reset" if time==0 else "later_common_times")
        grouped.setdefault(group,[]).append(rec)
    output=[]
    for (lot,key,phase),group in grouped.items():
        vals=np.array([float(r["action_l1"]) for r in group])
        singles=np.array([[float(x) for x in r["one_field_5s_to_15s_action_l1"].split("|")] for r in group])
        output.append(dict(inventory=lot,expert=key,phase=phase,paired_observations=len(group),
              initializations=len({r["seed"] for r in group}),changed_actor_actions=int((vals>0).sum()),
              mean_action_l1_delta=float(vals.mean()),max_action_l1_delta=float(vals.max()),
              logit_max_delta=max(float(r["logit_maxabs"]) for r in group),
              **{"mean_action_l1_if_only_"+f+"_restored":float(singles[:,i].mean()) for i,f in enumerate(fields)},
              comparator="same causal market history and pre-action account; one feature changed at a time, other actor inputs held fixed"))
    table(STATS/"expert_same_state_projection_action_summary.csv",output)


def main():
    require(sys.dont_write_bytecode and not ANALYSIS.exists(),"Use Python -B on an open analysis owner.")
    market=market_statistics()
    bundle,tally,episodes,records=main_records()
    e,phases,paths,actions,refs,cuts=bundle
    bootstrap=Bootstrap(MATCHES)
    stats(e,bootstrap)
    print("[analysis] Finished the prespecified whole-seed bootstrap and checks of both factorial paths",flush=True)
    write_metrics(e,phases,paths,actions,refs,cuts,bootstrap)
    tally.output()
    validate_same_state_inference()
    ep=OWNER/"episodes/native_episode_summary.csv"
    table(ep,episodes)
    seal(MANIFESTS/"archive_schema.json",dict(status="PASS",partition_format="checksummed NPY arrays in a ZIP container",
         protocol_sha256=sha(PROTOCOL),partition_axes="inventory, condition, 64 matched seeds and all four policies",
         episode_join=["inventory","condition","seed","policy"],native_time="episode-relative seconds after the 15s warmup",
         observation_arrays="native_observations and observations are normalized native and actual actor rows; lookbacks second axis is [5s,15s]",
         fill_leg_modes={"0":"active execution SELL market match","1":"passive execution ASK match"},
         order_request_types={"0":"market submit","1":"limit submit","2":"native applied cancellation"},
         quote_snapshots="bid/ask immediately before the incoming fill-generating market order; decision quotes before action",
         cut="native StrategicAgent event at t=75. A separate cut exists for both Stationary and Dynamic when actually reached.",
         phase="A fill at 75s can precede or follow the cut, based on actual event order",
         state_sha256_columns=list(STATE_FIELDS),terminal_quote="native final timestamp quote and depth, may have native nonfinite sentinels"))
    artifacts={p.relative_to(OWNER).as_posix():sha(p) for p in sorted(STATS.iterdir()) if p.is_file()}
    artifacts[ep.relative_to(OWNER).as_posix()]=sha(ep)
    seal(ANALYSIS,dict(status="PASS",main_native_episodes=len(episodes),**records,bootstrap_replicates=BOOTSTRAPS,
          market_only_probes=market["probe_paths"],main_archive_sha256=sha(NATIVE_ROLLOUTS),
          statistical_artifacts=artifacts,primary_unit="matched initialization seed",
          proven_stationary_dynamic_pre_turn_identity=True,priced_leg_reward_reconciliation=True,verified_at=now()))
    print(f"[analysis] {len(artifacts)} analytical outputs verified",flush=True)


if __name__=="__main__":
    main()


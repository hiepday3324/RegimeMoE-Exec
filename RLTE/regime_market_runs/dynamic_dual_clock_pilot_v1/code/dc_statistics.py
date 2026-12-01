"""Seed-level inference for every prespecified execution-matched and cross-clock contrast."""
from itertools import product

import numpy as np

from audit_data import ticks
from audit_statistics import Bootstrap as RootBootstrap, sample_summary
from dc_io import (BOOTSTRAPS, BOOT_SEED, CLOCK, COMPARE, G15, G5, LOTS, MATCHES, O15, O5, POLICIES, REGISTRY,
                    SCENARIOS, STATS, bind, read, require, seal, sha)
from dc_store import table


class Bootstrap(RootBootstrap):
    __init__=bind(RootBootstrap.__init__,dict(RootBootstrap.__init__.__globals__,
                  MATCHES=MATCHES,BOOTSTRAPS=BOOTSTRAPS,BOOT_SEED=BOOT_SEED))
    run=bind(RootBootstrap.run,dict(RootBootstrap.run.__globals__,MATCHES=MATCHES,BOOTSTRAPS=BOOTSTRAPS))


def regressor(data,inventory,scenario,terms):
    return sum(w*ticks(data[inventory,scenario]["reward"][:,POLICIES.index(key)],inventory)
               for w,key in terms)/inventory


def estimate(e,filled,boot):
    registry=read(REGISTRY)
    records=registry["primary"]
    require(len(records)==54 and registry["family_size"]==54 and registry["bootstrap_replicates"]==BOOTSTRAPS,
            "Statistical registry does not account for all 54 comparisons.")
    assert_population=np.ones(MATCHES,dtype=bool)
    primary=[]
    absolute=[]
    intervals=[]
    secondary=[]
    bands=[]
    for r in records:
        a,b,lot,sc=(r[k] for k in ("candidate","comparator","inventory","scenario"))
        contrast=regressor(e,lot,sc,((1,a),(-1,b)))
        primary.append((dict(r,contrast=f"{a} − {b}",matched_seed_scope="registered initialization seed",
            execution_matched=CLOCK[a]==CLOCK[b],reward_units="native quote ticks per initial parent-order lot"),
            contrast,assert_population))
    paired,q=boot.run(primary,simultaneous=True)
    table(STATS/"paired_comparisons.csv",paired)
    for lot,sc in product(LOTS,SCENARIOS):
        for policy_id,key in enumerate(POLICIES):
            x=e[lot,sc][:,policy_id]
            qty=filled[lot,sc][:,policy_id]
            require((qty==lot).all(),"Episode completion did not reconcile to full priced execution.")
            y=x["reward"]
            intervals.append(({},y,assert_population))
            absolute.append(dict(inventory=lot,scenario=sc,policy=key,execution_interval_s=CLOCK[key],
                **sample_summary(y),mean_completion_time_s=float(x["completion_seconds"].mean()),
                median_completion_time_s=float(np.median(x["completion_seconds"])),mean_executed_lots=float(qty.mean()),
                total_executed_lots=int(qty.sum()),rate_natural_completion=float((~x["native_terminal_liquidation"]).mean()),
                mean_passive_fill_share=float(x["passive_fill_share"].mean()),reward_units="native quote ticks per initial parent-order lot"))
        for title,terms in [
            ("G15 − G5",((1,G15),(-1,G5))),
            ("Oracle15 − Oracle5",((1,O15),(-1,O5))),
            ("(Oracle15 − G15) − (Oracle5 − G5)",((1,O15),(-1,G15),(-1,O5),(1,G5))),
        ]:
            secondary.append((dict(inventory=lot,scenario=sc,contrast=title,scope="exploratory paired estimate"),
                regressor(e,lot,sc,terms),assert_population))
    level,_=boot.run(intervals)
    for row,ci in zip(absolute,level,strict=True):
        row["marginal_ci95_low"]=ci["ci95_low"]
        row["marginal_ci95_high"]=ci["ci95_high"]
    additional,_=boot.run(secondary)
    table(STATS/"absolute_rewards.csv",absolute)
    table(STATS/"exploratory_cross_clock_bridges.csv",additional)
    seal(STATS/"bootstrap_intervals.json",dict(status="PASS",primary_comparisons=len(records),resamples=BOOTSTRAPS,seed=BOOT_SEED,
         simultaneous_max_statistic_quantile=q,registration_sha256=sha(REGISTRY),
         paired_table_sha256=sha(STATS/"paired_comparisons.csv"),
         resampling="Preserve the same within-replicate matched initialization seed selections across all six cells and all contrast families."))
    return len(paired)


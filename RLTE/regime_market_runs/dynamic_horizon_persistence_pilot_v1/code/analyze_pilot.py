"""Read back every native partition and publish the preregistered offline tables."""
from collections import Counter
import csv
import gzip
import io
from pathlib import Path
import sys

import numpy as np

from pilot_io import (BOOTSTRAPS, CELLS, DIAG, MANIFESTS, MATCHES, MODELS, OWNER, POLICIES, PERSISTENCE_PAIRS,
                      PROTOCOL, SCENARIOS, SEEDS, STATS, TOTAL, now, read, require, seal, sha)
from pilot_metrics import ConditionDiagnostics, boot, matched_changes, resampling, reward_tables
from pilot_storage import ResetComparison, atomic, decision_index, load, partition_entries
from run_pilot import lock, registered

ANALYSIS = MANIFESTS/"analysis_complete.json"


def publish_csv(path, rows):
    require(rows, f"Expected nonempty analytical output: {path.name}.")
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    raw=stream.getvalue().encode("utf-8")
    payload=gzip.compress(raw,compresslevel=3,mtime=0) if path.suffix==".gz" else raw
    if path.exists():
        require(path.is_file() and not path.is_symlink() and path.read_bytes()==payload,
                f"Previously published content differs at {path.name}.")
    else:
        with atomic(path) as f:
            f.write(payload)
    require(path.read_bytes()==payload,f"Analytical publication did not read back: {path.name}.")
    return sha(path)


def separate_episodes(data, analysis):
    e,d,f,r,tap=(data[k] for k in ("episodes","decisions","fills","events","pre_reversal_inventory"))
    start,length,_,_=decision_index(e)
    fi=np.searchsorted(f["episode"],np.arange(len(e)+1))
    ri=np.searchsorted(r["episode"],np.arange(len(e)+1))
    for j,e_row in enumerate(e):
        yield analysis.episode(d[start[j]:start[j]+length[j]], e_row, f[fi[j]:fi[j+1]], r[ri[j]:ri[j+1]], tap[ri[j]:ri[j+1]])


def exposure_changes(cells, ids):
    records=[]
    for lots in (20,60):
        for large,small in PERSISTENCE_PAIRS:
            a,b=cells[lots,large],cells[lots,small]
            for policy in POLICIES:
                a_rows,b_rows=a.by_policy[policy],b.by_policy[policy]
                require([r["seed"] for r in a_rows]==[r["seed"] for r in b_rows],
                        "History/exposure comparison does not share exact matched seed order.")
                for name in ("native_completion_s","decisions","meaningful_adaptation_opportunities","buy_exposure_s","sell_exposure_s"):
                    delta=np.array([x[name]-y[name] for x,y in zip(a_rows,b_rows,strict=True)],dtype=float)
                    ci=np.quantile(boot(delta[:,None],ids)[:,0],(.025,.975))
                    records.append(dict(inventory=lots,policy=policy,larger_or_alternative=large,reference=small,
                        outcome=name,matched_seeds=len(delta),mean_difference=float(delta.mean()),
                        ci95_low=float(ci[0]),ci95_high=float(ci[1]),bootstrap_replicates=BOOTSTRAPS))
    return records


def main():
    registered()
    require(not ANALYSIS.exists(), "A complete offline analysis is already published.")
    attempts=[read(f) for f in (OWNER/"attempts").glob("execution_*.json")]
    good=[x for x in attempts if x["status"]=="rollouts_complete"]
    require(good and all(r["expected"]==r["committed_native_episodes"]==TOTAL
                         and r["protocol_sha256"]==sha(PROTOCOL)
                         and r["frozen_after"]==read(MODELS)["frozen_inputs"]["in_memory"] for r in good),
            "Native execution or frozen state is incomplete.")
    entries=list(partition_entries())
    require(len(entries)==72 and all(f.is_file() and not f.is_symlink() for _,f in entries), "Missing isolated decision partitions.")
    seed_match=np.asarray(read(SEEDS)["seed_blocks"]["pilot_common"]["seeds"])
    hashes={}
    summaries={}
    all_episodes=[]
    all_events=[]
    cells={}
    banks={}
    cross=ResetComparison()
    proof={}
    seed_truth=None
    shared=None
    reset_score={}
    for lot,sc in CELLS:
        horizon,turns=SCENARIOS[sc]
        label=f"{lot}/{sc}"
        meta=dict(inventory=lot,scenario=sc,condition=label,horizon_s=horizon,nominal_initial_persistence_s=turns[0],
                  nominal_mean_regime_s=horizon/(1+len(turns)))
        diagnostics=ConditionDiagnostics(meta,horizon//5)
        result=[]
        counts=Counter()
        for h,path in entries:
            if (h["inventory"],h["scenario"])!=(lot,sc):
                continue
            data=load(path,h)
            cross.update(h,data)
            hashes[path.relative_to(OWNER).as_posix()]=sha(path)
            result.append(data["episodes"])
            all_episodes.extend(separate_episodes(data,diagnostics))
            counts.update({k:len(data[k]) for k in ("episodes","decisions","fills","events")})
            steps=data["decisions"][data["episodes"]["first_decision"]]
            for row in range(3,len(steps),len(POLICIES)):
                k=lot,int(data["episodes"]["seed"][row])
                p=float(steps["probability_buy"][row])
                require(p==reset_score.setdefault(k,p), "A same-lot seed's Static-Old probability differs across scenarios.")
        ep=np.concatenate(result).reshape(MATCHES,len(POLICIES))
        require(counts["episodes"]==MATCHES*len(POLICIES) and np.array_equal(ep["seed"][:,0],seed_match),
                "A cell does not cover the complete common seed roster.")
        truth=ep["initial_buy"][:,0]
        if seed_truth is None:
            seed_truth=truth.copy()
            shared={"ALL":resampling(MATCHES), "BUY":resampling(int(truth.sum()),1), "SELL":resampling(int((~truth).sum()),2)}
        require(np.array_equal(truth,seed_truth), "Starting regimes differ across the common seed roster.")
        out,paired,adv,bridge=reward_tables(meta,ep,shared)
        tables=diagnostics.summaries()
        tables.update(absolute_reward_results=out,paired_reward_comparisons=paired,
                      oracle_advantage_analysis=[adv],reward_identity_by_seed=bridge)
        for name,rows in tables.items():
            summaries.setdefault(name,[]).extend(rows)
        for r in diagnostics.entry.values():
            all_events.extend(r)
        banks[lot,sc]=ep["reward"]
        cells[lot,sc]=diagnostics
        proof[label]=dict(counts)
        print(f"[analysis] {label}: {counts['episodes']:,} episodes checked",flush=True)
    require(sum(v["episodes"] for v in proof.values())==TOTAL and len(all_episodes)==TOTAL
            and len(cross.cross_lot_checked)==MATCHES and len(reset_score)==2*MATCHES,
            "Completed reward and initialization coverage is inconsistent.")
    require(len(summaries["paired_reward_comparisons"])==432
            and len(summaries["oracle_advantage_analysis"])==18
            and len(summaries["reward_identity_by_seed"])==18*MATCHES,
            "Reward contrast or algebraic bridge coverage differs.")
    summaries["matched_scenario_comparisons"]=[row for lot in (20,60) for row in matched_changes(lot,banks,shared["ALL"])]
    summaries["matched_exposure_changes"]=exposure_changes(cells,shared["ALL"])
    for name,r in summaries.items():
        path=STATS/(name+".csv")
        hashes[path.relative_to(OWNER).as_posix()]=publish_csv(path,r)
    for directory,name,rows in (
        ("episodes","native_pilot_episodes.csv.gz",all_episodes),
        ("diagnostics","scheduled_and_actual_reversal_ledger.csv.gz",all_events),
    ):
        path=OWNER/directory/name
        hashes[path.relative_to(OWNER).as_posix()]=publish_csv(path,rows)
    seal(ANALYSIS,dict(status="PASS",episodes=TOTAL,by_cell=proof,common_seeds_exact_cross_inventory=len(cross.cross_lot_checked),
         identical_per_lot_reset_scores=len(reset_score),bootstraps=BOOTSTRAPS,exact_seed_bridges=18*MATCHES,
         initial_regimes={"BUY":int(seed_truth.sum()),"SELL":int((~seed_truth).sum())},
         hashes=hashes,scope="all native outcomes; common bootstrap indices shared across scenarios",finished_at=now()))
    print("[analysis] 18 cells, 144 main contrasts and 4,608 exact seed-level bridges verified",flush=True)


if __name__=="__main__":
    require(sys.dont_write_bytecode,"Use Python -B for the read-only archive pass.")
    with lock():
        main()



"""Verified archived comparator trajectories for offline FixedReset diagnostics."""
from collections import defaultdict
import csv
import gzip

import numpy as np

from fixed_io import BENCHMARK, BINARY, CONTROLS, ORACLES, read, require, verified
from fixed_profiles import member
from fixed_storage import ORACLE, binary_read, oracle_read, original
from oracle_storage import historical_read
import reward10k_protocol as archived


def published_rows(owner):
    record=read(owner/"complete.json")
    paths=record.get("artifact_sha256",record.get("artifacts_sha256"))
    name,digest=next((k,v) for k,v in paths.items() if k.endswith("/bootstrap_intervals.json"))
    detailed=read(verified(owner,name,digest))
    return detailed.get("rows",detailed.get("comparisons"))


def archived_events():
    completed=read(BENCHMARK/"complete.json")
    paths=completed["artifacts_sha256"]
    name,digest=next((k,v) for k,v in paths.items() if k.endswith("/routing_events.csv.gz"))
    with gzip.open(verified(BENCHMARK,name,digest),"rt",encoding="utf-8",newline="") as f:
        actual=defaultdict(list)
        for row in csv.DictReader(f):
            if row["event"]=="requested_reversal" and row["policy"] in CONTROLS[:2]:
                require(row["executed"] in ("True","False"),"Archived reversal status is invalid.")
                if row["executed"]=="True":
                    key=(int(row["inventory"]),row["scenario"],int(row["seed"]),row["policy"])
                    actual[key].append(int(row["time_seconds"]))
    return {k:tuple(v) for k,v in actual.items()}


def bank(lot,sc,offset,seeds,event_history):
    base=[]
    for i in range(0,len(seeds),archived.BATCH):
        group=seeds[i:i+archived.BATCH]
        data=historical_read(lot,sc,offset+i,group,("episodes","decisions"))
        e,d=data["episodes"],data["decisions"]
        for j,seed in enumerate(group):
            records=[]
            for old_idx,policy in ((0,"G"),(6,"Hybrid-5s")):
                p=list(member(e,d,None,j*7+old_idx))
                p[2]=event_history.get((lot,sc,seed,policy),())
                require(len(p[2])==int(p[0]["executed_reversals"]),"Archived actual regime event coverage differs.")
                records.append(tuple(p))
            base.append(records)
    bi=binary_read(lot,sc,offset,seeds,("episodes","decisions","events","fills","reference_bid"))
    ora=oracle_read(lot,sc,offset,seeds,ORACLE,("episodes","decisions","events"))
    for i,group in enumerate(base):
        e,d,r=(bi[k] for k in ("episodes","decisions","events"))
        group.append(member(e,d,r,2*i+1,bi["fills"],bi["reference_bid"]))
        e,d,r=(ora[k] for k in ("episodes","decisions","events"))
        group.extend(member(e,d,r,2*i+k) for k in (0,1))
    ep=np.asarray([[p[0] for p in g] for g in base],dtype=original.EPISODE)
    first=np.asarray([[p[1][0] for p in g] for g in base],dtype=original.STEP)
    require(ep.shape==first.shape==(len(seeds),5) and np.array_equal(ep["seed"][:,0],seeds),
            "Original episode/decision bank is not matched to this partition.")
    for name in ("seed","initial_buy","reset_sha256","schedule_sha256"):
        require((ep[name]==ep[name][:,0,None]).all(),f"Archived control divergence in {name}.")
    require((first["time"]==0).all() and np.array_equal(first["buy"],ep["initial_buy"])
            and np.array_equal(first["probability_buy"][:,1],first["probability_buy"][:,2]),
            "Archived first clock, label, or static probabilities differ.")
    return base,(ep,first)


def verify_prior_contrasts(meta,reward,truth):
    names=CONTROLS
    for src in (BINARY,ORACLES):
        for row in published_rows(src):
            if row["condition"]!=meta["condition"] or row["candidate"] not in names or row["comparator"] not in names:
                continue
            i,j=map(names.index,(row["candidate"],row["comparator"]))
            label=row["initial_regime"]
            mask=(np.ones(len(truth),bool) if label=="ALL" else (truth if label=="BUY" else ~truth))
            expected=row["mean_difference"]
            require(abs(float((reward[mask,i]-reward[mask,j]).mean())-expected)<2e-14
                    and int(mask.sum())==row["matched_seeds"],f"Sealed archived contrast differs for {meta['condition']} {row['contrast']}.")

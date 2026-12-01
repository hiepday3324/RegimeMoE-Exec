
"""Sealed source comparisons and an atomic independently validated Binary archive."""
from contextlib import contextmanager
import json
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from binary_io import BATCH, CELLS, NEW, ORACLES, OWNER, ORACLE_SHA, PROTOCOL, SCHEDULES, SEEDS, bind, read, require, sha
from binary_native import EVENT, FILL, ROUTE, original
from oracle_storage import baselines, file_data, array_hash
import reward10k_protocol as archived_spec
from audit_data import native_steps_check, ticks

ARRAYS=dict(episodes=original.EPISODE,decisions=original.STEP,observations=np.dtype("<f4"),
            events=EVENT,fills=FILL,reference_bid=np.dtype("<f8"),routing=ROUTE)
atomic=contextmanager(bind(archived_spec.atomic_file.__wrapped__,
                           dict(archived_spec.atomic_file.__wrapped__.__globals__,OWNER=OWNER)))
check_native=bind(native_steps_check,dict(native_steps_check.__globals__,POLICIES=NEW))


def oracle_sources():
    require(sha(ORACLES/"complete.json")==ORACLE_SHA,"Sealed Oracle receipt changed.")
    record=read(ORACLES/"complete.json")
    analysis=read(ORACLES/"manifests/oracle_analysis_complete.json")
    protocol=read(ORACLES/"oracle_protocol.json")
    prior_batch=protocol["protocol"]["archive_batch_seeds"]
    name=next(p for p in analysis["artifacts_sha256"] if p.endswith("/bootstrap_intervals.json"))
    paired=read(ORACLES/name)
    require(paired["family_size"]==30 and paired["replicates"]==20000,"Published Oracle family changed.")
    return record,protocol,prior_batch,paired


def oracle_read(lots,scenario,i,seeds,records,fields=("episodes",)):
    receipt,protocol,_,_=records
    name=f"decisions/{lots}_{scenario}_{i:05d}.npz"
    require(name in receipt["artifacts_sha256"],f"Unsealed historical Oracle shard: {name}")
    meta,arrays=file_data(ORACLES/name,fields)
    policies=protocol["protocol"]["new_policies"]
    require(meta==dict(lots=lots,scenario=scenario,index=i,seeds=seeds,protocol_sha256=ORACLE_PROTOCOL_SHA,policies=policies)
            and policies==["Oracle-Hysteresis","Oracle-Immediate"],"Oracle archive range or row order changed.")
    if "episodes" in arrays:
        e=arrays["episodes"]
        require(e.dtype==original.EPISODE and len(e)==2*len(seeds) and np.array_equal(e["seed"],np.repeat(seeds,2))
                and np.array_equal(e["policy"],np.tile((0,1),len(seeds))),"Unmatched Oracle episode records.")
    return arrays


ORACLE_PROTOCOL_SHA=sha(ORACLES/"oracle_protocol.json")


def source_population():
    reference,hybrid=baselines()
    records=oracle_sources()
    _,_,size,oracle=records
    roster=read(SEEDS)["evaluation"]
    priors={}
    verification={}
    for lots,scenario in CELLS:
        cell=f"{lots}/{scenario}"
        seeds=roster[cell]
        chunks=[oracle_read(lots,scenario,i,seeds[i:i+size],records)["episodes"].reshape(-1,2)
                for i in range(0,len(seeds),size)]
        e=np.concatenate(chunks,axis=0)
        control=reference[cell]
        for key in ("seed","initial_buy","reset_sha256","schedule_sha256"):
            require((e[key]==control[key][:,0,None]).all(),f"Existing control cohorts disagree in {cell}/{key}.")
        old_reward=np.concatenate((control["reward"],e["reward"]),axis=1)
        old_keys=("G","Hybrid-5s","Oracle-Hysteresis","Oracle-Immediate")
        for row in oracle["comparisons"]:
            if row["condition"]!=cell:
                continue
            a,b=(old_keys.index(row[k]) for k in ("candidate","comparator"))
            group=row["initial_regime"]
            truth=control["initial_buy"][:,0]
            mask=np.ones(len(truth),dtype=bool) if group=="ALL" else (truth if group=="BUY" else ~truth)
            require(row["matched_seeds"]==mask.sum()
                    and abs((old_reward[mask,a]-old_reward[mask,b]).mean()-row["mean_difference"])<2e-14,
                    f"Archived Oracle reward estimate differs: {cell}/{row['contrast']}/{group}.")
        verification[cell]=dict(hybrid_minus_g=float((old_reward[:,1]-old_reward[:,0]).mean()),
            oracle_hysteresis_minus_g=float((old_reward[:,2]-old_reward[:,0]).mean()),
            oracle_immediate_minus_g=float((old_reward[:,3]-old_reward[:,0]).mean()),
            exact_matched_initial_evidence=len(e))
        priors[cell]=e
    return reference,priors,hybrid,records,verification


def entries():
    roster=read(SEEDS)["evaluation"]
    digest=sha(PROTOCOL)
    for lot,scenario in CELLS:
        seeds=roster[f"{lot}/{scenario}"]
        for i in range(0,len(seeds),BATCH):
            header=dict(lots=lot,scenario=scenario,index=i,seeds=seeds[i:i+BATCH],
                        protocol_sha256=digest,policies=list(NEW))
            yield header,OWNER/"decisions"/f"binary_decision_records_{lot}_{scenario}_{i:05d}.npz"


def validate(header,data,source):
    lot,scenario,seeds=(header[k] for k in ("lots","scenario","seeds"))
    e,d,obs,r,f,reference,route=(data[k] for k in ARRAYS)
    require(all(data[k].dtype==dtype for k,dtype in ARRAYS.items())
            and e.shape==(len(seeds)*2,) and d.ndim==r.ndim==f.ndim==1 and route.shape==d.shape
            and reference.shape==e.shape and np.isfinite(reference).all()
            and obs.shape==(len(d),{20:67,60:147}[lot]) and np.isfinite(obs).all(),"Binary archive schema mismatch.")
    plan=np.asarray(SCHEDULES[scenario])
    index,start,length=check_native(e,d,obs,plan,seeds,lot)
    for key in ("seed","initial_buy","reset_sha256","schedule_sha256"):
        require((e[key].reshape(-1,2)==source[key][:,0,None]).all(),f"Native initialization mismatch: {key}")
    left,right=start[::2],start[1::2]
    require(d["action"][left].tobytes()==d["action"][right].tobytes()
            and d["probability_buy"][left].tobytes()==d["probability_buy"][right].tobytes(),
            "Matched Binary initial actions or probabilities differ.")
    count=e["executed_reversals"].astype(np.int64)
    event_ep=np.repeat(np.arange(len(e)),count)
    rank=np.arange(len(r))-np.repeat(np.cumsum(count)-count,count)
    require((count<=len(plan)).all() and np.array_equal(event_ep,r["episode"])
            and np.array_equal(r["seed"],e["seed"][event_ep]) and np.array_equal(r["policy"],e["policy"][event_ep])
            and np.array_equal(r["requested_seconds"],plan[rank]) and np.array_equal(r["effective_seconds"],plan[rank])
            and np.array_equal(r["before_buy"],e["initial_buy"][event_ep]^(rank%2==1))
            and (r["before_buy"]!=r["after_buy"]).all(),"Explicit executed Strategic event ledger mismatch.")
    episodes=np.repeat(np.arange(len(e)),length)
    actual=np.full((len(e),len(plan)),999,dtype=int)
    actual[r["episode"],rank]=r["effective_seconds"]
    seen=(actual[episodes]<d["time"][:,None]).sum(axis=1)
    require(np.array_equal(d["buy"],e["initial_buy"][episodes]^(seen%2==1))
            and np.array_equal(d["recent_reversal"],np.r_[-1,plan][seen]),"Pre-action truth disagrees with actual Strategic events.")
    prob=d["probability_buy"]
    buy=prob>=.5
    nominees=np.where(buy,1,2)
    previous=np.r_[0,d["expert"][:-1]]
    prior=np.r_[-1,d["pending"][:-1]]
    later=index!=0
    waits=(e["policy"][episodes]==0)&later&(previous!=nominees)&(prior!=nominees)
    require(np.isfinite(prob).all() and ((prob>=0)&(prob<=1)).all()
            and np.array_equal(d["nomination"],nominees) and np.array_equal(route["predicted_buy"],buy)
            and np.array_equal(d["expert"],np.where(waits,previous,nominees))
            and np.array_equal(d["pending"],np.where(waits,nominees,-1))
            and np.array_equal(d["pending_count"],waits)
            and np.array_equal(route["static_at_reset"],~later)
            and np.array_equal(route["confirmed_switch"],later&(previous!=d["expert"])),
            "Binary nomination, confirmed activation or counter differs from the registered rule.")
    validate_fills(lot,e,d,f,reference,start,length)


def validate_fills(lot,e,d,f,reference,start,length):
    ep=f["episode"]
    j=f["decision"]
    require((ep<len(e)).all() and (j<length[ep]).all() and (f["quantity"]>0).all()
            and np.isfinite(f["execution_price"]).all() and np.isfinite(f["native_event_seconds"]).all()
            and np.isin(f["mode"],(0,1)).all(),"Invalid price tape index or data.")
    which=start[ep]+j
    time=f["native_event_seconds"]
    q=f["quantity"]
    require((which[1:]>=which[:-1]).all() and (time>=d["time"][which]).all() and (time<=d["next_time"][which]).all()
            and np.array_equal(f["native_terminal_liquidation"],(time==150)&(f["mode"]==0)),
            "Fill events were out of their native interval or liquidation classification changed.")
    quantity=np.bincount(which,weights=q,minlength=len(d))
    pause=q*(f["mode"]==1)
    liquid=q*f["native_terminal_liquidation"]
    tick_values=np.bincount(which,weights=q*(f["execution_price"]-reference[ep]),minlength=len(d))
    require(np.array_equal(quantity,d["volume_before"]-d["volume_after"])
            and np.array_equal(tick_values,ticks(d["reward"],lot))
            and np.array_equal(np.bincount(ep,weights=liquid,minlength=len(e))>0,e["native_terminal_liquidation"])
            and np.allclose(np.bincount(ep,weights=pause,minlength=len(e))/lot,e["passive_fill_share"],atol=1e-15,rtol=0),
            "The exact native prices and fills did not reconcile to rewards and positions.")


def publish(path,header,data,source):
    validate(header,data,source)
    metadata=dict(header,array_sha256={name:array_hash(arr) for name,arr in data.items()})
    with atomic(path) as stream:
        with ZipFile(stream,"w",ZIP_DEFLATED,compresslevel=1) as archive:
            archive.writestr("identity.json",json.dumps(metadata,separators=(",",":"),allow_nan=False))
            for name in ARRAYS:
                with archive.open(name+".npy","w",force_zip64=True) as out:
                    np.lib.format.write_array(out,data[name],allow_pickle=False)


def load(path,header,source):
    meta,data=file_data(path,ARRAYS)
    require(meta==header,f"Unexpected cohort/protocol in existing partition: {path}")
    validate(header,data,source)
    return data

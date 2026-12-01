
"""Checksum-bound source readers, resume-safe matched shards, and native validation."""
from contextlib import contextmanager
import json
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from oracle_io import (BATCH, BENCHMARK, CELLS, CONTROLS, NEW, OWNER, PER_CELL, PROTOCOL, SCHEDULES, SEEDS,
                       SOURCE_PINS, bind, read, require, sha)
from oracle_native import EVENT, original
import reward10k_protocol as archived_spec
from reward10k_storage import array_hash

ARCHIVED = tuple(archived_spec.POLICIES.index(k) for k in CONTROLS)
ARRAYS = dict(episodes=original.EPISODE,decisions=original.STEP,observations=np.dtype("<f4"),events=EVENT)
atomic = contextmanager(bind(archived_spec.atomic_file.__wrapped__,
                             dict(archived_spec.atomic_file.__wrapped__.__globals__,OWNER=OWNER)))


def file_data(path,names):
    require(path.is_file() and not path.is_symlink(),f"Missing or nonordinary archive: {path}")
    with ZipFile(path) as f:
        meta=json.loads(f.read("identity.json"))
        digests=meta.pop("array_sha256")
        require(all(key in digests for key in names) and f.namelist().count("identity.json")==1,
                f"Unexpected archive schema: {path}")
        stored={}
        for key in names:
            require(f.namelist().count(key+".npy")==1,f"Ambiguous array: {path}/{key}")
            with f.open(key+".npy") as stream:
                value=np.lib.format.read_array(stream,allow_pickle=False)
            require(array_hash(value)==digests[key],f"Archive array checksum mismatch: {path}/{key}")
            stored[key]=value
    return meta,stored


def historical_read(lot,scenario,offset,seeds,fields=("episodes",)):
    path=BENCHMARK/"batches"/f"{lot}_{scenario}_{offset:05d}.npz"
    require(path.resolve().is_relative_to(BENCHMARK),f"Invalid archive location: {path}")
    meta,arrays=file_data(path,fields)
    require(meta==dict(lots=lot,scenario=scenario,index=offset,seeds=seeds,
                    configuration_sha256=HISTORICAL_CONFIG_SHA,episodes=len(seeds)*len(archived_spec.POLICIES)),
            f"Historical archive identity mismatch: {path}")
    if "episodes" in arrays:
        e=arrays["episodes"]
        m=len(archived_spec.POLICIES)
        require(e.dtype==original.EPISODE and np.array_equal(e["seed"],np.repeat(seeds,m))
                and np.array_equal(e["policy"],np.tile(np.arange(m),len(seeds))),f"Historical seed/policy mismatch: {path}")
    return arrays


HISTORICAL_CONFIG_SHA=sha(BENCHMARK/"protocol.json")


def baselines():
    require(sha(BENCHMARK/"complete.json")==SOURCE_PINS[BENCHMARK],"Original completion identity changed.")
    roster=read(SEEDS)
    source=read(BENCHMARK/"complete.json")
    pairs=read(BENCHMARK/source["analysis_directory"]/"paired_comparisons.json")["results"]
    result={}
    for lot,scenario in CELLS:
        cell=f"{lot}/{scenario}"
        seeds=roster["evaluation"][cell]
        require(len(seeds)==PER_CELL,f"Incomplete matched cell: {cell}")
        rows=[]
        for i in range(0,len(seeds),archived_spec.BATCH):
            picked=seeds[i:i+archived_spec.BATCH]
            path=f"batches/{lot}_{scenario}_{i:05d}.npz"
            require(path in source["native_shards_sha256"],f"Unsealed historical archive: {path}")
            raw=historical_read(lot,scenario,i,picked)["episodes"].reshape(-1,len(archived_spec.POLICIES))
            rows.append(raw[:,ARCHIVED])
        old=np.concatenate(rows,axis=0)
        for k in ("seed","initial_buy","reset_sha256","schedule_sha256"):
            require(np.array_equal(old[k][:,0],old[k][:,1]),f"Original paired inputs disagree: {cell}/{k}")
        a,b=old["reward"].T
        truth=old["initial_buy"][:,0]
        for p,mask in (("ALL",np.ones(len(old),dtype=bool)),("BUY",truth),("SELL",~truth)):
            match=pairs[cell][p]["Hybrid-5s minus G"]
            require(int(mask.sum())==match["N"] and abs(float((b[mask]-a[mask]).mean())-match["mean"])<2e-14,
                    f"Original sealed Hybrid−G mean or cohort differs: {cell}/{p}")
        result[cell]=old
    return result,pairs


def shard_entries():
    roster=read(SEEDS)["evaluation"]
    config=sha(PROTOCOL)
    yield from ((dict(lots=lot,scenario=scenario,index=index,seeds=seed_list[index:index+BATCH],
                      protocol_sha256=config,policies=list(NEW)),
                 OWNER/"decisions"/f"{lot}_{scenario}_{index:05d}.npz")
                for lot,scenario in CELLS
                for seed_list in [roster[f"{lot}/{scenario}"]]
                for index in range(0,len(seed_list),BATCH))


def validate(header,data,source):
    n_pol=len(NEW)
    e,d,obs,r=(data[key] for key in ARRAYS)
    lot,seeds,scenario=(header[key] for key in ("lots","seeds","scenario"))
    require(all(data[key].dtype==expected for key,expected in ARRAYS.items())
            and e.shape==(len(seeds)*n_pol,) and d.ndim==r.ndim==1
            and obs.shape==(len(d),{20:67,60:147}[lot]) and np.isfinite(obs).all(),
            "Invalid Oracle archive schema.")
    es=e.reshape(-1,n_pol)
    require(np.array_equal(es["seed"],np.broadcast_to(np.asarray(seeds)[:,None],es.shape))
            and np.array_equal(es["policy"],np.broadcast_to(np.arange(n_pol),es.shape)),
            "Oracle archive seed/policy pairing failed.")
    for key in ("seed","initial_buy","reset_sha256","schedule_sha256"):
        require((es[key]==source[key][:,0,None]).all(),f"Historical native initialization differs in {key}.")
    completion=e["completion_seconds"]
    length=e["decisions"].astype(int)
    count=e["executed_reversals"].astype(np.int64)
    require(np.isfinite(e["reward"]).all() and np.isfinite(completion).all()
            and ((0<=completion)&(completion<=150)).all() and np.all((1<=length)&(length<=30))
            and np.isfinite(e["passive_fill_share"]).all()
            and ((0<=e["passive_fill_share"])&(e["passive_fill_share"]<=1)).all()
            and (e["native_terminal_liquidation"]==(completion==150)).all() and not e["terminal_inventory"].any()
            and len(d)==length.sum() and np.array_equal(e["first_decision"],np.r_[0,np.cumsum(length)[:-1]])
            and (e["final_buy"]==(e["initial_buy"]^(count%2==1))).all(),
            "Incomplete, corrupted or inconsistent terminal outcomes.")
    start=e["first_decision"].astype(int)
    last=start+length-1
    event_ep=np.repeat(np.arange(len(e)),count)
    t=np.asarray(SCHEDULES[scenario],dtype=int)
    require((count<=len(t)).all() and np.array_equal(event_ep,r["episode"]),"Executed event records do not match episode counts.")
    ri=np.arange(len(r))-np.repeat(np.cumsum(count)-count,count)
    require(np.array_equal(r["seed"],e["seed"][event_ep]) and np.array_equal(r["policy"],e["policy"][event_ep])
            and np.array_equal(r["requested_seconds"],t[ri]) and np.array_equal(r["effective_seconds"],t[ri])
            and np.array_equal(r["before_buy"],e["initial_buy"][event_ep]^(ri%2==1)) and (r["after_buy"]!=r["before_buy"]).all()
            and np.all(count>=np.searchsorted(t,completion,side="left"))
            and np.all(count<=np.searchsorted(t,completion,side="right")),
            "Native executed reversal record is inconsistent with the committed schedule and time.")
    positions=np.arange(len(d))-np.repeat(start,length)
    times=5*positions
    ei=np.repeat(np.arange(len(e)),length)
    actual=np.full((len(e),len(t)),999,dtype=int)
    actual[r["episode"],ri]=r["effective_seconds"]
    past=(actual[ei]<times[:,None]).sum(axis=1)
    require(np.array_equal(d["time"],times) and np.array_equal(obs[:,0],(times/150).astype("f4"))
            and np.array_equal(d["recent_reversal"],np.r_[-1,t][past])
            and np.array_equal(d["buy"],e["initial_buy"][ei]^(past%2==1))
            and np.array_equal(obs[:,1],(d["volume_before"]/lot).astype("f4"))
            and (d["volume_before"][start]==lot).all() and (d["volume_after"]<=d["volume_before"]).all()
            and np.array_equal(d["volume_before"][positions>0],d["volume_after"][np.flatnonzero(positions>0)-1])
            and not d["volume_after"][last].any()
            and np.isfinite(d["next_time"]).all() and (d["next_time"]>=d["time"]).all()
            and (d["next_time"][last]==completion).all()
            and (d["next_time"][np.flatnonzero(positions>0)-1]==times[positions>0]).all(),
            "Native time, label or fill path mismatch.")
    require(np.isfinite(d["reward"]).all() and np.isfinite(d["cumulative_reward"]).all()
            and np.allclose(np.add.reduceat(d["reward"],start),e["reward"],atol=1e-8,rtol=0)
            and (d["cumulative_reward"][last]==e["reward"]).all()
            and np.isfinite(d["action"]).all() and (d["action"]>=0).all()
            and np.allclose(d["action"].sum(axis=1),1.,atol=1e-6,rtol=0),
            "Native reward or action accounting mismatch.")
    expert=d["expert"]
    nomination=np.where(d["buy"],1,2)
    delayed=e["policy"][ei]==0
    prev=np.r_[0,expert[:-1]]
    prior_pending=np.r_[-1,d["pending"][:-1]]
    needs=delayed&(positions>0)&(prev!=nomination)
    pending=needs&(prior_pending!=nomination)
    require(np.array_equal(d["nomination"],nomination) and np.isnan(d["probability_buy"]).all()
            and np.array_equal(expert,np.where(pending,prev,nomination))
            and np.array_equal(d["pending"],np.where(pending,nomination,-1))
            and np.array_equal(d["pending_count"],pending)
            and (expert[~delayed]==nomination[~delayed]).all(),
            "Oracle routing, temporality or two-confirmation invariant failed.")


def publish(path,header,data,source):
    validate(header,data,source)
    meta=dict(header,array_sha256={key:array_hash(value) for key,value in data.items()})
    with atomic(path) as stream:
        with ZipFile(stream,"w",ZIP_DEFLATED,compresslevel=1) as archive:
            archive.writestr("identity.json",json.dumps(meta,separators=(",",":"),allow_nan=False))
            for key in ARRAYS:
                with archive.open(key+".npy","w",force_zip64=True) as out:
                    np.lib.format.write_array(out,data[key],allow_pickle=False)


def load(path,header,source):
    meta,data=file_data(path,ARRAYS)
    require(meta==header,f"Completed shard belongs to a different protocol or cohort: {path}")
    validate(header,data,source)
    return data

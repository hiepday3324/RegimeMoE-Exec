
"""Atomic fixed-reset archives, verified source blocks, and native semantics checks."""
from contextlib import contextmanager
import json
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from fixed_io import (BATCH, BENCHMARK, BINARY, CELLS, CONTROLS, NEW, ORACLES, OWNER, PROTOCOL, SCHEDULES,
                      SEEDS, bind, read, require, sha)
from fixed_native import original
from audit60_archives import check_events
from audit_data import native_steps_check, ticks
from binary_storage import ARRAYS as BINARY_ARRAYS, oracle_sources, oracle_read, validate_fills
from oracle_storage import array_hash, file_data, historical_read
import reward10k_protocol as archived

ARRAYS=dict(BINARY_ARRAYS,reset_features=np.dtype("<f4"))
check_native=bind(native_steps_check,dict(native_steps_check.__globals__,POLICIES=NEW))
atomic=contextmanager(bind(archived.atomic_file.__wrapped__,dict(archived.atomic_file.__wrapped__.__globals__,OWNER=OWNER)))
BINARY_PROTOCOL_SHA=sha(BINARY/"protocol.json")
BINARY_RECEIPT=read(BINARY/"complete.json")
ORACLE=oracle_sources()


def entries():
    roster=read(SEEDS)["evaluation"]
    code=sha(PROTOCOL)
    for lots,scenario in CELLS:
        seeds=roster[f"{lots}/{scenario}"]
        for offset in range(0,len(seeds),BATCH):
            h=dict(lots=lots,scenario=scenario,index=offset,seeds=seeds[offset:offset+BATCH],
                   protocol_sha256=code,policies=list(NEW))
            yield h,OWNER/"decisions"/f"fixed_reset15_{lots}_{scenario}_{offset:05d}.npz"


def binary_read(lot,sc,offset,seeds,fields):
    name=f"decisions/binary_decision_records_{lot}_{sc}_{offset:05d}.npz"
    require(name in BINARY_RECEIPT["artifacts_sha256"],f"Unexpected Binary control partition {name}.")
    meta,data=file_data(BINARY/name,fields)
    require(meta==dict(lots=lot,scenario=sc,index=offset,seeds=seeds,
                      protocol_sha256=BINARY_PROTOCOL_SHA,policies=["Binary-Hysteresis","Binary-Immediate"]),
            "Binary control has wrong matched cohort.")
    e=data["episodes"]
    require(e.dtype==original.EPISODE and np.array_equal(e["seed"],np.repeat(seeds,2))
            and np.array_equal(e["policy"],np.tile((0,1),len(seeds))),"Binary policy or seed labels changed.")
    return data


def archive_blocks(lot,sc,offset,seeds,fields=("episodes","decisions")):
    """Return original two clock-5 benchmark shards, the Binary shard, and the Oracle shard."""
    require(BATCH==2*archived.BATCH==ORACLE[2] and offset%BATCH==0,"Archive grids differ unexpectedly.")
    fields=tuple(fields)
    base=[historical_read(lot,sc,offset+i,seeds[i:i+archived.BATCH],fields)
          for i in range(0,len(seeds),archived.BATCH)]
    o=oracle_read(lot,sc,offset,seeds,ORACLE,fields)
    b=binary_read(lot,sc,offset,seeds,fields)
    return base,b,o


def controls(lot,sc,offset,seeds):
    base,b,o=archive_blocks(lot,sc,offset,seeds)
    e,d=[],[]
    for xs in base:
        q=xs["episodes"].reshape(-1,7)[:,(0,6)]
        e.append(q)
        d.append(xs["decisions"][q["first_decision"]])
    all_e=np.concatenate((np.concatenate(e),b["episodes"][1::2,None],o["episodes"].reshape(-1,2)),axis=1)
    all_d=np.concatenate((np.concatenate(d),b["decisions"][b["episodes"]["first_decision"][1::2],None],
                         o["decisions"][o["episodes"]["first_decision"].reshape(-1,2)]),axis=1)
    for k in ("seed","initial_buy","reset_sha256","schedule_sha256"):
        require((all_e[k]==all_e[k][:,0,None]).all(),f"Historical control comparison differs in {lot}/{sc}/{k}.")
    require(all_e.shape==all_d.shape==(len(seeds),len(CONTROLS)) and np.array_equal(all_e["seed"][:,0],seeds)
            and (all_d["time"]==0).all()
            and np.array_equal(all_d["buy"],all_e["initial_buy"])
            and np.array_equal(all_d["expert"][:,4],np.where(all_e["initial_buy"][:,4],1,2)),
            "Sealed controls do not share same initial identities or Oracle mapping.")
    return all_e,all_d


def validate(h,data,inputs=None,statics=None):
    lot,sc,seeds=(h[k] for k in ("lots","scenario","seeds"))
    e,d,obs,r,f,bid,route,restored=(data[k] for k in ARRAYS)
    require(set(data)==set(ARRAYS) and all(data[k].dtype==t for k,t in ARRAYS.items())
            and len(e)==2*len(seeds) and obs.shape==(len(d),{20:67,60:147}[lot])
            and bid.shape==(len(e),) and restored.shape==(len(e),3) and np.isfinite(obs).all() and np.isfinite(bid).all(),
            "FixedReset partition schema or range changed.")
    times=np.asarray(SCHEDULES[sc])
    index,start,length=check_native(e,d,obs,times,seeds,lot)
    check_events(e,d,r,length,times)
    validate_fills(lot,e,d,f,bid,start,length)
    require(np.array_equal(restored[::2],restored[1::2])
            and (restored[:,2]==0).all() and np.isfinite(restored).all() and np.all(np.abs(restored[:,0])<=1.)
            and np.array_equal(d["probability_buy"][start[::2]],d["probability_buy"][start[1::2]]),
            "Paired policies were not scored on identical restored features.")
    if statics:
        prob=statics[lot,"Static-Old"].predict(restored)[2]
        require(np.max(np.abs(prob-d["probability_buy"][start]))<2e-15,"Archived reset probability differs from verified scorer.")
    if inputs is not None:
        old,old_steps=inputs
        for k in ("seed","initial_buy","reset_sha256","schedule_sha256"):
            require((e[k].reshape(-1,2)==old[k][:,0,None]).all(),f"Restored 5s native initialization changed: {lot}/{sc}/{k}")
        # If the selected expert at reset is shared, its action and realized first interval must also match.
        fixed=d[start].reshape(-1,2)
        for newcol,prevcol in ((0,1),(1,2),(1,4)):
            v,p=fixed[:,newcol],old_steps[:,prevcol]
            same=v["expert"]==p["expert"]
            for k in ("action","volume_before","volume_after","reward","cumulative_reward","next_time"):
                if not np.array_equal(v[k][same],p[k][same]):
                    changed=np.flatnonzero(same & np.any(v[k]!=p[k],axis=1)) if k=="action" else np.flatnonzero(same & (v[k]!=p[k]))
                    where=int(changed[0])
                    raise RuntimeError(f"{lot}/{sc}/{seeds[where]} first matched expert has unequal {k}, policies {newcol}/{prevcol}.")
    probability=d["probability_buy"]
    policy=np.repeat(e["policy"],length)
    binary=policy==1
    binary_nom=np.where(probability>=.5,1,2)
    hybrid_nom=np.where(probability<=.20,2,np.where(probability>=.60,1,0))
    nom=np.where(binary,binary_nom,hybrid_nom)
    previous=np.r_[0,d["expert"][:-1]]
    prior=np.r_[-1,d["pending"][:-1]]
    later=index!=0
    wait=~binary & later & (previous!=nom) & (prior!=nom)
    require(np.isfinite(probability).all() and ((probability>=0)&(probability<=1)).all()
            and np.array_equal(d["nomination"],nom) and np.array_equal(d["expert"],np.where(wait,previous,nom))
            and np.array_equal(d["pending_count"],wait) and np.array_equal(d["pending"],np.where(wait,nom,-1))
            and np.array_equal(route["predicted_buy"],probability>=.5)
            and np.array_equal(route["confirmed_switch"],later&(previous!=d["expert"]))
            and np.array_equal(route["static_at_reset"],~later),
            "Frozen activation, prediction, pending count or abstention contract changed.")
    return start,length


def load(path,h,inputs=None,statics=None):
    meta,data=file_data(path,ARRAYS)
    require(meta==h,f"Resume archive belongs to another protocol: {path}.")
    validate(h,data,inputs,statics)
    return data


def publish(path,h,data,inputs,statics):
    validate(h,data,inputs,statics)
    description=dict(h,array_sha256={name:array_hash(arr) for name,arr in data.items()})
    with atomic(path) as stream:
        with ZipFile(stream,"w",ZIP_DEFLATED,compresslevel=1) as archive:
            archive.writestr("identity.json",json.dumps(description,separators=(",",":"),allow_nan=False))
            for name in ARRAYS:
                with archive.open(name+".npy","w",force_zip64=True) as out:
                    np.lib.format.write_array(out,data[name],allow_pickle=False)

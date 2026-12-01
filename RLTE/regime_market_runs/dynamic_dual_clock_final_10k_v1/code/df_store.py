"""Pack the pilot tape schema and independently verify all five-policy partitions."""
from contextlib import contextmanager
from functools import lru_cache
import csv
import json
from zipfile import ZIP_DEFLATED,ZipFile

import numpy as np

from df_io import A, BATCH, CELLS, CLOCK, DUAL, F, G, HORIZON, O, OWNER, P, PROTOCOL, SCENARIOS, SEEDS, bind, read, require, sha
import dc_store as pilot
from dc_native import schedule
from reset_static_models import features as static_features
from oracle_storage import array_hash,file_data
from audit_data import ticks
import reward10k_protocol as source

ARRAYS=pilot.ARRAYS
pack=bind(pilot.pack,dict(pilot.pack.__globals__,POLICIES=P))
atomic=contextmanager(bind(source.atomic_file.__wrapped__,dict(source.atomic_file.__wrapped__.__globals__,OWNER=OWNER)))
li=P.index(DUAL)
oi=P.index(O)
N=len(P)


class MatchedReset(pilot.MatchedReset):
    update=bind(pilot.MatchedReset.update,dict(pilot.MatchedReset.update.__globals__,POLICIES=P))


def entries():
    seeds=read(SEEDS)["seed_blocks"]["evaluation"]["seeds"]
    run=sha(PROTOCOL)
    for lot,sc in CELLS:
        for start in range(0,len(seeds),BATCH):
            h=dict(inventory=lot,scenario=sc,offset=start,seeds=seeds[start:start+BATCH],protocol_sha256=run,policies=list(P))
            yield h,OWNER/"decisions"/f"{lot}_{sc}_{start:05d}.npz"


def writer(f,fields):
    w=csv.DictWriter(f,fieldnames=list(fields),lineterminator="\n")
    w.writeheader()
    return w


def table(path,rows):
    require(rows and all(set(x)==set(rows[0]) for x in rows),f"Incomplete or inconsistent table {path.name}.")
    with atomic(path,text=True) as f:
        writer(f,rows[0]).writerows(rows)


def offsets(ep,n):
    return np.r_[0,np.cumsum(np.bincount(ep,minlength=n))]


@lru_cache(maxsize=16000)
def schedule_hash(seed,sc):
    return schedule(seed,sc).record()["sha256"].encode()


def labels(real,ep,time,initial):
    before=real[ep]
    visible=(before>=0)&(before<time[:,None])
    return initial[ep]^(visible.sum(axis=1)%2!=0),np.max(np.where(visible,before,-1),axis=1)


def validate(meta,data):
    require(set(data)==set(ARRAYS) and all(data[k].dtype==dt for k,dt in ARRAYS.items()),"Unexpected native archive schema.")
    lot,sc,seeds=(meta[k] for k in ("inventory","scenario","seeds"))
    e,d,x,r,k,f,o,c,b,h,s=(data[key] for key in ARRAYS)
    n=len(e)
    begin,size,ep,tick=pilot.episode_arrays(e)
    last=begin+size-1
    require(n==len(seeds)*N and np.array_equal(e["seed"],np.repeat(seeds,N))
            and np.array_equal(e["policy"],np.tile(np.arange(N),len(seeds)))
            and (size>0).all() and (size<=HORIZON//CLOCK).all() and len(d)==len(ep)
            and np.array_equal(begin,np.r_[0,np.cumsum(size[:-1])])
            and x.shape==(len(d),27+2*lot) and np.isfinite(x).all()
            and s.shape==(n,3) and h.shape==(n,5) and len(b)==n and np.isfinite(b).all(),
            "Native episode coverage, observations or execution width changed.")
    resets=x[begin].reshape(-1,N,x.shape[1])
    ids=e.reshape(-1,N)
    require((resets==resets[:,:1]).all() and (h.reshape(-1,N,5)==h[::N,None,:]).all()
           and all((ids[q]==ids[q][:,:1]).all() for q in ("initial_buy","reset_sha256","schedule_sha256"))
           and (b.reshape(-1,N)==b[::N,None]).all()
           and np.array_equal(ids["schedule_sha256"][:,0],np.array([schedule_hash(int(seed),sc) for seed in seeds],dtype="S64")),
           "Matched physical reset, native expert observation, RNG provenance or scenario differs.")
    terminal=e["native_terminal_liquidation"]
    end=e["completion_seconds"]
    body=tick>0
    require(np.array_equal(d["time"],CLOCK*tick) and np.array_equal(x[:,0],(d["time"]/HORIZON).astype("<f4"))
        and np.array_equal(x[:,1],(d["volume_before"]/lot).astype("<f4"))
        and (d["volume_before"]>0).all() and (d["volume_after"]<=d["volume_before"]).all()
        and np.array_equal(d["volume_before"][body],d["volume_after"][np.flatnonzero(body)-1])
        and np.array_equal(d["time"][body],d["next_time"][np.flatnonzero(body)-1])
        and ((d["time"]<=d["next_time"])&(d["next_time"]<=d["time"]+CLOCK)).all()
        and np.array_equal(d["next_time"][last],end) and np.array_equal(terminal,end==HORIZON)
        and (d["volume_after"][last]==0).all() and (e["terminal_inventory"]==0).all()
        and np.array_equal(ticks(d["cumulative_reward"][last],lot),ticks(e["reward"],lot))
        and np.array_equal(ticks(np.add.reduceat(d["reward"],begin),lot),ticks(e["reward"],lot))
        and np.isfinite(d["action"]).all() and (d["action"]>=0).all()
        and np.allclose(d["action"].sum(axis=1),1.,rtol=0,atol=1e-6),
        "Native action clock, source actor constraints, inventory or reward differs.")
    nturn=e["executed_reversals"].astype(int)
    turn_slots=offsets(k["episode"],n)
    turn_index=np.arange(len(k))-turn_slots[k["episode"]]
    defined=np.asarray(SCENARIOS[sc])
    directions=e["initial_buy"]
    require((nturn<=len(defined)).all() and np.array_equal(np.diff(turn_slots),nturn)
         and np.array_equal(k["episode"],np.repeat(np.arange(n),nturn))
         and np.array_equal(k["seed"],e["seed"][k["episode"]]) and np.array_equal(k["policy"],e["policy"][k["episode"]])
         and np.array_equal(k["requested_seconds"],k["effective_seconds"])
         and np.array_equal(k["effective_seconds"],defined[turn_index])
         and np.array_equal(k["before_buy"],directions[k["episode"]]^(turn_index%2!=0))
         and np.array_equal(k["after_buy"],~k["before_buy"])
         and (k["effective_seconds"]<=end[k["episode"]]).all()
         and (nturn>=np.sum(defined[None,:]<end[:,None],axis=1)).all()
         and np.array_equal(e["final_buy"],directions^(nturn%2!=0)),
         "The real StrategicAgent event tape disagrees with causal time, allowed censoring or the schedule.")
    actual=np.full((n,len(defined)),-1,dtype=np.int16)
    actual[k["episode"],turn_index]=k["effective_seconds"]
    y,turn=labels(actual,ep,d["time"],directions)
    require(np.array_equal(y,d["buy"]) and np.array_equal(turn,d["recent_reversal"]),
            "An execution decision consumed a future StrategicAgent reversal.")
    pol=e["policy"]
    dual=pol==li
    d_policy=pol[ep]
    dt=dual[ep]
    correct=np.where(y,1,2)
    require(np.array_equal(d["expert"][d_policy<3],d_policy[d_policy<3])
            and np.array_equal(d["expert"][d_policy==oi],correct[d_policy==oi])
            and np.isfinite(d["probability_buy"][dt]).all() and np.isnan(d["probability_buy"][~dt]).all()
            and (d["nomination"][~dt]==-1).all() and (d["pending"]==-1).all() and (d["pending_count"]==0).all(),
            "Fixed specialist, frozen Generalist, Oracle or binary routing semantics changed.")
    possible=np.arange(0,HORIZON,5)
    want=(possible[None,:]<=end[:,None]).sum(axis=1)*dual
    require(np.array_equal(r["episode"],np.repeat(np.arange(n),want))
            and np.array_equal(r["time"],5*(np.arange(len(r))-offsets(r["episode"],n)[r["episode"]]))
            and np.array_equal(r["boundary"],r["time"]%CLOCK==0)
            and (r["latest_native_log_time"]<=r["time"]).all() and (r["remaining"]>0).all()
            and (r["remaining"]<=lot).all() and np.isfinite(r["compact_obs"]).all()
            and np.isfinite(r["temporal_features"]).all() and np.array_equal(r["compact_obs"][:,0],(r["time"]/HORIZON).astype("<f4"))
            and np.array_equal(r["compact_obs"][:,1],(r["remaining"]/lot).astype("<f4")),
            "Causal router snapshots are missing, duplicate or outside active observations.")
    rt=r["boundary"]
    ir=begin[r["episode"]]+r["time"]//CLOCK
    rt_y,rt_turn=labels(actual,r["episode"],r["time"],directions)
    p=r["p_buy"][rt]
    require(np.array_equal(rt_y,r["buy"]) and np.array_equal(rt_turn,r["last_reversal"])
            and np.array_equal(ir[rt],np.flatnonzero(dt)) and np.array_equal(r["remaining"][rt],d["volume_before"][dt])
            and np.array_equal(r["activation_time"],d["time"][ir]) and np.array_equal(r["active_expert"],d["expert"][ir])
            and np.isnan(r["p_buy"][~rt]).all() and (r["nomination"][~rt]==-1).all()
            and np.isfinite(p).all() and (p>=0).all() and (p<=1).all()
            and np.array_equal(p,d["probability_buy"][dt]) and np.array_equal(r["nomination"][rt],np.where(p>=.5,1,2))
            and np.array_equal(r["nomination"][rt],d["nomination"][dt]) and np.array_equal(r["nomination"][rt],d["expert"][dt])
            and pilot.samebytes(r["compact_obs"][rt][:,[0,1,4,5]],x[dt][:,[0,1,5,3]])
            and np.isnan(s[~dual]).all() and pilot.samebytes(s[dual],static_features(x[begin[dual]])),
            "Boundary-only inference, absence of intermediate nominations, or frozen input semantics changed.")
    # On precisely the same native input and the same expert, the reset action is identical.
    own=d["expert"][begin[dual]].astype(int)
    corresponding=begin[np.flatnonzero(dual)-li+own]
    require(pilot.samebytes(d["action"][begin[dual]],d["action"][corresponding]),"DualClock reset action differs from its matched frozen specialist.")
    times=c["time"]
    require(np.array_equal(c["episode"],np.repeat(np.arange(n),size+terminal))
            and np.array_equal(times,CLOCK*(np.arange(len(c))-offsets(c["episode"],n)[c["episode"]]))
            and np.array_equal(c["liquidation"],times==HORIZON)
            and (o["time"]%CLOCK==0).all() and (o["time"]<=end[o["episode"]]).all(),
            "An additional native execution call, submission or cancellation appears on the router clock.")
    sl=begin[f["episode"]]+f["decision"]
    q=f["lots"]
    require((f["decision"]<size[f["episode"]]).all() and (q>0).all() and np.isfinite(f["price"]).all()
          and np.isin(f["mode"],(0,1)).all() and (f["time"]>=d["time"][sl]).all() and (f["time"]<=d["next_time"][sl]).all()
          and np.array_equal(np.bincount(sl,weights=q,minlength=len(d)),d["volume_before"]-d["volume_after"])
          and np.array_equal(np.bincount(sl,weights=q*(f["price"]-b[f["episode"]]),minlength=len(d)),ticks(d["reward"],lot))
          and np.array_equal(f["liquidation"],(f["time"]==HORIZON)&(f["mode"]==0))
          and np.array_equal(np.bincount(f["episode"],weights=q*f["liquidation"],minlength=n)>0,terminal)
          and np.allclose(np.bincount(f["episode"],weights=q*(f["mode"]==1),minlength=n)/lot,e["passive_fill_share"],rtol=0,atol=1e-15),
          "Archived priced fills or terminal liquidity do not reconcile to native reward.")
    return n


def write(path,meta,data):
    validate(meta,data)
    h=dict(meta,array_sha256={k:array_hash(v) for k,v in data.items()})
    with atomic(path) as stream:
        with ZipFile(stream,"w",ZIP_DEFLATED,compresslevel=1) as z:
            z.writestr("identity.json",json.dumps(h,separators=(",",":"),allow_nan=False))
            for key,value in data.items():
                with z.open(key+".npy","w",force_zip64=True) as f:
                    np.lib.format.write_array(f,value,allow_pickle=False)


def load(path,head):
    h,d=file_data(path,ARRAYS)
    require(h==head,"Wrong phase or seed identity for the native partition.")
    validate(head,d)
    return d


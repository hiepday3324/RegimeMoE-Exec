"""Checksum-bound native audit partitions and independent invariants."""
from contextlib import contextmanager
import json
from zipfile import ZIP_DEFLATED,ZipFile

import numpy as np

from audit_io import BATCH, CONDITIONS, HORIZON, LOTS, OWNER, POLICIES, PROTOCOL, REVERSAL, SEEDS, bind, read, require, sha
from audit_native import ALL,FILL_DTYPE,ORDER_DTYPE,QUOTE_DTYPE,TURN_DTYPE,STATE_FIELDS,original
from oracle_native import EVENT
from oracle_storage import array_hash,file_data
from audit_data import ticks
import reward10k_protocol as archived

ARRAYS=dict(episodes=original.EPISODE,decisions=original.STEP,observations=np.dtype("<f4"),
            native_observations=np.dtype("<f4"),lookbacks=np.dtype("<f4"),quotes=QUOTE_DTYPE,
            final_quote=np.dtype("<f8"),reference_bid=np.dtype("<f8"),reset_state=np.dtype("S64"),
            fills=FILL_DTYPE,orders=ORDER_DTYPE,cut=TURN_DTYPE,events=EVENT)
atomic=contextmanager(bind(archived.atomic_file.__wrapped__,
                           dict(archived.atomic_file.__wrapped__.__globals__,OWNER=OWNER)))


def entries():
    seeds=read(SEEDS)["seed_blocks"]["evaluation"]["seeds"]
    for lot in LOTS:
        for sc in CONDITIONS:
            for offset in range(0,len(seeds),BATCH):
                h=dict(lots=lot,condition=sc,offset=offset,seeds=seeds[offset:offset+BATCH],
                       policies=list(POLICIES),protocol_sha256=sha(PROTOCOL))
                yield h,OWNER/"decisions"/f"audit_{lot}_{sc}_{offset:03d}.npz"


def offsets(e):
    length=e["decisions"].astype(int)
    start=e["first_decision"].astype(int)
    ep=np.repeat(np.arange(len(e)),length)
    return start,length,ep,np.arange(len(ep))-start[ep]


def validate(meta,data):
    lot,sc,seeds=(meta[k] for k in ("lots","condition","seeds"))
    clock,is_dynamic,width=ALL[sc]
    require(set(data)==set(ARRAYS) and all(data[k].dtype==v for k,v in ARRAYS.items()),"Invalid native audit schema.")
    e,d,obs,raw,w,q,final,bid,reset,f,o,cut,events=(data[k] for k in ARRAYS)
    nf=len(POLICIES)
    start,length,ep,index=offsets(e)
    require(len(e)==len(seeds)*nf and np.array_equal(e["seed"],np.repeat(seeds,nf))
            and np.array_equal(e["policy"],np.tile(np.arange(nf),len(seeds)))
            and np.array_equal(start,np.r_[0,np.cumsum(length[:-1])])
            and (0<length).all() and (length<=HORIZON//clock).all() and len(d)==length.sum(),
            "Seed/policy order or native interval count differs.")
    require(obs.shape==raw.shape==(len(d),27+2*lot) and w.shape==(len(d),2,4)
            and len(q)==len(d) and final.shape==(len(e),4) and len(bid)==len(e)
            and reset.shape==(len(e),len(STATE_FIELDS))
            and np.isfinite(obs).all() and np.isfinite(raw).all() and np.isfinite(bid).all(),
            "Missing or malformed clock/observation/market evidence.")
    require(raw[:,-4:].tobytes()==w[:,int(clock==15)].tobytes()
            and obs[:,-4:].tobytes()==w[:,int(width==15)].tobytes() and obs[:,:-4].tobytes()==raw[:,:-4].tobytes(),
            "Clock adapter modified an unapproved actor input or used the wrong window.")
    require(np.array_equal(d["time"],index*clock) and np.array_equal(raw[:,0],(d["time"]/HORIZON).astype("f4"))
            and np.array_equal(raw[:,1],(d["volume_before"]/lot).astype("f4"))
            and np.array_equal(e["native_terminal_liquidation"], e["completion_seconds"]==HORIZON),
            "Incorrect action clock, time fraction or execution inventory.")
    group=e.reshape(-1,nf)
    require(all((group[k]==group[k][:,:1]).all() for k in ("initial_buy","reset_sha256","schedule_sha256"))
            and (reset.reshape(-1,nf,reset.shape[1])==reset[::nf,None]).all()
            and (raw[start].reshape(-1,nf,raw.shape[1])==raw[start[::nf],None]).all()
            and np.array_equal(bid,q["bid"][start]),"Matched policies did not start at the same physical book or reward reference.")
    continuation=np.flatnonzero(index>0)
    last=start+length-1
    require((d["volume_before"]>=d["volume_after"]).all() and (d["volume_before"]>0).all()
            and (e["terminal_inventory"]==0).all() and (d["volume_after"][last]==0).all()
            and np.array_equal(d["volume_before"][continuation],d["volume_after"][continuation-1])
            and np.array_equal(d["next_time"][last],e["completion_seconds"])
            and np.array_equal(d["next_time"][continuation-1],d["time"][continuation])
            and ((d["next_time"]>=d["time"]) & (d["next_time"]<=d["time"]+clock)).all()
            and np.array_equal(ticks(d["cumulative_reward"][last],lot),ticks(e["reward"],lot))
            and np.array_equal(ticks(np.add.reduceat(d["reward"],start),lot),ticks(e["reward"],lot))
            and (d["action"]>=0).all() and np.allclose(d["action"].sum(axis=1),1.,rtol=0,atol=1e-6),
            "Native action, completion, inventory or reward failed.")
    p=e["policy"][ep]
    real=e["executed_reversals"]>0
    changed=real[ep]&(d["time"]>REVERSAL)
    require(np.array_equal(d["buy"],e["initial_buy"][ep]^changed)
            and np.array_equal(d["recent_reversal"],np.where(changed,REVERSAL,-1))
            and np.array_equal(d["expert"],np.where(p<3,p,np.where(d["buy"],1,2)))
            and np.array_equal(d["nomination"],np.where(p<3,-1,d["expert"]))
            and np.isnan(d["probability_buy"]).all() and (d["pending"]==-1).all() and (d["pending_count"]==0).all(),
            "Policy label, true pre-action regime, or classifier-free Oracle behavior changed.")
    require(not real.any() if not is_dynamic else np.all(e["executed_reversals"]<=1),"Unexpected actual reversals.")
    c=np.zeros(len(e),dtype=bool)
    ci=cut["episode"]
    require(np.all(np.diff(ci.astype(int))>0) and (ci<len(e)).all(),"Duplicated or invalid 75s markers.")
    c[ci]=True
    require((c|(e["completion_seconds"]<=REVERSAL)).all() and ((~c)|(e["completion_seconds"]>=REVERSAL)).all()
            and np.array_equal(cut["real_reversal"],real[ci])
            and np.array_equal(real,c&is_dynamic)
            and np.array_equal(events["episode"],np.flatnonzero(real))
            and (events["requested_seconds"]==REVERSAL).all() and (events["effective_seconds"]==REVERSAL).all()
            and np.array_equal(events["before_buy"],e["initial_buy"][real])
            and np.array_equal(events["after_buy"],~e["initial_buy"][real])
            and np.array_equal(e["final_buy"],e["initial_buy"]^real),"75s native cut/reversal placement differs.")
    epf=f["episode"]
    sd=start[epf]+f["decision"]
    t,qty=f["time"],f["qty"]
    require((epf<len(e)).all() and (f["decision"]<length[epf]).all() and (qty>0).all()
            and np.isfinite(f["price"]).all() and np.isin(f["mode"],(0,1)).all()
            and (t>=d["time"][sd]).all() and (t<=d["next_time"][sd]).all()
            and np.all(np.diff(sd.astype(int))>=0)
            and np.array_equal(f["liquidation"],(t==HORIZON)&(f["mode"]==0))
            and ((f["after_cut"] | (t<=REVERSAL)) & ((~f["after_cut"]) | (t>=REVERSAL))).all()
            and np.array_equal(f["after_actual_turn"],f["after_cut"]&is_dynamic),
            "Priced fill left native time/phase bounds.")
    by=lambda weights:np.bincount(epf,weights=weights,minlength=len(e))
    require(np.array_equal(np.bincount(sd,weights=qty,minlength=len(d)),d["volume_before"]-d["volume_after"])
            and np.array_equal(np.bincount(sd,weights=qty*(f["price"]-bid[epf]),minlength=len(d)),ticks(d["reward"],lot))
            and np.array_equal(by(qty*f["after_cut"])[ci],cut["remaining_before"])
            and (by(qty*f["after_cut"])[~c]==0).all()
            and np.array_equal(by(qty*f["liquidation"])>0,e["native_terminal_liquidation"])
            and np.allclose(by(qty*(f["mode"]==1))/lot,e["passive_fill_share"],rtol=0,atol=1e-15)
            and np.isin(o["kind"],(0,1,2)).all(),"Native priced fill economics or pre-turn inventory do not reconcile.")
    return len(e)


def publish(path,meta,data):
    validate(meta,data)
    h=dict(meta,array_sha256={k:array_hash(v) for k,v in data.items()})
    with atomic(path) as st:
        with ZipFile(st,"w",ZIP_DEFLATED,compresslevel=1) as f:
            f.writestr("identity.json",json.dumps(h,separators=(",",":"),allow_nan=False))
            for k,v in data.items():
                with f.open(k+".npy","w",force_zip64=True) as part:
                    np.lib.format.write_array(part,v,allow_pickle=False)


def load(path,meta):
    h,data=file_data(path,ARRAYS)
    require(meta==h,f"Native partition metadata differs in {path.name}.")
    validate(meta,data)
    return data


def episode_parts(data,index):
    row=data["episodes"][index]
    a=int(row["first_decision"])
    b=a+int(row["decisions"])
    part={k:data[k][a:b] for k in ("decisions","observations","native_observations","lookbacks","quotes")}
    for key in ("orders","fills"):
        z=data[key]
        a,b=np.searchsorted(z["episode"],(index,index+1))
        part[key]=z[a:b]
    part.update(episode=row,bid=data["reference_bid"][index],state=data["reset_state"][index],
                final_quote=data["final_quote"][index])
    c=data["cut"]
    i=int(np.searchsorted(c["episode"],index))
    part["cut"]=c[i] if i<len(c) and c[i]["episode"]==index else None
    return part


PHASED_DECISION=("time","buy","volume_before","expert","action")
SETTLED=("reward","cumulative_reward","next_time","volume_after")
NATIVE_TAPE_FIELDS={"orders":("decision","time","kind","lots","after_cut"),
                    "fills":("decision","time","mode","qty","price","bid","ask","after_cut","liquidation")}


def same_path(a,b,*,prefix):
    """Require exact causal prefix through the t=75 action or entirely stationary specialist parity."""
    d,e=a["decisions"],b["decisions"]
    select=lambda x:(x["time"]<=REVERSAL) if prefix else np.ones(len(x),dtype=bool)
    l,r=select(d),select(e)
    def same(x,y):
        return x.shape==y.shape and x.tobytes()==y.tobytes()
    require(same(a["state"],b["state"]) and a["bid"]==b["bid"],"Unmatched physical reset or reward reference.")
    for k in PHASED_DECISION:
        require(same(d[k][l],e[k][r]),f"Native matched decision differs for {k}.")
    for k in ("observations","native_observations","lookbacks","quotes"):
        require(same(a[k][l],b[k][r]),f"Matched native feature/quote prefix differs for {k}.")
    before=lambda z:(z["next_time"]<=REVERSAL)&(z["time"]<REVERSAL) if prefix else np.ones(len(z),dtype=bool)
    for k in SETTLED:
        require(same(d[k][before(d)],e[k][before(e)]),f"Matched settled prefix differs for {k}.")
    for key,fields in NATIVE_TAPE_FIELDS.items():
        z,h=a[key],b[key]
        if prefix:
            z,h=z[~z["after_cut"]],h[~h["after_cut"]]
        require(all(same(z[k],h[k]) for k in fields),f"Matched native event tape differs for {key}.")
    ca,cb=a["cut"],b["cut"]
    require((ca is None)==(cb is None) and (ca is None or all(ca[k]==cb[k] for k in ("remaining_before","bid","ask"))),
            "Same policies disagreed at the actual 75s cut.")
    if not prefix:
        require(a["episode"]["reward"]==b["episode"]["reward"] and same(a["final_quote"],b["final_quote"]),
                "Matched stationary terminal reward or quote changed.")


class MatchedReset:
    def __init__(self):
        self.physical={}
        self.by_lot={}

    def update(self,meta,data):
        lot=meta["lots"]
        for idx in range(0,len(data["episodes"]),len(POLICIES)):
            e=data["episodes"][idx]
            seed=int(e["seed"])
            a,b=data["reset_state"][idx][:-1].tobytes(),bool(e["initial_buy"])
            require(self.physical.setdefault(seed,(a,b))==(a,b),"Same seed saw a different initial LOB, background RNG or true direction.")
            d=int(e["first_decision"])
            obs=data["native_observations"][d,:-4]
            state=(data["reset_state"][idx].tobytes(),obs.tobytes())
            require(self.by_lot.setdefault((lot,seed),state)==state,"Unapproved same-lot reset drift outside native feature windows.")


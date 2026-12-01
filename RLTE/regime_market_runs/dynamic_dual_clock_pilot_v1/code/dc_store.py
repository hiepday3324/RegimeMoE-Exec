"""Checksum-bound native episode, routing, order and fill records."""
from contextlib import contextmanager
import csv
import json
from zipfile import ZIP_DEFLATED,ZipFile

import numpy as np

from dc_io import (B15, B5, BATCH, CLOCK, DUAL, G15, G5, HORIZON, LOTS, ORACLES, OWNER, POLICIES, PRACTICAL,
                   PROTOCOL, RECOGNITION, SCENARIOS, SEEDS, bind, read, require, sha)
from dc_native import EID, STATE_FIELDS, original, schedule
from dc_features import OBS_INDICES
from oracle_native import EVENT
from oracle_storage import array_hash,file_data
from audit_data import ticks
import reward10k_protocol as older

ROUTER=np.dtype([("episode","<u4"),("time","u1"),("boundary","?"),("buy","?"),("last_reversal","i2"),
    ("nomination","i1"),("active_expert","i1"),("activation_time","u1"),("remaining","u1"),
    ("latest_native_log_time","<f8"),("p_buy","<f8"),("compact_obs","<f4",(6,)),("temporal_features","<f8",(7,))])
FILL=np.dtype([("episode","<u4"),("decision","u1"),("time","<f8"),("mode","u1"),("lots","u1"),("price","<f8"),("liquidation","?")])
ORDER=np.dtype([("episode","<u4"),("time","<f8"),("kind","U30"),("side","U3"),("lots","u1"),("price","<f8"),("order_id","<i8")])
CALL=np.dtype([("episode","<u4"),("time","u1"),("liquidation","?"),("action_sha256","S64")])
ARRAYS=dict(episodes=original.EPISODE,decisions=original.STEP,expert_observations=np.dtype("<f4"),
    router=ROUTER,events=EVENT,fills=FILL,order_requests=ORDER,execution_calls=CALL,
    reference_bid=np.dtype("<f8"),reset_state=np.dtype("S64"),static_features=np.dtype("<f4"))
atomic=contextmanager(bind(older.atomic_file.__wrapped__,dict(older.atomic_file.__wrapped__.__globals__,OWNER=OWNER)))


def table(path,rows):
    require(rows and all(set(r)==set(rows[0]) for r in rows),f"No records or inconsistent schema for {path.name}.")
    with atomic(path,text=True) as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def entries():
    all_seeds=read(SEEDS)["seed_blocks"]["evaluation"]["seeds"]
    config=sha(PROTOCOL)
    for lot in LOTS:
        for scenario in SCENARIOS:
            for offset in range(0,len(all_seeds),BATCH):
                yield (dict(inventory=lot,scenario=scenario,offset=offset,seeds=all_seeds[offset:offset+BATCH],
                    protocol_sha256=config,policies=list(POLICIES)),OWNER/"decisions"/f"{lot}_{scenario}_{offset:03d}.npz")


def pack(lot,sc,outputs,seeds):
    def population(data,ids):
        require([(x["job"].seed,x["job"].source,x["job"].scenario) for x in data]==
                [(s,k,sc) for s in ids for k in POLICIES],"Incorrect native seed-policy ordering.")
    base=bind(original.packed,dict(original.packed.__globals__,POLICIES=POLICIES,match_population=population))
    d=base(lot,outputs,seeds)
    d["expert_observations"]=d.pop("observations")
    n=len(outputs)
    bids=np.empty(n,dtype="<f8")
    hashes=np.empty((n,len(STATE_FIELDS)),dtype="S64")
    statics=np.full((n,3),np.nan,dtype="<f4")
    fills,router,events,orders,calls=[],[],[],[],[]
    for i,out in enumerate(outputs):
        term=out["terminal"]
        bids[i]=term["native_reference_bid"]
        hashes[i]=out["reset"]["physical_reset"]
        s=out["reset"]["reset_features"]
        if s is not None:
            statics[i]=s
        for rev in term["transitions"]:
            events.append((i,out["job"].seed,POLICIES.index(out["job"].source),rev["requested_switch_time"],
               rev["effective_strategic_event_time"],rev["direction_before"]=="buy",rev["direction_after"]=="buy"))
        frames=[x["frame"] for x in out["steps"]]+[term]
        router.extend((i,*row) for f in frames for row in f["router_ticks"])
        for j,f in enumerate(frames[1:]):
            fills.extend((i,j,*leg) for leg in f["priced_fills"])
            orders.extend((i,*leg) for leg in f["orders"])
            calls.extend((i,*leg) for leg in f["execution_calls"])
    d.update(router=np.asarray(router,dtype=ROUTER),events=np.asarray(events,dtype=EVENT),
             fills=np.asarray(fills,dtype=FILL),order_requests=np.asarray(orders,dtype=ORDER),
             execution_calls=np.asarray(calls,dtype=CALL),reference_bid=bids,reset_state=hashes,static_features=statics)
    return d


def episode_arrays(x):
    lengths=x["decisions"].astype(int)
    start=x["first_decision"].astype(int)
    episodes=np.repeat(np.arange(len(x)),lengths)
    return start,lengths,episodes,np.arange(len(episodes))-start[episodes]


def samebytes(l,r):
    return l.shape==r.shape and l.tobytes()==r.tobytes()


def validate(h,data):
    lot,sc,seeds=(h[k] for k in ("inventory","scenario","seeds"))
    require(set(data)==set(ARRAYS) and all(data[k].dtype==v for k,v in ARRAYS.items()),"Wrong native archive types.")
    e,d,x,r,k,f,o,c,b,state,s=(data[name] for name in ARRAYS)
    npol=len(POLICIES)
    starts,lengths,ed,idx=episode_arrays(e)
    intervals=np.array([CLOCK[p] for p in POLICIES])[e["policy"]]
    n=len(e)
    final=starts+lengths-1
    require(len(seeds)*npol==n and np.array_equal(e["seed"],np.repeat(seeds,npol))
            and np.array_equal(e["policy"],np.tile(np.arange(npol),len(seeds))) and np.array_equal(starts,np.r_[0,np.cumsum(lengths[:-1])])
            and (lengths>0).all() and (lengths*intervals<=HORIZON).all() and len(d)==len(ed)
            and x.shape==(len(d),27+2*lot) and np.isfinite(x).all() and len(b)==n and np.isfinite(b).all()
            and state.shape==(n,len(STATE_FIELDS)) and s.shape==(n,3),
            "Incomplete or misindexed native decisions/seed identities.")
    require(np.array_equal(d["time"],idx*intervals[ed]) and np.array_equal(x[:,0],(d["time"]/HORIZON).astype("f4"))
            and np.array_equal(x[:,1],(d["volume_before"]/lot).astype("f4"))
            and np.array_equal(e["completion_seconds"],d["next_time"][final])
            and np.array_equal(e["native_terminal_liquidation"],e["completion_seconds"]==HORIZON)
            and (e["terminal_inventory"]==0).all() and (d["volume_after"][final]==0).all()
            and ((d["next_time"]>=d["time"])&(d["next_time"]<=d["time"]+intervals[ed])).all()
            and (d["volume_before"]>=d["volume_after"]).all() and (d["volume_before"]>0).all()
            and np.array_equal(d["volume_after"][np.flatnonzero(idx>0)-1],d["volume_before"][idx>0])
            and np.array_equal(d["next_time"][np.flatnonzero(idx>0)-1],d["time"][idx>0])
            and np.array_equal(ticks(d["cumulative_reward"][final],lot),ticks(e["reward"],lot))
            and np.array_equal(ticks(np.add.reduceat(d["reward"],starts),lot),ticks(e["reward"],lot))
            and (d["action"]>=0).all() and np.allclose(d["action"].sum(axis=1),1,atol=1e-6,rtol=0),
            "Native clock, frozen action, reward or completion changed.")
    group=e.reshape(-1,npol)
    require(all((group[z]==group[z][:,:1]).all() for z in ("initial_buy","schedule_sha256"))
            and (state.reshape(-1,npol,state.shape[1])==state[::npol,None]).all()
            and (b.reshape(-1,npol)==b[::npol,None]).all()
            and (x[starts,:-4].reshape(-1,npol,x.shape[1]-4)==x[starts[::npol],None,:-4]).all(),
            "Same-seed pre-action book, account, direction or common observation differs.")
    for interval in set(CLOCK.values()):
        pos=np.array([i for i,p in enumerate(POLICIES) if CLOCK[p]==interval])
        hashes=group["reset_sha256"][:,pos]
        require((hashes==hashes[:,:1]).all(),"Same-clock native reset hashes differ among matched policies.")
    bp,fp,dp=(POLICIES.index(a) for a in PRACTICAL)
    initial=d[starts].reshape(-1,npol)
    ss=s.reshape(-1,npol,3)[:,[bp,fp,dp]]
    require(np.isfinite(ss).all() and (ss==ss[:,:1]).all()
            and all(np.array_equal(initial[z][:,bp],initial[z][:,dp]) for z in ("probability_buy","expert","action"))
            and np.array_equal(initial["probability_buy"][:,bp],initial["probability_buy"][:,fp])
            and np.array_equal(initial["expert"][:,bp],initial["expert"][:,fp]),
            "Static-Old reset probability, specialist or same-clock first action changed.")
    practical=np.isin(e["policy"],[bp,fp,dp])
    require(np.isfinite(d["probability_buy"][practical[ed]]).all() and np.isnan(d["probability_buy"][~practical[ed]]).all()
            and (d["pending"]==-1).all() and (d["pending_count"]==0).all(),"Unexpected private input, abstention or hysteresis.")
    positions=np.r_[0,np.cumsum(np.bincount(r["episode"],minlength=n))]
    switches=np.r_[0,np.cumsum(np.bincount(k["episode"],minlength=n))]
    calls=np.r_[0,np.cumsum(np.bincount(c["episode"],minlength=n))]
    require((np.diff(r["episode"].astype(int))>=0).all() and (np.diff(k["episode"].astype(int))>=0).all()
            and (np.diff(c["episode"].astype(int))>=0).all(),"Missing chronological episode order in native tapes.")
    chosen=d["expert"]
    require((chosen[np.isin(e["policy"][ed],[POLICIES.index(G15),POLICIES.index(G5)])]==0).all(),
            "The frozen Generalist selected a specialist.")
    oracle=np.isin(e["policy"][ed],[POLICIES.index(key) for key in ORACLES])
    require(np.array_equal(chosen[oracle],np.where(d["buy"][oracle],1,2))
            and (d["nomination"][~practical[ed]]==-1).all(),"Oracle saw an incorrect or future regime.")
    for j,ep in enumerate(e):
        rows=d[starts[j]:final[j]+1]
        xx=x[starts[j]:final[j]+1]
        native=r[positions[j]:positions[j+1]]
        turns=k[switches[j]:switches[j+1]]
        selected=c[calls[j]:calls[j+1]]
        source=POLICIES[ep["policy"]]
        count=int(ep["executed_reversals"])
        turn_times=turns["effective_seconds"]
        plan=schedule(int(ep["seed"]),sc)
        end=ep["completion_seconds"]
        require(count==len(turns) and ep["schedule_sha256"].decode()==plan.record()["sha256"]
             and np.array_equal(turn_times,SCENARIOS[sc][:count]) and np.array_equal(turn_times,turns["requested_seconds"])
             and all(t in turn_times for t in SCENARIOS[sc] if t<end) and (turn_times<=end).all()
             and np.array_equal(turns["before_buy"],ep["initial_buy"]^(np.arange(count)%2!=0))
             and np.array_equal(turns["after_buy"],~turns["before_buy"])
             and bool(ep["final_buy"])==bool(ep["initial_buy"]^(count%2!=0)),
             "Executed reversals differ from the native ordering or legitimate censoring.")
        def labels(times):
            offsets=np.searchsorted(turn_times,times,side="left")
            return (ep["initial_buy"]^(offsets%2!=0),np.r_[-1,turn_times][offsets])
        y,t=labels(rows["time"])
        require(np.array_equal(y,rows["buy"]) and np.array_equal(t,rows["recent_reversal"])
                and np.array_equal(selected["time"],np.r_[rows["time"],[HORIZON] if ep["native_terminal_liquidation"] else []])
                and np.array_equal(selected["liquidation"],selected["time"]==HORIZON),
                "An action call is missing or occurred at a router-only/terminal timestamp.")
        if source not in PRACTICAL:
            require(not len(native) and np.isnan(s[j]).all(),"Unregistered production router trace in a control.")
            continue
        bound=native["boundary"]
        step=RECOGNITION[source]
        t0=native["time"]
        y,t=labels(t0)
        require(len(native)>0 and np.array_equal(t0,np.arange(len(native))*step)
              and (t0<HORIZON).all() and (t0<=end).all()
              and ((len(native)*step>=end) or step==CLOCK[source])
              and np.array_equal(y,native["buy"]) and np.array_equal(t,native["last_reversal"])
              and np.array_equal(bound,t0%CLOCK[source]==0)
              and np.array_equal(t0[bound],rows["time"]) and np.array_equal(native["remaining"][bound],rows["volume_before"])
              and (native["remaining"]>0).all() and (native["remaining"]<=lot).all()
              and (native["latest_native_log_time"]<=t0).all()
              and (native["p_buy"]>=0).all() and (native["p_buy"]<=1).all()
              and np.isfinite(native["temporal_features"]).all() and np.isfinite(native["compact_obs"]).all()
              and np.array_equal(native["compact_obs"][:,0],(t0/HORIZON).astype("f4"))
              and np.array_equal(native["compact_obs"][:,1],(native["remaining"]/lot).astype("f4"))
              and np.array_equal(native["nomination"],np.where(native["p_buy"]>=.5,1,2))
              and np.array_equal(native["p_buy"][bound],rows["probability_buy"])
              and np.array_equal(native["nomination"][bound],rows["nomination"])
              and np.array_equal(native["active_expert"],rows["expert"][t0//CLOCK[source]])
              and np.array_equal(native["activation_time"],rows["time"][t0//CLOCK[source]])
              and np.array_equal(native["nomination"][bound],rows["expert"]),
              "Temporal history, virtual probe, current label or actual expert activation violates the fixed timing.")
        if source==DUAL:
            legal=np.arange(0,HORIZON,5)
            require(np.array_equal(t0,legal[legal<=end]),"A live intermediate router timestamp is missing.")
            require(samebytes(native["compact_obs"][bound][:,[0,1,4,5]],xx[:,list(OBS_INDICES)][:,[0,1,4,5]]),
                    "Router and native expert do not observe the same physical boundary state.")
        else:
            require(samebytes(native["compact_obs"],xx[:,list(OBS_INDICES)]),"Single-clock router history differs from native observations.")
    slot=starts[f["episode"]]+f["decision"]
    qty=f["lots"]
    require((qty>0).all() and np.isfinite(f["price"]).all() and np.isin(f["mode"],(0,1)).all()
       and (f["time"]>=d["time"][slot]).all() and (f["time"]<=d["next_time"][slot]).all()
       and np.array_equal(np.bincount(slot,weights=qty,minlength=len(d)),d["volume_before"]-d["volume_after"])
       and np.array_equal(np.bincount(slot,weights=qty*(f["price"]-b[f["episode"]]),minlength=len(d)),ticks(d["reward"],lot))
       and np.array_equal(f["liquidation"],(f["time"]==HORIZON)&(f["mode"]==0))
       and np.array_equal(np.bincount(f["episode"],weights=qty*f["liquidation"],minlength=n)>0,e["native_terminal_liquidation"])
       and np.allclose(np.bincount(f["episode"],weights=qty*(f["mode"]==1),minlength=n)/lot,
                       e["passive_fill_share"],atol=1e-15,rtol=0)
       and (o["time"]%intervals[o["episode"]]==0).all() and (o["time"]<=e["completion_seconds"][o["episode"]]).all(),
       "Native fill pricing, order placement, liquidation or volume fails reconciliation.")
    return n


def write(path,header,data):
    validate(header,data)
    h=dict(header,array_sha256={k:array_hash(v) for k,v in data.items()})
    with atomic(path) as stream:
        with ZipFile(stream,"w",ZIP_DEFLATED,compresslevel=1) as f:
            f.writestr("identity.json",json.dumps(h,separators=(",",":"),allow_nan=False))
            for k,v in data.items():
                with f.open(k+".npy","w",force_zip64=True) as handle:
                    np.lib.format.write_array(handle,v,allow_pickle=False)


def load(path,header):
    h,d=file_data(path,ARRAYS)
    require(h==header,"Native partition owner/seed identity differs.")
    validate(h,d)
    return d


class MatchedReset:
    def __init__(self):
        self.physical={}
        self.inventory={}
    def update(self,header,d):
        lot=header["inventory"]
        for i in range(0,len(d["episodes"]),len(POLICIES)):
            e=d["episodes"][i]
            s=int(e["seed"])
            digest=d["reset_state"][i]
            native=(digest[:-1].tobytes(),bool(e["initial_buy"]),float(d["reference_bid"][i]))
            require(self.physical.setdefault(s,native)==native,"Market reset differs across matched inventories or scenarios.")
            account=digest[-1]
            obs=d["expert_observations"][e["first_decision"]]
            require(self.inventory.setdefault((lot,s),(account,obs.tobytes()))==(account,obs.tobytes()),
                    "Same lot and seed give a different native 15s reset among scenarios.")


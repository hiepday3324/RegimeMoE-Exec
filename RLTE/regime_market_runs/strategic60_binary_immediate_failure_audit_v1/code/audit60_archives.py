
"""Decode and reconcile the sealed native archives without importing simulator code."""
from collections import defaultdict
import csv
from dataclasses import dataclass
import gzip
import hashlib
import json
from zipfile import ZipFile

import numpy as np

from audit60_io import BENCHMARK, BINARY, ORACLES, SEEDS, FIDELITY, SCHEDULES, bind, read, require, sha
from audit_data import native_steps_check, obs_sha, ticks

import sys
sys.path.insert(1,str(FIDELITY/"code"))
from fidelity_core import FEATURES, forecast, frozen_models

SCHEMA=read(BINARY/"manifests/archive_schema.json")["arrays"]


def dtype(spec):
    if isinstance(spec,str):
        return np.dtype(spec)
    return np.dtype([tuple(row[:2]) if len(row)==2 else (row[0],row[1],tuple(row[2])) for row in spec])


DTYPES={k:dtype(v["dtype"]) for k,v in SCHEMA.items()}
VA=bind(native_steps_check,dict(native_steps_check.__globals__,POLICIES=(0,1)))
VG=bind(native_steps_check,dict(native_steps_check.__globals__,POLICIES=tuple(range(7))))
OLD=read(BENCHMARK/"complete.json")
BINARY_CONF=sha(BINARY/"protocol.json")
ORACLE_CONF=sha(ORACLES/"oracle_protocol.json")
BENCH_CONF=sha(BENCHMARK/"protocol.json")
ORACLE_RECEIPT=read(ORACLES/"complete.json")
BINARY_RECEIPT=read(BINARY/"complete.json")


@dataclass(slots=True)
class Episode:
    e: np.void
    steps: np.ndarray
    observations: np.ndarray
    executed: tuple
    fills: np.ndarray | None = None
    reference_bid: float | None = None


def read_part(path,fields,expected):
    with ZipFile(path) as zipfile:
        names=zipfile.namelist()
        require(names.count("identity.json")==1 and len(set(names))==len(names),f"Ambiguous NPZ layout: {path}")
        meta=json.loads(zipfile.read("identity.json"))
        known=meta.pop("array_sha256")
        require(meta==expected,f"Sealed partition header does not match seed or policy: {path}")
        data={}
        for name in fields:
            with zipfile.open(name+".npy") as stream:
                array=np.lib.format.read_array(stream,allow_pickle=False)
            digest=hashlib.sha256(memoryview(np.ascontiguousarray(array)).cast("B")).hexdigest()
            require(array.dtype==DTYPES[name] and digest==known[name],f"Array checksum or schema mismatch: {path}/{name}")
            data[name]=array
    return data


def strategy_events_g():
    """Read recorded executed/event-status rows for G, including explicit censoring."""
    root=BENCHMARK/OLD["analysis_directory"]
    g=defaultdict(list)
    scheduled=defaultdict(list)
    with gzip.open(root/"routing_events.csv.gz","rt",encoding="utf-8",newline="") as stream:
        for row in csv.DictReader(stream):
            if row["policy"]!="G" or row["event"]!="requested_reversal":
                continue
            k=(int(row["inventory"]),row["scenario"],int(row["seed"]))
            stamp=int(row["time_seconds"])
            flag=row["executed"]
            require(flag in ("True","False") and row["true_regime"] in ("","BUY","SELL","buy","sell"),"Malformed old execution-status log.")
            scheduled[k].append(stamp)
            if flag=="True":
                require(row["true_regime"].upper() in ("BUY","SELL"),"Executed G event lacks true direction.")
                g[k].append((stamp,row["true_regime"].upper()=="BUY"))
    roster=read(SEEDS)["evaluation"]
    required={(int(cell.split("/")[0]),cell.split("/")[1],seed)
              for cell,seeds in roster.items() for seed in seeds}
    require(set(scheduled)==required and all(tuple(events)==SCHEDULES[k[1]] for k,events in scheduled.items()),
            "Original G scheduled/executed ledger does not cover the matched cohorts.")
    return g


def check_events(e,d,r,lengths,plan):
    n=e["executed_reversals"].astype(np.int64)
    ix=np.repeat(np.arange(len(e)),n)
    order=np.arange(len(r))-np.repeat(np.cumsum(n)-n,n)
    require(np.array_equal(ix,r["episode"]) and np.array_equal(r["seed"],e["seed"][ix])
            and np.array_equal(r["policy"],e["policy"][ix]) and (n<=len(plan)).all()
            and np.array_equal(r["requested_seconds"],plan[order])
            and np.array_equal(r["effective_seconds"],plan[order])
            and np.array_equal(r["before_buy"],e["initial_buy"][ix]^(order%2==1))
            and (r["after_buy"]!=r["before_buy"]).all(),"Actual event rows disagree with native chronology.")
    by_ep=np.full((len(e),len(plan)),999,dtype=int)
    by_ep[ix,order]=r["effective_seconds"]
    j=np.repeat(np.arange(len(e)),lengths)
    seen=(by_ep[j]<d["time"][:,None]).sum(axis=1)
    require(np.array_equal(d["buy"],e["initial_buy"][j]^(seen%2==1))
            and np.array_equal(d["recent_reversal"],np.r_[-1,plan][seen]),
            "Archived pre-action labels disagree with the executed native event ledger.")
    return n


def check_price_tape(data,lots,start,length):
    ep=data["episodes"]
    d=data["decisions"]
    f=data["fills"]
    bid=data["reference_bid"]
    i=f["episode"]
    j=f["decision"]
    require(len(bid)==len(ep) and np.isfinite(bid).all() and (i<len(ep)).all() and (j<length[i]).all()
            and (f["quantity"]>0).all() and np.isfinite(f["execution_price"]).all()
            and np.isin(f["mode"],(0,1)).all(),"Invalid price-tape shape or quantity.")
    which=start[i]+j
    q=f["quantity"]
    time=f["native_event_seconds"]
    require((which[1:]>=which[:-1]).all() and (time>=d["time"][which]).all() and (time<=d["next_time"][which]).all()
            and np.array_equal(f["native_terminal_liquidation"],(time==150)&(f["mode"]==0)), "Price tape time or liquidation flag changed.")
    reward_ticks=np.bincount(which,weights=q*(f["execution_price"]-bid[i]),minlength=len(d))
    qty=np.bincount(which,weights=q,minlength=len(d))
    passive=np.bincount(i,weights=q*(f["mode"]==1),minlength=len(ep))
    liquid=np.bincount(i,weights=q*f["native_terminal_liquidation"],minlength=len(ep))
    require(np.array_equal(qty,d["volume_before"]-d["volume_after"])
            and np.array_equal(reward_ticks,ticks(d["reward"],lots))
            and np.allclose(passive/lots,ep["passive_fill_share"],atol=1e-15,rtol=0)
            and np.array_equal(liquid>0,ep["native_terminal_liquidation"]),
            "Binary execution prices and quantities do not exactly reproduce native step accounting.")


def probability_replay(data,lots,model):
    e=data["episodes"][1::2]
    d=data["decisions"]
    obs=data["observations"]
    reach=np.arange(30)<e["decisions"][:,None]
    offset=np.where(reach,e["first_decision"][:,None]+np.arange(30),0)
    raw=obs[offset]
    a=np.stack((raw[:,:,-4],raw[:,:,-1]*np.float32(10),raw[:,:,5],raw[:,:,3]*np.float32(10)),axis=-1).astype(float)
    static,temporal=(model[lots,k] for k in ("static","temporal"))
    pred=np.empty(reach.shape)
    pred[:,0]=forecast(static,a[:,0][:,[0,1,3]])
    for j in range(1,30):
        window=a[:,max(0,j-temporal[0]+1):j+1,:2]
        v=np.column_stack((a[:,j],window[:,:,0].mean(axis=1),window[:,:,0].std(axis=1),window[:,:,1].std(axis=1)))
        pred[:,j]=forecast(temporal,v)
    indicated=d[offset[reach]]
    difference=float(np.abs(pred[reach]-indicated["probability_buy"]).max())
    predicted=indicated["probability_buy"]>=.5
    require(difference<=2e-15 and np.array_equal(pred[reach]>=.5,predicted)
            and np.array_equal(indicated["expert"],np.where(predicted,1,2))
            and np.array_equal(indicated["expert"],indicated["nomination"])
            and not indicated["pending_count"].any() and (indicated["pending"]==-1).all(),
            "Frozen probability replay or Immediate mapping differs from the archive.")
    return dict(n=len(indicated),max_probability_error=difference,exact_probabilities=int((pred[reach]==indicated["probability_buy"]).sum()))


def pick(data,j,events,fill_range=None):
    e=data["episodes"][j]
    k=int(e["first_decision"])
    end=k+int(e["decisions"])
    return Episode(e,data["decisions"][k:end],data["observations"][k:end],events,
                   data["fills"][fill_range] if fill_range is not None else None,
                   float(data["reference_bid"][j]) if fill_range is not None else None)


def recorded_events(rows):
    return tuple((int(x["effective_seconds"]),bool(x["after_buy"])) for x in rows)


def primary_batches(lots,scenario,seeds,g_events,models):
    plan=np.asarray(SCHEDULES[scenario])
    for offset in range(0,len(seeds),128):
        block=seeds[offset:offset+128]
        names=(f"decisions/binary_decision_records_{lots}_{scenario}_{offset:05d}.npz",
               f"decisions/{lots}_{scenario}_{offset:05d}.npz")
        require(names[0] in BINARY_RECEIPT["artifacts_sha256"] and names[1] in ORACLE_RECEIPT["artifacts_sha256"],
                "Unknown new-Binary or Oracle source partition.")
        info=dict(lots=lots,scenario=scenario,index=offset,seeds=block)
        b=read_part(BINARY/names[0],DTYPES,dict(info,protocol_sha256=BINARY_CONF,policies=["Binary-Hysteresis","Binary-Immediate"]))
        o=read_part(ORACLES/names[1],("episodes","decisions","observations","events"),
                    dict(info,protocol_sha256=ORACLE_CONF,policies=["Oracle-Hysteresis","Oracle-Immediate"]))
        event_offsets=[]
        for data in (b,o):
            e,d,x=(data[k] for k in ("episodes","decisions","observations"))
            require(x.shape==(len(d),{20:67,60:147}[lots]) and np.isfinite(x).all(),"Bad archived native observation tensor.")
            idx,start,length=VA(e,d,x,plan,block,lots)
            count=check_events(e,d,data["events"],length,plan)
            event_offsets.append(np.r_[0,np.cumsum(count)])
            if data is b:
                check_price_tape(b,lots,start,length)
                r=b["routing"]
                require(np.array_equal(r["predicted_buy"],d["probability_buy"]>=.5)
                        and np.array_equal(r["static_at_reset"],d["time"]==0)
                        and np.array_equal(r["confirmed_switch"],(d["time"]>0)&(d["expert"]!=np.r_[0,d["expert"][:-1]])),
                        "Stored Binary decisions and switching rows disagree.")
            else:
                owner=np.repeat(e["policy"],length)
                oracle=d[owner==1]
                require(np.array_equal(oracle["expert"],np.where(oracle["buy"],1,2))
                        and np.isnan(oracle["probability_buy"]).all() and not oracle["pending_count"].any(),
                        "Oracle-Immediate did not exactly match its available true direction.")
        proof=probability_replay(b,lots,models)
        n_f=np.bincount(b["fills"]["episode"],minlength=len(b["episodes"]))
        fends=np.r_[0,np.cumsum(n_f)]
        g=[]
        for start in range(0,len(block),64):
            population=block[start:start+64]
            original=offset+start
            name=f"batches/{lots}_{scenario}_{original:05d}.npz"
            require(name in OLD["native_shards_sha256"],"Unknown original G source partition.")
            olds=read_part(BENCHMARK/name,("episodes","decisions","observations"),dict(lots=lots,scenario=scenario,
                           index=original,seeds=population,configuration_sha256=BENCH_CONF,episodes=len(population)*7))
            require(olds["observations"].shape==(len(olds["decisions"]),{20:67,60:147}[lots]),"Bad archived G observation shape.")
            VG(olds["episodes"],olds["decisions"],olds["observations"],plan,population,lots)
            for l,seed in enumerate(population):
                ev=tuple(g_events.get((lots,scenario,seed),()))
                p=pick(olds,7*l,ev)
                require(len(ev)==p.e["executed_reversals"] and all(t==plan[j] and after==(bool(p.e["initial_buy"])^((j+1)%2==1))
                         for j,(t,after) in enumerate(ev)),"Archived G event status does not match its native episode.")
                g.append(p)
        rows=[]
        for k,seed in enumerate(block):
            i=2*k+1
            ep=[]
            for j,data in enumerate((b,o)):
                ix=event_offsets[j]
                ev=recorded_events(data["events"][ix[i]:ix[i+1]])
                ep.append(pick(data,i,ev,slice(fends[i],fends[i+1]) if j==0 else None))
            g0,bi,oi=g[k],*ep
            for key in ("seed","initial_buy","reset_sha256","schedule_sha256"):
                require(g0.e[key]==bi.e[key]==oi.e[key],f"Common initialization differs: {lots}/{scenario}/{seed}/{key}.")
            require(oi.observations[0].tobytes()==bi.observations[0].tobytes()==g0.observations[0].tobytes()
                    and obs_sha(bi.observations[0])==bi.e["reset_sha256"].decode(),
                    "Matched native reset observation bytes differ.")
            rows.append((seed,(g0,bi,oi)))
        yield rows,proof

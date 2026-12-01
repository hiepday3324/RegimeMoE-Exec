"""Price ordinary aggressive fills against their identical native action-time quote."""
from collections import defaultdict
from contextlib import closing
import json
import zlib

import numpy as np

from extract_tapes import EXTRACT, bank_key
from offline_inputs import CELLS, DYNAMIC, EXTERNAL, POLICIES, RL, db_read, require, table


def calculate():
    result=defaultdict(lambda:np.zeros(5,dtype=np.int64))
    for q,s in CELLS:
        for path in sorted((DYNAMIC/"decisions").glob(f"{q}_{s}_*.npz")):
            with np.load(path,allow_pickle=False) as raw:
                e,d,x=raw["episodes"],raw["decisions"],raw["expert_observations"]
                a=raw["fills"]
                f=a[(a["mode"]==0)&~a["liquidation"]]
                pos=f["episode"]
                j=e["first_decision"][pos]+f["decision"]
                ref=raw["reference_bid"][pos]
                require(np.array_equal(d["time"][j],f["time"]),"RL aggressive event does not have an identical action-time quote.")
                bid=np.rint(x[j,2]*10).astype(int)+ref.astype(int)
                ask=bid+np.rint(x[j,4]*10).astype(int)
                lots=f["lots"].astype(int)
                price=f["price"].astype(int)
                values=np.column_stack((np.ones(len(f),dtype=int),lots,lots*(price-bid),lots*(price-ask),lots*(2*price-bid-ask)))
                require(np.all(values[:,2]<=0),"RL regular market fill price above its pre-action best bid.")
                for i,p in enumerate(RL):
                    for label in ("ALL","BUY","SELL"):
                        sel=e["policy"][pos]==i
                        if label!="ALL":
                            sel&=e["initial_buy"][pos]==(label=="BUY")
                        result[q,s,p,label]+=values[sel].sum(axis=0)
    for path in sorted((EXTERNAL/"episodes/execution_archives").glob("worker_*.sqlite3")):
        with closing(db_read(path)) as db:
            for q,s,summ,blob in db.execute(
                "select inventory,scenario,summary_json,trace from episodes where scenario!='Stationary' and policy='Heuristic POV'"):
                a=json.loads(summ)
                b=json.loads(zlib.decompress(blob))
                quotes={call[0]:(int(call[1]),int(call[2])) for call in b["calls"]}
                n=qty=relative_bid=relative_ask=relative_mid2=0
                for f in b["fills"]:
                    if f[6] or f[7]:
                        continue
                    bid,ask=quotes[f[3]]
                    price,vol=f[4],f[5]
                    require(price<=bid,"POV regular matched price above the same-event pre-action quote.")
                    n+=1
                    qty+=vol
                    relative_bid+=vol*(price-bid)
                    relative_ask+=vol*(price-ask)
                    relative_mid2+=vol*(2*price-bid-ask)
                for label in ("ALL",a["initial_regime"]):
                    result[q,s,"Heuristic POV",label]+=(n,qty,relative_bid,relative_ask,relative_mid2)
    report=[]
    with np.load(EXTRACT,allow_pickle=False) as results:
        for q,s in CELLS:
            reconstructed=results[bank_key(q,s)]
            for j,p in enumerate(POLICIES):
                for label in ("ALL","BUY","SELL"):
                    n,lots,bid,ask,mid2=(int(v) for v in result[q,s,p,label])
                    a=reconstructed[:,j]
                    if label!="ALL":
                        a=a[a["initial_buy"]==(label=="BUY")]
                    require(lots==a["qty"][:,1].sum() and bid==a["exact_quote_slippage"].sum(),
                            "Bid slippage or regular aggressive volume differs from the primary reconstruction.")
                    report.append(dict(inventory=q,scenario=s,policy=p,initial_regime=label,n=len(a),
                         aggressive_regular_priced_legs=n,aggressive_regular_lots=lots,
                         vwap_minus_pre_action_bid=bid/lots if lots else "NOT AVAILABLE",
                         vwap_minus_pre_action_ask=ask/lots if lots else "NOT AVAILABLE",
                         vwap_minus_pre_action_mid=mid2/(2*lots) if lots else "NOT AVAILABLE",
                         passive_same_event_full_quotes="NOT AVAILABLE",terminal_included=False,
                         source="native RL expert_observations [2,4] and reference_bid or SQL trace.calls bid/ask; fill event equals action clock"))
    table("regular_aggressive_price_vs_quotes.csv",report)
    print("[quotes] Regular aggressive price offsets verified against same-event bids, asks and midpoints",flush=True)


if __name__=="__main__":
    calculate()

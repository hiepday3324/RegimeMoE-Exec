
"""Paired execution-clock and active/passive fill accounting from the original native records."""
from collections import Counter

import numpy as np

from fixed_io import POLICIES, require

CLOCKS=("pre-action t=0","settled 5s","settled 10s","settled 15s","first actual FixedReset Binary reversal","own terminal")
PROFILE_POLICIES=("G","Binary-Immediate","Binary-Immediate-FixedReset","Oracle-Immediate")
PROFILE_SLOTS=tuple(POLICIES.index(name) for name in PROFILE_POLICIES)
PROFILE_FIELDS=("time","sold","cumulative_reward","last_native_settlement","actually_executes_first_reversal",
                "known_absolute_proceeds","known_priced_lots","initial_expert","initial_market_action_fraction")
EARLY_GROUPS=("ALL","BUY start","SELL start","correct restored reset","wrong restored reset",
              "wrong to correct","correct to wrong","same initial expert as Oracle")


def member(episode,steps,events,i,fill=None,bid=None):
    e=episode[i]
    start=int(e["first_decision"])
    seq=steps[start:start+int(e["decisions"])]
    if events is None:
        t=()
    else:
        ids=np.searchsorted(events["episode"],(i,i+1))
        t=tuple(map(int,events["effective_seconds"][ids[0]:ids[1]]))
    f=None
    if fill is not None:
        ids=np.searchsorted(fill["episode"],(i,i+1))
        f=fill[ids[0]:ids[1]]
    return e,seq,t,f,float(bid[i]) if bid is not None else None


def snapshot_episode(pair,lot,anchor=None):
    episode,steps,events,priced,bid=pair
    start=steps["time"]
    end=steps["next_time"]
    out=np.full((len(CLOCKS),len(PROFILE_FIELDS)),np.nan)
    for j,s in enumerate((0,5,10,15,anchor,float(episode["completion_seconds"]))):
        if s is None:
            continue
        own_term=j==len(CLOCKS)-1
        k=int(np.searchsorted(start,s,side="left"))-1 if not own_term else len(start)-1
        if k>=0:
            require(end[k]<=s,"Execution snapshot is ahead of the native settlement.")
        if k<0:
            sold=reward=0.
        else:
            sold=lot-int(steps[k]["volume_after"])
            reward=float(steps[k]["cumulative_reward"])
        gross=np.nan
        measured=np.nan
        if priced is not None:
            fills=priced[priced["decision"]<=k]
            measured=int(fills["quantity"].sum())
            gross=float(np.dot(fills["quantity"],fills["execution_price"]))
            require(measured==sold and abs((gross-measured*bid)/lot-reward)<1e-9,
                    "Priced native fill tape disagrees with the fixed-clock quantity/reward pair.")
        out[j,:]=(s,sold,reward,float(end[k]) if k>=0 else np.nan,
                  int(anchor is not None and anchor in events),gross,measured,
                  float(steps[0]["expert"]),float(steps[0]["action"][0]))
    return out


def average(x):
    return float(x.mean()) if len(x) else None


def initial_rows(meta,w,z,initial,old_p,new_p,oracle_expert,binary_expert):
    truth=np.asarray(initial,bool)
    before=(old_p>=.5)==truth
    after=(new_p>=.5)==truth
    groups=(np.ones(len(truth),bool),truth,~truth,after,~after,~before&after,before&~after,oracle_expert==binary_expert)
    table=[]
    for group,selection in zip(EARLY_GROUPS,groups,strict=True):
        for k,window in enumerate(CLOCKS):
            eligible=selection&np.isfinite(w[:,2,k,0])
            n=int(eligible.sum())
            for j,name in enumerate(PROFILE_POLICIES):
                data=w[eligible,j,k,:]
                qty=data[:,1]
                reward=data[:,2]
                traded=float(qty.sum())
                price=bool(n) and np.isfinite(data[:,5]).all()
                vx=float(data[:,5].sum()/traded) if traded and price else None
                first=Counter(data[:,7])
                table.append(dict(meta,seed_group=group,window=window,policy=name,resets=len(truth),eligible_matched_seeds=n,
                    mean_filled_lots=average(qty),mean_remaining_inventory=average(meta["inventory"]-qty),
                    mean_cumulative_native_reward=average(reward),native_fill_vwap_absolute=vx,
                    native_fill_vwap_relative_to_reset_bid=float(reward.sum()*meta["inventory"]/traded) if traded else None,
                    priced_fill_tape_available=price,mean_completion_s=average(z[eligible,j]["completion_seconds"]),
                    mean_obs_or_anchor_s=average(data[:,0]),matching_actual_first_reversal_paths=int(data[:,4].sum()) if n else 0,
                    mean_initial_market_fraction=average(data[:,8]),initial_expert_G=int(first[0]),initial_expert_F=int(first[1]),initial_expert_A=int(first[2]),
                    mean_binary_fixed_minus_oracle_cumulative_reward=average(w[eligible,2,k,2]-w[eligible,3,k,2]),
                    mean_old_binary_minus_oracle_cumulative_reward=average(w[eligible,1,k,2]-w[eligible,3,k,2]),
                    mean_binary_correction_cumulative_reward=average(w[eligible,2,k,2]-w[eligible,1,k,2]),
                    accounting="same native cutoff with settled quantity and cumulative reward; own terminal uses each path's native end"))
    return table

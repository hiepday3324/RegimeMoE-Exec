
"""Exact decision-ledger accounting and descriptive routing-event associations."""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from audit_data import DT, HORIZON, HYBRIDS, ID, N, NAME, POLICIES, STEPS, ticks
from audit_integrity import require
from audit_stats import G, H, S, population, spec_row, summary

GRID = np.arange(STEPS+1)*DT
UPPER = (30,60,90,120,150)
TIME_BUCKETS = ("pre-first reversal","transition straddles first reversal","transition straddles later reversal",
                "first 15 seconds after last reversal","more than 15 seconds after last reversal","forced terminal decision window")
CLOCK_PAIRS = (("Hybrid-5s","G"),("Hybrid-5s","Static-5s"),("Static-5s","G"),
               ("F","G"),("A","G"))
TRANS_CONTEXTS = ("before any observed reversal","1–5 s after",">5–15 s after",">15–30 s after",
                  ">30–45 s after",">45 s after")


def clock_analysis(cell, data):
    """Credit archived transition rewards at the next native clock boundary."""
    e, s = cell.e, cell.s
    valid = cell.valid
    ni, pi, di = np.nonzero(valid)
    after = s["next_time"][valid]
    boundaries = np.maximum(di+1, np.ceil(after/DT).astype(int))
    credit = np.zeros((*e.shape,STEPS+1),dtype=np.int64)
    native_ticks = ticks(s["reward"][valid],cell.lots)
    np.add.at(credit,(ni,pi,boundaries),native_ticks)
    cum = np.cumsum(credit,axis=2)
    total = ticks(e["reward"],cell.lots)
    require(np.array_equal(cum[:,:,-1],total), f"Timeline reward conservation failed for {cell.key}")
    volume = np.zeros_like(cum)
    volume[:,:,:STEPS] = s["volume_before"]
    # Invalid packed decision slots are zero and contribute no new volume or reward.
    require(not volume[:,:,:STEPS][~valid].any(), "Invalid inventory after closure.")
    terminal_window = credit[:,:,-1] / cell.lots
    cohorts = population(cell)
    for p,mask in cohorts.items():
        eligible = int(mask.sum())
        for label,i in ID.items():
            for j,t in enumerate(GRID):
                data["policy_time_profile"].append(dict(spec_row(cell,p,denominator=eligible),
                    policy=label,time_seconds=int(t),n=eligible,mean_cumulative_reward=float(cum[mask,i,j].mean()/cell.lots),
                    mean_remaining_lots=float(volume[mask,i,j].mean()),
                    mean_remaining_fraction=float(volume[mask,i,j].mean()/cell.lots),
                    active_fraction=float((volume[mask,i,j]>0).mean())))
        for left,right in CLOCK_PAIRS:
            i,j = ID[left],ID[right]
            rc = cum[mask,i]-cum[mask,j]
            dv = volume[mask,i]-volume[mask,j]
            for k,t in enumerate(GRID):
                diff = rc[:,k]
                confirm = p=="ALL" and (t in (30,60,90,120,145,150) or t==cell.schedule[0])
                moment = summary(diff/cell.lots,cell.key,"clock",left,right,t,bootstrap=confirm,reward_ticks=diff,lots=cell.lots)
                both = (volume[mask,i,k]>0)&(volume[mask,j,k]>0)
                data["reward_clock_profile"].append(dict(spec_row(cell,p,denominator=eligible),contrast=f"{left} minus {right}",
                    time_seconds=int(t),mean_remaining_lot_difference=float(dv[:,k].mean()),
                    both_active_seeds=int(both.sum()),
                    mean_inventory_delta_when_both_active=float(dv[both,k].mean()) if both.any() else None,
                    **moment))
    first_boundary = cell.schedule[0]//DT
    ranges = [(0,30),(30,60),(60,90),(90,120),(120,145),(145,150),
              (0,cell.schedule[0]),(cell.schedule[0],150)]
    for idx,(lo,hi) in enumerate(ranges):
        tier = "adjacent clock window" if idx<6 else "split at first reversal time, before its same-timestamp event"
        change = cum[:,:,hi//DT]-cum[:,:,lo//DT]
        for left,right in CLOCK_PAIRS:
            i,j = ID[left],ID[right]
            pair = change[:,i]-change[:,j]
            data["reward_phase_analysis"].append(dict(spec_row(cell,"ALL"),analysis="common clock",
                window_family=tier,phase=f"{lo} to {hi} s",start_seconds=lo,end_seconds=hi,contrast=f"{left} minus {right}",
                **summary(pair/cell.lots,cell.key,"clockwindow",lo,hi,left,right,reward_ticks=pair,lots=cell.lots)))

    step_t = s["time"][valid].astype(int)
    recent = s["recent_reversal"][valid]
    phase = np.where(recent<0,0,np.where(step_t-recent<=15,3,4))
    crossing = np.zeros(len(step_t),dtype=bool)
    for number,t in enumerate(cell.schedule):
        reaches = e["executed_reversals"][ni,pi]>number
        inside = (step_t<=t)&((t<after)|((t==after)&(s["volume_after"][valid]==0)))
        this = reaches & inside
        require(not (crossing & this).any(),"Multiple reversals in one archived transition.")
        phase[this] = 1 if number==0 else 2
        crossing |= this
    is_liquidation = e["native_terminal_liquidation"][ni,pi] & (di==STEPS-1)
    phase[is_liquidation]=5
    by = np.zeros((*e.shape,len(TIME_BUCKETS)),dtype=np.int64)
    exposure = np.zeros_like(by)
    np.add.at(by,(ni,pi,phase),native_ticks)
    np.add.at(exposure,(ni,pi,phase),1)
    require(np.array_equal(by.sum(axis=-1),total),"Native event-epoch accounting does not sum to episode reward.")
    for k,name in enumerate(TIME_BUCKETS):
        for left,right in CLOCK_PAIRS:
            i,j = ID[left],ID[right]
            pair = by[:,i,k]-by[:,j,k]
            data["reward_phase_analysis"].append(dict(spec_row(cell,"ALL"),analysis="each policy's native event epochs",
                window_family="mutually exclusive per policy",phase=name,contrast=f"{left} minus {right}",
                left_exposed_episodes=int((exposure[:,i,k]>0).sum()),right_exposed_episodes=int((exposure[:,j,k]>0).sum()),
                left_mean_reward_per_all_seeds=float(by[:,i,k].mean()/cell.lots),
                right_mean_reward_per_all_seeds=float(by[:,j,k].mean()/cell.lots),
                **summary(pair/cell.lots,cell.key,"eventwindow",k,left,right,reward_ticks=pair,lots=cell.lots)))
    require((cum[:,:,first_boundary] == cum[:,:,cell.schedule[0]//DT]).all(),"Pre-event boundary mismatch.")
    return volume,terminal_window


def trace_arrays(cell, policy):
    k = ID[policy]
    ep, s = cell.e[:,k], cell.s[:,k]
    v = cell.valid[:,k]
    expert, recent = s["expert"],s["recent_reversal"]
    before = np.column_stack((expert[:,0],expert[:,:-1]))
    ranked = v.copy()
    ranked[:,0]=False
    switched = ranked & (expert!=before)
    nominated = s["nomination"]
    prior_pending = np.column_stack((np.full(N,-1,dtype=int),s["pending"][:,:-1]))
    challenger = ranked & (nominated!=before)
    confirmed = challenger & (nominated==prior_pending)
    pending = np.where(challenger & ~confirmed,nominated,-1)
    expected = np.where(confirmed,nominated,before)
    require(np.array_equal(confirmed,switched) and np.array_equal(expert[v],expected[v])
            and np.array_equal(s["pending"][v],pending[v])
            and np.array_equal(s["pending_count"][v],(pending[v]!=-1).astype(np.uint8))
            and np.array_equal(nominated[:,0],expert[:,0]), f"Hysteresis rederivation differs for {cell.key}/{policy}.")
    last = np.maximum.accumulate(np.where(switched,np.arange(STEPS),-1),axis=1)
    prev = np.column_stack((np.full(N,-1),last[:,:-1]))
    prev_recent = np.take_along_axis(recent,np.maximum(prev,0),axis=1)
    repeated = switched & (prev>=0) & (prev_recent==recent)
    time = s["time"].astype(int)
    elapsed = time-recent
    context = np.where(recent<0,0,np.searchsorted([5,15,30,45],elapsed,side="left")+1)
    target = np.where(s["buy"],1,2)
    return dict(ep=ep,s=s,v=v,before=before,switched=switched,above=ranked,repeat=repeated,target=target,
                nominated=nominated,different=challenger,previous=prev,elapsed=elapsed,context=context,time=time,
                carry_across_reversal=switched & (recent!=np.column_stack((recent[:,0],recent[:,:-1]))))


def switching_tables(cell,data,published):
    traces={}
    for name in HYBRIDS:
        t = trace_arrays(cell,name)
        traces[name]=t
        e,s,v,ex,sw,rp = (t[k] for k in ("ep","s","v","target","switched","repeat"))
        expert = s["expert"]
        wrong = sw & (expert!=ex) & (expert!=0)
        correct = sw & (expert==ex)
        dwell = np.where(v,s["next_time"]-s["time"],0.)
        require(np.allclose(dwell.sum(axis=1),e["completion_seconds"],rtol=0,atol=1e-10),"Expert dwell times do not cover episode duration.")
        total_reversals = int(e["executed_reversals"].sum())
        reference = published[name]
        counts = dict(confirmed_switches=int(sw.sum()),repeat_switches_within_regime=int(rp.sum()),
                      correct_regime_matched_switches=int(correct.sum()),wrong_specialist_switches=int(wrong.sum()),
                      executed=total_reversals, requested=N*len(cell.schedule),censored=N*len(cell.schedule)-total_reversals)
        require(all(count==reference.get(key,0) for key,count in counts.items())
                and counts["confirmed_switches"]==cell.evidence[f"{name} recorded switches"]
                and counts["repeat_switches_within_regime"]==cell.evidence[f"{name} recorded repeats"],
                f"Switching results differ from independent archives/published diagnostics for {cell.key}/{name}")
        for pop,mask in population(cell).items():
            view = mask[:,None]
            switches = int((sw&view).sum())
            eligible = int((t["above"]&view).sum())
            elapsed_seconds = float(dwell[mask].sum())
            obs = int((v&view).sum())
            true_turns = int(e["executed_reversals"][mask].sum())
            referrals = t["nominated"]
            false_nom = v & view & (referrals!=0) & (referrals!=ex)
            temporal_wrong = false_nom & t["above"]
            row = dict(spec_row(cell,pop,denominator=int(mask.sum())),policy=name,n=int(mask.sum()),
                       requested_switches=int(mask.sum())*len(cell.schedule),executed_reversals=true_turns,
                       censored_reversals=int(mask.sum())*len(cell.schedule)-true_turns,decision_rows=obs,
                       eligible_post_reset_decisions=eligible,realized_episode_seconds=elapsed_seconds,
                       episodes_with_switch=int((sw.any(axis=1)&mask).sum()),confirmed_switches=switches,
                       repeated_switches=int((rp&view).sum()),correct_specialist_switches=int((correct&view).sum()),
                       incorrect_specialist_switches=int((wrong&view).sum()), switches_to_G=int((sw&view&(expert==0)).sum()),
                       before_observed_reversal=int((sw&view&(s["recent_reversal"]<0)).sum()),
                       after_observed_reversal=int((sw&view&(s["recent_reversal"]>=0)).sum()),
                       wrong_specialist_nominations=int(false_nom.sum()),later_wrong_specialist_nominations=int(temporal_wrong.sum()),
                       later_binary_errors=int((t["above"]&view&((s["probability_buy"]>=.5)!=s["buy"])).sum()),
                       later_G_nominations=int((t["above"]&view&(referrals==0)).sum()),
                       differing_expert_proposals=int((t["different"]&view).sum()),
                       pending_confirmation_decisions=int((v&view&(s["pending_count"]==1)).sum()),
                       confirmations_with_nomination_carried_across_reversal=int((t["carry_across_reversal"]&view).sum()),
                       switch_rate_per_100_later_decisions=100*switches/eligible if eligible else None,
                       switch_rate_per_100_episode_seconds=100*switches/elapsed_seconds if elapsed_seconds else None,
                       switch_rate_per_executed_reversal=switches/true_turns if true_turns else None)
            for k,expert_name in enumerate(NAME):
                row[f"decision_count_{expert_name}"]=int((v&view&(expert==k)).sum())
                row[f"dwell_seconds_{expert_name}"]=float(dwell[view&(expert==k)].sum())
            data["switching_counts"].append(row)
            for exposure in range(len(cell.schedule)+1):
                group=mask&(e["executed_reversals"]==exposure)
                den=int(t["above"][group].sum())
                sw_n=int(sw[group].sum())
                seconds=float(dwell[group].sum())
                data["switching_opportunities"].append(dict(spec_row(cell,pop,denominator=int(mask.sum())),policy=name,
                    exposure=exposure,n=int(group.sum()),eligible_decisions=den,seconds=seconds,confirmed_switches=sw_n,
                    repeats=int(rp[group].sum()),per_100_decisions=100*sw_n/den if den else None,
                    per_100_seconds=100*sw_n/seconds if seconds else None))
        for a,origin in enumerate(NAME):
            for b,destination in enumerate(NAME):
                if a==b:
                    continue
                for label,truth in (("ALL",None),("BUY",True),("SELL",False)):
                    risk=t["above"]&(t["before"]==a)
                    if truth is not None:
                        risk &= s["buy"]==truth
                    for epoch,ctx in [(-1,"ALL"),*enumerate(TRANS_CONTEXTS)]:
                        at_risk=risk if epoch<0 else risk&(t["context"]==epoch)
                        event=sw&at_risk&(expert==b)
                        n=int(event.sum())
                        fraction=s["volume_before"][event]/cell.lots
                        origin_to_confirmation = (t["nominated"]==b)&at_risk
                        prev=t["previous"][event]
                        times=t["time"][event]
                        intervals=(times[prev>=0]-prev[prev>=0]*DT)
                        visible=t["elapsed"][event&(s["recent_reversal"]>=0)]
                        life=np.broadcast_to(e["completion_seconds"][:,None],v.shape)[event]
                        row=dict(spec_row(cell,f"{label} visible regime / {ctx}",unit="eligible decision",denominator=int(at_risk.sum())),
                                 policy=name,source_expert=origin,destination_expert=destination,n=n,
                                 candidate_nominations=int(origin_to_confirmation.sum()),
                                 rate_per_100_origin_decisions=100*n/at_risk.sum() if at_risk.any() else None,
                                 repeated=int((event&rp).sum()),t135_or_later=int((times>=135).sum()),
                                 within_15s_of_completion=int(((life-times)<=15).sum()),
                                 in_liquidating_episode=int((event&e["native_terminal_liquidation"][:,None]).sum()),
                                 high_remaining_inventory_half_or_more=int((fraction>=.5).sum()),
                                 median_seconds_since_executed_observed_reversal=float(np.median(visible)) if visible.size else None,
                                 median_seconds_between_switches=float(np.median(intervals)) if intervals.size else None,
                                 median_decision_time_seconds=float(np.median(times)) if n else None,
                                 mean_remaining_lots=float(s["volume_before"][event].mean()) if n else None,
                                 median_remaining_fraction=float(np.median(fraction)) if n else None)
                        data["switching_transition_matrix"].append(row)
    return traces


def standardize(cell,data,scope,mask0,mask1,keys,gap):
    # Overlap weighting for two disjoint groups. Outcomes remain matched arm differences within each seed.
    active=mask0|mask1
    joined=np.column_stack(keys)
    ids=np.unique(joined,axis=0,return_inverse=True)[1]
    cells=[]
    for level in np.unique(ids[active]):
        sub=(ids==level)
        a,b=mask0&sub,mask1&sub
        n0,n1=int(a.sum()),int(b.sum())
        if not (n0 and n1):
            continue
        w=n0*n1/(n0+n1)
        left,right=float(gap[a].mean()),float(gap[b].mean())
        stratum=joined[np.flatnonzero(sub)[0]].tolist()
        cells.append((n0,n1,w,left,right))
        data["switching_strata"].append(dict(spec_row(cell,scope),stratum="/".join(map(str,stratum)),base_seeds=n0,
                    contrast_seeds=n1,overlap_weight=w,base_mean=left,contrast_mean=right,within_stratum_difference=right-left))
    weight=sum(x[2] for x in cells)
    average=lambda idx: sum(x[2]*x[idx] for x in cells)/weight if weight else None
    first,second=average(3),average(4)
    data["switching_overlap_adjustment"].append(dict(spec_row(cell,scope),conditioning=
         "Initial regime, Hybrid realized reversals, Hybrid duration bands of 30 seconds, Hybrid decision-count bands of six decisions, Hybrid remaining fraction at 30 s (0 or thirds). Repeat comparison additionally stratifies by 2, 3, or 4+ switches.",
         candidate_base_seeds=int(mask0.sum()),candidate_contrast_seeds=int(mask1.sum()),common_strata=len(cells),
         supported_base_seeds=sum(x[0] for x in cells),supported_contrast_seeds=sum(x[1] for x in cells),
         base_weighted_mean_gap=first,contrast_weighted_mean_gap=second,difference=second-first if weight else None))


def switch_associations(cell,data,trace,vol):
    r=cell.e["reward"]
    iu=ticks(r,cell.lots)
    gap=r[:,H]-r[:,G]
    sw=trace["switched"].sum(axis=1)
    repeated=trace["repeat"].any(axis=1)
    ep=trace["ep"]
    for pop,base in population(cell).items():
        for tag,group in (
            ("zero switches",sw==0),("one switch",sw==1),("two switches",sw==2),("three or more",sw>=3),
            ("at least one repeat",repeated),("two or more, no repeat",(sw>=2)&~repeated),
            ("two or more, with repeat",(sw>=2)&repeated)):
            mask=base&group
            n=int(mask.sum())
            data["switching_reward_associations"].append(dict(spec_row(cell,pop,denominator=int(base.sum())),group=tag,
                mean_hybrid_reward=float(r[mask,H].mean()) if n else None,mean_g_reward=float(r[mask,G].mean()) if n else None,
                mean_hybrid_completion=float(ep["completion_seconds"][mask].mean()) if n else None,
                mean_g_completion=float(cell.e["completion_seconds"][mask,G].mean()) if n else None,
                mean_hybrid_executed_reversals=float(ep["executed_reversals"][mask].mean()) if n else None,
                mean_hybrid_decisions=float(ep["decisions"][mask].mean()) if n else None,
                mean_inventory_at_30s_lots=float(vol[mask,H,6].mean()) if n else None,
                **summary(gap[mask],cell.key,"switch_count",pop,tag,reward_ticks=iu[mask,H]-iu[mask,G],lots=cell.lots)))
    remainder=(vol[:,H,6]*3+cell.lots-1)//cell.lots
    keys=(cell.initial_buy.astype(int),ep["executed_reversals"],np.searchsorted(UPPER,ep["completion_seconds"],side="left"),
          (ep["decisions"]-1)//6,remainder)
    standardize(cell,data,"1+ vs zero (common strata)",sw==0,sw>=1,keys,gap)
    standardize(cell,data,"3+ vs zero (common strata)",sw==0,sw>=3,keys,gap)
    standardize(cell,data,"repeat vs no repeat, at least two switches", (sw>=2)&~repeated,(sw>=2)&repeated,(*keys,np.minimum(sw,4)),gap)


def recognition(cell,data,trace,published):
    ep,s,v,sw,target = (trace[name] for name in ("ep","s","v","switched","target"))
    direction_correct=(s["probability_buy"]>=.5)==s["buy"]
    chosen=s["expert"]
    true_specialist=chosen==target
    guess_specialist=s["nomination"]==target
    eligible=trace["above"]
    other=cell.s[:,G]
    g_active=cell.valid[:,G]
    r=cell.e["reward"]
    raw_gap=r[:,H]-r[:,G]
    iu=ticks(r,cell.lots)
    step_delta=s["reward"]-other["reward"]
    definitions=[
        ("decision","correct binary / matching active specialist",eligible&direction_correct&true_specialist),
        ("decision","correct binary / matching active F",eligible&direction_correct&true_specialist&(chosen==1)),
        ("decision","correct binary / matching active A",eligible&direction_correct&true_specialist&(chosen==2)),
        ("decision","correct binary / active G",eligible&direction_correct&(chosen==0)),
        ("decision","correct binary / opposite active specialist",eligible&direction_correct&~true_specialist&(chosen!=0)),
        ("decision","incorrect binary / matching active specialist",eligible&~direction_correct&true_specialist),
        ("decision","incorrect binary / active G",eligible&~direction_correct&(chosen==0)),
        ("decision","incorrect binary / opposite active specialist",eligible&~direction_correct&~true_specialist&(chosen!=0)),
        ("decision","correct specialist nomination / pending different expert",eligible&guess_specialist&~true_specialist&(s["pending_count"]!=0)),
        ("decision","repeat switch",trace["repeat"]),
        ("decision","G nominee (abstention)",eligible&(s["nomination"]==0)),
    ]
    count_post=eligible.sum(axis=1)
    definitions.extend([
        ("episode","at least one later decision; all later binary labels correct",(count_post>0)&~(eligible&~direction_correct).any(axis=1)),
        ("episode","at least one later decision; at least one binary error",(eligible&~direction_correct).any(axis=1)),
        ("episode","at least one later specialist decision; every later specialist assignment correct",
         (eligible&(chosen!=0)).any(axis=1)&~(eligible&(chosen!=0)&~true_specialist).any(axis=1)),
        ("episode","at least one later decision / always G after reset",(count_post>0)&~(eligible&(chosen!=0)).any(axis=1)),
        ("episode","every decision active on correct specialist",(v&~true_specialist).sum(axis=1)==0),
    ])
    for level,name,group in definitions:
        mask=group.any(axis=1) if level=="decision" else group
        retained=int(mask.sum())
        row=dict(spec_row(cell,"ALL",denominator=N),group=name,event_level=level,represented_seeds=retained,
                 events=int(group.sum()),share_of_all_matched_seeds=retained/N,
                 mean_hybrid_reward=float(r[mask,H].mean()) if retained else None,mean_g_reward=float(r[mask,G].mean()) if retained else None)
        if level=="decision" and group.any():
            count=group.sum(axis=1)
            both=group&g_active
            present=(both.sum(axis=1)>0)
            row.update(eligible_event_denominator=int(eligible.sum()),
                       mean_same_interval_gap_equal_seed_weight=float(((step_delta*group).sum(axis=1)[mask]/count[mask]).mean()),
                       both_active_event_count=int(both.sum()),both_active_seed_count=int(present.sum()),
                       mean_same_interval_gap_both_active_equal_seed_weight=float(
                           ((step_delta*both).sum(axis=1)[present]/both.sum(axis=1)[present]).mean()) if present.any() else None)
        data["regime_recognition_vs_reward"].append(dict(row,
            **summary(raw_gap[mask],cell.key,"recognition",level,name,reward_ticks=iu[mask,H]-iu[mask,G],lots=cell.lots)))
    # Distinguish an executed reversal from one that the policy had time to observe and confirm.
    counts=defaultdict(lambda:np.zeros(N,dtype=np.int8))
    delays=defaultdict(list)
    valid_opportunities=missed=0
    for number,event in enumerate(cell.schedule):
        post=v&(s["recent_reversal"]==event)
        after=post.sum(axis=1)
        executed=ep["executed_reversals"]>number
        require(not (post.any(axis=1)&~executed).any(),"Observed reversal was never executed.")
        missing=STEPS
        first=np.min(np.where(post,np.arange(STEPS),missing),axis=1)
        nomin=np.min(np.where(post&guess_specialist,np.arange(STEPS),missing),axis=1)
        confirms=np.min(np.where(post&sw&true_specialist,np.arange(STEPS),missing),axis=1)
        visible=after>0
        safe_idx=np.minimum(first,STEPS-1)
        pdir=np.arange(N)
        needed=visible&(trace["before"][pdir,safe_idx]!=target[pdir,safe_idx])
        sufficient=needed&(after>=2)
        valid_opportunities+=int(sufficient.sum())
        missed+=int((sufficient&(confirms==missing)).sum())
        phases=(
            ("censored before event",~executed),("executed, no later observation",executed&~visible),
            ("already on new specialist at first post-event decision",visible&~needed),
            ("needed switch with fewer than two observations",needed&(after<2)),
            ("confirmed within first two post-event observations",sufficient&(confirms<=first+1)),
            ("confirmed after first two post-event observations",sufficient&(confirms>first+1)&(confirms<missing)),
            ("missed despite correct specialist nomination",sufficient&(confirms==missing)&(nomin<missing)),
            ("missed with no correct specialist nomination",sufficient&(confirms==missing)&(nomin==missing)))
        require(np.array_equal(sum(mask.astype(int) for _,mask in phases),np.ones(N,dtype=int)),"Invalid adaptation partition.")
        for name,mask in phases:
            counts[name]+=mask
            for key,hit in (("nomination",nomin),("confirmation",confirms)):
                delays[name,key].extend((hit[mask&(hit<missing)]*DT-event).tolist())
    reference=published["Hybrid-5s"]["confirmations_on_sufficient_opportunities"]
    require(reference["N"]==valid_opportunities and reference["missed"]==missed,"Reconstructed adaptation opportunities differ.")
    for name,times in counts.items():
        mask=times>0
        nominal,confirmed=delays[name,"nomination"],delays[name,"confirmation"]
        data["regime_recognition_vs_reward"].append(dict(spec_row(cell,"ALL"),group=name,event_level="requested reversal",
            represented_seeds=int(mask.sum()),events=int(times.sum()),share_of_all_matched_seeds=float(mask.mean()),
            eligible_event_denominator=N*len(cell.schedule),
            median_nomination_delay_seconds=float(np.median(nominal)) if nominal else None,
            median_confirmation_delay_seconds=float(np.median(confirmed)) if confirmed else None,
            **summary(raw_gap[mask],cell.key,"adaptation",name,reward_ticks=iu[mask,H]-iu[mask,G],lots=cell.lots)))

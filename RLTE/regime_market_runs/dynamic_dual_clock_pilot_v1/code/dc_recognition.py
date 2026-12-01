"""Causal classifier replays, timing diagnostics and matched boundary comparisons."""
import numpy as np
from sklearn.metrics import roc_auc_score

from dc_features import CompactHistory, frozen5
from dc_io import B15, B5, BLOCKS, DUAL, G15, G5, HORIZON, MATCHES, POLICIES, PRACTICAL, require
from dc_models import history15
from dc_store import episode_arrays, samebytes


def pair_bits(a,b):
    return samebytes(np.asarray(a,dtype="<f8"),np.asarray(b,dtype="<f8"))


def average(x):
    return float(np.mean(x)) if len(x) else None


def median(x):
    return float(np.median(x)) if len(x) else None


def stratification(r):
    dt=r["time"].astype(int)-r["last_reversal"].astype(int)
    observed=r["time"]>0
    reversal=observed&(r["last_reversal"]>=0)&(dt>0)
    soon=reversal&(dt<=15)
    return {"all_temporal":observed,"post_any_executed_turn":reversal,"first_15s_after_turn":soon}


def seed_interval(bootstrap,ep,weights,eligible):
    per_seed=np.bincount(ep//len(POLICIES),weights=weights,minlength=MATCHES)
    ticks=np.bincount(ep//len(POLICIES),weights=eligible,minlength=MATCHES)
    mass=bootstrap.counts@ticks
    draws=(bootstrap.counts@per_seed)[mass>0]/mass[mass>0]
    if not len(draws):
        return None,None
    q=np.quantile(draws,[.025,.975])
    return float(q[0]),float(q[1])


def scoring_summary(r,bootstrap):
    n=len(r)
    p=r["p_buy"]
    y=r["buy"]
    pred=p>=.5
    buy=int(y.sum())
    sell=n-buy
    match=pred==y
    lo,hi=seed_interval(bootstrap,r["episode"],match,np.ones(n,dtype=float))
    return dict(ticks=n,distinct_seeds=len(np.unique(r["episode"]//len(POLICIES))),buy_ticks=buy,sell_ticks=sell,
        correct=int(match.sum()),wrong=int((~match).sum()),accuracy=average(match),
        accuracy_marginal_ci95_low=lo,accuracy_marginal_ci95_high=hi,
        auc=float(roc_auc_score(y,p)) if buy and sell else None,brier=average((p-y)**2),
        BUY_recall=average(pred[y]),SELL_recall=average(~pred[~y]),
        prediction_scope="Temporal only; Static reset excluded; decision-pooled description; seed-resampled accuracy interval")


def replay_cell(lot,scenario,data,models,bootstrap,experts):
    e,d,x,r,k=(data[z] for z in ("episodes","decisions","expert_observations","router","events"))
    starts,lengths,by_episode,_=episode_arrays(e)
    tape=np.r_[0,np.cumsum(np.bincount(r["episode"],minlength=len(e)))]
    event=np.r_[0,np.cumsum(np.bincount(k["episode"],minlength=len(e)))]
    sidecar=data["static_features"]
    temporals=[]
    boundaries=[]
    offline=[]
    delays=[]
    observations=[]
    evidence={"continuous_later_router_scores":0,"boundary_only_temporal_scores":0,"reset_parities":0,
              "online_probability_replays":0,"dual_boundaries_same_nomination_and_action":0,
              "saved_intermediate_inference_calls":0}
    for j,ep in enumerate(e):
        policy=POLICIES[ep["policy"]]
        if policy not in PRACTICAL:
            continue
        sl=slice(starts[j],starts[j]+lengths[j])
        steps,full=d[sl],x[sl]
        route=r[tape[j]:tape[j+1]]
        turns=k[event[j]:event[j+1]]
        seed=int(ep["seed"])
        frozen_logits=models.temporal5[lot] if policy!=B15 else models.temporal15[lot]
        live=history15(lot) if policy==B15 else frozen5.History(lot) if policy==B5 else CompactHistory(lot)
        h15=history15(lot) if policy==DUAL else None
        deferred=CompactHistory(lot) if policy==DUAL else None
        step=0
        for u,row in enumerate(route):
            t=int(row["time"])
            if policy==DUAL:
                z=live.observe(row["compact_obs"])[frozen_logits.window]
                later=deferred.observe(row["compact_obs"])[frozen_logits.window]
                require(samebytes(z,later),"Skipping probability inference changed the independent rolling history.")
            elif policy==B15:
                z=live.observe(full[u])
            else:
                z=live.observe(full[u])[frozen_logits.window]
            require(samebytes(z,row["temporal_features"]),"Frozen Temporal replay disagrees with captured features.")
            p=float(models.static[lot].predict(sidecar[j])[2] if t==0 else frozen_logits.probability(z))
            require(pair_bits(p,row["p_buy"]),"Original frozen model replay changed its archived probability.")
            evidence["online_probability_replays"]+=1
            if t==0:
                evidence["reset_parities"]+=1
            if policy!=DUAL:
                continue
            if t>0:
                evidence["continuous_later_router_scores"]+=1
            if not row["boundary"]:
                evidence["saved_intermediate_inference_calls"]+=1
                continue
            original_features=h15.observe(full[step])
            action=steps[step]
            step+=1
            if t==0:
                continue
            p5=float(frozen_logits.probability(later))
            p15=float(models.temporal15[lot].probability(original_features))
            nomination=1 if p5>=.5 else 2
            infer=experts.expert_action(lot,"F" if nomination==1 else "A",full[step-1])
            require(pair_bits(p,p5) and nomination==action["expert"]==row["nomination"]
                    and action["time"]==t and row["activation_time"]==t and samebytes(infer,action["action"]),
                    "Continuous and boundary-only scores differ in specialist or exact native expert action.")
            evidence["boundary_only_temporal_scores"]+=1
            evidence["dual_boundaries_same_nomination_and_action"]+=1
            y=bool(row["buy"])
            start=max(0,u-2)
            earlier=route[start:u]
            same_regime=(earlier["last_reversal"]==row["last_reversal"])&(~earlier["boundary"])
            informed=(earlier["p_buy"]>=.5)==y
            intermediates=int(same_regime.sum())
            correct_earlier=bool((informed&same_regime).any())
            p5_correct=(p5>=.5)==y
            p15_correct=(p15>=.5)==y
            delay=None if row["last_reversal"]<0 else int(t-row["last_reversal"])
            offline.append(dict(inventory=lot,scenario=scenario,seed=seed,time_s=t,buy=y,remaining_lots=int(row["remaining"]),
                last_reversal_s=int(row["last_reversal"]),seconds_since_reversal=delay,
                temporal5_p_buy=p5,temporal15_p_buy=p15,temporal5_correct=p5_correct,temporal15_correct=p15_correct,
                nomination5="F" if p5>=.5 else "A",nomination15="F" if p15>=.5 else "A",
                actual_executing_expert="F" if action["expert"]==1 else "A",
                intervening_5s_rows_in_current_regime=intermediates,any_earlier_correct_nomination_in_current_regime=correct_earlier,
                correct_earlier_nomination_overwritten=correct_earlier and not p5_correct,cohort_policy=DUAL))
        for i,turn in enumerate(turns):
            t=int(turn["effective_seconds"])
            stop=int(turns["effective_seconds"][i+1]) if i+1<len(turns) else HORIZON
            router=(route["time"]>t)&(route["time"]<=stop)
            execution=(steps["time"]>t)&(steps["time"]<=stop)
            target=1 if turn["after_buy"] else 2
            nom=route["time"][router&(route["nomination"]==target)]
            correct=steps["time"][execution&(steps["expert"]==target)]
            first_nom=int(nom[0])-t if len(nom) else None
            first_exec=int(correct[0])-t if len(correct) else None
            require(first_exec is None or (first_nom is not None and first_nom<=first_exec),
                    "Correct execution occurred before causal recognition.")
            delays.append(dict(inventory=lot,scenario=scenario,policy=policy,seed=seed,actual_reversal_seconds=t,
                direction="SELL→BUY" if turn["after_buy"] else "BUY→SELL",
                next_actual_turn_or_horizon_s=stop,completed_s=float(ep["completion_seconds"]),
                observed_router_ticks=int(router.sum()),observed_execution_boundaries=int(execution.sum()),
                first_correct_nomination_delay_s=first_nom,first_correct_execution_delay_s=first_exec,
                nomination_before_vs_execution_latency_s=first_exec-first_nom if first_exec is not None else None,
                no_causal_nomination_opportunity=not router.any(),no_execution_opportunity=not execution.any()))
    for p in PRACTICAL:
        rr=r[e["policy"][r["episode"]]==POLICIES.index(p)]
        for tag,mask in stratification(rr).items():
            for scope,use in (("all_nomination_ticks",mask),("execution_boundaries",mask&rr["boundary"])):
                summary=scoring_summary(rr[use],bootstrap)
                temporals.append(dict(inventory=lot,scenario=scenario,architecture=p,period=tag,scope=scope,**summary))
    for idx,p in enumerate(POLICIES):
        ep=e["policy"][by_episode]==idx
        native=d[ep]
        indices=by_episode[ep]
        for period,mask in (("all_native_execution_including_static",np.ones(len(native),dtype=bool)),
                            ("later_excludes_static",native["time"]>0),
                            ("first_15s_after_turn",(native["recent_reversal"]>=0)&
                             (native["time"].astype(int)-native["recent_reversal"]<=15))):
            branch=native[mask]
            row_ids=indices[mask]
            always=p in (G15,G5)
            yes=(branch["expert"]==np.where(branch["buy"],1,2)) if not always else np.zeros(len(branch),dtype=bool)
            wrong=~yes if not always else np.zeros(len(branch),dtype=bool)
            rem=branch["volume_before"][wrong]
            route_count=int(mask.sum())
            lo,hi=seed_interval(bootstrap,row_ids,yes,np.ones(len(branch),dtype=float)) if not always else (None,None)
            prob=branch["probability_buy"]
            classify_correct=(prob>=.5)==branch["buy"]
            if p in PRACTICAL:
                require(np.array_equal(yes,classify_correct),"At an execution boundary the latest binary route did not activate its nomination.")
            boundaries.append(dict(inventory=lot,scenario=scenario,policy=p,period=period,execution_boundaries=route_count,
                seeds_with_boundary=len(np.unique(row_ids//len(POLICIES))),
                temporal_direction_accuracy=average(classify_correct) if p in PRACTICAL and period!="all_native_execution_including_static" else None,
                correct_specialist=int(yes.sum()),wrong_specialist=int(wrong.sum()),generalist=int((branch["expert"]==0).sum()),
                active_specialist_accuracy=average(yes) if not always else None,accuracy_marginal_ci95_low=lo,accuracy_marginal_ci95_high=hi,
                wrong_specialist_rate=average(wrong) if not always else None,wrong_specialist_mean_remaining_lots=average(rem),
                wrong_specialist_median_remaining_lots=median(rem),wrong_specialist_mean_remaining_fraction=average(rem/lot),
                BUY_active_fidelity=average(yes[branch["buy"]]) if not always else None,
                SELL_active_fidelity=average(yes[~branch["buy"]]) if not always else None))
    summary=offline_metrics(lot,scenario,offline,bootstrap)
    reversal=delay_metrics(lot,scenario,delays)
    return dict(temporal=temporals,boundaries=boundaries,offline=offline,offline_summary=summary,events=delays,
                delays_summary=reversal,evidence=evidence)


def offline_metrics(lot,scenario,rows,bootstrap):
    result=[]
    for name in ("all_temporal","post_any_executed_turn","first_15s_after_turn"):
        selected=[v for v in rows if name=="all_temporal" or
                  (v["seconds_since_reversal"] is not None and
                   (name=="post_any_executed_turn" or v["seconds_since_reversal"]<=15))]
        y=np.array([v["buy"] for v in selected],dtype=bool)
        p5=np.array([v["temporal5_p_buy"] for v in selected])
        p15=np.array([v["temporal15_p_buy"] for v in selected])
        seed_idx=np.array([v["seed"] for v in selected],dtype=np.int64)
        # The local seed roster is a contiguous, preverified block held fixed for
        # every condition. Leave seeds without a relevant boundary in the draw.
        seed_idx-=BLOCKS["evaluation"]["start"]
        require((seed_idx>=0).all() and (seed_idx<MATCHES).all(),"Offline boundary classifier rows are outside approved seeds.")
        a=(p5>=.5)==y
        b=(p15>=.5)==y
        both=p5.size and len(np.unique(y))==2
        diff=a.astype(float)-b.astype(float)
        lo,hi=seed_interval(bootstrap,seed_idx*len(POLICIES),diff,np.ones(len(seed_idx),dtype=float))
        result.append(dict(inventory=lot,scenario=scenario,period=name,matched_boundary_ticks=len(y),distinct_seeds=len(np.unique(seed_idx)),
            buy_ticks=int(y.sum()),sell_ticks=int((~y).sum()),temporal5_accuracy=average(a),temporal15_accuracy=average(b),
            accuracy_difference=average(diff),difference_ci95_low=lo,difference_ci95_high=hi,
            temporal5_auc=float(roc_auc_score(y,p5)) if both else None,temporal15_auc=float(roc_auc_score(y,p15)) if both else None,
            temporal5_BUY_recall=average(a[y]),temporal15_BUY_recall=average(b[y]),
            temporal5_SELL_recall=average(a[~y]),temporal15_SELL_recall=average(b[~y]),
            only_temporal5_correct=int((a&~b).sum()),only_temporal15_correct=int((b&~a).sum()),
            both_correct=int((a&b).sum()),both_wrong=int((~a&~b).sum()),
            only_temporal5_correct_with_current_regime_intermediate_rows=sum(v["temporal5_correct"] and not v["temporal15_correct"]
                      and v["intervening_5s_rows_in_current_regime"]>0 for v in selected),
            earlier_correct_nomination_overwritten=sum(v["correct_earlier_nomination_overwritten"] for v in selected),
            inference_scope="same observed DualClock trajectory and native boundary, seed bootstrap on accuracy difference; model plus history comparison"))
    return result


def delay_metrics(lot,scenario,events):
    out=[]
    for policy in PRACTICAL:
        for direction in ("ALL","BUY→SELL","SELL→BUY"):
            group=[r for r in events if r["policy"]==policy and direction in ("ALL",r["direction"])]
            a=[r["first_correct_nomination_delay_s"] for r in group if r["first_correct_nomination_delay_s"] is not None]
            b=[r["first_correct_execution_delay_s"] for r in group if r["first_correct_execution_delay_s"] is not None]
            duration=[r["nomination_before_vs_execution_latency_s"] for r in group if r["nomination_before_vs_execution_latency_s"] is not None]
            n_nom=sum(r["observed_router_ticks"]>0 for r in group)
            n_exec=sum(r["observed_execution_boundaries"]>0 for r in group)
            out.append(dict(inventory=lot,scenario=scenario,policy=policy,direction=direction,executed_reversal_events=len(group),
                        events_with_router_opportunity=n_nom,events_with_execution_opportunity=n_exec,
                        right_censored_no_router_opportunity=len(group)-n_nom,right_censored_no_execution_opportunity=len(group)-n_exec,
                        correct_nominations=len(a),correct_executions=len(b),
                        correct_nomination_coverage=len(a)/n_nom if n_nom else None,correct_execution_coverage=len(b)/n_exec if n_exec else None,
                        conditional_median_nomination_delay_s=median(a),conditional_median_execution_delay_s=median(b),
                        conditional_mean_nomination_delay_s=average(a),conditional_mean_execution_delay_s=average(b),
                        earlier_correct_nomination_before_correct_execution=sum(x>0 for x in duration),
                        both_observed_delay_pairs=len(duration),median_nomination_lead_when_both_correct_s=median(duration)))
    return out


"""Matched whole-seed statistics and actual event-clock exposure summaries."""
from collections import defaultdict
from fractions import Fraction
import math

import numpy as np
from sklearn.metrics import roc_auc_score

from pilot_io import BINARY, BOOTSTRAPS, BOOT_SEED, CONTRASTS, HYBRID, POLICIES, SCENARIOS, require
from audit_data import ticks

GAP_NAMES = ("oracle_minus_g", "binary_minus_g", "oracle_minus_binary")
LABELS = ("SELL", "BUY")
EXPERTS = ("G", "F", "A")
FIXED = (HYBRID, BINARY)


def mean(x):
    return float(np.mean(x)) if len(x) else None


def med(x):
    return float(np.median(x)) if len(x) else None


def ratio(n, d):
    return float(n/d) if d else None


def reward_fields(x):
    return dict(mean_reward=float(x.mean()), sample_sd=float(x.std(ddof=1)) if len(x)>1 else None,
                median_reward=float(np.median(x)), p05_reward=float(np.quantile(x,.05)), minimum_reward=float(x.min()))


def resampling(n, population=0):
    require(n > 0, "Bootstrap requires at least one matched seed.")
    generator = np.random.default_rng(np.random.SeedSequence((BOOT_SEED,population)))
    return generator.integers(0,n,size=(BOOTSTRAPS,n),dtype=np.int16)


def boot(values, ids):
    # Chunking keeps all contrasts on the same drawn seeds without a large dense tensor.
    out = np.empty((len(ids),values.shape[1]))
    for lo in range(0,len(ids),512):
        ids_part = ids[lo:lo+512]
        out[lo:lo+len(ids_part)] = values[ids_part].mean(axis=1)
    return out


def paired(raw, integer, draws):
    lo, hi = np.quantile(draws,(.025,.975))
    q = max(1,math.ceil(len(raw)*.05))
    return dict(matched_seeds=len(raw), mean_difference=float(raw.mean()), sample_sd=float(raw.std(ddof=1)) if len(raw)>1 else None,
        median_difference=float(np.median(raw)), ci95_low=float(lo), ci95_high=float(hi),
        wins=int((integer>0).sum()), losses=int((integer<0).sum()), ties=int((integer==0).sum()),
        win_rate=float((integer>0).mean()), loss_rate=float((integer<0).mean()), tie_rate=float((integer==0).mean()),
        p05=float(np.quantile(raw,.05)), worst_5pct_mean=float(np.partition(raw,q-1)[:q].mean()), minimum=float(raw.min()),
        interval_type="exploratory raw percentile, whole initialization seed")


def reward_tables(meta, episodes, ids_by_population):
    truth = episodes["initial_buy"][:,0]
    rewards = episodes["reward"]
    native = ticks(rewards,meta["inventory"])
    ints = np.column_stack([native[:,a]-native[:,b] for a,b in CONTRASTS])
    raw = np.column_stack([rewards[:,a]-rewards[:,b] for a,b in CONTRASTS])
    require(np.array_equal(ints[:,1],ints[:,0]-ints[:,3]), "Practical advantage bridge failed at native integer ticks.")
    for g,b,o in rewards[:,(0,4,5)]:
        g,b,o = (Fraction.from_float(float(v)) for v in (g,b,o))
        require(b-g == (o-g)-(o-b), "Exact binary64 rational reward bridge failed.")
    bridge_rows = []
    for seed, s in zip(episodes["seed"][:,0],ints,strict=True):
        bridge_rows.append(dict(meta,seed=int(seed),oracle_minus_g_ticks=int(s[0]),binary_minus_g_ticks=int(s[1]),
                                oracle_minus_binary_ticks=int(s[3]),identity_holds=True))
    out, comparisons, advantage = [], [], None
    lot = meta["inventory"]
    for population, mask in (("ALL", np.ones(len(truth),dtype=bool)),("BUY",truth),("SELL",~truth)):
        n = int(mask.sum())
        if n == 0:
            continue
        draws = boot(ints[mask],ids_by_population[population])/lot
        mean_draws = boot(native[mask],ids_by_population[population])/lot
        for j,policy in enumerate(POLICIES):
            e=episodes[mask,j]
            lp,hp=map(float,np.quantile(mean_draws[:,j],(.025,.975)))
            out.append(dict(meta, policy=policy, initial_regime=population, episodes=n, ci95_mean_low=lp,
                            ci95_mean_high=hp, **reward_fields(e["reward"])))
        for j,(a,b) in enumerate(CONTRASTS):
            comparisons.append(dict(meta, initial_regime=population, candidate=POLICIES[a], comparator=POLICIES[b],
                bootstrap_replicates=BOOTSTRAPS, **paired(raw[mask,j],ints[mask,j],draws[:,j])))
        if population == "ALL":
            keep = (raw[:,0].mean() > 0) and (np.quantile(draws[:,0],.025) > 0)
            valid = draws[:,0] != 0
            rates = draws[valid,1]/draws[valid,0] if keep else np.array([])
            rec = dict(meta, matched_seeds=n, oracle_advantage_captured=float(raw[:,1].mean()/raw[:,0].mean()) if keep else None,
                capture_ci95_low=float(np.quantile(rates,.025)) if keep else None,
                capture_ci95_high=float(np.quantile(rates,.975)) if keep else None,
                capture_defined=bool(keep), capture_eligible_bootstrap_draws=int(valid.sum()) if keep else 0,
                max_display_bridge_roundoff=float(np.max(np.abs(raw[:,1] - (raw[:,0]-raw[:,3])))))
            for j,key in zip((0,1,3),GAP_NAMES,strict=True):
                rec[key] = float(raw[:,j].mean())
                rec[key+"_ci95_low"],rec[key+"_ci95_high"] = map(float,np.quantile(draws[:,j],(.025,.975)))
            advantage=rec
    return out,comparisons,advantage,bridge_rows


def matched_changes(lot, banks, ids):
    rows=[]
    from pilot_io import PERSISTENCE_PAIRS
    for high,low in PERSISTENCE_PAIRS:
        new,old=banks[lot,high],banks[lot,low]
        for label,name in ((0,"oracle_minus_g"),(1,"binary_minus_g"),(2,"oracle_minus_binary")):
            indices=((5,0),(4,0),(5,4))[label]
            a,b=indices
            delta = (new[:,a]-new[:,b])-(old[:,a]-old[:,b])
            exact = ticks(delta,lot)
            draws=boot(exact[:,None],ids)[:,0]/lot
            rows.append(dict(inventory=lot, candidate_scenario=high, comparator_scenario=low,
                             candidate_horizon_s=SCENARIOS[high][0], comparator_horizon_s=SCENARIOS[low][0],
                             paired_quantity=name, **paired(delta,exact,draws)))
    return rows


def classifier_metrics(p, buy):
    n=len(p)
    if n==0:
        return dict(classifier_decisions=0,buy_decisions=0,sell_decisions=0,auc=None,
                    accuracy=None,brier=None,buy_recall=None,sell_recall=None,tp=0,tn=0,fp=0,fn=0)
    predicted=p>=.5
    yes,no=int(buy.sum()),int((~buy).sum())
    tp,tn=int((predicted&buy).sum()),int((~predicted&~buy).sum())
    return dict(classifier_decisions=n,buy_decisions=yes,sell_decisions=no,
                auc=float(roc_auc_score(buy,p)) if yes and no else None,
                accuracy=(tp+tn)/n,brier=float(np.mean((p-buy)**2)),
                buy_recall=ratio(tp,yes),sell_recall=ratio(tn,no),tp=tp,tn=tn,fp=no-tn,fn=yes-tp)


class ConditionDiagnostics:
    def __init__(self, meta, steps):
        self.meta = meta
        self.steps = steps
        self.schedule = SCENARIOS[meta["scenario"]][1]
        self.data = defaultdict(list)
        self.by_policy = defaultdict(list)
        self.entry = defaultdict(list)
        self.truth = defaultdict(lambda: np.zeros((2,3),dtype=int))
        self.clock = defaultdict(lambda: np.zeros((2,3)))
        self.preds = defaultdict(list)
        self.delays = defaultdict(list)
        self.holdings = defaultdict(list)

    def episode(self, step, e, fills, events, tap):
        lot = self.meta["inventory"]
        end = float(e["completion_seconds"])
        policy = POLICIES[e["policy"]]
        true_buy = bool(e["initial_buy"])
        actual_times = events["effective_seconds"]
        lengths = np.diff(np.r_[0,actual_times,end])
        buy = bool(e["initial_buy"])
        exposure = np.zeros((2,3))
        observed = np.zeros((2,3),dtype=int)
        for s in step:
            observed[int(s["buy"]),int(s["expert"])]+=1
        for start, stop, width in zip(np.r_[0,actual_times], np.r_[actual_times,end], lengths, strict=True):
            if width:
                overlap = np.maximum(0,np.minimum(step["next_time"],stop)-np.maximum(step["time"],start))
                exposure[int(buy)] += np.bincount(step["expert"],weights=overlap,minlength=3)
            buy=not buy
        require(abs(exposure.sum()-end) < 1e-9 and int(observed.sum())==len(step), "Routing exposure does not conserve duration/decisions.")
        self.truth[policy]+=observed
        self.clock[policy]+=exposure
        position,end_cause = 0,"natural" if end<self.meta["horizon_s"] else "terminal horizon"
        observed_epochs,total_after,meaningful,matched_active=0,0,0,0
        switched=np.r_[False,step["expert"][1:]!=step["expert"][:-1]]
        switch_count=int(switched.sum())
        repeated_switches=0
        for stamp in np.unique(step["recent_reversal"]):
            repeated_switches+=max(0,int((switched & (step["recent_reversal"]==stamp)).sum())-1)
        counts=defaultdict(int)
        exec_q=lot
        for j,t in enumerate(self.schedule):
            actual=j<len(actual_times)
            row=dict(self.meta, seed=int(e["seed"]), policy=policy, initial_regime=LABELS[int(true_buy)],
                     reversal_number=j+1, scheduled_time_s=t, actual_time_s=int(actual_times[j]) if actual else None,
                     executed=int(actual), observed=0, with_any_later_decision=0, meaningful=0, later_decisions_total=0,
                     post_reversal_epoch_decisions=0, reversal_direction=None, inventory_before_lots=None,
                     inventory_before_fraction=None, cumulative_filled_before_reversal_lots=None,
                     cumulative_filled_after_reversal_lots=None, pre_reversal_active_expert=None,
                     matching_specialist_already_active=None, detection_delay_seconds=None,
                     correct_nomination_delay_seconds=None, correct_activation_delay_seconds=None,
                     status="after completion" if t>end else "preempted at completion" if t==end else "executed")
            if actual:
                t=int(actual_times[j])
                present=step[step["recent_reversal"]==t]
                total_after+=int((step["time"]>t).any())
                observed_epochs+=int(bool(len(present)))
                meaningful+=int(len(present)>=2)
                target=1 if bool(events[j]["after_buy"]) else 2
                direction="BUY→SELL" if target==2 else "SELL→BUY"
                position=int(tap[j])
                if not j:
                    exec_q=lot-position
                require(len(present)==0 or np.all(present["buy"]==(target==1)),
                        "Observed regime epoch crosses an executed reversal.")
                pre=step[step["time"]<=t][-1]["expert"]
                active=present["expert"]==target
                nomination=present["nomination"]==target
                predicted=(present["probability_buy"]>=.5)==(target==1)
                def delay(mask):
                    return float(present["time"][mask][0])-t if mask.any() else None
                detection=delay(predicted) if policy in FIXED else None
                hit=delay(active)
                nom=delay(nomination)
                matched_active+=int(hit is not None)
                if detection is not None:
                    self.delays[policy,"detection"].append(detection)
                    self.delays[policy,direction].append(detection)
                if hit is not None:
                    self.delays[policy,"activation"].append(hit)
                row.update(observed=int(len(present)>0),with_any_later_decision=int((step["time"]>t).any()),
                    meaningful=int(len(present)>=2),later_decisions_total=int((step["time"]>t).sum()),
                    post_reversal_epoch_decisions=len(present),reversal_direction=direction,inventory_before_lots=position,
                    inventory_before_fraction=position/lot,cumulative_filled_before_reversal_lots=lot-position,
                    cumulative_filled_after_reversal_lots=position,pre_reversal_active_expert=EXPERTS[pre],
                    matching_specialist_already_active=int(pre==target),detection_delay_seconds=detection,
                    correct_nomination_delay_seconds=nom,correct_activation_delay_seconds=hit,status="executed")
            else:
                require(t>=end, "Requested reversal went missing before native completion.")
                counts[row["status"]]+=1
            self.entry[policy,j+1].append(row)
        grid=np.arange(0,self.meta["horizon_s"]+1,5)
        require(np.all(np.diff(fills["native_event_seconds"])>=0), "Native fill times are out of execution order.")
        sums=np.r_[0,np.cumsum(fills["quantity"],dtype=int)]
        inv=lot-sums[np.searchsorted(fills["native_event_seconds"], grid, side="right")]
        inv[0]=lot
        self.holdings[policy].append(inv)
        ep=dict(self.meta,seed=int(e["seed"]),policy=policy,initial_regime=LABELS[int(true_buy)],
             episode_reward=float(e["reward"]),native_completion_s=end,completion_reason=end_cause,decisions=len(step),
             natural_early=int(end<self.meta["horizon_s"]),terminal_horizon=int(end==self.meta["horizon_s"]),
             scheduled=len(self.schedule),executed=len(events),observed=observed_epochs,any_subsequent=total_after,
             after_completion=counts["after completion"],preempted_at_completion=counts["preempted at completion"],
             meaningful_adaptation_opportunities=meaningful,correct_specialist_activated_in_epoch=matched_active,
             buy_exposure_s=float(exposure[1].sum()),sell_exposure_s=float(exposure[0].sum()),
             lots_before_first_actual_reversal=exec_q,lots_after_first_actual_reversal=lot-exec_q,
             first_actual_reversal_s=int(actual_times[0]) if len(actual_times) else None,
             terminal_liquidation_lots=int(fills["quantity"][fills["native_terminal_liquidation"]].sum()),
             passive_fill_share=float(e["passive_fill_share"]),expert_switches=switch_count,repeated_switches=repeated_switches,
             latest_decision_s=int(step["time"][-1]),active_decisions_at_or_after_150=int((step["time"]>=150).sum()))
        require(ep["scheduled"]==ep["executed"]+ep["after_completion"]+ep["preempted_at_completion"],
                "Requested reversal opportunities do not reconcile.")
        if policy in FIXED:
            for phase, subset in (("reset",step[:1]),("temporal all",step[1:]),
                                  ("pre-reversal temporal",step[1:][step[1:]["recent_reversal"]<0]),
                                  ("post-reversal temporal",step[step["recent_reversal"]>=0])):
                self.preds[policy,phase].append(subset)
        self.by_policy[policy].append(ep)
        return ep

    def summaries(self):
        lot=self.meta["inventory"]
        n_matches=len(self.by_policy[POLICIES[0]])
        results={x:[] for x in ("completion_time_analysis","actual_reversal_exposure","inventory_at_reversal",
                                "routing_fidelity_analysis","temporal_classification","remaining_inventory_curves",
                                "completion_distributions")}
        for policy in POLICIES:
            data=self.by_policy[policy]
            n=len(data)
            require(n==n_matches, "Episode diagnostics did not retain the same cohort per policy.")
            key=dict(self.meta,policy=policy,episodes=n)
            def field(name):
                return np.array([r[name] for r in data])
            end=field("native_completion_s")
            results["completion_time_analysis"].append(dict(key,mean_completion_s=mean(end),median_completion_s=med(end),
                p10_completion_s=float(np.quantile(end,.1)),p90_completion_s=float(np.quantile(end,.9)),
                natural_early_count=int(field("natural_early").sum()),natural_early_fraction=float(field("natural_early").mean()),
                reaches_horizon_count=int(field("terminal_horizon").sum()),reaches_horizon_fraction=float(field("terminal_horizon").mean()),
                mean_active_decisions=mean(field("decisions")),mean_buy_exposure_s=mean(field("buy_exposure_s")),
                mean_sell_exposure_s=mean(field("sell_exposure_s")),mean_lots_before_first_actual_reversal=mean(field("lots_before_first_actual_reversal")),
                mean_lots_after_first_actual_reversal=mean(field("lots_after_first_actual_reversal")),
                mean_passive_fill_share=mean(field("passive_fill_share")),mean_terminal_liquidation_lots=mean(field("terminal_liquidation_lots")),
                episodes_with_decision_at_or_after_150=int((field("active_decisions_at_or_after_150")>0).sum()),
                decisions_at_or_after_150=int(field("active_decisions_at_or_after_150").sum())))
            sum_keys=("scheduled","executed","observed","any_subsequent","after_completion","preempted_at_completion","meaningful_adaptation_opportunities")
            results["actual_reversal_exposure"].append(dict(key,**{k:int(field(k).sum()) for k in sum_keys},
                episodes_with_executed=int((field("executed")>0).sum()),
                episodes_with_meaningful=int((field("meaningful_adaptation_opportunities")>0).sum()),
                mean_meaningful_per_episode=mean(field("meaningful_adaptation_opportunities"))))
            for j in range(1,len(self.schedule)+1):
                rows=self.entry[policy,j]
                actual=[row for row in rows if row["executed"]]
                remaining=[row["inventory_before_lots"] for row in actual]
                results["inventory_at_reversal"].append(dict(key,reversal_number=j,scheduled_time_s=self.schedule[j-1],
                    executed=len(actual),observed=sum(r["observed"] for r in actual),meaningful=sum(r["meaningful"] for r in actual),
                    mean_pre_turn_inventory=mean(remaining),median_pre_turn_inventory=med(remaining),
                    mean_pre_turn_fraction=ratio(sum(remaining),lot*len(remaining)),
                    mean_lots_filled_before=mean([r["cumulative_filled_before_reversal_lots"] for r in actual]),
                    mean_lots_filled_after=mean([r["cumulative_filled_after_reversal_lots"] for r in actual]),
                    status="actual executed reversal denominator, no synthetic inventory for censored events"))
            decision=self.truth[policy]
            time=self.clock[policy]
            for name, group in (("ALL",[0,1]),("BUY",[1]),("SELL",[0])):
                n=int(decision[group].sum())
                s=float(time[group].sum())
                cor=sum(decision[i,2-i] for i in group)
                opp=sum(decision[i,1+i] for i in group)
                cor_time=sum(time[i,2-i] for i in group)
                opp_time=sum(time[i,1+i] for i in group)
                results["routing_fidelity_analysis"].append(dict(key,true_regime=name,observed_decisions=n,
                    observed_seconds=s,correct_specialist_count=int(cor),wrong_specialist_count=int(opp),g_count=int(decision[group,0].sum()),
                    correct_specialist_rate=ratio(cor,n),wrong_specialist_rate=ratio(opp,n),g_abstention_rate=ratio(decision[group,0].sum(),n),
                    correct_specialist_time_s=float(cor_time),wrong_specialist_time_s=float(opp_time),
                    g_seconds=float(time[group,0].sum()),correct_specialist_time_rate=ratio(cor_time,s),
                    wrong_specialist_time_rate=ratio(opp_time,s),g_time_rate=ratio(time[group,0].sum(),s),
                    confirmed_expert_switches=int(field("expert_switches").sum()) if name=="ALL" else None,
                    switches_per_100_decisions=100*ratio(field("expert_switches").sum(),n) if name=="ALL" and n else None,
                    repeated_switches_within_regime=int(field("repeated_switches").sum()) if name=="ALL" else None,
                    median_detection_delay_s=med(self.delays[policy,"detection"]) if name=="ALL" else None,
                    valid_detection_delays=len(self.delays[policy,"detection"]) if name=="ALL" else None,
                    median_buy_to_sell_detection_s=med(self.delays[policy,"BUY→SELL"]) if name=="ALL" else None,
                    median_sell_to_buy_detection_s=med(self.delays[policy,"SELL→BUY"]) if name=="ALL" else None,
                    activation_delay_median_s=med(self.delays[policy,"activation"]) if name=="ALL" else None))
            if policy in FIXED:
                for phase in ("reset","temporal all","pre-reversal temporal","post-reversal temporal"):
                    x=np.concatenate(self.preds[policy,phase])
                    results["temporal_classification"].append(dict(key,phase=phase,
                        **classifier_metrics(x["probability_buy"],x["buy"])))
            holdings=np.asarray(self.holdings[policy])
            for j,t in enumerate(np.arange(0,self.meta["horizon_s"]+1,5)):
                vals=holdings[:,j]
                results["remaining_inventory_curves"].append(dict(key,native_time_s=int(t),
                    mean_remaining_lots=mean(vals),median_remaining_lots=med(vals),mean_remaining_fraction=mean(vals)/lot,
                    p10_fraction=float(np.quantile(vals/lot,.1)),p90_fraction=float(np.quantile(vals/lot,.9)),
                    zero_inventory=int((vals==0).sum())))
            for j,t in enumerate(np.arange(0,self.meta["horizon_s"]+1,5)):
                results["completion_distributions"].append(dict(key,native_time_s=int(t),completed=int((end<=t).sum()),
                    empirical_fraction_completed=float((end<=t).mean())))
        return results


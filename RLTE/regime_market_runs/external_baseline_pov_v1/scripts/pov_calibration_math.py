
"""Confirmatory reproduction of the predeclared development-only selection."""
from collections import defaultdict
from fractions import Fraction
import math
from statistics import fmean, stdev

from pov_inputs import RATES, SCENARIOS


def quantile(ordered, p):
    position = (len(ordered)-1)*p
    lo,hi = math.floor(position),math.ceil(position)
    return ordered[lo]+(ordered[hi]-ordered[lo])*(position-lo)


def analyze(records,expected_seeds):
    cohort = set(expected_seeds)
    buckets = defaultdict(list)
    for record in records:
        key = (int(record["inventory"]),record["scenario"],int(record["total_percent"]))
        buckets[key].append(record)
    expected = [(q,s,p) for q in (20,60) for s in SCENARIOS for p in RATES]
    if set(buckets)!=set(expected) or len(cohort)!=128:
        raise RuntimeError("Development records omit a requested cell or its matched seed roster.")
    per_condition, exact_means = [], {}
    for key in expected:
        inventory,scenario,percent = key
        rows = buckets[key]
        if len(rows)!=len(cohort) or {int(r["seed"]) for r in rows}!=cohort:
            raise RuntimeError(f"Missing or duplicate development seed in {key}.")
        rewards = sorted(float(r["reward"]) for r in rows)
        if not all(math.isfinite(reward) for reward in rewards):
            raise RuntimeError(f"Nonfinite native reward in {key}.")
        # Each native float is interpreted as its exact binary rational. Score
        # ties are resolved on this exact arithmetic, independently of display.
        mean = sum(map(Fraction,rewards),Fraction())/len(rows)
        exact_means[key] = mean
        shares = [float(r["regular_share_total"]) for r in rows if r["regular_share_total"] not in (None,"")]
        external_ratios = [float(r["regular_to_external"]) for r in rows if r["regular_to_external"] not in (None,"")]
        lower_tail_count = math.ceil(.05*len(rows))
        completion = fmean(float(r["completion_time_s"])<150 for r in rows)
        per_condition.append(dict(inventory=inventory,scenario=scenario,total_percent=percent,
             external_coefficient=str(Fraction(percent,100-percent)),episodes=len(rows),mean_native_reward=float(mean),
             sample_reward_sd=stdev(rewards),reward_p05=quantile(rewards,.05),reward_p10=quantile(rewards,.10),
             worst_5pct_mean_reward=fmean(rewards[:lower_tail_count]),worst_tail_count=lower_tail_count,
             min_reward=rewards[0],natural_completion_rate=completion,
             mean_regular_lots=fmean(int(r["realized_regular_lots"]) for r in rows),
             mean_terminal_liquidation_lots=fmean(int(r["terminal_liquidation_lots"]) for r in rows),
             mean_completion_time_s=fmean(float(r["completion_time_s"]) for r in rows),
             mean_realized_regular_share_total=fmean(shares) if shares else None,realized_total_share_episodes=len(shares),
             mean_realized_regular_to_external=fmean(external_ratios) if external_ratios else None,
             realized_external_ratio_episodes=len(external_ratios)))

    scores,selected = [], {}
    for inventory in (20,60):
        by_rate = {p:sum((exact_means[inventory,s,p] for s in SCENARIOS),Fraction())/len(SCENARIOS) for p in RATES}
        best = max(RATES,key=lambda p:(by_rate[p],-p))
        selected[str(inventory)] = dict(total_percent=best,total_volume_share=str(Fraction(best,100)),
            external_coefficient=str(Fraction(best,100-best)),score=float(by_rate[best]),score_exact=str(by_rate[best]),
            grid_boundary=best in (RATES[0],RATES[-1]))
        for p,score in by_rate.items():
            scores.append(dict(inventory=inventory,total_percent=p,mean_native_reward=float(score),
                 score_exact=str(score),selected=p==best,**{s:float(exact_means[inventory,s,p]) for s in SCENARIOS}))
    return per_condition,scores,selected

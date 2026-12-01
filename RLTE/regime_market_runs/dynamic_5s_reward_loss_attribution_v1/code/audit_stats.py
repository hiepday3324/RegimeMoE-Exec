
"""Matched-seed bridges, expert contrasts and prespecified tail diagnostics."""
from __future__ import annotations

import hashlib
import math
from fractions import Fraction

import numpy as np

from audit_data import ID, N, POLICIES, ticks
from audit_integrity import require

REPS = 20_000
SEED = 2026112201
H, S, G, O, SO = (ID[name] for name in ("Hybrid-5s", "Static-5s", "G", "Hybrid-Old", "Static-Old"))
PAIRS = (("Hybrid-5s", "G"), ("Hybrid-5s", "Static-5s"), ("Static-5s", "G"),
         ("Hybrid-5s", "Hybrid-Old"), ("Hybrid-Old", "G"), ("Static-5s", "Static-Old"), ("Static-Old", "G"))
EXPERT_PAIRS = (("F", "G"), ("A", "G"), ("F", "A"))


def population(cell):
    return {"ALL": np.ones(N, dtype=bool), "BUY": cell.initial_buy, "SELL": ~cell.initial_buy}


def rng_for(*fields):
    digest = hashlib.sha256("/".join(map(str, fields)).encode()).digest()
    seed = [SEED, *np.frombuffer(digest[:16], dtype="<u4").tolist()]
    return np.random.default_rng(np.random.SeedSequence(seed))


def draws(values, rng, joint=False):
    """One sampled item represents a whole matched seed. Equal outcomes can share a multinomial bin."""
    values = np.asarray(values)
    size = len(values)
    if not joint:
        points, counts = np.unique(values, return_counts=True)
        if len(points) == 1:
            return np.full(REPS, points[0], dtype=float)
        if len(points) <= 500:
            result = np.empty(REPS)
            for start in range(0, REPS, 512):
                stop = min(REPS, start + 512)
                occurrences = rng.multinomial(size, counts / size, size=stop-start)
                result[start:stop] = (occurrences @ points) / size
            return result
    shape = (REPS,) + values.shape[1:]
    result = np.empty(shape, dtype=float)
    for start in range(0, REPS, 128):
        stop = min(REPS, start + 128)
        sampled = rng.integers(size, size=(stop-start, size), dtype=np.int32)
        result[start:stop] = values[sampled].mean(axis=1)
    return result


def ci(simulated):
    return [float(x) for x in np.quantile(simulated, [.025, .975])]


def tail(values, alpha=.05):
    if not len(values):
        return None
    n = max(1, math.ceil(alpha * len(values)))
    return float(np.partition(values, n-1)[:n].mean())


def summary(values, *tag, bootstrap=True, simulated=None, reward_ticks=None, lots=None):
    values = np.asarray(values)
    n = len(values)
    if not n:
        return dict(n=0, mean=None, sd=None, ci_low=None, ci_high=None)
    measure = values if reward_ticks is None else reward_ticks
    low, high = None, None
    if bootstrap:
        if simulated is None:
            simulated = draws(measure, rng_for(*tag)) if n > 1 else np.full(REPS, measure[0], dtype=float)
            if reward_ticks is not None:
                simulated /= lots
        low, high = ci(simulated)
    return dict(n=n, mean=float(values.mean()), sd=float(values.std(ddof=1)) if n > 1 else None,
                ci_low=low, ci_high=high, median=float(np.median(values)), q01=float(np.quantile(values,.01)),
                q05=float(np.quantile(values,.05)), q25=float(np.quantile(values,.25)), q75=float(np.quantile(values,.75)),
                q95=float(np.quantile(values,.95)), worst_5pct_mean=tail(values), minimum=float(values.min()),
                maximum=float(values.max()), win=float((measure>0).mean()), loss=float((measure<0).mean()),
                tie=float((measure==0).mean()), float_win=float((values>0).mean()), float_loss=float((values<0).mean()),
                float_tie=float((values==0).mean()))


def spec_row(cell, group, unit="matched seed", denominator=N):
    return dict(condition=cell.key, inventory=cell.lots, scenario=cell.scenario,
                cohort=group, unit=unit, eligible_denominator=denominator)


def bridges(cell, data, published):
    raw = cell.e["reward"]
    integer = ticks(raw, cell.lots)
    retained = {}
    identities = ((H,S,G),(H,O,G),(S,SO,G))
    labels = ("temporal_plus_static", "new_hybrid_plus_old_hybrid", "new_static_plus_old_static")
    for key, (left,middle,right) in zip(labels, identities, strict=True):
        total, first, second = (raw[:,a]-raw[:,b] for a,b in ((left,right),(left,middle),(middle,right)))
        discrepancy = total - (first+second)
        t1,t2,t3 = (integer[:,a]-integer[:,b] for a,b in ((left,right),(left,middle),(middle,right)))
        require(np.array_equal(t1,t2+t3), f"Native tick bridge failed: {cell.key}/{key}")
        retained[key] = dict(exact_integer_tick_rows=N, raw_float_nonzero_residual_rows=int((discrepancy!=0).sum()),
                             raw_float_max_abs_residual=float(np.max(np.abs(discrepancy))))
    # Check exact differences a second way directly on the original binary64 inputs.
    for vals in raw[:,[H,S,G,O,SO]]:
        h,s,g,o,so = map(Fraction.from_float, map(float,vals))
        require(h-g == (h-s)+(s-g) and h-g == (h-o)+(o-g) and s-g == (s-so)+(so-g),
                "Exact rational identity failed for recorded binary64 rewards.")
    retained["exact_binary_rational_rows_per_identity"] = N
    columns = tuple((ID[a],ID[b]) for a,b in PAIRS)
    d = np.column_stack([raw[:,i]-raw[:,j] for i,j in columns])
    dt = np.column_stack([integer[:,i]-integer[:,j] for i,j in columns])
    tables = []
    for name, mask in population(cell).items():
        draws_joint = draws(d[mask], rng_for(cell.key,"joint_bridge",name), joint=True)
        for i,(a,b) in enumerate(PAIRS):
            contrast = f"{a} minus {b}"
            v = d[mask,i]
            row = dict(spec_row(cell,name), contrast=contrast, **summary(v,simulated=draws_joint[:,i],reward_ticks=dt[mask,i]))
            row["fraction_all_seeds"] = len(v)/N
            row["net_contribution_per_all_seeds"] = float(v.sum()/N)
            if contrast in published[name]:
                old = published[name][contrast]
                require(old["N"]==row["n"] and abs(old["mean"]-row["mean"])<5e-14
                        and abs(old["tie_share"]-row["float_tie"])<5e-14 and abs(old["win_share"]-row["float_win"])<5e-14
                        and abs(old["loss_share"]-row["float_loss"])<5e-14, f"Published pairing differs for {cell.key}/{name}/{contrast}")
                row["published_raw_low"],row["published_raw_high"] = old["raw_ci95"]
                if name=="ALL":
                    row["published_family_low"],row["published_family_high"] = old["simultaneous_ci95"]
                    row["published_family_conclusion"] = old["simultaneous_conclusion"]
            tables.append(row)
    data["reward_bridge_by_condition"].extend(tables)
    data["seed_bridges"].extend(dict(condition=cell.key, inventory=cell.lots, scenario=cell.scenario,
                                   seed=int(seed), initial_regime="BUY" if buy else "SELL",
                                   unit="matched seed", **{f"{a}_minus_{b}":float(d[row,i])
                                   for i,(a,b) in enumerate(PAIRS)})
                                for row,(seed,buy) in enumerate(zip(cell.seeds,cell.initial_buy,strict=True)))
    return retained


def verify_original_primary(cell, original, config, cell_number):
    """Independently reproduce the parent draw stream and input means for its ALL family."""
    cols = [(ID[a],ID[b]) for a,b in config["contrasts"]]
    r = cell.e["reward"]
    sample = np.column_stack([r[:,a]-r[:,b] for a,b in cols])
    rng = np.random.default_rng(np.random.SeedSequence([config["bootstrap_seed"],cell_number,0]))
    boot = draws(sample,rng,joint=True)
    means = sample.mean(axis=0)
    se = sample.std(axis=0,ddof=1)/np.sqrt(len(sample))
    for i,(left,right) in enumerate(config["contrasts"]):
        row = original["ALL"][f"{left} minus {right}"]
        require(np.allclose(ci(boot[:,i]),row["raw_ci95"],rtol=0,atol=1e-12)
                and abs(means[i]-row["mean"])<1e-13 and abs(se[i]-row["se"])<1e-13,
                f"Original bootstrap differs: {cell.key}/{left}/{right}")
    return np.divide(boot-means,se,out=np.zeros_like(boot),where=se!=0)


def compare_experts(cell, data, ctime, volume, settlement, published):
    r = cell.e["reward"]
    g = cell.e
    units = ticks(r,cell.lots)
    inv_times = (30,45,75,90,120,145)
    for label, mask in population(cell).items():
        for policy in POLICIES:
            k = ID[policy]
            sample = r[mask,k]
            previous = published[policy][label]
            require(len(sample)==previous["N"] and abs(sample.mean()-previous["mean"])<1e-13
                    and abs(sample.std(ddof=1)-previous["sample_sd"])<1e-13, f"Policy mean or sample SD differs: {policy}/{label}")
            row = dict(spec_row(cell,label,unit="policy episode (one per matched seed)"),
                       policy=policy,**summary(sample,bootstrap=False),
                       average_completion_seconds=float(ctime[mask,k].mean()),
                       passive_fill_share=float(g["passive_fill_share"][mask,k].mean()),
                       forced_liquidation_fraction=float(g["native_terminal_liquidation"][mask,k].mean()),
                       mean_executed_reversals=float(g["executed_reversals"][mask,k].mean()),
                       mean_final_inventory=float(g["terminal_inventory"][mask,k].mean()),
                       mean_145_150_reward=float(settlement[mask,k].mean()))
            row.update({f"mean_inventory_t{t}_lots":float(volume[mask,k,t//5].mean()) for t in inv_times})
            liquidate = mask & g["native_terminal_liquidation"][:,k]
            count = int(liquidate.sum())
            row.update(liquidation_episodes=count,
                       mean_inventory_t145_if_liquidating=float(volume[liquidate,k,29].mean()) if count else None,
                       mean_145_150_reward_if_liquidating=float(settlement[liquidate,k].mean()) if count else None)
            data["policy_execution_profile"].append(row)
        for a,b in EXPERT_PAIRS:
            i,j = ID[a],ID[b]
            pair = r[mask,i]-r[mask,j]
            contrast = f"{a} minus {b}"
            row = dict(spec_row(cell,label),contrast=contrast,
                       **summary(pair,cell.key,"expert",label,contrast,reward_ticks=units[mask,i]-units[mask,j],lots=cell.lots),
                       completion_delta_seconds=float((ctime[mask,i]-ctime[mask,j]).mean()),
                       passive_fill_share_delta=float((g["passive_fill_share"][mask,i]-g["passive_fill_share"][mask,j]).mean()),
                       forced_liquidation_fraction_delta=float((g["native_terminal_liquidation"][mask,i].astype(int)
                                                                -g["native_terminal_liquidation"][mask,j]).mean()),
                       mean_145_150_reward_delta=float((settlement[mask,i]-settlement[mask,j]).mean()))
            row.update({f"mean_inventory_delta_t{t}_lots":float((volume[mask,i,t//5]-volume[mask,j,t//5]).mean()) for t in inv_times})
            data["paired_expert_comparisons"].append(row)
    for a,b in EXPERT_PAIRS:
        values = units[:,ID[a]]-units[:,ID[b]]
        yes,no = values[cell.initial_buy], values[~cell.initial_buy]
        rng = rng_for(cell.key,"expert_initial_association",a,b)
        low,high = ci((draws(yes,rng)-draws(no,rng))/cell.lots)
        data["expert_initial_regime_interactions"].append(dict(spec_row(cell,"BUY minus SELL subgroup contrast"),
            contrast=f"{a} minus {b}",buy_seeds=len(yes),sell_seeds=len(no),
            mean_buy_minus_sell=float((yes.mean()-no.mean())/cell.lots),ci_low=low,ci_high=high))


def initial_assignment(cell,data):
    r = cell.e["reward"]
    integer = ticks(r,cell.lots)
    e = cell.s[:,S,0]["expert"]
    p = cell.s[:,S,0]["probability_buy"]
    correct = np.where(cell.initial_buy,1,2)
    category = np.where(e==0,"abstention-to-G",np.where(e==correct,"direction-matched specialist","opposite specialist"))
    by = (("initial_expert",np.asarray(("G","F","A"))[e],("G","F","A")),
          ("expert_vs_initial_regime",category,("direction-matched specialist","opposite specialist","abstention-to-G")),
          ("p_buy_binary",np.where((p>=.5)==cell.initial_buy,"correct","incorrect"),("correct","incorrect")))
    for dim,groups,values in by:
        for key in values:
            for pop,base in population(cell).items():
                mask = base & (groups==key)
                n = int(mask.sum())
                row = dict(spec_row(cell,pop,denominator=int(base.sum())),dimension=dim,group=key,group_seeds=n,
                           percent_of_cohort=100*n/base.sum(),buy_start_seeds=int((mask&cell.initial_buy).sum()),
                           correct_specialist=int((mask&(e==correct)).sum()),
                           wrong_specialist=int((mask&(e!=correct)&(e!=0)).sum()),abstentions=int((mask&(e==0)).sum()),
                           mean_initial_p_buy=float(p[mask].mean()) if n else None)
                for left,right in (("Hybrid-5s","G"),("Static-5s","G"),("Hybrid-5s","Static-5s")):
                    i,j = ID[left],ID[right]
                    pair = r[mask,i]-r[mask,j]
                    data["initial_assignment_analysis"].append(dict(row,contrast=f"{left} minus {right}",
                        **summary(pair,cell.key,dim,key,pop,left,right,reward_ticks=integer[mask,i]-integer[mask,j],lots=cell.lots),
                        net_contribution_per_all_seeds=float(pair.sum()/N)))
    data["initial_predictions"].extend(dict(condition=cell.key, inventory=cell.lots, scenario=cell.scenario,seed=int(seed),
          unit="matched seed", true_initial_regime="BUY" if buy else "SELL", probability_buy=float(prob), initial_expert=("G","F","A")[expert],
          routing_semantics=category[i], hybrid_reward=float(r[i,H]), static_reward=float(r[i,S]), g_reward=float(r[i,G]))
          for i,(seed,buy,prob,expert) in enumerate(zip(cell.seeds,cell.initial_buy,p,e,strict=True)))


def loss_tails(cell,data):
    r = cell.e["reward"]
    d = r[:,H]-r[:,G]
    units = ticks(r,cell.lots)[:,H]-ticks(r,cell.lots)[:,G]
    losses = np.maximum(-units,0)/cell.lots
    gross = losses.sum()
    # Deterministic tie ordering by seed does not affect a tick-mass estimate.
    order = np.argsort(units,kind="stable")
    for pct in (1,5,10,100):
        selected = order[:math.ceil(pct*N/100)]
        data["tail_loss_analysis"].append(dict(spec_row(cell,"ALL"),group=f"bottom {pct}% by paired reward",
            n=len(selected),gross_loss_mass=float(losses[selected].sum()),share_all_gross_losses=float(losses[selected].sum()/gross),
            mean_delta=float(d[selected].mean()),negative_seeds=int((units[selected]<0).sum()),
            net_contribution_per_all_seeds=float(d[selected].sum()/N),worst_seed=int(cell.seeds[selected[0]]),
            worst_delta=float(d[selected[0]])))
    for label,mask in population(cell).items():
        group = int(mask.sum())
        data["tail_loss_analysis"].append(dict(spec_row(cell,label),group="initial regime",n=group,
            gross_loss_mass=float(losses[mask].sum()),share_all_gross_losses=float(losses[mask].sum()/gross),
            net_contribution_per_all_seeds=float(d[mask].sum()/N),gross_gain_mass=float(np.maximum(units[mask],0).sum()/cell.lots),
            negative_seeds=int((units[mask]<0).sum()),mean_delta=float(d[mask].mean()),
            median_delta=float(np.median(d[mask])),worst_5pct_mean=tail(d[mask])))

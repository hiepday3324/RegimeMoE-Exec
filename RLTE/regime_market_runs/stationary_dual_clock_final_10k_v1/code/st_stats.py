"""Prespecified matched-seed inference and consolidated Stationary reward tables."""
import math

import numpy as np

from st_io import BASELINES, BOOT_SEED, BOOTSTRAPS, DUAL, LOTS, MATCHES, POLICIES, REGISTRY, STATS, read, require, seal, sha
from st_store import table
from df_statistics import effect

UNIT = "native price ticks per initial parent-order lot"


def bootstrap(x, rng):
    """Share multiplicities across every column in one historical seed cohort."""
    require(x.shape == (MATCHES, 11) and np.isfinite(x).all(), "Incomplete matched bootstrap data.")
    n, m = x.shape
    results = np.empty((BOOTSTRAPS, m))
    for start in range(0, BOOTSTRAPS, 64):
        stop = min(start + 64, BOOTSTRAPS)
        b = stop - start
        draws = rng.integers(0, n, size=(b, n), dtype=np.int64)
        draws += np.arange(b, dtype=np.int64)[:, None] * n
        counts = np.bincount(draws.ravel(), minlength=b * n).reshape(b, n)
        require((counts.sum(axis=1) == n).all(), "A replicate dropped a matched seed.")
        results[start:stop] = counts @ x / n
    return results


def central(reward):
    low = math.ceil(.05 * len(reward))
    q05, med, q95 = np.quantile(reward, (.05, .5, .95))
    return dict(seeds=len(reward), mean_reward=float(reward.mean()), sample_sd=float(reward.std(ddof=1)),
                median_reward=float(med), reward_q05=float(q05), reward_q95=float(q95),
                mean_of_lowest_5pct=float(np.partition(reward, low - 1)[:low].mean()))


def evaluate(populations):
    spec = read(REGISTRY)
    strength = spec["contrasts"]
    identities = [(l, p) for l in LOTS for p in BASELINES]
    require(spec["family_size"] == 10 and spec["bootstrap_replicates"] == BOOTSTRAPS and spec["bootstrap_seed"] == BOOT_SEED
            and [(r["inventory"], r["comparator"]) for r in strength] == identities
            and all(r["candidate"] == DUAL and r["id"] == i for i, r in enumerate(strength, 1)),
            "The locked paired family changed.")
    rngs = np.random.SeedSequence(BOOT_SEED).spawn(len(LOTS))
    native, paired, draws = {}, {}, {}
    n_baselines = len(BASELINES)
    for lot, draw_rng in zip(LOTS, rngs, strict=True):
        raw = populations[lot]["reward_ticks"]
        require(raw.shape == (MATCHES, len(POLICIES)), "The Stationary pair matrix has missing seeds.")
        native[lot] = raw / lot
        paired[lot] = (raw[:, -1, None] - raw[:, :n_baselines]) / lot
        columns = np.column_stack((native[lot], paired[lot]))
        draws[lot] = bootstrap(columns, np.random.default_rng(draw_rng))
    observed = np.column_stack([paired[l] for l in LOTS])
    distribution = np.column_stack([draws[l][:, len(POLICIES):] for l in LOTS])
    means = observed.mean(axis=0)
    sd = observed.std(axis=0, ddof=1)
    se = sd / math.sqrt(MATCHES)
    require(distribution.shape == (BOOTSTRAPS, 10)
            and all(se[j] > 0 or np.all(observed[:, j] == observed[0, j]) for j in range(len(se))),
            "Joint bootstrap dimension or scale changed.")
    standardized = np.abs(np.divide(distribution - means, se, out=np.zeros_like(distribution), where=se > 0))
    critical = float(np.quantile(standardized.max(axis=1), .95, method="higher"))
    comparisons = []
    for j, row in enumerate(strength):
        diff = observed[:, j]
        low, high = float(means[j] - critical * se[j]), float(means[j] + critical * se[j])
        w, l, t = (int(v.sum()) for v in (diff > 0, diff < 0, diff == 0))
        require(w + l + t == MATCHES, "Missing a paired outcome sign.")
        comparisons.append(dict(row, seeds=MATCHES, mean_difference=float(means[j]), sample_sd_paired=float(sd[j]),
                                median_difference=float(np.median(diff)), simultaneous_ci95_low=low,
                                simultaneous_ci95_high=high, wins=w, losses=l, ties=t, win_rate=w/MATCHES,
                                loss_rate=l/MATCHES, tie_rate=t/MATCHES, adjusted_result=effect(low, high),
                                supported_superiority=low > 0, adjusted_significant=low > 0 or high < 0,
                                bootstrap_replicates=BOOTSTRAPS, unit=UNIT))
    absolute, regime, execution = [], [], []
    index = {}
    for lot in LOTS:
        cohort = populations[lot]
        band = np.quantile(draws[lot][:, :len(POLICIES)], (.025, .975), axis=0)
        y = cohort["initial_buy"]
        for j, policy in enumerate(POLICIES):
            source = "new native evaluation" if policy == DUAL else "archived Stationary exact reproduction"
            ids = dict(inventory=lot, policy=policy, source=source)
            r = native[lot][:, j]
            stats = dict(ids, **central(r), marginal_ci95_low=float(band[0,j]), marginal_ci95_high=float(band[1,j]), unit=UNIT)
            absolute.append(stats)
            index[lot,policy] = stats
            for label, mask in (("BUY", y), ("SELL", ~y)):
                require(mask.sum() > 1, "Original seed roster lacks an initial regime.")
                regime.append(dict(ids, initial_regime=label, **central(r[mask]), unit=UNIT))
            duration = cohort["completion_seconds"][:, j]
            passive = cohort["passive_fill_share"][:, j]
            d = cohort["decisions"][:, j]
            terminal = duration == 150
            quantity = cohort["terminal_liquidation_lots"] if policy == DUAL else None
            execution.append(dict(ids, seeds=MATCHES, natural_completion_episodes=int((~terminal).sum()),
                 natural_completion_rate=float((~terminal).mean()), mean_completion_time_s=float(duration.mean()),
                 median_completion_time_s=float(np.median(duration)), total_filled_parent_lots=int(MATCHES * lot),
                 terminal_liquidation_episodes=int(terminal.sum()), terminal_liquidation_rate=float(terminal.mean()),
                 terminal_liquidation_occurrence_basis=("priced native terminal fill tape" if policy==DUAL else
                           "native completion at the 150s liquidation boundary"),
                 mean_terminal_liquidation_lots=None if quantity is None else float(quantity.mean()),
                 total_terminal_liquidation_lots=None if quantity is None else int(quantity.sum()),
                 terminal_quantity_basis=("priced native terminal fill tape" if policy==DUAL else
                                          "unavailable in historical episode and step tapes"),
                 mean_native_decisions=float(d.mean()), mean_passive_fill_share=float(passive.mean())))
    paper = []
    for p in POLICIES:
        row = {"policy": p, "source": index[20,p]["source"], "unit": UNIT}
        for l in LOTS:
            m = index[l,p]
            row.update({f"Strategic{l}_n": MATCHES, f"Strategic{l}_mean": m["mean_reward"], f"Strategic{l}_sd": m["sample_sd"],
                        f"Strategic{l}_mean_plus_minus_sd": f"{m['mean_reward']:.6f} ± {m['sample_sd']:.6f}"})
        paper.append(row)
    outputs = {"absolute_rewards.csv": absolute, "primary_paired_comparisons.csv": comparisons,
               "reward_by_initial_regime.csv": regime, "execution_metrics.csv": execution, "paper_results_table.csv": paper}
    for basename, records in outputs.items():
        table(STATS / basename, records)
    seal(STATS / "bootstrap_intervals.json", dict(status="PASS", simultaneous_family_size=len(comparisons),
        replicates=BOOTSTRAPS, seed=BOOT_SEED, critical_value=critical, registry_sha256=sha(REGISTRY),
        contrasts_sha256=sha(STATS / "primary_paired_comparisons.csv"),
        interval="max centered standardized absolute paired mean across both independently resampled inventories",
        absolute_intervals="marginal whole-seed percentile"))
    return len(comparisons)

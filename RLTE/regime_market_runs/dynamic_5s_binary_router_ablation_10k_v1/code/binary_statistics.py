
"""Paired seed statistics for the frozen 36-comparison family."""
from fractions import Fraction

import numpy as np

from binary_io import BOOTSTRAPS, BOOT_SEED, CONTRASTS, POLICIES, bind, require
from oracle_statistics import reward_summary
import oracle_statistics as previous
from audit_data import ticks

_draw=bind(previous.draws,dict(previous.draws.__globals__,BOOT_SEED=BOOT_SEED,BOOTSTRAPS=BOOTSTRAPS))
comparisons=bind(previous.comparisons,dict(previous.comparisons.__globals__,CONTRASTS=CONTRASTS,
                                           POLICIES=POLICIES,BOOTSTRAPS=BOOTSTRAPS,draws=_draw))


def bridges(reward,lots):
    g,h,bh,bi,oh,oi=ticks(reward,lots).T
    require(np.array_equal(bi-g,(bi-bh)+(bh-g))
            and np.array_equal(oi-h,(oi-bi)+(bi-bh)+(bh-h)),"Binary exact native-tick reward bridges failed.")
    for row in reward:
        g,h,bh,bi,_,oi=(Fraction.from_float(float(v)) for v in row)
        require(bi-g==(bi-bh)+(bh-g) and oi-h==(oi-bi)+(bi-bh)+(bh-h),
                "Binary bridges failed in exact arithmetic on recorded native rewards.")
    g,h,bh,bi,oh,oi=reward.T
    return dict(matched_seeds=len(g),exact_native_reward_tick_rows=len(g),exact_rational_binary64_rows=len(g),
        binary_g_float_residual_max=float(np.abs((bi-g)-((bi-bh)+(bh-g))).max()),
        oracle_hybrid_float_residual_max=float(np.abs((oi-h)-((oi-bi)+(bi-bh)+(bh-h))).max()))


def simultaneous(rows,max_by_cell):
    family=[x for x in rows if x["initial_regime"]=="ALL" and x["origin"]=="new paired diagnostic contrast"]
    require(len(family)==36 and len(max_by_cell)==6,"The frozen statistical family size changed.")
    max_stats=np.max(np.stack(max_by_cell),axis=0)
    require(max_stats.shape==(BOOTSTRAPS,) and np.isfinite(max_stats).all(),"Invalid whole-seed family distribution.")
    critical=float(np.quantile(max_stats,.95))
    for row in family:
        mean,se=row["mean_difference"],row["standard_error"]
        lo,hi=mean-critical*se,mean+critical*se
        row.update(simultaneous_ci_low=lo,simultaneous_ci_high=hi,
                   p_adjusted=float((1+np.count_nonzero(max_stats>=abs(mean)/se))/(1+BOOTSTRAPS)) if se else (1. if mean==0 else None),
                   conclusion="above zero" if lo>0 else ("below zero" if hi<0 else "includes zero"))
    return critical

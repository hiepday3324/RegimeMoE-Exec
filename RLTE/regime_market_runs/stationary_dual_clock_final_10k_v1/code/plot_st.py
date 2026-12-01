"""Render Stationary reward, contrast and routing figures in SVG and PNG."""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from st_io import ANALYSIS, BASELINES, DUAL, FIG, LOTS, OWNER, POLICIES, STATS, read, require, seal, sha
from run_st import ROOT
from st_sources import csv_rows
from st_store import atomic
from plot_audit import errs, new, style

FIGURES = FIG / "figure_manifest.json"
COLORS = ("#687781", "#178074", "#aa572c", "#496b9c", "#514976", "#8e4277")
matplotlib.rcParams["svg.fonttype"] = "none"


def rows(name, *keys):
    return {tuple(r[k] for k in keys): r for r in csv_rows(STATS / name)}


def render(fig, name):
    for fmt in ("svg", "png"):
        opts = {"metadata": {"Date": None}} if fmt=="svg" else {"dpi": 220}
        with atomic(FIG / f"{name}.{fmt}") as stream:
            fig.savefig(stream, format=fmt, bbox_inches="tight", pad_inches=.24, **opts)
    plt.close(fig)


def absolute():
    a = rows("absolute_rewards.csv", "inventory", "policy")
    fig, axes = new("Absolute native Stationary execution reward",
                    "10,000 matched seeds per inventory  ·  Marginal whole-seed 95% intervals", size=(12.2,5.4))
    fig.subplots_adjust(top=.77,bottom=.23,wspace=.28)
    lo = min(float(r["marginal_ci95_low"]) for r in a.values())
    hi = max(float(r["marginal_ci95_high"]) for r in a.values())
    for l, ax in zip(LOTS, axes[0], strict=True):
        for k,(p,color) in enumerate(zip(POLICIES,COLORS,strict=True)):
            r = a[str(l),p]
            ranges = [[float(r[key])] for key in ("mean_reward","marginal_ci95_low","marginal_ci95_high")]
            errs(ax,[k],*ranges,color=color)
        ax.set_xticks(range(6), ("G","F","A","Static-\nOld","Hybrid-\nTemporal","DualClock\nMoE"))
        ax.set_title(f"Strategic{l}",loc="left")
        ax.set_ylim(lo - .18, hi + .18)
        style(ax, "Native price ticks per initial lot")
    render(fig,"01_absolute_stationary_reward")


def primary():
    p = rows("primary_paired_comparisons.csv","inventory","comparator")
    fig,axes = new("Paired Stationary reward differences from DualClock MoE",
                   "DualClock minus archived policy  ·  Simultaneous 95% intervals across all ten comparisons",
                   size=(12.2,5.65))
    fig.subplots_adjust(top=.77,bottom=.16,left=.15,wspace=.52)
    lo = min(0,min(float(r["simultaneous_ci95_low"]) for r in p.values()))
    hi = max(0,max(float(r["simultaneous_ci95_high"]) for r in p.values()))
    pad = .05 * max(hi-lo,.03)
    for l,ax in zip(LOTS,axes[0],strict=True):
        selected=[p[str(l), x] for x in BASELINES]
        for i,r in enumerate(selected):
            center,low,high=(float(r[k]) for k in ("mean_difference","simultaneous_ci95_low","simultaneous_ci95_high"))
            color = "#275e58" if low>0 else "#9d462a" if high<0 else "#666a76"
            ax.errorbar(center,i,xerr=[[center-low],[high-center]],fmt="o",color=color,ecolor=color,capsize=4,markersize=5)
        ax.axvline(0,color="#84939d",linewidth=.9,zorder=0)
        ax.set_xlim(lo-pad,hi+pad)
        ax.set_yticks(range(len(BASELINES)), BASELINES)
        ax.invert_yaxis()
        ax.set_title(f"Strategic{l}",loc="left")
        style(ax, None, zero=False)
        ax.set_xlabel("Native price ticks per initial lot")
    render(fig,"02_paired_stationary_comparisons")


def routing():
    a = rows("routing_accuracy.csv","inventory","scope")
    s = rows("stationary_switching_analysis.csv","inventory","initial_regime")
    fig,axes = new("Static and Temporal routing in constant market regimes",
                  "Temporal accuracy includes later execution boundaries  ·  Corrections and disruptions use their respective reset groups",
                  size=(12.3,5.8))
    fig.subplots_adjust(top=.77,bottom=.24,wspace=.31)
    for l,ax in zip(LOTS,axes[0],strict=True):
        st=a[str(l),"Static reset only"]
        tm=a[str(l),"Temporal later execution boundaries"]
        switch=s[str(l),"ALL"]
        v=[float(st["accuracy"]),float(tm["accuracy"]),float(switch["initially_wrong_ever_corrected_rate"]),
           float(switch["initially_correct_ever_wrong_rate"])]
        ax.bar(np.arange(len(v)),np.array(v)*100,color=("#496b9c","#8e4277","#178074","#aa572c"),width=.62)
        for j,z in enumerate(v):
            ax.text(j,z*100+1.7,f"{z:.1%}",ha="center",va="bottom",fontsize=9)
        ax.set_ylim(0,108)
        ax.set_yticks(np.arange(0,101,20))
        ax.set_xticks(range(4),("Static\naccuracy","Temporal\naccuracy","Incorrect reset\never corrected",
                              "Correct reset\never disrupted"))
        ax.set_title(f"Strategic{l}",loc="left")
        style(ax,"Observed rate (%)",zero=False)
    render(fig,"03_stationary_routing_and_switching")


def main():
    require(sys.dont_write_bytecode and read(ANALYSIS)["status"]=="PASS" and not FIGURES.exists(),
            "The full Stationary analysis is required for figures.")
    absolute()
    primary()
    routing()
    paths = sorted([*FIG.glob("*.svg"), *FIG.glob("*.png")])
    require(len(paths)==6,"Missing a vector or preview figure.")
    seal(FIGURES,dict(status="PASS",pairs=3,analysis_sha256=sha(ANALYSIS),
                      artifact_sha256={p.relative_to(OWNER).as_posix():sha(p) for p in paths}))
    print("[figures] three vector figures and PNG previews saved",flush=True)


if __name__ == "__main__":
    main()

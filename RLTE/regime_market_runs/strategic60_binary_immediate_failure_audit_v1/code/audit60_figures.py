
"""Create the six requested scientific figures from audited tables."""
import csv
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from audit60_io import ANALYSIS, OWNER, TABLES, read, require

SCENARIOS=("single","double","triple")
BLUE="#2469a0"
ORANGE="#c35826"
TEAL="#117c73"
VIOLET="#7851a8"
DARK="#152d3d"
COLORS={"G":DARK,"Binary-Immediate":ORANGE,"Oracle-Immediate":TEAL}
CONTRASTS=("Binary-Immediate − G","Binary-Immediate − Oracle-Immediate","Oracle-Immediate − G")
BINS=("(0,5]","(5,10]","(10,15]","(15,30]","(30,150]")


def rows(name):
    with (TABLES/(name+".csv")).open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def view(records,lots,scenario,**fields):
    return [r for r in records if r["inventory"]==str(lots) and r["scenario"]==scenario
            and all(r[k]==str(v) for k,v in fields.items())]


def item(records,lots,scenario,**fields):
    results=view(records,lots,scenario,**fields)
    require(len(results)==1,f"Figure input is not unique for {lots}/{scenario}: {fields}.")
    return results[0]


def val(row,key):
    value=row[key]
    return float(value) if value else np.nan


def figure(title,xlabel,ylabel):
    fig,ax=plt.subplots(1,3,figsize=(13.0,4.4),sharey=True,layout="constrained")
    fig.suptitle(title,fontsize=16,weight="bold")
    fig.supxlabel(xlabel,fontsize=11)
    fig.supylabel(ylabel,fontsize=11)
    for sc,a in zip(SCENARIOS,ax,strict=True):
        a.set_title(sc.title(),loc="left",weight="bold",fontsize=11)
    return fig,ax


def finish(fig,name):
    path=OWNER/"figures"/(name+".png")
    with path.open("xb") as f:
        fig.savefig(f,format="png",dpi=170,facecolor="white",bbox_inches="tight")
    plt.close(fig)


def reset_probability():
    data=rows("reset_error_probability_distribution")
    fig,ax=figure("Strategic60 reset probabilities separate BUY and SELL imperfectly",
                  "Frozen Static-5s probability of BUY","Share of observations within true regime")
    for sc,a in zip(SCENARIOS,ax,strict=True):
        for regime,color in (("BUY",BLUE),("SELL",ORANGE)):
            rr=view(data,60,sc,true_regime=regime)
            levels=[val(x,"low") for x in rr]+[1.]
            a.stairs([val(x,"fraction") for x in rr],levels,color=color,label=f"True {regime}",linewidth=2)
        a.axvline(.5,color=DARK,ls="--",lw=1)
        a.set_xlim(0,1)
        a.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.))
    ax[-1].legend(frameon=False,fontsize=9)
    finish(fig,"reset_probability_by_true_direction")


def reset_reward():
    data=rows("classifier_error_reward_association")
    fig,ax=figure("Strategic60 paired reward gaps by reset correctness",
                  "Paired mean difference and exploratory 95% interval","Initial prediction")
    for sc,a in zip(SCENARIOS,ax,strict=True):
        for k,label in enumerate(("Wrong reset","Correct reset")):
            for j,(contrast,color) in enumerate(zip(CONTRASTS[:2],(BLUE,ORANGE),strict=True)):
                r=item(data,60,sc,group=label,contrast=contrast)
                m=val(r,"mean")
                y=k+(-.10 if j==0 else .10)
                a.errorbar(m,y,xerr=[[max(0,m-val(r,"ci_low"))],[max(0,val(r,"ci_high")-m)]],
                           color=color,marker="o",markersize=5,capsize=3,lw=1.5)
        a.set_yticks([0,1],["Wrong reset","Correct reset"])
        a.axvline(0,color=DARK,lw=.9)
        a.set_ylim(-.45,1.45)
        a.grid(axis="y",visible=False)
    ax[-1].legend(handles=[Line2D([],[],color=c,marker="o",label=l)
                  for c,l in zip((BLUE,ORANGE),("Binary − G","Binary − Oracle"),strict=True)],
                  frameon=False,fontsize=9,loc="lower left")
    finish(fig,"reward_gap_by_reset_correctness")


def early_fills():
    data=rows("cumulative_reward_gap")
    fig,ax=plt.subplots(2,3,figsize=(13,6.3),layout="constrained",sharey=True,sharex=True)
    for i,lots in enumerate((20,60)):
        for j,sc in enumerate(SCENARIOS):
            a=ax[i,j]
            a.set_title(f"Strategic{lots} {sc}",loc="left",weight="bold",fontsize=10)
            pair=view(data,lots,sc,group="All seeds",contrast=CONTRASTS[0])
            o=view(data,lots,sc,group="All seeds",contrast=CONTRASTS[2])
            for policy,d,k in (("Binary-Immediate",pair,"candidate_mean_sold_lots"),
                               ("G",pair,"comparator_mean_sold_lots"),("Oracle-Immediate",o,"candidate_mean_sold_lots")):
                paint=[r for r in d if val(r,"nominal_clock_s")<=15]
                a.plot([val(r,"nominal_clock_s") for r in paint],[val(r,k)/lots for r in paint],
                       label=policy,color=COLORS[policy],lw=1.8,marker="o",markersize=4)
            a.set_xticks([0,5,10,15])
            a.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.))
    ax[0,2].legend(frameon=False,fontsize=8)
    fig.suptitle("The specialists settle larger fractions of the parent order early",fontsize=16,weight="bold")
    fig.supxlabel("Native elapsed time in seconds")
    fig.supylabel("Mean share of parent order sold")
    finish(fig,"cumulative_filled_first_15s")


def reversal_probabilities():
    data=rows("post_reversal_age_profiles")
    fig,ax=figure("Strategic60 classifier probabilities after executed reversals",
                  "Seconds since the native reversal, grouped by pre-action observation","Mean frozen Temporal-5s P(BUY)")
    for sc,a in zip(SCENARIOS,ax,strict=True):
        for side,color in (("BUY→SELL",ORANGE),("SELL→BUY",BLUE)):
            d={r["elapsed_bin_seconds"]:r for r in view(data,60,sc,reversal_direction=side)}
            a.plot(range(5),[val(d[b],"average_p_buy") for b in BINS],marker="o",lw=1.8,color=color,label=side)
        a.axhline(.5,color=DARK,lw=.9,ls="--")
        a.set_xticks(range(5),["0–5","5–10","10–15","15–30",">30"])
        a.set_ylim(.0,1.)
    ax[-1].legend(frameon=False,fontsize=9,loc="best")
    finish(fig,"temporal_probability_after_reversal")


def streaks():
    data=rows("classifier_error_reward_association")
    groups=[f"Observed BUY→SELL, longest wrong run {s}" for s in ("0","1","2","≥3")]
    fig,ax=figure("Strategic60 reward gaps by longest false-BUY run after BUY→SELL",
                  "Consecutive false BUY decisions in one observed SELL epoch","Binary − Oracle mean and exploratory 95% interval")
    for sc,a in zip(SCENARIOS,ax,strict=True):
        for k,group in enumerate(groups):
            r=item(data,60,sc,group=group,contrast=CONTRASTS[1])
            if val(r,"n")==0:
                continue
            m=val(r,"mean")
            a.errorbar(k,m,yerr=[[max(0,m-val(r,"ci_low"))],[max(0,val(r,"ci_high")-m)]],
                       color=ORANGE,marker="o",markersize=5,capsize=3,lw=1.5)
            a.annotate(f"n={int(r['n']):,}",(k,m),xytext=(0,10),textcoords="offset points",ha="center",fontsize=8)
        a.axhline(0,color=DARK,lw=.9)
        a.set_xticks(range(4),["0","1","2","≥3"])
        a.margins(x=.13,y=.19)
    finish(fig,"sell_false_buy_run_reward")


def reward_clock():
    data=rows("cumulative_reward_gap")
    fig,ax=figure("Strategic60 paired native reward gaps over elapsed time",
                  "Native elapsed time in seconds, settled accounting","Mean cumulative paired reward gap")
    for sc,a in zip(SCENARIOS,ax,strict=True):
        for group,style in (("All seeds","-"),("Correct reset","--")):
            for contrast,color in zip(CONTRASTS[:2],(BLUE,ORANGE),strict=True):
                d=view(data,60,sc,group=group,contrast=contrast)
                a.plot([val(r,"nominal_clock_s") for r in d],[val(r,"mean_cumulative_reward_gap") for r in d],
                       color=color,lw=1.7,ls=style)
        a.axhline(0,color=DARK,lw=.9)
    ax[-1].legend(handles=[Line2D([],[],color=BLUE,label="Binary − G"),Line2D([],[],color=ORANGE,label="Binary − Oracle"),
                            Line2D([],[],color=DARK,label="All seeds"),Line2D([],[],color=DARK,ls="--",label="Correct reset")],
                  frameon=True,fontsize=8,loc="lower right")
    finish(fig,"cumulative_paired_native_reward")


if __name__=="__main__":
    require(sys.dont_write_bytecode and read(ANALYSIS)["status"]=="PASS","Audited tables are required before plotting.")
    plt.rcParams.update({"font.family":"DejaVu Sans","axes.spines.top":False,"axes.spines.right":False,
                         "axes.grid":True,"grid.alpha":.24,"axes.axisbelow":True,"text.color":DARK,
                         "axes.labelcolor":DARK,"xtick.color":DARK,"ytick.color":DARK,"axes.titlecolor":DARK})
    for plot in (reset_probability,reset_reward,early_fills,reversal_probabilities,streaks,reward_clock):
        plot()
    print("[figures] Six diagnostic figures written",flush=True)

"""Generate eight static scientific figures for all registered scenarios."""
import csv
from functools import lru_cache
import gzip

import matplotlib
matplotlib.use("Agg")
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import matplotlib.pyplot as plt
import numpy as np

from pilot_io import BINARY, HYBRID, ORACLE, OWNER, POLICIES, SCENARIOS, STATS, require
from pilot_storage import atomic

COLORS = dict(zip(POLICIES,("#263e50","#99661f","#7361a7","#128070","#b94c28","#2572ae")))
SHORT = ("G","F","A","Hybrid","Binary","Oracle")
SC = tuple(SCENARIOS)
INK="#183242"
CLOCK_COLORS={150:"#276783",225:"#b14c26",300:"#1b8270"}
LABELS=[f"{sc} · {SCENARIOS[sc][0]}s" for sc in SC]


@lru_cache(maxsize=None)
def table(name):
    with (STATS/(name+".csv")).open(encoding="utf-8",newline="") as f:
        return tuple(csv.DictReader(f))


def one(name, **values):
    matches = [r for r in table(name) if all(r[k]==str(v) for k,v in values.items())]
    require(len(matches)==1, f"Plot expected one {name} row for {values}.")
    return matches[0]


def save(fig, name):
    with atomic(OWNER/"figures"/(name+".png")) as output:
        fig.savefig(output,format="png",dpi=152,bbox_inches="tight",facecolor="white")
    plt.close(fig)


def effects(policy, name, title):
    fig, ax=plt.subplots(1,2,figsize=(11.3,5.4),sharex=True,sharey=True,layout="constrained")
    fig.suptitle(title, fontsize=15,weight="bold")
    for a,lot in zip(ax,(20,60),strict=True):
        a.set_title(f"Strategic{lot}",loc="left",weight="bold")
        a.axvline(0,color=INK,lw=1)
        for y,sc in enumerate(SC):
            r=one("paired_reward_comparisons", inventory=lot, scenario=sc, candidate=policy, comparator="G",initial_regime="ALL")
            m,lo,hi=[float(r[k]) for k in ("mean_difference","ci95_low","ci95_high")]
            a.errorbar(m,y,xerr=[[m-lo],[hi-m]],fmt="o",capsize=3,lw=1.4,color=CLOCK_COLORS[SCENARIOS[sc][0]])
        a.set_yticks(range(9),LABELS)
        a.grid(axis="y",visible=False)
    ax[0].invert_yaxis()
    fig.supxlabel("Paired native reward difference with exploratory 95% CI")
    save(fig,name)


def all_policies():
    fig,axes=plt.subplots(2,1,figsize=(13.8,7.9),sharex=True,sharey=True,layout="constrained")
    fig.suptitle("Mean native reward for all six policies",fontsize=16,weight="bold")
    for a,lot in zip(axes,(20,60),strict=True):
        a.set_title(f"Strategic{lot}",loc="left",weight="bold")
        for j,policy in enumerate(POLICIES):
            rows=[one("absolute_reward_results",inventory=lot,scenario=s,initial_regime="ALL",policy=policy) for s in SC]
            m,lo,hi=(np.array([float(r[k]) for r in rows]) for k in ("mean_reward","ci95_mean_low","ci95_mean_high"))
            a.errorbar(np.arange(9)+(.103*(j-2.5)),m,yerr=[m-lo,hi-m],fmt="o",capsize=2,
                       markersize=4,lw=1,color=COLORS[policy],label=SHORT[j])
        a.grid(axis="x",visible=False)
        a.axhline(0,color=INK,lw=.75)
    axes[-1].set_xticks(range(9),LABELS)
    axes[0].legend(loc="upper right",ncol=6,frameon=False,fontsize=9)
    fig.supylabel("Mean reward and exploratory 95% seed bootstrap CI")
    save(fig,"all_policy_mean_rewards")


def potential(filename="oracle_advantage_and_routing_gap"):
    fig,axes=plt.subplots(1,2,figsize=(11.4,5.25),sharex=True,sharey=True,layout="constrained")
    fig.suptitle("Oracle advantage and the practical routing gap",fontsize=15,weight="bold")
    adv=table("oracle_advantage_analysis")
    low=min(float(r[k]) for r in adv for k in ("oracle_minus_g_ci95_low","oracle_minus_binary_ci95_low"))
    high=max(float(r[k]) for r in adv for k in ("oracle_minus_g_ci95_high","oracle_minus_binary_ci95_high"))
    label_offsets={
        20: {"S1":(13,12),"S2":(-26,13),"S3":(-20,-18),"S4":(13,-17),"S5":(-8,17),"S7":(13,-18),"S9":(-28,15)},
        60: {"S1":(18,18),"S2":(-29,8),"S3":(-12,-20),"S4":(18,-16),"S5":(21,-8),"S7":(15,12),"S9":(-29,15)},
    }
    for a,lot in zip(axes,(20,60),strict=True):
        a.set_title(f"Strategic{lot}",loc="left",weight="bold")
        a.plot([low,high],[low,high],ls="--",c="#8d999e",lw=1,label="Binary equals G")
        for s in SC:
            r=one("oracle_advantage_analysis",inventory=lot,scenario=s)
            x,x0,x1=[float(r["oracle_minus_g"+k]) for k in ("","_ci95_low","_ci95_high")]
            y,y0,y1=[float(r["oracle_minus_binary"+k]) for k in ("","_ci95_low","_ci95_high")]
            a.errorbar(x,y,xerr=[[x-x0],[x1-x]],yerr=[[y-y0],[y1-y]],fmt="o",capsize=2,alpha=.75,
                       color=CLOCK_COLORS[SCENARIOS[s][0]],lw=1)
            dx,dy=label_offsets[lot].get(s,(7,8))
            a.annotate(s,(x,y),xytext=(dx,dy),textcoords="offset points",fontsize=8,color=INK,ha="center",va="center",
                       bbox={"facecolor":"white","edgecolor":"none","alpha":.88,"pad":.65},
                       arrowprops={"arrowstyle":"-","color":"#839298","lw":.6})
    handles=[Line2D([0],[0],marker="o",linestyle="none",color=c,label=f"{h}s") for h,c in CLOCK_COLORS.items()]
    axes[1].legend(handles=handles,frameon=False,loc="upper left")
    fig.supxlabel("Oracle-Immediate − G with exploratory 95% CI")
    fig.supylabel("Oracle-Immediate − corrected Binary with exploratory 95% CI")
    save(fig,filename)


def grid_curves(source, field, title, ylabel, name):
    fig,axes=plt.subplots(6,3,figsize=(14.2,15.2),sharex=True,sharey=True,layout="constrained")
    fig.suptitle(title,fontsize=17,weight="bold")
    exact_completion=source=="completion_distributions"
    if exact_completion:
        with gzip.open(OWNER/"episodes/native_pilot_episodes.csv.gz","rt",encoding="utf-8",newline="") as f:
            bank=tuple(csv.DictReader(f))
    else:
        bank=table(source)
    for column,(lot,sc) in enumerate((l,s) for l in (20,60) for s in SC):
        a=axes.flat[column]
        rows=[r for r in bank if r["inventory"]==str(lot) and r["scenario"]==sc]
        for policy in POLICIES:
            data=[r for r in rows if r["policy"]==policy]
            if exact_completion:
                ends=np.sort(np.array([float(r["native_completion_s"]) for r in data]))
                a.step(np.r_[0,ends,SCENARIOS[sc][0]],np.r_[0,np.arange(1,len(ends)+1)/len(ends),1],
                       where="post",color=COLORS[policy],lw=1.5)
            else:
                a.plot([float(r["native_time_s"]) for r in data],[float(r[field]) for r in data],
                       color=COLORS[policy],lw=1.5)
        for turn in SCENARIOS[sc][1]:
            a.axvline(turn,color="#b4bfc2",ls=":",lw=.75,zorder=0)
        a.set_title(f"Strategic{lot} · {sc} · {SCENARIOS[sc][0]}s",loc="left",fontsize=9,weight="bold")
        a.set(xlim=(0,300),ylim=(-.023,1.023),xticks=(0,75,150,225,300),yticks=(0,.5,1))
        a.yaxis.set_major_formatter(PercentFormatter(1.))
    labels=[Line2D([0],[0],color=COLORS[p],label=short,lw=2) for p,short in zip(POLICIES,SHORT,strict=True)]
    axes.flat[1].legend(handles=labels,frameon=False,ncol=3,loc="best",fontsize=8)
    fig.supxlabel("Native seconds · dotted lines show scheduled reversals")
    fig.supylabel(ylabel)
    save(fig,name)


def exposure():
    fig,axes=plt.subplots(2,2,figsize=(13.2,7.6),sharex=True,sharey=True,layout="constrained")
    fig.suptitle("Actual reversal exposure and usable adaptation opportunities",fontsize=16,weight="bold")
    for i,(k,title) in enumerate((("executed","Executed reversals"),("meaningful_adaptation_opportunities","Reversals with ≥2 valid post-event decisions"))):
        for j,lot in enumerate((20,60)):
            a=axes[i,j]
            vals=np.array([[int(one("actual_reversal_exposure",inventory=lot,scenario=sc,policy=p)[k])/256
                             for sc in SC] for p in POLICIES])
            im=a.imshow(vals,aspect="auto",cmap="YlGnBu",vmin=0,vmax=3)
            a.set_title(f"Strategic{lot} · {title}",loc="left",fontsize=10,weight="bold")
            a.set_yticks(range(6),SHORT)
            a.set_xticks(range(9),SC)
            a.grid(False)
            for r in range(6):
                for c in range(9):
                    a.text(c,r,f"{vals[r,c]:.2f}",ha="center",va="center",
                           fontsize=8,color="white" if vals[r,c]>1.65 else INK)
    fig.colorbar(im,ax=axes,shrink=.77,pad=.02,label="Events per native episode")
    save(fig,"executed_reversal_exposure")


def temporal(filename="temporal_accuracy_by_persistence"):
    fig,axes=plt.subplots(2,2,figsize=(12,7.2),sharex=True,sharey=True,layout="constrained")
    fig.suptitle("Frozen Temporal-5s accuracy and nominal regime persistence",fontsize=15,weight="bold")
    durations={s:h/(1+len(t)) for s,(h,t) in SCENARIOS.items()}
    order=sorted(SC,key=lambda s:durations[s])
    values=[float(r["accuracy"]) for r in table("temporal_classification") if r["phase"] in
            ("temporal all","post-reversal temporal") and r["accuracy"]]
    floor=min(.5,float(np.floor(min(values)*10))/10)
    for i,phase in enumerate(("temporal all","post-reversal temporal")):
        for j,lot in enumerate((20,60)):
            a=axes[i,j]
            a.set_title(f"Strategic{lot} · {'all later decisions' if i==0 else 'observed post-reversal'}",
                        loc="left",fontsize=10,weight="bold")
            for k,policy in enumerate((HYBRID,BINARY)):
                for index,s in enumerate(order):
                    r=one("temporal_classification",inventory=lot,scenario=s,policy=policy,phase=phase)
                    x=index+(-.12 if k==0 else .12)
                    if r["accuracy"] == "":
                        a.plot(x,floor,marker="x",color=COLORS[policy],ms=6)
                        continue
                    yy=float(r["accuracy"])
                    a.plot(x,yy,marker=("s","o")[k],ms=6,color=COLORS[policy])
            a.set(ylim=(floor-.04,1.02),xticks=range(9))
            a.set_xticklabels([f"{s}\n{durations[s]:g}s" for s in order],fontsize=8)
            a.set_yticks(np.arange(floor,1.01,.1))
            a.yaxis.set_major_formatter(PercentFormatter(1.))
            a.grid(axis="x",visible=False)
    lines=[Line2D([0],[0],linestyle="none",marker=marker,color=COLORS[p],label=label)
           for p,marker,label in ((HYBRID,"s","Hybrid"),(BINARY,"o","Binary"))]
    axes[0,1].legend(handles=lines,loc="lower right",frameon=False)
    fig.supxlabel("Scenarios ordered by nominal mean regime duration · × denotes zero observed decisions")
    fig.supylabel("Descriptive accuracy across realized pre-action decisions")
    save(fig,filename)


def style():
    plt.rcParams.update({"font.family":"DejaVu Sans","axes.spines.top":False,"axes.spines.right":False,
        "axes.grid":True,"grid.alpha":.19,"axes.axisbelow":True,"text.color":INK,"axes.labelcolor":INK,"axes.titlecolor":INK})


if __name__=="__main__":
    style()
    effects(ORACLE,"oracle_minus_g","Oracle-Immediate versus the frozen Generalist")
    effects(BINARY,"binary_minus_g","Corrected Binary routing versus the frozen Generalist")
    all_policies()
    potential()
    grid_curves("remaining_inventory_curves","mean_remaining_fraction","Mean remaining inventory by experimental condition",
                "Fraction of parent-order lots remaining","remaining_inventory_over_time")
    grid_curves("completion_distributions","empirical_fraction_completed","Empirical native completion-time distributions",
                "Fraction of episodes completed","completion_time_distributions")
    exposure()
    temporal()
    print("[figures] 8 checked-design scientific figures generated",flush=True)


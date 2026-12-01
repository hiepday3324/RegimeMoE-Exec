
"""Plot the sealed-cohort routing diagnostics using the derived audit tables."""
from __future__ import annotations

import csv
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from fidelity_io import OWNER, TABLES, require

CELLS=("20/single","20/double","20/triple","60/single","60/double","60/triple")
LABELS=("S20 single","S20 double","S20 triple","S60 single","S60 double","S60 triple")
BLUE="#246b99"
ORANGE="#b25e2b"
GRAY="#9ca7b3"
RED="#ae4654"
INK="#223146"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,
    "axes.spines.right":False,"axes.grid":True,"grid.alpha":.17,"axes.axisbelow":True,
    "legend.frameon":False,"axes.titlepad":7,"figure.facecolor":"white","axes.facecolor":"white"})


def records(name):
    with (TABLES/(name+".csv")).open(newline="",encoding="utf-8") as f:
        return list(csv.DictReader(f))


def select(rows,**items):
    return [r for r in rows if all(r[k]==str(v) for k,v in items.items())]


def one(rows,**selectors):
    found=select(rows,**selectors)
    require(len(found)==1,f"Unexpected plot selection {selectors}.")
    return found[0]


def label_percent(ax):
    ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    ax.set_ylim(0,1.01)


def save(fig,name,directory=None):
    destination=directory or OWNER/"figures"
    with (destination/(name+".png")).open("xb") as f:
        fig.savefig(f,format="png",dpi=180,metadata={"Title":name.replace("_"," ")})
    plt.close(fig)


def activation():
    data=records("routing_fidelity_by_condition")
    results=[one(data,policy="Hybrid-5s",condition=c,phase="ALL") for c in CELLS]
    fig,ax=plt.subplots(figsize=(11,4.8),layout="constrained")
    groups=np.arange(len(CELLS))
    for k,mode in enumerate(("decision","time")):
        base=np.zeros(len(CELLS))
        p=groups+.19*(2*k-1)
        for key,color,text in (("CSAR",BLUE,"Correct specialist"),("GAR",GRAY,"G active"),("WSAR",RED,"Wrong specialist")):
            h=np.array([float(row[f"{mode}_{key}"]) for row in results])
            ax.bar(p,h,bottom=base,width=.34,color=color,label=text if k==0 else None,edgecolor="white",linewidth=.55)
            for xpos,y,lift in zip(p,base,h,strict=True):
                if lift>=.055:
                    ax.text(xpos,y+lift/2,f"{lift:.0%}",ha="center",va="center",fontsize=8,color="white" if key!="GAR" else INK)
            base+=h
        for j in range(len(CELLS)):
            ax.text(p[j],-.026,"D" if k==0 else "T",ha="center",va="top",color=INK,fontsize=9,clip_on=False)
    ax.set_xticks(groups,LABELS)
    ax.tick_params(axis="x",pad=17)
    label_percent(ax)
    ax.set_ylabel("Share of eligible decisions or seconds")
    ax.set_title("Hybrid-5s active expert by true regime",loc="left",fontweight="bold",fontsize=15)
    ax.legend(ncol=3,loc="upper center",bbox_to_anchor=(.5,-.17))
    fig.text(.5,.005,"D  observed decisions     T  held-expert time split at executed reversals",ha="center",fontsize=9)
    save(fig,"01_specialist_and_g_exposure")


def classification():
    r=select(records("classifier_vs_actual_expert"),policy="Hybrid-5s",phase="Temporal later")
    fig,axs=plt.subplots(1,2,figsize=(10,4.6),layout="constrained")
    cats=("correct specialist","G active","wrong specialist")
    for ax,lot in zip(axs,(20,60),strict=True):
        mat=np.array([[sum(int(x["decisions"]) for x in r if x["inventory"]==str(lot)
                     and x["binary_correct"]==b and x["activated_category"]==k) for k in cats] for b in ("True","False")])
        share=mat / mat.sum(axis=1)[:,None]
        coloring=ax.imshow(share,vmin=0,vmax=1,cmap="Blues",aspect="auto")
        ax.set_xticks(range(3),("Correct F/A","G active","Wrong F/A"))
        ax.set_yticks((0,1),("Binary correct","Binary incorrect"))
        ax.set_title(f"Strategic{lot}",loc="left",fontweight="bold")
        for i,j in np.ndindex(mat.shape):
            ax.text(j,i,f"{share[i,j]:.1%}\n{mat[i,j]:,}",ha="center",va="center",
                    color="white" if share[i,j]>.52 else INK,fontsize=11)
        ax.grid(False)
    fig.colorbar(coloring,ax=axs,shrink=.78,format=PercentFormatter(1))
    fig.suptitle("Correct direction and active expert are different outcomes",fontweight="bold",fontsize=14)
    fig.supxlabel("Temporal decisions grouped by binary correctness then by expert active",fontsize=10)
    save(fig,"02_binary_vs_active_expert")


def reversal():
    rows=records("post_reversal_fidelity_curve")
    fig,axs=plt.subplots(2,2,figsize=(11,7.3),layout="constrained",sharey=True,sharex=True)
    fig.suptitle("Nomination and activation after executed reversals",fontweight="bold",fontsize=15)
    for i,lot in enumerate((20,60)):
        for j,direction in enumerate(("BUY→SELL","SELL→BUY")):
            ax=axs[i,j]
            ax.set_title(f"Strategic{lot}  {direction}",loc="left",fontweight="bold")
            for stack,color in (("Hybrid-Old",ORANGE),("Hybrid-5s",BLUE)):
                r=select(rows,inventory=lot,policy=stack,direction=direction)
                points=[]
                for upper in range(5,46,5):
                    chunk=[x for x in r if int(x["age_bin_upper_inclusive_seconds"])==upper]
                    weights=np.array([int(x["decisions"]) for x in chunk])
                    if not weights.size:
                        continue
                    weighted=lambda k:np.average([float(x[k]) for x in chunk],weights=weights)
                    points.append([weighted(key) for key in ("mean_actual_seconds","matching_nomination_rate","correct_activation_rate")])
                a=np.asarray(points)
                ax.plot(a[:,0],a[:,2],color=color,lw=2,marker="o",ms=3,label=stack+" active")
                ax.plot(a[:,0],a[:,1],color=color,ls="--",lw=1.4,label=stack+" nominee")
            label_percent(ax)
            ax.set_xlim(0,45)
            if i==1:
                ax.set_xlabel("Seconds since actual executed reversal")
            if j==0:
                ax.set_ylabel("Share of observed decisions")
    axs[0,0].legend(fontsize=8,loc="lower right")
    fig.supxlabel("First 45 seconds shown. Each point uses observed decision rows within its 5-second bin.",fontsize=9)
    save(fig,"03_post_reversal_adaptation")


def reward(directory=None):
    rows=records("routing_fidelity_reward_association")
    selected=(
        ("no wrong specialist at any decision","No wrong active decision"),
        ("one or more wrong specialist decisions","Any wrong active decision"),
        ("90% or more correct-specialist time","≥90% correct time"),
        ("G for at least half of elapsed time","G for ≥50% of time"),
        ("perfect binary at every observation","Perfect direction"),
        ("perfect specialist active at every decision","Perfect active specialist"),
        ("at least one eligible correct adaptation","Eligible correct adaptation"),
        ("at least one missed eligible adaptation","Eligible miss"),
    )
    fig,axes=plt.subplots(2,3,figsize=(14,7.1),layout="constrained",sharex=True)
    fig.suptitle("Hybrid-5s − G among observed routing subgroups",fontweight="bold",fontsize=15)
    interval_limits=[]
    for index,(cell,ax) in enumerate(zip(CELLS,axes.flat,strict=True)):
        vals=[one(rows,condition=cell,policy="Hybrid-5s",group=tag) for tag,_ in selected]
        m=np.array([float(r["mean"]) for r in vals])
        ri=np.array([[float(r["ci_low"]),float(r["ci_high"])] for r in vals])
        interval_limits.append((ri.min(),ri.max()))
        y=np.arange(len(vals))
        ax.errorbar(m,y,xerr=np.abs(ri-m[:,None]).T,fmt="o",ms=4,lw=1.3,capsize=2.5,color=BLUE)
        ax.axvline(0,color=ORANGE,lw=.9)
        ax.set_yticks(y,[k for _,k in selected] if index%3==0 else [])
        ax.set_ylim(len(vals)-.4,-.7)
        ax.set_title(LABELS[index],loc="left",fontweight="bold")
        for yy,row in enumerate(vals):
            ax.text(.98,yy,f"{int(row['n']):,}",transform=ax.get_yaxis_transform(),ha="right",va="center",fontsize=7,color=INK)
        if index>=3:
            ax.set_xlabel("Mean paired gap, exploratory 95% CI")
    left,right=np.min(interval_limits,axis=0)[0],np.max(interval_limits,axis=0)[1]
    width=right-left
    axes.flat[0].set_xlim(left-width*.05,right+width*.22)
    fig.supxlabel("Right-hand numbers are matched seeds. Cohorts are defined by Hybrid's realized path.",fontsize=9)
    save(fig,"04_reward_by_fidelity",directory)


def inventory():
    rows=records("routing_fidelity_by_regime")
    fig,axs=plt.subplots(1,2,figsize=(11,4.7),layout="constrained",sharey=True)
    x=np.arange(3)
    fig.suptitle("Specialist precision by visible BUY and SELL",fontweight="bold",fontsize=15)
    for ax,regime in zip(axs,("BUY","SELL"),strict=True):
        for lot,color in ((20,BLUE),(60,ORANGE)):
            r=[one(rows,condition=f"{lot}/{scenario}",true_regime=regime,phase="ALL",policy="Hybrid-5s")
               for scenario in ("single","double","triple")]
            for idx,mode in enumerate(("decision","time")):
                key=mode+"_specialist_precision"
                p=np.array([float(z[key]) for z in r])
                interval=np.array([[float(z[key+"_ci_low"]),float(z[key+"_ci_high"])] for z in r])
                ax.errorbar(x+(.07 if lot==60 else -.07),p,yerr=np.abs(interval-p[:,None]).T,
                    color=color,marker="s" if idx else "o",ms=4,ls="--" if idx else "-",capsize=2,label=f"S{lot} {mode}")
        ax.set_xticks(x,("Single","Double","Triple"))
        label_percent(ax)
        ax.set_title(regime+" regime",loc="left",fontweight="bold")
        ax.set_xlabel("Reversal schedule")
    axs[0].set_ylabel("Correct among F/A only")
    axs[1].legend(fontsize=8,loc="lower right")
    save(fig,"05_inventory_precision")


def main():
    require(not list((OWNER/"figures").glob("*.png")),"Figure destination already used.")
    activation();classification();reversal();reward();inventory()
    print("[plots] five fidelity figures rendered",flush=True)


if __name__=="__main__":
    main()

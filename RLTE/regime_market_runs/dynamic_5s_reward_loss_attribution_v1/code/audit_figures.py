
"""Render publication-style diagnostic figures from the completed audit tables."""
from __future__ import annotations

import csv
import gzip
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from audit_integrity import OWNER, require

COLOR = {"G":"#536476", "F":"#c88000", "A":"#278178", "Hybrid-5s":"#1969a3",
         "Static-5s":"#944f96", "difference":"#323e4d"}
CELLS = ("20/single","20/double","20/triple","60/single","60/double","60/triple")
CELLS_LABEL = [f"Strategic{key.replace('/', ' · ')}" for key in CELLS]
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,
                     "axes.spines.right":False,"axes.grid":True,"grid.alpha":.17,"axes.axisbelow":True,
                     "legend.frameon":False,"axes.titlepad":8,"figure.facecolor":"white","axes.facecolor":"white"})


def read_table(name,gz=False):
    ext = ".csv.gz" if gz else ".csv"
    access=gzip.open if gz else open
    with access(OWNER/"tables"/(name+ext),"rt",encoding="utf-8",newline="") as stream:
        return list(csv.DictReader(stream))


def subset(rows,**selectors):
    return [row for row in rows if all(row[key]==value for key,value in selectors.items())]


def panels(title):
    figure,axes=plt.subplots(2,3,figsize=(12,6.9),layout="constrained")
    figure.suptitle(title,fontweight="bold",fontsize=15)
    for ax,name in zip(axes.flat,CELLS_LABEL,strict=True):
        ax.set_title(name,loc="left",fontsize=10,fontweight="bold")
    return figure,axes.flat


def save(figure,name):
    path=OWNER/"figures"/(name+".png")
    with path.open("xb") as stream:
        figure.savefig(stream,format="png",dpi=180,metadata={"Title":name.replace("_"," ")})
    plt.close(figure)


def distribution(data):
    fig,axes=panels("Hybrid-5s minus G across matched seeds")
    x=[float(r["Hybrid-5s_minus_G"]) for r in data]
    lo,hi=np.floor(min(x)*10)/10,np.ceil(max(x)*10)/10
    bins=np.arange(lo,hi+.10001,.1)
    for cell,ax in zip(CELLS,axes,strict=True):
        values=np.array([float(row["Hybrid-5s_minus_G"]) for row in subset(data,condition=cell)])
        ax.hist(values,bins=bins,weights=np.ones(len(values))*100/len(values),color=COLOR["Hybrid-5s"],alpha=.86)
        ax.axvline(0,color="#4a4a4a",lw=1.0)
        ax.axvline(values.mean(),color="#94293e",lw=1.6,ls="--",label="Mean difference")
        ax.set_xlim(lo,hi)
        ax.set_xlabel("Paired native reward difference")
        ax.set_ylabel("% of 10,000 seeds")
    fig.axes[0].legend(loc="upper left",fontsize=8)
    save(fig,"01_hybrid_minus_g_distribution")


def bridge(rows):
    fig,ax=plt.subplots(figsize=(10,5.8),layout="constrained")
    columns=(("Static-5s minus G","Initial policy gap",COLOR["Static-5s"]),
             ("Hybrid-5s minus Static-5s","Temporal increment",COLOR["Hybrid-5s"]),
             ("Hybrid-5s minus G","Total gap",COLOR["difference"]))
    for i,(contrast,label,color) in enumerate(columns):
        valid=[subset(rows,condition=cell,contrast=contrast,cohort="ALL")[0] for cell in CELLS]
        means=np.array([float(r["mean"]) for r in valid])
        interval=np.array([[float(r["ci_low"]),float(r["ci_high"])] for r in valid])
        ax.errorbar(means,np.arange(len(CELLS))+.20*(i-1),xerr=np.abs(interval-means[:,None]).T,
                    fmt="o",color=color,label=label,ms=5,lw=1.4,capsize=2.4)
    ax.axvline(0,lw=1,color="#4a4a4a")
    ax.axhline(2.5,lw=.9,color="#aaa")
    ax.set_yticks(np.arange(len(CELLS)),CELLS_LABEL)
    ax.invert_yaxis()
    ax.set_title("Observed policy-level reward bridge",loc="left",fontweight="bold",fontsize=15)
    ax.set_xlabel("Mean paired difference with exploratory 95% CI")
    ax.legend(ncol=3,loc="lower center",bbox_to_anchor=(.5,-.26))
    save(fig,"02_reward_bridge")


def experts(rows):
    fig,axes=panels("Frozen expert reward by initial regime")
    for cell,ax in zip(CELLS,axes,strict=True):
        for i,policy in enumerate(("G","F","A")):
            values=[float(subset(rows,condition=cell,cohort=d,policy=policy)[0]["mean"]) for d in ("BUY","SELL")]
            ax.bar(np.arange(2)+.24*(i-1),values,width=.22,color=COLOR[policy],label=policy)
        ax.set_xticks([0,1],["BUY start","SELL start"])
        ax.set_ylim(-2.05,.16)
        ax.axhline(0,color="#555",lw=.85)
        ax.set_ylabel("Mean episode reward")
    fig.axes[0].legend(ncol=3,loc="upper right",fontsize=9)
    save(fig,"03_frozen_experts_by_regime")


def switches(rows):
    fig,axes=panels("Paired reward gaps by observed Hybrid-5s switch count")
    groups=("zero switches","one switch","two switches","three or more")
    for cell,ax in zip(CELLS,axes,strict=True):
        items=[subset(rows,condition=cell,cohort="ALL",group=name)[0] for name in groups]
        series=[dict(med=float(row["median"]),q1=float(row["q25"]),q3=float(row["q75"]),whislo=float(row["q05"]),
                     whishi=float(row["q95"]),mean=float(row["mean"]),fliers=[]) for row in items]
        ax.bxp(series,showfliers=False,showmeans=True,patch_artist=True,
               boxprops={"facecolor":"#d9e7f2","edgecolor":COLOR["Hybrid-5s"]},
               meanprops={"marker":"D","markerfacecolor":"#94293e","markeredgecolor":"none","markersize":4},
               medianprops={"color":"#152f4a","linewidth":1.3})
        ax.set_xticks(range(1,5),[f"{i}\n{int(r['n']):,}" for i,r in zip(("0","1","2","3+"),items,strict=True)])
        ax.set_ylabel("Hybrid-5s minus G")
        ax.set_xlabel("Switches and seed count")
        ax.axhline(0,color="#555",lw=.85)
    save(fig,"04_switch_count_and_reward")


def timeline(rows):
    fig,axes=panels("Cumulative reward gap along the native decision clock")
    plans=((75,),(45,90),(30,66,102))*2
    for cell,ax,times in zip(CELLS,axes,plans,strict=True):
        for contrast,color in (("Hybrid-5s minus G",COLOR["difference"]),
                               ("Static-5s minus G",COLOR["Static-5s"]),
                               ("Hybrid-5s minus Static-5s",COLOR["Hybrid-5s"])):
            chosen=subset(rows,condition=cell,cohort="ALL",contrast=contrast)
            ax.plot([int(r["time_seconds"]) for r in chosen],[float(r["mean"]) for r in chosen],
                    label=contrast.replace(" minus "," − "),color=color,lw=1.8)
        for t in times:
            ax.axvline(t,color="#999",lw=.85,ls="--")
        ax.axhline(0,color="#999",lw=.85)
        ax.set_xlim(0,150)
        ax.set_xticks([0,30,60,90,120,150])
        ax.set_ylabel("Cumulative reward difference")
        ax.set_xlabel("Settled decision boundary, seconds")
    fig.axes[0].legend(fontsize=8,loc="lower left")
    save(fig,"05_reward_gap_by_clock")


def main():
    require(not list((OWNER/"figures").glob("*.png")),"Figure destination already used.")
    distribution(read_table("seed_bridges",gz=True))
    bridge(read_table("reward_bridge_by_condition"))
    experts(read_table("policy_execution_profile"))
    switches(read_table("switching_reward_associations"))
    timeline(read_table("reward_clock_profile"))
    print("[figures] five plots rendered")


if __name__=="__main__":
    main()

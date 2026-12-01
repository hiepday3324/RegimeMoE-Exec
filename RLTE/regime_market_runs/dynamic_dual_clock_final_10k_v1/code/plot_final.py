"""Five paper figures as vector SVG and high-resolution PNG preview."""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyze_final import csv_rows
from df_io import ANALYSIS,A,DUAL,F,FIG,G,LOTS,O,OWNER,P,SCENARIOS,STATS,read,require,seal,sha
from df_store import atomic
from plot_audit import errs,new,style

FIGURES=FIG/"figure_manifest.json"
COLORS=("#84939a","#138174","#b65e2d","#7351ab","#2d5593")
MARKS={p:COLORS[j] for j,p in enumerate(P)}
matplotlib.rcParams["svg.fonttype"]="none"


def indexed(name,*keys):
    return {tuple(r[k] for k in keys):r for r in csv_rows(STATS/name)}


def render(fig,stem):
    for fmt in ("svg","png"):
        options=dict(format=fmt,bbox_inches="tight",pad_inches=.23)
        if fmt=="svg":
            options["metadata"]={"Date":None}
        else:
            options["dpi"]=230
        with atomic(FIG/f"{stem}.{fmt}") as f:
            fig.savefig(f,**options)
    plt.close(fig)


def padded(seq):
    lo,hi=min(0,min(seq)),max(0,max(seq))
    width=max(.02,hi-lo)
    return lo-.07*width,hi+.07*width


def absolute():
    data=indexed("absolute_rewards.csv","inventory","scenario","policy")
    fig,ax=new("Absolute native reward at the 15-second execution clock",
       "10,000 matched seeds per cell  ·  Whole-seed marginal 95% confidence intervals",
       shape=(2,3),size=(12.7,7.6))
    fig.subplots_adjust(top=.82,bottom=.14,wspace=.3,hspace=.50)
    limits=padded([float(r[k]) for r in data.values() for k in ("marginal_ci95_low","marginal_ci95_high")])
    for i,l in enumerate(LOTS):
        for j,s in enumerate(SCENARIOS):
            panel=ax[i,j]
            for k,p in enumerate(P):
                row=data[str(l),s,p]
                vals=[[float(row[f])] for f in ("mean_reward","marginal_ci95_low","marginal_ci95_high")]
                errs(panel,[k],*vals,color=MARKS[p])
            panel.set_xticks(range(len(P)),("G15","F15","A15","DualClock\nMoE","Oracle15"))
            panel.set_title(f"Strategic{l} · {s}",loc="left")
            panel.set_ylim(*limits)
            style(panel,"Native reward per initial lot" if j==0 else None)
    render(fig,"01_absolute_mean_reward")


def comparison(stem,title,ylabel,pairs,palette):
    rec=indexed("primary_paired_comparisons.csv","inventory","scenario","candidate","comparator")
    description="10,000 matched seeds per estimate  ·  Simultaneous 95% confidence intervals across 30 prespecified contrasts"
    fig,axes=new(title,description,size=(11.9,5.1))
    limits=padded([float(rec[str(l),s,a,b][k]) for l in LOTS for s in SCENARIOS for a,b,_ in pairs
                   for k in ("simultaneous_ci95_low","simultaneous_ci95_high")])
    for ax,l in zip(axes[0],LOTS):
        for j,((a,b,label),color) in enumerate(zip(pairs,palette)):
            group=[rec[str(l),s,a,b] for s in SCENARIOS]
            points=[[float(r[k]) for r in group] for k in ("mean_difference","simultaneous_ci95_low","simultaneous_ci95_high")]
            errs(ax,np.arange(len(group))+(j-(len(pairs)-1)/2)*.17,*points,color=color,label=label)
        ax.set_ylim(*limits)
        ax.set_xticks(range(len(SCENARIOS)),tuple(SCENARIOS))
        ax.set_title(f"Strategic{l}",loc="left")
        style(ax,ylabel)
    if len(pairs)>1:
        fig.legend(*axes[0,0].get_legend_handles_labels(),loc="lower center",ncol=len(pairs),bbox_to_anchor=(.50,.005))
    render(fig,stem)


def recognition():
    rec=indexed("routing_accuracy.csv","inventory","scenario","scope")
    fig,axes=new("DualClock Temporal recognition at actual execution boundaries",
          "Static reset excluded  ·  Rates describe live native boundaries  ·  Counts below show observed first-boundary events",
          size=(12.4,5.5))
    fig.subplots_adjust(top=.81,bottom=.20,wspace=.28)
    groups=(("Temporal all later boundaries","All later boundaries","#7351ab"),
            ("Temporal after any observed reversal","Post-reversal boundaries","#128174"),
            ("Temporal first boundary after reversal","First boundary after each turn","#b65e2d"))
    for ax,l in zip(axes[0],LOTS):
        for j,(name,label,color) in enumerate(groups):
            f=[float(rec[str(l),s,name]["accuracy"])*100 for s in SCENARIOS]
            ax.bar(np.arange(len(f))+(j-1)*.24,f,width=.21,label=label,color=color)
        ax.set_xticks(range(len(SCENARIOS)),[f"{s}\nn={rec[str(l),s,groups[-1][0]]['execution_boundaries']}" for s in SCENARIOS])
        ax.set_title(f"Strategic{l}",loc="left")
        ax.set_ylim(0,100)
        style(ax,"Correct regime recognition (%)",zero=False)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="lower center",ncol=3,bbox_to_anchor=(.5,.015))
    render(fig,"05_temporal_and_post_reversal_accuracy")


def main():
    require(sys.dont_write_bytecode and read(ANALYSIS)["status"]=="PASS" and not FIGURES.exists(),
            "Figures require the complete verified analysis.")
    absolute()
    comparison("02_dualclock_vs_generalist","DualClock MoE versus Generalist G15","Paired reward difference per initial lot",
               ((DUAL,G,"DualClock MoE − G15"),),(MARKS[DUAL],))
    comparison("03_dualclock_vs_fixed_specialists","DualClock MoE versus both fixed specialists","Paired reward difference per initial lot",
               ((DUAL,F,"DualClock MoE − F15"),(DUAL,A,"DualClock MoE − A15")),(MARKS[F],MARKS[A]))
    comparison("04_oracle_vs_dualclock","Remaining reward gap to the privileged Oracle15","Paired reward difference per initial lot",
               ((O,DUAL,"Oracle15 − DualClock MoE"),),(MARKS[O],))
    recognition()
    outputs=sorted([*FIG.glob("*.svg"),*FIG.glob("*.png")])
    require(len(outputs)==10,"Missing publication vector or preview output.")
    seal(FIGURES,dict(status="PASS",analysis_sha256=sha(ANALYSIS),figure_pairs=5,
        artifacts={p.relative_to(OWNER).as_posix():sha(p) for p in outputs}))
    print("[figures] five publication SVGs and PNG previews saved",flush=True)


if __name__=="__main__":
    main()


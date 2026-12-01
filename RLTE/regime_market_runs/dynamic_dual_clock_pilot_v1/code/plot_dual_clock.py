"""Produce four standalone scientific figures from the verified pilot tables."""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyze_dual_clock import csv_rows
from dc_io import ANALYSIS, B15, B5, DUAL, G15, LOTS, O15, OWNER, POLICIES, SCENARIOS, STATS
from dc_io import read,require,seal,sha
from dc_store import atomic
from plot_audit import errs,new,style

FIG=OWNER/"figures"
FIG_RECEIPT=FIG/"figure_receipt.json"
COLORS=("#7c8d99","#405593","#287da4","#718469","#00786e","#a5632e","#8454a8")


def indexed(name,*keys):
    return {tuple(r[k] for k in keys):r for r in csv_rows(STATS/name)}


def save(fig,name):
    with atomic(FIG/name) as buffer:
        fig.savefig(buffer,format="png",dpi=170,bbox_inches="tight",pad_inches=.23)
    plt.close(fig)


def abs_plot():
    d=indexed("absolute_rewards.csv","inventory","scenario","policy")
    fig,ax=new("Absolute native reward across execution clocks",
       "256 matched seeds in each cell · whole-seed marginal 95% intervals · native reward per parent lot",(2,3),(12.6,7.6))
    fig.subplots_adjust(top=.81,bottom=.18,wspace=.32,hspace=.49)
    bounds=(min(float(r["marginal_ci95_low"]) for r in d.values()),
            max(float(r["marginal_ci95_high"]) for r in d.values()))
    for i,lot in enumerate(LOTS):
        for j,sc in enumerate(SCENARIOS):
            a=ax[i,j]
            for k,p in enumerate(POLICIES):
                q=d[str(lot),sc,p]
                errs(a,[k],[float(q["mean"])],[float(q["marginal_ci95_low"])],[float(q["marginal_ci95_high"])],color=COLORS[k])
            a.set_xticks(range(7),("G15","O15","B15","G5","O5","B5","Dual"),rotation=15)
            a.set_title(f"Strategic{lot} · {sc}",loc="left")
            a.set_ylim(min(-.05,bounds[0]-.1),max(.05,bounds[1]+.1))
            style(a,"Mean reward" if j==0 else None)
    fig.text(.08,.07,"O = Oracle-Immediate · B = Binary · B5 uses FixedReset · Dual recognizes at 5s and executes at 15s",
             color="#435169",fontsize=9)
    save(fig,"01_absolute_rewards.png")


def paired_plot():
    d=indexed("paired_comparisons.csv","inventory","scenario","candidate","comparator")
    fig,ax=new("DualClock versus the matched 15s baseline and both Binary controls",
        "256 matched seeds per estimate · simultaneous 95% intervals across the 54 prespecified contrasts",size=(12.1,5.2))
    relevant=[row for (_,_,a,b),row in d.items() if a==DUAL and b in (G15,B15,B5)]
    ymin=min(float(row["simultaneous_ci95_low"]) for row in relevant)-.025
    ymax=max(float(row["simultaneous_ci95_high"]) for row in relevant)+.025
    for a,lot in zip(ax[0],LOTS):
        for i,(p,color) in enumerate(((G15,COLORS[0]),(B15,COLORS[2]),(B5,COLORS[5]))):
            rows=[d[str(lot),sc,DUAL,p] for sc in SCENARIOS]
            vals=[[float(r[k]) for r in rows] for k in ("mean","simultaneous_ci95_low","simultaneous_ci95_high")]
            errs(a,np.arange(len(rows))+(i-1)*.15,*vals,color=color,label=p)
        a.set_xticks(range(len(SCENARIOS)),tuple(SCENARIOS))
        a.set_ylim(ymin,ymax)
        style(a,"DualClock minus comparison policy")
        a.set_title(f"Strategic{lot}",loc="left")
    fig.legend(*ax[0,0].get_legend_handles_labels(),loc="lower center",ncol=3,bbox_to_anchor=(.52,.01))
    save(fig,"02_dual_clock_paired_reward.png")


def boundary_plot():
    sel=indexed("matched_boundary_recognition_comparison.csv","inventory","scenario","period")
    fig,ax=new("Temporal classifiers on the same DualClock execution states",
       "Static reset excluded · 15s execution boundaries · exploratory 95% intervals resample initialization seeds",
       (2,2),(11.7,7.2))
    relevant=[row for (_,_,period),row in sel.items() if period in ("all_temporal","first_15s_after_turn")]
    ymin=min(0,min(float(row["difference_ci95_low"])*100 for row in relevant))-3
    ymax=max(float(row["difference_ci95_high"])*100 for row in relevant)+3
    for j,lot in enumerate(LOTS):
        all_rows=[sel[str(lot),sc,"all_temporal"] for sc in SCENARIOS]
        a=ax[0,j]
        for idx,(field,label,color) in enumerate((("temporal15_accuracy","Temporal-15s",COLORS[2]),
                                                   ("temporal5_accuracy","Temporal-5s",COLORS[-1]))):
            a.bar(np.arange(3)+(idx-.5)*.28,[100*float(r[field]) for r in all_rows],.24,color=color,label=label)
        a.set_xticks(range(3),[f"{s}\nn={r['matched_boundary_ticks']} ticks" for s,r in zip(SCENARIOS,all_rows)])
        a.set_ylim(0,100)
        style(a,"Matched boundary accuracy (%)",zero=False)
        a.set_title(f"Strategic{lot} · all valid boundaries",loc="left")
        a=ax[1,j]
        for idx,(period,label,color) in enumerate((("all_temporal","All later",COLORS[-1]),
            ("first_15s_after_turn","First 15s after a turn",COLORS[5]))):
            rows=[sel[str(lot),sc,period] for sc in SCENARIOS]
            vals=[[100*float(r[k]) for r in rows] for k in ("accuracy_difference","difference_ci95_low","difference_ci95_high")]
            errs(a,np.arange(3)+(idx-.5)*.20,*vals,color=color,label=label)
        a.set_xticks(range(3),tuple(SCENARIOS))
        a.set_ylim(ymin,ymax)
        style(a,"Temporal-5s minus Temporal-15s (pp)")
        a.set_title(f"Strategic{lot} · paired accuracy difference",loc="left")
        a.legend(loc="best",fontsize=8)
    fig.legend(*ax[0,0].get_legend_handles_labels(),loc="upper center",ncol=2,bbox_to_anchor=(.52,.892))
    save(fig,"03_matched_boundary_recognition.png")


def delay_plot():
    d=indexed("adaptation_timing.csv","inventory","scenario","policy","direction")
    fig,ax=new("Earlier nomination and actual executing specialist",
      "DualClock only · actual post-reversal opportunities · medians conditional on a correct nomination or execution",size=(11.5,5.1))
    for a,lot in zip(ax[0],LOTS):
        rows=[d[str(lot),sc,DUAL,"ALL"] for sc in SCENARIOS]
        for j,(key,label,color) in enumerate((("conditional_median_nomination_delay_s","First correct nomination",COLORS[-1]),
              ("conditional_median_execution_delay_s","First correct executing specialist",COLORS[5]))):
            for i,r in enumerate(rows):
                if r[key]:
                    a.bar(i+(j-.5)*.28,float(r[key]),.25,color=color,label=label if i==0 else None)
        a.set_xticks(range(3),[f"{sc}\n{r['events_with_router_opportunity']} / {r['events_with_execution_opportunity']} opportunities"
                              for sc,r in zip(SCENARIOS,rows)])
        a.set_title(f"Strategic{lot}",loc="left")
        style(a,"Seconds after actual reversal",zero=False)
        a.legend(fontsize=8)
    save(fig,"04_nomination_vs_execution_delay.png")


def main():
    require(read(ANALYSIS)["status"]=="PASS" and not FIG_RECEIPT.exists(),"Verified analysis figure scope is not open.")
    abs_plot()
    paired_plot()
    boundary_plot()
    delay_plot()
    paths=sorted(FIG.glob("*.png"))
    require(len(paths)==4 and all(x.read_bytes()[:8]==b"\x89PNG\r\n\x1a\n" for x in paths),"Missing or malformed figures.")
    seal(FIG_RECEIPT,dict(status="PASS",analysis_sha256=sha(ANALYSIS),
         artifacts={x.relative_to(OWNER).as_posix():sha(x) for x in paths}))
    print("[figures] Four scientific figures saved",flush=True)


if __name__=="__main__":
    require(sys.dont_write_bytecode,"Use Python -B.")
    main()


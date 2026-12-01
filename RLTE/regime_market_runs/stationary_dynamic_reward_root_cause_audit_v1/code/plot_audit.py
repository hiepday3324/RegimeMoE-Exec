"""Eight publication-readable figures for the prespecified audit."""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

from analyze_audit import rows
from audit_io import ANALYSIS, CONDITIONS, LOTS, OWNER, POLICIES, STATS, read, require, seal, sha
from audit_metrics import CLOCK_FIELDS, PHASES
from audit_store import atomic

FIG=OWNER/"figures"
RECEIPT=FIG/"figure_receipt.json"
COLOR=("#405493","#007d73","#b95629","#8456ae")
CONDITION_COLOR={"E1":"#28558d","E2":"#8959ad","E3":"#28558d","E4":"#8959ad","E5":"#cc6822","E6":"#cc6822"}
KIND={"E1":"Stationary\n15s","E2":"Stationary\n5s","E3":"Dynamic\n15s","E4":"Dynamic\n5s",
      "E5":"Stationary\n5s / 15s input","E6":"Dynamic\n5s / 15s input"}
FONT={"figure.facecolor":"white","axes.facecolor":"white","axes.edgecolor":"#dae0e6","axes.labelcolor":"#202c3d",
      "text.color":"#202c3d","axes.titleweight":"bold","font.family":"DejaVu Sans","font.size":9,
      "xtick.color":"#344052","ytick.color":"#344052","grid.color":"#e8edf1","grid.linewidth":.75,
      "axes.spines.top":False,"axes.spines.right":False,"legend.frameon":False}
plt.rcParams.update(FONT)


def new(title,subtitle,shape=(1,2),size=(11,4.5)):
    fig,ax=plt.subplots(*shape,figsize=size,squeeze=False)
    fig.suptitle(title,x=.07,y=.985,ha="left",fontsize=15,weight="bold")
    fig.text(.07,.921,subtitle,ha="left",fontsize=9,color="#435169")
    fig.subplots_adjust(top=.82,bottom=.18,left=.08,right=.97,wspace=.28,hspace=.42)
    return fig,ax


def save(fig,name):
    with atomic(FIG/name) as stream:
        fig.savefig(stream,format="png",dpi=170,bbox_inches="tight",pad_inches=.23)
    plt.close(fig)


def errs(ax,x,v,l,h,**style):
    errors=np.array((np.maximum(0,np.asarray(v)-l),np.maximum(0,np.asarray(h)-v)))
    ax.errorbar(x,v,yerr=errors,fmt="o",capsize=2.7,lw=1.3,markersize=4,**style)


def style(ax,label=None,zero=True):
    if label:
        ax.set_ylabel(label)
    ax.grid(True,axis="y")
    ax.set_axisbelow(True)
    if zero:
        ax.axhline(0,color="#8893a2",lw=.65,zorder=1)


def keyed(rs,keys):
    return {tuple(r[k] for k in keys):r for r in rs}


def values(entries,start="simultaneous_ci95"):
    return [np.array([float(r[k]) for r in entries]) for k in ("mean",start+"_low",start+"_high")]


def absolute():
    d=keyed(rows(STATS/"absolute_reward_by_condition.csv"),("inventory","condition","policy","initial_regime"))
    fig,axs=new("Absolute native reward by condition","512 matched seeds per point · whole-seed marginal 95% intervals")
    for lot,ax in zip(LOTS,axs[0]):
        for j,key in enumerate(POLICIES):
            rr=[d[str(lot),sc,key,"ALL"] for sc in CONDITIONS]
            mu,lo,hi=values(rr,"mean_marginal_ci95")
            where=np.arange(6)+(j-1.5)*.17
            errs(ax,where,mu,lo,hi,color=COLOR[j],label=key)
        ax.set_xticks(np.arange(6),[KIND[c] for c in CONDITIONS],rotation=22,ha="right",rotation_mode="anchor")
        ax.set_title(f"Strategic{lot}",loc="left")
        style(ax,"Native reward per parent lot" if lot==20 else None)
    fig.legend(*axs[0,0].get_legend_handles_labels(),loc="lower center",ncol=4,bbox_to_anchor=(.52,-.02))
    save(fig,"01_absolute_reward.png")


def forest_panel(name,title,tags,labels):
    rs=rows(STATS/"factorial_reward_contrasts.csv")
    d=keyed(rs,("inventory","policy","contrast"))
    fig,axs=new(title,"512 matched seeds per estimate · simultaneous 95% intervals from the 148-contrast primary family",size=(11.5,4.7))
    for lot,ax in zip(LOTS,axs[0]):
        for j,key in enumerate(POLICIES):
            v=values([d[str(lot),key,c] for c in tags])
            errs(ax,np.arange(len(tags))+(j-1.5)*.16,*v,color=COLOR[j],label=key)
        ax.set_xticks(range(len(tags)),labels)
        ax.set_title(f"Strategic{lot}",loc="left")
        style(ax,"Paired reward change per parent lot" if lot==20 else None)
    fig.legend(*axs[0,0].get_legend_handles_labels(),loc="lower center",ncol=4,bbox_to_anchor=(.52,.015))
    save(fig,name)


def specialty(letter,regime,number):
    rec=rows(STATS/"specialist_advantage_over_generalist.csv")
    d=keyed([x for x in rec if x["initial_regime"]==regime and x["contrast"]==f"{letter}−G"],("inventory","conditions"))
    dynamic=keyed([x for x in rows(STATS/"specialist_phase_matched_reward_gaps.csv") if
                    x["current_regime"]==regime and x["policy"]==letter],("inventory","condition","phase"))
    fig,axs=new(f"Frozen {letter} versus G while the true regime is {regime}",
          "Top · whole Stationary episodes and simultaneous 95% CI. Bottom · aligned Dynamic phase contributions and exploratory 95% CI.",
          (2,2),(11.8,7))
    for i,lot in enumerate(LOTS):
        ax=axs[0,i]
        r=[d[str(lot),sc] for sc in ("E1","E2","E5")]
        for j,entry in enumerate(r):
            sc=("E1","E2","E5")[j]
            errs(ax,[j],*values([entry]),color=CONDITION_COLOR[sc])
        ax.set_xticks(range(3),[s+"\nn="+r[j]["seeds"] for j,s in enumerate(("Native 15s","Native 5s","5s / 15s input"))])
        style(ax,"Full-episode reward difference")
        ax.set_title(f"Strategic{lot} · Stationary {regime}",loc="left")
        ax=axs[1,i]
        for k,phase in enumerate(PHASES):
            v=[dynamic[str(lot),sc,phase] for sc in ("E3","E4","E6")]
            errs(ax,np.arange(3)+(k-.5)*.22,*values(v,"ci95"),color=("#216eb1","#b95629")[k],
                 label=("Before turn on "+regime+" starts","After turn into "+regime)[k])
        ax.set_xticks(range(3),("Native 15s","Native 5s","5s / 15s input"))
        ax.legend(loc="best",fontsize=8)
        style(ax,"Contribution per matched start")
        ax.set_title(f"Strategic{lot} · aligned Dynamic phases",loc="left")
    save(fig,f"0{number}_{letter.lower()}_vs_g_{regime.lower()}.png")


def feature_plot():
    lookup=rows(STATS/"expert_observation_feature_comparison.csv")
    sel=[x for x in lookup if x["comparison"]=="native_5s_state_native_vs_15s_projected"
         and x["carrier_policy"]=="G" and x["left_condition"]=="E4" and x["feature"] in CLOCK_FIELDS]
    rec=keyed(sel,("inventory","native_pre_action_seconds","feature"))
    labels=("Market order flow","Limit order flow","Cancellation flow","Short midpoint drift ÷ 10")
    fig,axs=new("Clock-dependent inputs on the same causal market history",
       "E4 G trajectories · 5s versus exact 15s windows · one observation per still-active seed at each common timestamp",size=(11.5,4.7))
    for ax,lot in zip(axs[0],LOTS):
        times=sorted({int(x["native_pre_action_seconds"]) for x in sel if x["inventory"]==str(lot)})
        for j,(feature,label) in enumerate(zip(CLOCK_FIELDS,labels)):
            y=[float(rec[str(lot),str(t),feature]["mean_absolute_difference"]) for t in times]
            ax.plot(times,y,marker="o",markersize=3,lw=1.3,color=COLOR[j],label=label)
        ax.set_xlabel("Native pre-action seconds")
        ax.set_title(f"Strategic{lot}",loc="left")
        ax.axvline(75,color="#8491a0",ls="--",lw=.8)
        ns=[rec[str(lot),str(t),CLOCK_FIELDS[0]]["matched_observations"] for t in times]
        ax.text(.01,-.22,f"n at first/last record  {ns[0]} / {ns[-1]}",transform=ax.transAxes,color="#435169")
        style(ax,"Mean absolute normalized input change" if lot==20 else None,zero=False)
    fig.legend(*axs[0,0].get_legend_handles_labels(),loc="lower center",ncol=4,bbox_to_anchor=(.52,-.04))
    save(fig,"05_feature_lookback.png")


def trajectories():
    mark=rows(STATS/"market_only_price_paths.csv")
    execution=rows(STATS/"market_price_inventory_paths.csv")
    fig,axs=new("Market prices without orders and inventory with frozen execution",
       "No-order trajectories use 64 matched seeds · executed trajectories use 512 matched seeds · dashed marker is the native 75s turn",
       (2,2),(11.8,7.2))
    for i,lot in enumerate(LOTS):
        ax=axs[0,i]
        for condition,color in (("E1",COLOR[0]),("E2",COLOR[1]),("E3",COLOR[2]),("E4",COLOR[3])):
            curr=[x for x in mark if x["inventory"]==str(lot) and x["condition"]==condition and x["initial_regime"]=="ALL"]
            curr.sort(key=lambda x:int(x["native_pre_action_seconds"]))
            ax.plot([int(x["native_pre_action_seconds"]) for x in curr],
                [float(x["mean_mid_change_from_own_reset"]) for x in curr],color=color,lw=1.45,label=condition)
        ax.axvline(75,color="#8491a0",ls="--",lw=.8)
        ax.set_title(f"Strategic{lot} · no execution orders",loc="left")
        style(ax,"Midpoint change in price ticks")
        ax.legend(ncols=4,fontsize=8,loc="best")
        ax=axs[1,i]
        for color,policy in zip(COLOR,POLICIES):
            for sc,ls in (("E1","--"),("E4","-")):
                curr=[x for x in execution if x["inventory"]==str(lot) and x["condition"]==sc
                      and x["policy"]==policy and x["initial_regime"]=="ALL"]
                curr.sort(key=lambda x:int(x["native_seconds"]))
                ax.plot([int(x["native_seconds"]) for x in curr],[float(x["mean_settled_remaining_fraction"]) for x in curr],
                    color=color,ls=ls,label=policy if sc=="E4" else None,lw=1.45)
        ax.axvline(75,color="#8491a0",ls=":",lw=.8)
        ax.set_title(f"Strategic{lot} · E1 dashed, E4 solid",loc="left")
        style(ax,"Fraction of parent order remaining")
        ax.set_xlabel("Native seconds")
        ax.legend(ncols=2,fontsize=8,loc="best")
    save(fig,"07_market_and_inventory.png")


def oracle():
    rs=rows(STATS/"oracle_advantage_analysis.csv")
    matched=[r for r in rs if r["group"]=="oracle_advantage" and r["contrast"]=="Oracle−G" and r["initial_regime"]=="ALL"]
    d=keyed(matched,("inventory","conditions"))
    fig,axs=new("Oracle-Immediate advantage over G","512 matched seeds per point · simultaneous 95% intervals · routing sees only the current pre-action regime")
    for ax,lot in zip(axs[0],LOTS):
        for i,sc in enumerate(CONDITIONS):
            errs(ax,[i],*values([d[str(lot),sc]]),color=CONDITION_COLOR[sc])
        ax.set_title(f"Strategic{lot}",loc="left")
        ax.set_xticks(range(6),[KIND[sc] for sc in CONDITIONS],rotation=22,ha="right",rotation_mode="anchor")
        style(ax,"Paired native reward difference")
    save(fig,"08_oracle_advantage.png")


def main():
    require(read(ANALYSIS)["status"]=="PASS" and not RECEIPT.exists(),"Verified native analysis is not ready for plotting.")
    absolute()
    forest_panel("02_clock_reversal.png","Native clock, reversal and their interaction",
        ("E2−E1","E3−E1","E4−E2","E4−E3","interaction"),("Stationary\nclock","Reversal\nat 15s","Reversal\nat 5s","Dynamic\nclock","Clock × reversal"))
    specialty("F","BUY",3)
    specialty("A","SELL",4)
    feature_plot()
    forest_panel("06_expert_lookback_restoration.png","Effect of restoring the original expert lookback at 5s",
         ("E5−E2","E6−E4","E5−E1","E6−E3"),("Stationary\nrestoration","Dynamic\nrestoration","Stationary\nresidual","Dynamic\nresidual"))
    trajectories()
    oracle()
    paths=sorted(FIG.glob("*.png"))
    require(len(paths)==8 and all(p.read_bytes()[:8]==b"\x89PNG\r\n\x1a\n" and p.stat().st_size>10000 for p in paths),
            "Missing or invalid scientific figures.")
    seal(RECEIPT,dict(status="PASS",figures={p.relative_to(OWNER).as_posix():sha(p) for p in paths},
                     analysis_sha256=sha(ANALYSIS)))
    print("[figures] Eight scientific figures written and verified",flush=True)


if __name__=="__main__":
    require(sys.dont_write_bytecode,"Use Python -B.")
    main()


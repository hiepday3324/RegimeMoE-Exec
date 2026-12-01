
"""Scientific figures for prespecified reward contrasts and observed reset effects."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from fixed_io import CELLS, OWNER
from report_fixed_reset import B, BL, H, HL, actual, auc_start, lookup, rows

INK="#173547"
BLUE="#246a96"
ORANGE="#bd552c"
GREEN="#207971"
CODES=[f"{lot} / {scenario}" for lot,scenario in CELLS]


def save(fig,name):
    with (OWNER/"figures"/(name+".png")).open("xb") as file:
        fig.savefig(file,format="png",dpi=180,facecolor="white",bbox_inches="tight")
    plt.close(fig)


def forest(filename="primary_reward_contrasts"):
    fig,ax=plt.subplots(1,2,figsize=(12,5.3),sharey=True,layout="constrained")
    fig.suptitle("Reward changes from restoring the Static reset pipeline",fontsize=16,weight="bold")
    for a,tags,title in zip(ax,(("C1","C2"),("C3","C4")),("Gain over original router","Difference versus Generalist G"),strict=True):
        a.set_title(title,loc="left",weight="bold",fontsize=11)
        a.axvline(0,lw=1,color=INK)
        for k,(tag,color,policy) in enumerate(zip(tags,(BLUE,ORANGE),("Hybrid-FixedReset","Binary-Immediate-FixedReset"),strict=True)):
            r=[actual(lot,s,tag) for lot,s in CELLS]
            mean=np.array([float(q["mean_difference"]) for q in r])
            lo=np.array([float(q["simultaneous_ci_low"]) for q in r])
            hi=np.array([float(q["simultaneous_ci_high"]) for q in r])
            y=np.arange(6)+(-.11 if k==0 else .11)
            a.errorbar(mean,y,xerr=[mean-lo,hi-mean],lw=1.6,marker="o",linestyle="none",capsize=3,color=color,label=policy)
        a.set_yticks(range(6),CODES)
        a.grid(axis="y",visible=False)
    ax[0].invert_yaxis()
    ax[1].legend(frameon=False,loc="best",fontsize=9)
    fig.supxlabel("Mean native reward difference and simultaneous 95% CI")
    save(fig,filename)


def reset_errors():
    fig,ax=plt.subplots(1,2,figsize=(12,4.65),sharey=True,layout="constrained")
    fig.suptitle("Wrong specialist assignments at the initial decision",fontsize=16,weight="bold")
    for a,prev,changed,name in zip(ax,(HL,BL),(H,B),("Hybrid","Immediate Binary"),strict=True):
        old=[int(auc_start(prev,l,s)["wrong_specialist"])/10000 for l,s in CELLS]
        new=[int(auc_start(changed,l,s)["wrong_specialist"])/10000 for l,s in CELLS]
        xy=np.arange(6)
        a.bar(xy-.17,old,width=.32,color=INK,label="Original Static-5s reset")
        a.bar(xy+.17,new,width=.32,color=GREEN,label="Restored Static-Old reset")
        a.set_xticks(xy,CODES,rotation=29,ha="right",fontsize=8)
        a.set_title(name,loc="left",weight="bold",fontsize=11)
        a.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.))
        a.grid(axis="x",visible=False)
    fig.supylabel("Share of 10,000 reset decisions")
    ax[-1].legend(frameon=False,fontsize=8)
    save(fig,"reset_wrong_specialist_assignments")


def gap():
    fig,a=plt.subplots(figsize=(8.5,4.65),layout="constrained")
    fig.suptitle("Share of the original Binary–Oracle mean gap recovered",fontsize=14,weight="bold")
    a.axvline(0,lw=1,color=INK)
    a.axvline(1,lw=1,color="#8b8b8b",ls="--")
    for j,(lot,s) in enumerate(CELLS):
        r=lookup(rows("oracle_gap_recovery"),inventory=lot,scenario=s)
        y=float(r["recovery_fraction"])
        if r["recovery_ci_low"] and r["recovery_ci_high"]:
            l,h=float(r["recovery_ci_low"]),float(r["recovery_ci_high"])
            a.hlines(j,l,h,color=GREEN,lw=1.8)
            a.vlines([l,h],j-.055,j+.055,color=GREEN,lw=1.4)
        a.plot(y,j,"o",color=GREEN,ms=6)
    a.set_yticks(range(6),CODES)
    a.invert_yaxis()
    a.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.))
    a.set_xlabel("Ratio of paired mean differences and joint-bootstrap 95% interval")
    a.grid(axis="y",visible=False)
    save(fig,"oracle_gap_recovery")


if __name__=="__main__":
    plt.rcParams.update({"font.family":"DejaVu Sans","axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,
                         "grid.alpha":.22,"axes.axisbelow":True,"text.color":INK,"axes.labelcolor":INK,"axes.titlecolor":INK})
    forest()
    reset_errors()
    gap()
    print("[figures] Primary reward, reset routing and Oracle recovery figures written",flush=True)

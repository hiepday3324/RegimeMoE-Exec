
"""Offline scientific figures for the controlled frozen-lookback test."""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from audit_reset_io import OWNER, TABLES,require

BLUE="#176d93"
ORANGE="#bf572d"
DARK="#173449"


def records(name):
    with (TABLES/(name+".csv")).open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def save(fig,name):
    with (OWNER/"figures"/(name+".png")).open("xb") as f:
        fig.savefig(f,format="png",dpi=175,facecolor="white",bbox_inches="tight")
    plt.close(fig)


def roc(pred,label):
    i=np.argsort(-pred,kind="stable")
    p,y=pred[i],label[i]
    keep=np.r_[p[1:]!=p[:-1],True]
    t=np.r_[0.,np.cumsum(y)[keep]/y.sum()]
    f=np.r_[0.,np.cumsum(~y)[keep]/(~y).sum()]
    return f,t


def plot_roc():
    score=records("classifier_input_comparison")
    summary=records("classifier_cross_evaluation")
    fig,axes=plt.subplots(1,2,figsize=(9.5,4.7),sharex=True,sharey=True,layout="constrained")
    fig.suptitle("Same reset, same Static-Old model, different lookbacks",fontsize=15,weight="bold")
    for lots,a in zip(("20","60"),axes,strict=True):
        a.set_title(f"Strategic{lots} · 256 matched seeds",loc="left",weight="bold",fontsize=10)
        a.plot([0,1],[0,1],color="#8f9ba3",lw=.9,ls=":")
        for window,color in (("15s",BLUE),("5s",ORANGE)):
            key=(lots,"Static-Old",window)
            rs=[r for r in score if (r["inventory"],r["model"],r["representation"])==key]
            y=np.asarray([int(r["true_BUY"]) for r in rs])==1
            p=np.asarray([float(r["probability_buy"]) for r in rs])
            x,z=roc(p,y)
            q=next(r for r in summary if (r["inventory"],r["model"],r["representation"])==key)
            a.plot(x,z,color=color,lw=2,label=f"{window} history  ·  AUC {float(q['auc']):.3f}")
        a.set(xlim=(0,1),ylim=(0,1))
        a.set_aspect("equal",adjustable="box")
        a.legend(frameon=True,loc="lower right",fontsize=9)
    fig.supxlabel("False positive rate for BUY")
    fig.supylabel("True positive rate for BUY")
    save(fig,"frozen_static_old_lookback_roc")


def plot_components():
    rows=records("feature_effect_on_frozen_probability")
    fig,axes=plt.subplots(1,2,figsize=(9.5,4.25),sharey=True,layout="constrained")
    fig.suptitle("Which inputs move the frozen P(BUY) at reset?",fontsize=15,weight="bold")
    for lots,a in zip(("20","60"),axes,strict=True):
        a.set_title(f"Strategic{lots} · 256 matched seeds",loc="left",weight="bold",fontsize=10)
        for j,(name,color) in enumerate((("Static-Old",BLUE),("Static-5s",ORANGE))):
            matched=[x for x in rows if (x["inventory"],x["model"],x["label"])==(lots,name,"ALL")]
            require(len(matched)==3,"Feature-effect coverage changed.")
            vals=[float(r["mean_abs_probability_component"]) for r in matched]
            a.bar(np.arange(3)+(-.17 if j==0 else .17),vals,width=.31,color=color,label=name)
        a.set_xticks(np.arange(3),["Market order\nimbalance","Short midpoint\ndrift","Cumulative\nmidpoint drift"],fontsize=9)
        a.set_ylim(0,None)
    axes[1].legend(frameon=False,fontsize=9)
    fig.supylabel("Mean absolute contribution to the change in P(BUY)")
    save(fig,"reset_probability_feature_contributions")


if __name__=="__main__":
    plt.rcParams.update({"font.family":"DejaVu Sans","axes.spines.top":False,"axes.spines.right":False,
                         "axes.grid":True,"grid.alpha":.22,"axes.axisbelow":True,"text.color":DARK,
                         "axes.labelcolor":DARK,"axes.titlecolor":DARK,"xtick.color":DARK,"ytick.color":DARK})
    plot_roc()
    plot_components()
    print("[figures] Controlled ROC and feature-effects figures written",flush=True)

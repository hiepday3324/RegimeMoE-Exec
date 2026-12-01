
"""Render vector SVG and 300-dpi PNG figures from the sealed plotting data."""
import sys

from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from benchmark_integrity import FIG, MAN, STATS, require, read, seal, sha
from benchmark_inputs import rows
from benchmark_protocol import CELLS, EXTERNAL, REWARD_UNIT, family

DATA = STATS/"plotting_data"
COLORS = {"SL":"#CD8737","TWAP":"#12806F","Heuristic POV":"#98532B","G":"#646E7C","G15":"#646E7C",
          "F":"#8797A9","F15":"#8797A9","A":"#A2A2A2","A15":"#A2A2A2","Static-Old":"#7895AA",
          "Hybrid-Temporal":"#175998","DualClock MoE":"#175998","Oracle15":"#805898"}
NAMES = {"Hybrid-Temporal":"Hybrid-Temporal","DualClock MoE":"DualClock MoE","Heuristic POV":"Heuristic POV"}


def display_axes(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="x",color="#E2E7EC",linewidth=.75)
    ax.spines[["top","right","left"]].set_visible(False)
    ax.spines["bottom"].set_color("#C2CBD1")
    ax.tick_params(axis="y",length=0,labelsize=9)
    ax.tick_params(axis="x",colors="#3D4852",labelsize=9)


def export(fig,name):
    for ext in ("svg","png"):
        path = FIG/f"{name}.{ext}"
        require(not path.exists(),f"Plot already exists: {name}.{ext}")
        fig.savefig(path,bbox_inches="tight",dpi=300,facecolor="white")
    plt.close(fig)


def cell_points(ax,key,table,field,show_names,xlim):
    q,scenario = key
    labels,values = zip(*[(r["policy"],float(r[field])) for r in table if
                          (int(r["inventory"]),r["scenario"])==key],strict=True)
    y = np.arange(len(labels),0,-1)
    ax.scatter(values,y,s=45,
               c=[COLORS[label] for label in labels],linewidth=0,zorder=3)
    ax.set(xlim=xlim,ylim=(.45,len(labels)+.65),yticks=y)
    ax.set_yticklabels([NAMES.get(label,label) for label in labels] if show_names else [""]*len(labels))
    side = f"Strategic{q}" if scenario=="Stationary" else f"Strategic{q} · {scenario}"
    ax.set_title(side,loc="left",fontsize=11,fontweight="semibold",pad=10)
    display_axes(ax)


def means_figure(group):
    table = list(rows(DATA/f"{group.lower()}_reward_points.csv"))
    keys = [key for key in CELLS if family(key[1])==group]
    dims = (1,2) if group=="Stationary" else (2,3)
    fig, axes = plt.subplots(*dims, figsize=(9.4,3.55) if group=="Stationary" else (11.3,6.15),layout="constrained")
    low = min(0,*(float(r["mean_reward"]) for r in table))
    high = max(0,*(float(r["mean_reward"]) for r in table))
    margin = max(.035,.06*(high-low))
    for k,(ax,key) in enumerate(zip(axes.flatten(),keys,strict=True)):
        cell_points(ax,key,table,"mean_reward",k%dims[1]==0,(low-margin,high+margin))
        ax.axvline(0,color="#99A3AD",linewidth=.9,linestyle="--",zorder=1)
    fig.suptitle(f"{group} mean execution reward",fontweight="bold",fontsize=15)
    fig.supxlabel(f"Mean reward ({REWARD_UNIT})",fontsize=10)
    export(fig,f"{group.lower()}_reward_comparison")


def forest():
    table = list(rows(DATA/"paired_forest_points.csv"))
    fig,axes = plt.subplots(1,2,figsize=(12,9.2),width_ratios=(.85,1.2),layout="constrained")
    for group,ax in zip(("Stationary","Dynamic"),axes,strict=True):
        chosen = [r for r in table if r["family"]==group]
        groups = len(chosen)//3
        yy = [(groups-1-i//3)*4.1+(2-i%3) for i in range(len(chosen))]
        for y,r in zip(yy,chosen,strict=True):
            avg,lo,hi = (float(r[k]) for k in ("mean_paired_gap","simultaneous_ci95_low","simultaneous_ci95_high"))
            color = COLORS[r["comparator"]]
            ax.errorbar(avg,y,xerr=[[avg-lo],[hi-avg]],color=color,fmt="o",ms=5,capsize=3,linewidth=1.6,
                        markerfacecolor="white" if lo<=0<=hi else color,zorder=4)
        ax.axvline(0,color="#687783",linewidth=1.1,linestyle="--")
        labels = [f"{r['inventory']}{'' if group=='Stationary' else ' ' + r['scenario']} · {r['comparator']}" for r in chosen]
        ax.set_yticks(yy,labels)
        ax.set_ylim(-.65,max(yy)+.7)
        ax.set_title("Hybrid-Temporal · Stationary" if group=="Stationary" else "DualClock MoE · Dynamic",
                     loc="left",fontsize=11,fontweight="semibold",pad=11)
        display_axes(ax)
    fig.suptitle("RegimeMoE minus external baseline",fontweight="bold",fontsize=15)
    fig.supxlabel(f"Mean paired reward difference ({REWARD_UNIT})\n"
                  "Simultaneous 95% intervals within each panel. Open markers indicate intervals containing zero.",fontsize=10)
    export(fig,"primary_paired_forest")


def completion():
    table = list(rows(DATA/"natural_completion_points.csv"))
    fig,axes = plt.subplots(2,4,figsize=(13.6,6.35),layout="constrained")
    for row,q in enumerate((20,60)):
        for i,(col,s) in enumerate(zip(axes[row],("Stationary","S1","S4","S5"),strict=True)):
            cell_points(col,(q,s),table,"natural_completion_rate",i in (0,1),(0,1.025))
            col.set_xticks([0,.25,.5,.75,1])
            col.xaxis.set_major_formatter(PercentFormatter(xmax=1,decimals=0))
    fig.suptitle("Natural completion before the 150-second horizon",fontweight="bold",fontsize=15)
    fig.supxlabel("Share of episodes completing naturally",fontsize=10)
    export(fig,"natural_completion_comparison")


def run():
    done = read(MAN/"analysis_complete.json")
    require(done["status"]=="PASS" and all(sha(STATS/p)==d for p,d in done["table_files_sha256"].items()),
            "Only the sealed final plotting data may be plotted.")
    plt.switch_backend("Agg")
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"svg.fonttype":"none","figure.dpi":120,
                         "axes.labelcolor":"#25313A","text.color":"#26333D"})
    means_figure("Stationary")
    means_figure("Dynamic")
    forest()
    completion()
    files = {p.name:sha(p) for p in sorted(FIG.iterdir()) if p.is_file()}
    require(len(files)==8,"Exactly four vector and four raster figures are expected.")
    seal(MAN/"figures_manifest.json",dict(status="PASS",svg_figures=4,png_figures=4,raster_dpi=300,
         raw_data="statistics/plotting_data",analytical_tables_sha256=sha(MAN/"analysis_complete.json"),artifact_sha256=files))
    print("[figures] Four vector SVGs and four high-resolution PNGs published",flush=True)


if __name__=="__main__":
    require(sys.dont_write_bytecode and len(sys.argv)==1,"Use Python -B to render final figures.")
    run()

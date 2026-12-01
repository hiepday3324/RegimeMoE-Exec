
"""Independent read-back, scientific figures and gated publication."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path

import numpy as np

from oracle_io import (BENCHMARK, CELLS, MANIFESTS, NEW, OWNER, POLICIES, PREFLIGHT, PROTOCOL, SEEDS, SOURCE_PINS, TOTAL,
                       now, read, require, seal, sha, verified_path)
from oracle_analysis import ANALYSIS
from oracle_report import COLORS, Study, interval, label, report
from oracle_storage import atomic, baselines
from run_oracle import lock_owner, registration


def verified_set(root,digests):
    with ThreadPoolExecutor(max_workers=8) as pool:
        for _ in pool.map(lambda item:verified_path(root,*item),digests.items()):
            pass


def independent(analysis,study):
    verified_set(OWNER,{**analysis["artifacts_sha256"],**analysis["native_partitions_sha256"]})
    baseline,old=baselines()
    completed={}
    decision_counts=Counter()
    route_counts=Counter()
    fill_counts=Counter()
    with study.locations["oracle_episode_results.csv"].open(encoding="utf-8",newline="") as file:
        for row in csv.DictReader(file):
            lot,scenario,policy,seed=(row[k] for k in ("inventory","scenario","policy","seed"))
            cell=lot+"/"+scenario
            key=(cell,policy,int(seed))
            require(key not in completed and policy in NEW and int(row["terminal_inventory"])==0
                    and int(row["total_filled_lots"])==int(lot),"Duplicate or incomplete native Oracle record on independent read-back.")
            completed[key]=(float(row["native_reward"]),row["initial_regime"])
            decision_counts[cell,policy]+=int(row["decision_count"])
            route_counts[cell,policy]+=int(row["executed_reversals"])
            fill_counts[cell,policy]+=int(row["total_filled_lots"])
    roster=read(SEEDS)["evaluation"]
    require(len(completed)==TOTAL and sum(decision_counts.values())==analysis["new_decisions"],
            "Independent new episode or decision count differs.")
    for lot,scenario in CELLS:
        cell=f"{lot}/{scenario}"
        seeds=roster[cell]
        prior=baseline[cell]
        reward=np.empty((len(seeds),len(POLICIES)))
        reward[:,:2]=prior["reward"]
        expected=tuple("BUY" if x else "SELL" for x in prior["initial_buy"][:,0])
        for j,p in enumerate(NEW,2):
            records=[completed[cell,p,seed] for seed in seeds]
            require(tuple(v[1] for v in records)==expected,"New and historical seeds differ in initial regime.")
            reward[:,j]=[v[0] for v in records]
            m=study.arch(study.route,cell,p,actual_regime="ALL")
            event=study.arch(study.sw,cell,p,reversal_direction="ALL")
            require(int(m["decisions"])==decision_counts[cell,p] and int(event["executed"])==route_counts[cell,p]
                    and int(m["generalist_decisions"])==0 and int(event["missed_with_opportunity"])==0
                    and int(event["within_regime_repeat_switches"])==0
                    and (p!="Oracle-Immediate" or int(m["wrong_decisions"])==0),
                    "Aggregate Oracle fidelity does not reconcile with the archive.")
        for i,name in enumerate(POLICIES):
            m=study.arch(study.mean,cell,name)
            require(abs(reward[:,i].mean()-float(m["mean_reward"]))<=2e-14 and int(m["n"])==len(seeds),
                    "Sealed reward mean differs from independent CSV/NPZ read-back.")
        for x in (r for r in study.cmp if r["condition"]==cell and r["initial_regime"]=="ALL"):
            a,b=(POLICIES.index(x[k]) for k in ("candidate","comparator"))
            require(abs(float((reward[:,a]-reward[:,b]).mean())-float(x["mean_difference"]))<=2e-14,
                    "Published paired contrast differs from the native rewards.")
            if a!=1:
                spread=float(x["standard_error"])*analysis["bootstrap_critical"]
                check=[float(x["mean_difference"])-spread,float(x["mean_difference"])+spread]
                require(np.array_equal(check,[float(x["simultaneous_ci_low"]),float(x["simultaneous_ci_high"])]),
                        "Simultaneous interval did not use the registered family statistic.")
            else:
                archived=old[cell]["ALL"]["Hybrid-5s minus G"]
                require([float(x["simultaneous_ci_low"]),float(x["simultaneous_ci_high"])]==archived["simultaneous_ci95"],
                        "Original uncertainty family changed.")
    return dict(status="PASS",seed_policy_rows=len(completed),oracle_decisions=sum(decision_counts.values()),
                condition_count=len(CELLS),new_primary_contrasts_verified=30,native_partition_hashes_verified=len(analysis["native_partitions_sha256"]),
                episode_reward_contrasts_reconciled=True,verified_at=now())


def draw(study):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    target=OWNER/"figures"/f"analysis_{study.analysis['registered_attempt']}"
    target.mkdir(exist_ok=False)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,
                          "axes.spines.right":False,"axes.grid":True,"grid.alpha":.2,"axes.axisbelow":True})
    def save(fig,name):
        path=target/name
        with atomic(path) as out:
            fig.savefig(out,format="png",dpi=180,facecolor="white")
        plt.close(fig)
    styles=[("Hybrid-5s",-0.21),("Oracle-Hysteresis",0.),("Oracle-Immediate",.21)]
    fig,ax=plt.subplots(figsize=(9,5),layout="constrained")
    ax.set_title("Paired reward differences versus G",loc="left",fontweight="bold",fontsize=15)
    y=np.arange(len(study.cells))
    ax.set_yticks(y,[label(c) for c in study.cells])
    ax.set_xlabel("Mean native reward difference and simultaneous 95% interval")
    ax.invert_yaxis()
    ax.axvline(0,color="#808590",lw=1)
    for name,offset in styles:
        entries=[study.pair(c,name) for c in study.cells]
        means=np.asarray([float(x["mean_difference"]) for x in entries])
        wh=np.asarray([[float(x["simultaneous_ci_low"]),float(x["simultaneous_ci_high"])] for x in entries])
        ax.errorbar(means,y+offset,xerr=np.abs(wh-means[:,None]).T,fmt="o",capsize=3,ms=5,color=COLORS[POLICIES.index(name)],
                    label=name+(" (original family)" if name=="Hybrid-5s" else ""))
    ax.legend(frameon=False,loc="best")
    save(fig,"01_reward_vs_g.png")

    fig,axes=plt.subplots(1,2,figsize=(11.5,5),layout="constrained",sharey=True)
    fig.suptitle("Opposite-specialist exposure under each routing rule",fontweight="bold",fontsize=15)
    for axis,(metric,title) in zip(axes,(("decision","Decision-weighted"),("time","Elapsed-time weighted")),strict=True):
        for j,(name,_) in enumerate(styles):
            frac=[float(study.arch(study.route,c,name,actual_regime="ALL")[f"wrong_{metric}_share"]) for c in study.cells]
            axis.bar(y+(j-1)*.24,frac,width=.22,color=COLORS[POLICIES.index(name)],label=name)
        axis.set_title(title,loc="left")
        axis.set_xticks(y,[label(c).replace("Strategic","S") for c in study.cells],rotation=38,ha="right")
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.set_ylim(0,None)
    axes[0].set_ylabel("Opposite specialist")
    axes[-1].legend(frameon=False)
    save(fig,"02_specialist_exposure.png")

    fig,axes=plt.subplots(2,3,figsize=(12,6.7),layout="constrained",sharex=True,sharey="row")
    fig.suptitle("Remaining inventory on the native execution clock",fontweight="bold",fontsize=15)
    for i,(cell,axis) in enumerate(zip(study.cells,axes.flat,strict=True)):
        for j,name in enumerate(POLICIES):
            r=[x for x in study.inventory if x["condition"]==cell and x["policy"]==name and x["initial_regime"]=="ALL"]
            axis.plot([int(x["native_clock_seconds"]) for x in r],[float(x["mean_remaining_lots_all"]) for x in r],
                      label=name,color=COLORS[j],lw=1.7)
        axis.set_title(label(cell),loc="left")
        axis.set_xlim(0,150)
        if i%3==0:
            axis.set_ylabel("Lots remaining")
        if i>=3:
            axis.set_xlabel("Native elapsed seconds")
    axes[0,2].legend(frameon=False)
    save(fig,"03_inventory_over_time.png")
    return target


def finish():
    if (OWNER/"complete.json").exists():
        verify_final()
        return
    registration()
    sci=read(MANIFESTS/"scientific_after.json")
    git=read(MANIFESTS/"git_provenance_after.json")
    analysis=read(ANALYSIS)
    require(analysis["status"]==sci["status"]==git["status"]==read(PREFLIGHT)["status"]=="PASS"
            and analysis["native_episodes"]==TOTAL and analysis["protocol_sha256"]==sha(PROTOCOL)
            and all(not v for section in sci["changes"].values() for v in section.values())
            and git["strict_git_fsck"]=="PASS","Required publication or scientific integrity gate failed.")
    evidence=Study(analysis)
    verify=independent(analysis,evidence)
    figdir=draw(evidence)
    require(len(list(figdir.glob("*.png")))==3,"Scientific figure output failed.")
    text=report(evidence,sci,git)
    with atomic(OWNER/"REPORT.md",text=True) as stream:
        stream.write(text.rstrip()+"\n\n## Figures\n\n")
        for p in sorted(figdir.glob("*.png")):
            stream.write(f"- [{p.stem[3:].replace('_',' ').capitalize()}]({p.as_posix().replace('/mnt/d/','D:/',1)})\n")
    seal(MANIFESTS/"oracle_independent_verification.json",verify)
    seal(MANIFESTS/"integrity_audit.json",dict(status="PASS",scientific_file_count=sci["files"],
        scientific_baseline_sha256=sci["baseline_sha256"],scientific_result_sha256=sha(MANIFESTS/"scientific_after.json"),
        scientific_differences=sci["changes"],source_benchmark_sha256=SOURCE_PINS[BENCHMARK],
        git_result_sha256=sha(MANIFESTS/"git_provenance_after.json"),git_paths=git["files_compared"],git_changes=git["differences"],
        git_head=git["state"]["head"],git_branch=git["state"]["branch"],git_fsck=git["strict_git_fsck"],
        scoped_origin_head_reflog=git["scoped_origin_head_reflog"],verified_at=now()))
    all_new={p.relative_to(OWNER).as_posix():sha(p) for p in sorted(OWNER.rglob("*"))
             if p.is_file() and not p.is_symlink() and not p.is_relative_to(OWNER/"runtime")}
    seal(OWNER/"complete.json",dict(status="complete",scientific_preservation="PASS",independent_verification="PASS",
        new_native_episodes=analysis["native_episodes"],new_decisions=analysis["new_decisions"],archived_control_episodes=120000,
        new_per_policy={p:60000 for p in NEW},conditions=analysis["conditions"],
        source_benchmark_sha256=SOURCE_PINS[BENCHMARK],required_tests=read(PREFLIGHT)["unit_tests"],
        original_bootstrap_family=24,new_bootstrap_family=30,bootstrap_replicates=20000,
        research_conclusion=evidence.verdict(),artifacts_sha256=all_new,completed_at=now()))
    verify_final()


def verify_final():
    receipt=read(OWNER/"complete.json")
    require(receipt["status"]=="complete" and receipt["new_native_episodes"]==TOTAL and receipt["new_bootstrap_family"]==30
            and (OWNER/"REPORT.md").read_text(encoding="utf-8").startswith(
                "| Condition | G | Hybrid-5s | Oracle-Hysteresis | Oracle-Immediate | Best mean reward |"),
            "Publication or required report header is incomplete.")
    verified_set(OWNER,receipt["artifacts_sha256"])
    print(f"[complete] {TOTAL:,} independent native Oracle episodes, all sealed artifacts verified; {receipt['research_conclusion']}",flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=["publish","verify"])
    args=cli.parse_args()
    with lock_owner():
        (finish if args.stage=="publish" else verify_final)()

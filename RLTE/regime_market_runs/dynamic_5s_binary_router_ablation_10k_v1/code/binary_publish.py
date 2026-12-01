
"""Independent episode read-back, figures and immutable completion."""
import argparse
from collections import Counter
import csv
from pathlib import Path

import numpy as np

from binary_io import (ANALYSIS, BENCHMARK, CELLS, MANIFESTS, NEW, ORACLE_SHA, OWNER, POLICIES, PREFLIGHT, PROTOCOL, SEEDS,
                       TOTAL, code_pins, now, read, require, seal, sha)
from binary_report import CONTRASTS, PALETTE, Study, label, render
from binary_storage import atomic, source_population
from oracle_publish import verified_set
from run_binary import lock, registered


def verify_analysis(s):
    a=s.analysis
    verified_set(OWNER,{**a["artifacts_sha256"],**a["native_partition_sha256"]})
    baseline,oracle,old,source,_=source_population()
    roster=read(SEEDS)["evaluation"]
    completed={}
    counts=Counter()
    fills=Counter()
    steps=Counter()
    events=Counter()
    liquidations=Counter()
    with s.paths["binary_episode_results.csv"].open(encoding="utf-8",newline="") as stream:
        for row in csv.DictReader(stream):
            lot=int(row["inventory"])
            cell=f"{lot}/{row['scenario']}"
            policy=row["policy"]
            seed=int(row["seed"])
            k=(cell,policy,seed)
            qty=int(row["executed_lots"])
            reward=float(row["reward"])
            native_price=float(row["mean_matched_execution_price"])
            reference=float(row["native_reference_bid"])
            require(k not in completed and policy in NEW and qty==lot and int(row["terminal_inventory"])==0
                    and int(row["active_filled_lots"])+int(row["passive_filled_lots"])==qty
                    and abs(reward-(native_price-reference))<2e-10,"Binary CSV duplicated or failed terminal priced fill verification.")
            completed[k]=(reward,row["initial_regime"])
            counts[cell,policy]+=1
            fills[cell,policy]+=int(row["settled_fill_legs"])
            steps[cell,policy]+=int(row["decisions"])
            events[cell,policy]+=int(row["executed_reversals"])
            liquidations[cell,policy]+=int(row["terminal_liquidation_lots"])
    require(len(completed)==TOTAL and set(counts.values())=={10000} and len(counts)==12
            and sum(fills.values())==a["priced_fill_legs"] and sum(steps.values())==a["native_decisions"]
            and sum(events.values())==a["actual_reversals"],"Independent archive counts do not match the study analysis.")
    family=0
    for lot,scenario in CELLS:
        cell=f"{lot}/{scenario}"
        base=baseline[cell]
        native=oracle[cell]
        seeds=roster[cell]
        reward=np.empty((len(seeds),6))
        reward[:,:2]=base["reward"]
        reward[:,4:]=native["reward"]
        initial=np.where(base["initial_buy"][:,0],"BUY","SELL")
        for j,policy in enumerate(NEW,2):
            lines=[completed[cell,policy,seed] for seed in seeds]
            require(np.array_equal([v[1] for v in lines],initial),"Binary initials changed on independent seed join.")
            reward[:,j]=[v[0] for v in lines]
            route=s.route(cell,policy)
            adaptation=s.flip(cell,policy)
            require(int(route["decisions"])==steps[cell,policy] and int(route["generalist_decisions"])==0
                    and int(adaptation["executed"])==events[cell,policy] and
                    int(s.reward(cell,policy)["terminal_liquidation_lots"])==liquidations[cell,policy],
                    "Routing or liquidation diagnostics disagree with the independently read native records.")
        for i,name in enumerate(POLICIES):
            for group in ("ALL","BUY","SELL"):
                mask=np.ones(len(initial),dtype=bool) if group=="ALL" else initial==group
                q=s.reward(cell,name,group)
                require(int(q["n"])==mask.sum() and abs(float(q["mean_reward"])-float(reward[mask,i].mean()))<2e-14,
                        "Episode means do not match the archived rewards.")
        for key,aa,bb in CONTRASTS:
            i,j=(POLICIES.index(x) for x in (aa,bb))
            x=s.choice(cell,key)
            gap=float((reward[:,i]-reward[:,j]).mean())
            observed=float(x["mean_difference"])
            spread=float(x["standard_error"])*a["bootstrap_critical"]
            require(abs(gap-observed)<2e-14 and int(x["matched_seeds"])==10000
                    and np.array_equal((observed-spread,observed+spread),
                                       (float(x["simultaneous_ci_low"]),float(x["simultaneous_ci_high"]))),
                    "Paired gap or familywise interval differed on independent read-back.")
            family+=1
        hybrid=s.select(s.pairs,cell,candidate="Hybrid-5s",comparator="G",initial_regime="ALL")
        require([float(hybrid[k]) for k in ("simultaneous_ci_low","simultaneous_ci_high")]
                ==old[cell]["ALL"]["Hybrid-5s minus G"]["simultaneous_ci95"],"Original Hybrid uncertainty changed.")
        for archival in [r for r in source[3]["comparisons"] if r["condition"]==cell and r["initial_regime"]=="ALL"]:
            x=s.select(s.oracle,cell,candidate=archival["candidate"],comparator=archival["comparator"],initial_regime="ALL")
            require(abs(float(x["mean_difference"])-archival["mean_difference"])<=1e-16
                    and x["conclusion"]==archival["conclusion"],"Original Oracle inference was changed.")
    require(family==36,"Not all 36 new comparisons were audited.")
    return dict(status="PASS",complete_new_episodes=len(completed),all_new_price_legs=sum(fills.values()),native_decisions=sum(steps.values()),
        conditions=6,independently_reconciled_primary_intervals=family,matched_archived_episodes=240000,verified_at=now())


def figures(s):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    base=OWNER/"figures"/("analysis_"+s.analysis["analysis_id"])
    dest=base
    revision=1
    while dest.exists():
        revision+=1
        dest=base.with_name(f"{base.name}_render{revision}")
    dest.mkdir(exist_ok=False)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,
                         "axes.spines.right":False,"axes.grid":True,"grid.alpha":.20,"axes.axisbelow":True})
    def save(fig,file):
        with atomic(dest/file) as stream:
            fig.savefig(stream,format="png",dpi=175,facecolor="white")
        plt.close(fig)

    xy=np.arange(len(s.cells))
    fig,ax=plt.subplots(figsize=(9.5,5.1),layout="constrained")
    ax.set_title("Binary routing versus G",loc="left",fontweight="bold",fontsize=15)
    series=[("C5","Binary-Immediate",.22,3),("C6","Binary-Hysteresis",0,2),("", "Hybrid-5s",-.22,1)]
    for k,p,offset,col in series:
        data=[s.choice(c,k) if k else s.select(s.pairs,c,candidate=p,comparator="G",initial_regime="ALL") for c in s.cells]
        m=np.array([float(x["mean_difference"]) for x in data])
        a=np.array([[float(x["simultaneous_ci_low"]),float(x["simultaneous_ci_high"])] for x in data])
        ax.errorbar(m,xy+offset,xerr=np.abs(a-m[:,None]).T,fmt="o",capsize=3,ms=4,color=PALETTE[col],
                    label=p if k else p+" (archived family)")
    ax.set_yticks(xy,[label(c) for c in s.cells])
    ax.set_xlabel("Mean paired reward gap against G, simultaneous 95% CI")
    ax.invert_yaxis()
    ax.axvline(0,color="#646d7b",lw=.9)
    ax.legend(frameon=False)
    save(fig,"01_binary_vs_g.png")

    fig,axes=plt.subplots(1,2,figsize=(12,4.9),layout="constrained",sharey=True)
    fig.suptitle("Nomination, confirmation and regime information",fontweight="bold",fontsize=15)
    for ax,lot in zip(axes,(20,60),strict=True):
        local=[c for c in s.cells if c.startswith(f"{lot}/")]
        for j,(key,p,col) in enumerate((
            ("C1","Binary-Hyst − Hybrid",2),("C2","Binary-Immediate − Binary-Hyst",3),
            ("C3","Oracle-Immediate − Binary-Immediate",5),("C4","Oracle-Hyst − Binary-Hyst",4),
        )):
            d=[s.choice(cell,key) for cell in local]
            mean=np.array([float(x["mean_difference"]) for x in d])
            ci=np.array([[float(x["simultaneous_ci_low"]),float(x["simultaneous_ci_high"])] for x in d])
            ax.errorbar(mean,np.arange(3)+(j-1.5)*.15,xerr=np.abs(ci-mean[:,None]).T,fmt="o",ms=4,capsize=3,
                        color=PALETTE[col],label=p)
        ax.set_yticks(np.arange(3),[c.split("/")[1].capitalize() for c in local])
        ax.set_ylim(2.54,-.54)
        ax.axvline(0,color="#646d7b",lw=.9)
        ax.set_title(f"Strategic{lot}",loc="left")
        ax.set_xlabel("Mean paired reward gap, simultaneous 95% CI")
    axes[1].legend(frameon=False,fontsize=8)
    save(fig,"02_routing_interventions.png")

    fig,axes=plt.subplots(1,2,figsize=(12,5),layout="constrained",sharey=True)
    fig.suptitle("Opposite-specialist exposure during true SELL",fontweight="bold",fontsize=15)
    for ax,unit in zip(axes,("decision","time"),strict=True):
        for j,p in enumerate(("Hybrid-5s",*NEW)):
            values=[float(s.route(c,p,"SELL")[f"wrong_{unit}_share"]) for c in s.cells]
            ax.bar(xy+(j-1)*.24,values,width=.22,color=PALETTE[j+1],label=p)
        ax.set_title("Decision-weighted" if unit=="decision" else "Elapsed-time weighted",loc="left")
        ax.set_xticks(xy,[label(c).replace("Strategic","S") for c in s.cells],rotation=35,ha="right")
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_ylim(0,None)
    axes[0].set_ylabel("Opposite expert F share")
    axes[1].legend(frameon=False,fontsize=8)
    save(fig,"03_sell_routing_errors.png")
    return dest


def verify_final():
    done=read(OWNER/"complete.json")
    require(done["status"]=="complete" and done["new_native_episodes"]==TOTAL and done["new_primary_comparisons"]==36
            and (OWNER/"REPORT.md").read_text(encoding="utf-8").startswith(
         "| Condition | G | Hybrid-5s | Binary-Hysteresis | Binary-Immediate | Oracle-Hysteresis | Oracle-Immediate |"),
            "Unexpected or incomplete final Binary receipt.")
    verified_set(OWNER,done["artifacts_sha256"])
    actual={p.relative_to(OWNER).as_posix() for p in OWNER.rglob("*")
            if p.is_file() and not p.is_relative_to(OWNER/"runtime") and p!=OWNER/"complete.json"}
    require(actual==set(done["artifacts_sha256"]),"Published Binary artifact inventory is incomplete.")
    print(f"[complete] {TOTAL:,} independent Binary episodes and {len(actual)} artifacts verified | {done['conclusion']}",flush=True)


def publish():
    if (OWNER/"complete.json").exists():
        verify_final()
        return
    registered()
    a=read(ANALYSIS)
    sci=read(MANIFESTS/"scientific_after.json")
    git=read(MANIFESTS/"git_provenance_after.json")
    registration=OWNER/a["analysis_registration"]
    expected=read(registration)["source_sha256"]
    actual=code_pins()
    changed={key for key in expected if expected[key]!=actual.get(key)}
    if changed:
        repair=read(MANIFESTS/"publication_repair.json")
        publisher="code/binary_publish.py"
        require(set(expected)==set(actual) and changed=={publisher} and repair["path"]==publisher
                and repair["previous_sha256"]==expected[publisher]==sha(OWNER/repair["archive"])
                and repair["current_sha256"]==actual[publisher]
                and repair["reference_analysis_sha256"]==sha(ANALYSIS),
                "Unregistered code changes beyond the recorded figure-rendering repair.")
    else:
        require(expected==actual,"Unexpected added sources after analysis registration.")
    require(a["status"]==sci["status"]==git["status"]==read(PREFLIGHT)["status"]=="PASS"
            and a["native_episodes"]==TOTAL and a["protocol_sha256"]==sha(PROTOCOL)
            and a["analysis_registration_sha256"]==sha(registration)
            and not any(change for group in sci["changes"].values() for change in group.values())
            and git["strict_git_fsck"]=="PASS","A required scientific, native or scoped Git gate failed.")
    study=Study(a)
    checked=verify_analysis(study)
    dest=figures(study)
    doc=render(study,sci,git)
    with atomic(OWNER/"REPORT.md",text=True) as stream:
        stream.write(doc.rstrip()+"\n\n## Figures\n\n")
        for picture in sorted(dest.glob("*.png")):
            stream.write(f"- [{picture.stem[3:].replace('_',' ').capitalize()}]({picture.as_posix().replace('/mnt/d/','D:/',1)})\n")
    seal(MANIFESTS/"independent_verification.json",checked)
    seal(MANIFESTS/"integrity_audit.json",dict(status="PASS",scientific_file_count=sci["files"],changes=sci["changes"],
         scientific_baseline_sha256=sci["baseline_sha256"],scientific_after_sha256=sha(MANIFESTS/"scientific_after.json"),
         git_audit_sha256=sha(MANIFESTS/"git_provenance_after.json"),git_paths=git["files_compared"],git_changes=git["differences"],
         git_head=git["state"]["head"],git_branch=git["state"]["branch"],git_fsck=git["strict_git_fsck"],
         origin_head_reflog=git["scoped_origin_head_reflog"],benchmark=sha(BENCHMARK/"complete.json"),
         oracle=ORACLE_SHA,verified_at=now()))
    artifacts={p.relative_to(OWNER).as_posix():sha(p) for p in sorted(OWNER.rglob("*"))
               if p.is_file() and not p.is_relative_to(OWNER/"runtime") and not p.is_symlink()}
    seal(OWNER/"complete.json",dict(status="complete",new_native_episodes=TOTAL,archived_control_episodes=240000,
        native_decisions=a["native_decisions"],priced_native_fill_legs=a["priced_fill_legs"],actual_reversals=a["actual_reversals"],
        new_by_policy={p:60000 for p in NEW},conditions=a["conditions"],new_primary_comparisons=36,bootstrap_replicates=20000,
        source_original_sha256=sha(BENCHMARK/"complete.json"),source_oracle_sha256=ORACLE_SHA,
        protected_scientific_files=sci["files"],independent_read_back="PASS",conclusion=study.verdict(),
        artifacts_sha256=artifacts,completed_at=now()))
    verify_final()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("publish","verify"))
    args=parser.parse_args()
    with lock():
        (publish if args.stage=="publish" else verify_final)()

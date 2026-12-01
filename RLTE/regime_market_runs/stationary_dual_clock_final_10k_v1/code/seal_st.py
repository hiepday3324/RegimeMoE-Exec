"""Validate preservation and independently reconcile the published Stationary study."""
from collections import Counter
import csv
import math
from pathlib import Path
import re
import sys
from xml.etree import ElementTree

import numpy as np
from PIL import Image

from st_io import (ANALYSIS, BASELINES, BATCH, BOOTSTRAPS, COMPLETE, DUAL, INTEGRITY, LOTS, MAN, MATCHES,
                   MODELS, NATIVE, OWNER, POLICIES, PREFLIGHT, PROTOCOL, REGISTRY, ROOT, SEEDS, STATS,
                   TOTAL, now, read, require, seal, sha, verified)
from run_st import lock
from analyze_st import EPISODE_INDEX
from plot_st import FIGURES
from st_sources import baseline_episodes, csv_rows
from st_store import HistoricalResets, entries, load, ticks

SCI = MAN / "scientific_after.json"
GIT = MAN / "git_provenance_after.json"
RECONCILIATION = OWNER / "diagnostics/independent_readback.json"


def integrity():
    sci, git, pre, native, models = (read(p) for p in (SCI,GIT,PREFLIGHT,NATIVE,MODELS))
    base = MAN / "scientific_before.json"
    require(sci["status"]==git["status"]=="PASS"
            and sci["baseline_sha256"]==sha(base) and len(read(base)["files"])==sci["files"]
            and not any(items for group in sci["changes"].values() for items in group.values()),
            "Byte-for-byte scientific preservation failed.")
    require(git["strict_git_fsck"]=="PASS" and git["baseline_sha256"]==sha(MAN/"git_before.json")
            and git["state"]==read(MAN/"git_provenance_start.json")["state"], "Scoped Git provenance failed.")
    guard = native["final_frozen_guard"]
    require(guard==pre["frozen_guard"] and guard["classifier_parameters_sha256"]==models["model_parameters_sha256"],
            "Frozen inference state changed.")
    inputs = models["frozen_source_identity"]["original"]
    hashes = {}
    for l in LOTS:
        for item in inputs[f"strategic{l}"]["experts"].values():
            relative = item["path"]
            verified(ROOT, relative, item["file_sha256"])
            hashes[relative] = item["file_sha256"]
    require(len(hashes)==6, "Frozen expert checkpoint inventory is incomplete.")
    seal(INTEGRITY, dict(status="PASS", protected_scientific_files=sci["files"], frozen_expert_sha256=hashes,
        frozen_experts_classifiers_and_normalizers_unchanged=True, protected_git_state_unchanged=True,
        head=git["state"]["head"], branch=git["state"]["branch"], index_sha256=git["state"]["index_sha256"],
        git_paths_checked=git["files_compared"], scoped_snapshot_changes=len(git["snapshot_ref_audit"]),
        scoped_new_objects=len(git["new_objects"]), scientific_after_sha256=sha(SCI), scoped_git_sha256=sha(GIT),
        model_manifest_sha256=sha(MODELS), checked_at=now()))


def scan_native(native):
    historic = HistoricalResets()
    rewards = {l:{} for l in LOTS}
    counts = Counter()
    hashes = {}
    with EPISODE_INDEX.open(encoding="utf-8",newline="") as stream:
        catalog = csv.DictReader(stream)
        for meta, path in entries():
            l = meta["inventory"]
            relative = path.relative_to(OWNER).as_posix()
            h = sha(path)
            require(h==native["partitions_sha256"][relative] and relative not in hashes,
                    "A native partition was changed or repeated.")
            hashes[relative] = h
            data = load(path,meta)
            historic.partition(meta,data)
            e = data["episodes"]
            quantity = np.bincount(data["fills"]["episode"],weights=data["fills"]["lots"] * data["fills"]["liquidation"],
                                   minlength=len(e))
            for j, ep in enumerate(e):
                row = next(catalog,None)
                seed = int(ep["seed"])
                require(seed not in rewards[l] and row is not None and int(row["inventory"])==l and int(row["seed"])==seed
                        and row["policy"]==DUAL and row["archive"]==relative and int(row["archive_row"])==j
                        and float(row["native_reward"])==ep["reward"] and float(row["completion_s"])==ep["completion_seconds"]
                        and int(row["native_decisions"])==ep["decisions"] and int(row["terminal_liquidation_lots"])==quantity[j]
                        and (row["initial_regime"]=="BUY")==ep["initial_buy"],
                        "A native seed is repeated or the episode index disagrees with the archive.")
                rewards[l][seed] = float(ep["reward"])
            counts.update({name:len(data[name]) for name in ("episodes","decisions","fills","router","events","execution_calls","order_requests")})
        require(next(catalog,None) is None, "Additional unregistered episode index row.")
    expect = read(SEEDS)["cohorts"]
    require(counts["episodes"]==TOTAL and counts["events"]==0 and len(hashes)==TOTAL//BATCH
            and hashes==native["partitions_sha256"] and counts==read(ANALYSIS)["counts"]
            and all(set(rewards[l])==set(expect[str(l)]["seeds"]) and len(rewards[l])==MATCHES for l in LOTS),
            "Native archives leave a missing or extra Stationary seed.")
    return rewards, counts, len(hashes)


def close(value, expected):
    return math.isclose(float(value), float(expected), rel_tol=0, abs_tol=1e-10)


def verify_statistics(rewards):
    family = read(REGISTRY)
    primary = STATS / "primary_paired_comparisons.csv"
    rep = read(STATS / "bootstrap_intervals.json")
    require(rep["status"]=="PASS" and rep["replicates"]==BOOTSTRAPS and rep["simultaneous_family_size"]==10
            and rep["registry_sha256"]==sha(REGISTRY) and rep["contrasts_sha256"]==sha(primary), "Bootstrap registration or results changed.")
    catalog = list(csv_rows(primary))
    ab = list(csv_rows(STATS/"absolute_rewards.csv"))
    paper = list(csv_rows(STATS/"paper_results_table.csv"))
    require(len(catalog)==len(family["contrasts"])==10 and len(ab)==12 and [r["policy"] for r in paper]==list(POLICIES),
            "Missing absolute or paired Stationary rows.")
    q = rep["critical_value"]
    for i, l in enumerate(LOTS):
        seeds = sorted(rewards[l])
        old = baseline_episodes(l)
        y = np.array([rewards[l][s] for s in seeds])
        for j, p in enumerate(POLICIES):
            values = y if p==DUAL else np.array([old[s,p][1] for s in seeds])
            a = ab[i*len(POLICIES)+j]
            avg, sd = math.fsum(values)/MATCHES, float(values.std(ddof=1))
            require(a["policy"]==p and int(a["inventory"])==l and int(a["seeds"])==MATCHES and close(a["mean_reward"],avg)
                    and close(a["sample_sd"],sd) and close(a["median_reward"],np.median(values))
                    and close(paper[j][f"Strategic{l}_mean"],avg) and close(paper[j][f"Strategic{l}_sd"],sd)
                    and int(paper[j][f"Strategic{l}_n"])==MATCHES, "Absolute reward or paper table differs from paired archives.")
            if p==DUAL:
                continue
            k = i*len(BASELINES)+j
            row = catalog[k]
            spec = family["contrasts"][k]
            d = (ticks(y,l) - ticks(values,l)) / l
            mean, sd = math.fsum(d)/MATCHES, float(d.std(ddof=1))
            half = q*sd/math.sqrt(MATCHES)
            low, high = mean-half, mean+half
            w,loss,t = (int(a.sum()) for a in (d>0,d<0,d==0))
            require(all(row[x]==str(spec[x]) for x in ("id","inventory","candidate","comparator"))
                    and row["candidate"]==DUAL and row["comparator"]==p and int(row["seeds"])==MATCHES
                    and int(row["bootstrap_replicates"])==BOOTSTRAPS and close(row["mean_difference"],mean)
                    and close(row["sample_sd_paired"],sd) and close(row["median_difference"],np.median(d))
                    and close(row["simultaneous_ci95_low"],low) and close(row["simultaneous_ci95_high"],high)
                    and [int(row[x]) for x in ("wins","losses","ties")]==[w,loss,t]
                    and all(close(row[x],n/MATCHES) for x,n in zip(("win_rate","loss_rate","tie_rate"),(w,loss,t),strict=True))
                    and row["adjusted_significant"]==str(low>0 or high<0) and row["supported_superiority"]==str(low>0),
                    "A paired Stationary comparison does not reconcile to archive rewards.")
    return len(catalog)


def verify_publication(figure):
    files = figure["artifact_sha256"]
    require(len(files)==6 and {Path(p).with_suffix("") for p in files if p.endswith(".svg")}==
            {Path(p).with_suffix("") for p in files if p.endswith(".png")} and figure["pairs"]==3
            and figure["analysis_sha256"]==sha(ANALYSIS), "Publication figures are incomplete.")
    for name, digest in files.items():
        p = verified(OWNER,name,digest)
        if p.suffix==".png":
            with Image.open(p) as image:
                require(image.format=="PNG" and min(image.size)>500, "Unreadable publication preview.")
                image.verify()
        else:
            nodes = list(ElementTree.parse(p).getroot().iter())
            require(nodes[0].tag.endswith("}svg") and any(n.tag.endswith("}path") for n in nodes)
                    and not any(n.tag.endswith("}image") for n in nodes), "Required vector figure is unavailable.")
    contents = (OWNER/"REPORT.md").read_text(encoding="utf-8")
    require(contents.index("## Absolute native reward") < contents.index("## Primary paired differences")
            and all(f"Q{i}." in contents for i in range(1,6)), "Report omits required results or order.")
    links = re.findall(r"\[[^]]+\]\(([^)]+)\)",contents)
    require(links and all((OWNER/p).is_file() and (OWNER/p).resolve().is_relative_to(OWNER) for p in links),
            "Missing report link.")
    return len(links)


def final():
    native, pre, analysis, science, fig = (read(p) for p in (NATIVE,PREFLIGHT,ANALYSIS,INTEGRITY,FIGURES))
    spec = read(PROTOCOL)
    require(all(x["status"]=="PASS" for x in (native,pre,analysis,science,fig))
            and native["episodes"]==TOTAL and native["policy"]==DUAL
            and native["episodes_by_inventory"]=={str(l):MATCHES for l in LOTS}
            and native["all_native_resets_equal_archived"] and native["failed_or_missing_main_jobs"]==0
            and native["protocol_sha256"]==sha(PROTOCOL) and analysis["native_complete_sha256"]==sha(NATIVE)
            and spec["main_episodes"]==TOTAL and spec["policy"]==DUAL and pre["extra_baseline_or_oracle_rollouts"]==0
            and pre["unit_tests"]==4 and pre["worker_pairs"]==pre["reset_only_market_probes"]==8
            and pre["completed_native_smoke_episodes"]==16 and pre["no_intermediate_orders_or_native_state_mutation"]
            and pre["constant_native_direction"] and analysis["paired_comparisons"]==10,
            "A native or preservation gate is missing.")
    for group in (spec["pinned_inputs"], spec["code"], analysis["artifact_sha256"]):
        for name, digest in group.items():
            verified(OWNER,name,digest)
    n_links = verify_publication(fig)
    rewards, counts, shards = scan_native(native)
    comparisons = verify_statistics(rewards)
    seal(RECONCILIATION,dict(status="PASS",native_arrays=dict(counts),verified_matched_episodes=TOTAL,
         partitions=shards,independently_checked_paired_comparisons=comparisons,
         figure_pairs=3,report_links=n_links,checked_at=now()))
    artifacts={}
    for parent in ("code", "tests", "manifests", "episodes", "decisions", "statistics", "figures", "diagnostics", "attempts"):
        for file in sorted((OWNER/parent).rglob("*")):
            if file.is_file():
                artifacts[file.relative_to(OWNER).as_posix()] = sha(file)
    for name in ("protocol.json","REPORT.md"):
        artifacts[name] = sha(OWNER/name)
    seal(COMPLETE,dict(status="complete",main_episodes=TOTAL,main_episodes_by_inventory=native["episodes_by_inventory"],
        only_new_policy=DUAL,main_partitions=shards,reused_archived_baseline_episodes=100_000,
        newly_run_baseline_or_oracle_episodes=0,smoke_episodes=pre["completed_native_smoke_episodes"],
        reset_only_probes=pre["reset_only_market_probes"],paired_comparisons=comparisons,bootstrap_replicates=BOOTSTRAPS,
        frozen_models_unchanged=True,protected_scientific_files=science["protected_scientific_files"],
        scoped_git_provenance="PASS",independent_readback="PASS",all_historical_reset_observations_matched=True,
        failure_or_missing_main_jobs=0,array_counts=dict(counts),reused_historical_cohorts=True,
        artifact_sha256=artifacts,completed_at=now()))
    print(f"[seal] {TOTAL:,} native Stationary episodes, {comparisons} paired results and {len(artifacts):,} verified artifacts",flush=True)


if __name__=="__main__":
    require(sys.dont_write_bytecode and not COMPLETE.exists() and len(sys.argv)==2,"Use Python -B on this isolated run.")
    with lock():
        {"integrity":integrity,"final":final}[sys.argv[1]]()

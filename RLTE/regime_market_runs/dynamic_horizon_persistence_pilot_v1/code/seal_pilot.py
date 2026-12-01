"""Independent seed, result, figure and integrity read-back before publishing."""
from collections import defaultdict
import csv
import gzip
import math
import re
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from pilot_io import (BOOTSTRAPS, CELLS, CONTRASTS, DIAG, HORIZON, MANIFESTS, MATCHES, MODELS, OWNER,
                      POLICIES, PREFLIGHT, PROTOCOL, SEEDS, STATS, TOTAL, now, read, require, seal, sha, verified)
from pilot_storage import ARRAYS, partition_entries
from run_pilot import lock, registered


def check_rollouts():
    path=OWNER/"episodes/native_pilot_episodes.csv.gz"
    roster=read(SEEDS)["seed_blocks"]["pilot_common"]["seeds"]
    expected=set(roster)
    rows=defaultdict(dict)
    counted_decisions=0
    with gzip.open(path,"rt",encoding="utf-8",newline="") as f:
        for row in csv.DictReader(f):
            lot,sc,policy,seed=int(row["inventory"]),row["scenario"],row["policy"],int(row["seed"])
            key=(lot,sc,policy)
            require((lot,sc) in CELLS and policy in POLICIES and seed in expected and seed not in rows[key],
                    "Episode export includes a duplicate or unregistered identity.")
            rows[key][seed]=float(row["episode_reward"])
            counted_decisions+=int(row["decisions"])
    require(len(rows)==len(CELLS)*len(POLICIES) and sum(len(v) for v in rows.values())==TOTAL
            and all(set(v)==expected for v in rows.values()), "Independent trajectory counts failed.")
    return rows,counted_decisions


def compare_independently(episodes):
    path=STATS/"paired_reward_comparisons.csv"
    seen=set()
    with path.open(encoding="utf-8",newline="") as f:
        for row in csv.DictReader(f):
            if row["initial_regime"]!="ALL":
                continue
            lot,sc,p,q=int(row["inventory"]),row["scenario"],row["candidate"],row["comparator"]
            key=(lot,sc,p,q)
            require(key not in seen, "Duplicate paired contrast.")
            seen.add(key)
            p1,p0=episodes[lot,sc,p],episodes[lot,sc,q]
            p1,p0=np.array([p1[s] for s in p1]),np.array([p0[s] for s in p1])
            raw=p1-p0
            rnd=np.rint(raw*lot)
            require(abs(math.fsum(raw)/MATCHES-float(row["mean_difference"]))<1e-12
                    and int((rnd>0).sum())==int(row["wins"]) and int((rnd<0).sum())==int(row["losses"])
                    and int((rnd==0).sum())==int(row["ties"]) and int(row["matched_seeds"])==MATCHES
                    and int(row["bootstrap_replicates"])==BOOTSTRAPS and float(row["ci95_low"])<=float(row["ci95_high"]),
                    "Independent native mean, paired signs or interval coverage differ.")
    require(seen=={(lot,sc,POLICIES[i],POLICIES[j]) for lot,sc in CELLS for i,j in CONTRASTS},
            "Missing preregistered comparison.")
    return len(seen)


def check_report():
    report=(OWNER/"REPORT.md").read_text(encoding="utf-8")
    require(all(f"Q{i}." in report for i in range(1,10)) and all(f"| {l} | {s} |" in report for l,s in CELLS)
            and "27,648" in report, "Required scientific report questions or coverage are missing.")
    links=re.findall(r"\[[^\]]+\]\(([^)]+)\)",report)
    require(all((OWNER/p).resolve().is_relative_to(OWNER) and (OWNER/p).is_file() for p in links),
            "Report contains a broken or out-of-scope evidence reference.")
    imgs=sorted((OWNER/"figures").glob("*.png"))
    require(len(imgs)==8, "Missing one or more of the eight requested figures.")
    for pic in imgs:
        with Image.open(pic) as fig:
            require(fig.format=="PNG" and min(fig.size)>500, f"Malformed rendered figure: {pic.name}")
            fig.verify()
    return len(links),len(imgs)


def main():
    registered()
    require(not (OWNER/"complete.json").exists(), "The pilot receipt is already sealed.")
    sc=read(MANIFESTS/"scientific_after.json")
    git=read(MANIFESTS/"git_provenance_after.json")
    a=read(MANIFESTS/"analysis_complete.json")
    pre=read(PREFLIGHT)
    hz=read(HORIZON)
    require(sc["status"]==git["status"]==a["status"]==pre["status"]==hz["status"]=="PASS"
            and sc["baseline_sha256"]==sha(MANIFESTS/"scientific_before.json")
            and sc["files"]==len(read(MANIFESTS/"scientific_before.json")["files"])
            and not any(values for change in sc["changes"].values() for values in change.values())
            and git["baseline_sha256"]==sha(MANIFESTS/"git_before.json"), "Protected workspace proof is incomplete.")
    require(a["episodes"]==TOTAL and a["exact_seed_bridges"]==len(CELLS)*MATCHES
            and a["common_seeds_exact_cross_inventory"]==MATCHES and not hz["unsupported"],
            "Incomplete supported matrix or pair identity.")
    entries={p.relative_to(OWNER).as_posix() for _,p in partition_entries()}
    require(len(entries)==72 and {k for k in a["hashes"] if k.startswith("decisions/")}==entries,
            "Decision archive index does not cover every native partition.")
    for path,digest in a["hashes"].items():
        verified(OWNER,path,digest)
    ep,decisions=check_rollouts()
    require(decisions==sum(x["decisions"] for x in a["by_cell"].values()), "Independent decision count differs.")
    contrasts=compare_independently(ep)
    links,figures=check_report()
    attempts=[read(p) for p in (OWNER/"attempts").glob("execution_*.json")]
    success=[r for r in attempts if r["status"]=="rollouts_complete"]
    require(success and all(r["committed_native_episodes"]==r["expected"]==TOTAL
                and r["frozen_after"]==read(MODELS)["frozen_inputs"]["in_memory"]
                and r["protocol_sha256"]==sha(PROTOCOL) for r in success), "Frozen final memory state differs.")
    integrity=dict(status="PASS", protected_files=sc["files"], scientific_baseline_sha256=sha(MANIFESTS/"scientific_before.json"),
                   scientific_after_sha256=sha(MANIFESTS/"scientific_after.json"),
                   scoped_git_provenance_sha256=sha(MANIFESTS/"git_provenance_after.json"),
                   frozen_identity_sha256=sha(MODELS), frozen_weights_verified=True)
    seal(MANIFESTS/"integrity_audit.json",integrity)
    seal(MANIFESTS/"archive_schema.json",dict(partitions=72,format="ZIP with hashed NPY arrays and a JSON identity header",
        arrays={name:(dt.descr if dt.names else dt.str) for name,dt in ARRAYS.items()},
        metadata="Each file identifies the preregistered cell, policy order and the exact 64 matched seeds.",
        fill_mode={"0":"active SELL", "1":"passive SELL"},time_unit="native episode-relative seconds",
        pre_reversal_inventory="one value per recorded actual Strategic event, before its order pair is generated",
        reset_state_columns=["pre-action event logs SHA-256","warmup order sequence SHA-256","book and queue SHA-256 excluding the verified next observation marker",
                             "native RNG SHA-256","inventory-specific execution account SHA-256"],
        terminal_liquidation="actual native fill legs flagged at the stored configuration horizon"))
    seal(DIAG/"independent_readback.json",dict(status="PASS", new_episodes=TOTAL, observed_decisions=decisions,
        verified_primary_contrasts=contrasts, verified_report_links=links, verified_figures=figures,
        checked_at=now()))
    package={}
    for dirname in ("code","tests","manifests","episodes","decisions","statistics","figures","diagnostics","attempts"):
        for f in sorted((OWNER/dirname).iterdir()):
            require(f.is_file() and not f.is_symlink(), f"Extra staged path in completed pilot: {f.name}")
            rel=f.relative_to(OWNER).as_posix()
            package[rel]=a["hashes"].get(rel) or sha(f)
    package.update({p.name:sha(p) for p in (PROTOCOL, OWNER/"REPORT.md")})
    failures=sum(x["failed_or_uncommitted_partition_jobs"] for x in attempts if x["status"]=="failed")
    receipt=dict(status="complete",verified_scope="all 18 inventory/scenario cells and six policies",
        new_native_episodes=TOTAL, new_native_decisions=decisions, matched_seeds_per_condition=MATCHES,
        supported_conditions=len(CELLS), unsupported_configurations=[], failed_or_uncommitted_partition_jobs=failures,
        smoke_replay_native_episodes=pre["native_smoke_episodes"],reset_only_probes=pre["reset_only_probes"],
        stationary_reset_only_probes=pre["stationary_reset_only_probes"],
        exact_replay_pairs=pre["replay_pairs"], all_known_files_preserved=sc["files"], global_history="unverified",
        independent_primary_contrasts=contrasts, artifact_sha256=package,completed_at=now())
    seal(OWNER/"complete.json",receipt)
    require(read(OWNER/"complete.json")==receipt,"Completion receipt failed its read-back.")
    print(f"[complete] {TOTAL:,} verified episodes and {len(package)} sealed artifacts",flush=True)


if __name__=="__main__":
    require(sys.dont_write_bytecode,"Use Python -B.")
    with lock():
        main()


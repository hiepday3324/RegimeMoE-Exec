
"""Independent archive, inference, report and integrity read-back before completion."""
from collections import Counter
import csv
import gzip
from pathlib import Path
import re
import sys

import numpy as np
from PIL import Image

from fixed_io import (CELLS, DIAG, MANIFESTS, MODELS, NEW, OWNER, PER_CELL, PREFLIGHT, PROTOCOL, SEEDS, TOTAL,
                      now, read, require, seal, sha, verified)
from fixed_storage import ARRAYS, entries
from reset_static_models import csv_rows
from run_fixed_reset import lock, registered


def check_new_episodes():
    cohorts=read(SEEDS)["evaluation"]
    counted={key:{policy:set() for policy in NEW} for key in cohorts}
    steps=0
    f=OWNER/"episodes/fixed_reset_episode_results.csv.gz"
    with gzip.open(f,"rt",encoding="utf-8",newline="") as stream:
        for row in csv.DictReader(stream):
            lot,scenario,seed,policy=int(row["inventory"]),row["scenario"],int(row["seed"]),row["policy"]
            group=counted[f"{lot}/{scenario}"][policy]
            require(seed not in group and row["terminal_inventory"]=="0"
                    and int(row["market_fill_lots"])+int(row["passive_fill_lots"])==lot,
                    "Duplicate seed or nonconserved parent inventory after archive read-back.")
            group.add(seed)
            steps+=int(row["decisions"])
    result={}
    for key,policies in counted.items():
        expected=set(cohorts[key])
        require(len(expected)==PER_CELL and all(s==expected for s in policies.values()),"Missing or extra seed per new policy/cell.")
        result[key]={policy:len(s) for policy,s in policies.items()}
    require(sum(j for x in result.values() for j in x.values())==TOTAL,"Native episode row count is not exactly 120,000.")
    return result,steps


def check_bridges():
    ref=read(SEEDS)["evaluation"]
    seen={k:set() for k in ref}
    with gzip.open(OWNER/"statistics/oracle_gap_by_seed.csv.gz","rt",encoding="utf-8",newline="") as stream:
        for r in csv.DictReader(stream):
            key=f"{r['inventory']}/{r['scenario']}"
            seed=int(r["seed"])
            n=int(r["inventory"])
            rounded=[round(float(r[k])*n) for k in ("oracle_immediate_minus_binary","fixed_binary_minus_binary",
                                                     "oracle_immediate_minus_fixed_binary")]
            require(seed not in seen[key] and rounded[0]==rounded[1]+rounded[2] and int(r["exact_native_identity"])==1,
                    "Independent native bridge verification failed.")
            seen[key].add(seed)
    require(all(v==set(ref[k]) for k,v in seen.items()),"Exact Oracle bridge is missing matched seeds.")
    return sum(len(v) for v in seen.values())


def report():
    p=OWNER/"REPORT.md"
    content=p.read_text(encoding="utf-8")
    require(all(s in content for s in ("Table A","Table B","Table C","120,000","36 primary","Oracle gap recovery")),
            "Requested report sections or workload facts are missing.")
    link=re.findall(r"\[[^\]]+\]\(([^)]+)\)",content)
    require(all((OWNER/name).is_file() for name in link),"Broken evidence link in report.")
    figures=sorted((OWNER/"figures").glob("*.png"))
    require(len(figures)==3,"Missing diagnostic figures.")
    for p in figures:
        with Image.open(p) as im:
            require(im.format=="PNG" and min(im.size)>650,"Incomplete diagnostic figure.")
            im.verify()
    return len(link),len(figures)


def pass_record(p):
    r=read(p)
    require(r["status"]=="PASS",f"Final scientific dependency did not pass: {p.name}")
    return r


def main():
    registered()
    require(not (OWNER/"complete.json").exists(),"A completion receipt already exists.")
    a=pass_record(MANIFESTS/"analysis_complete.json")
    sc=pass_record(MANIFESTS/"scientific_after.json")
    git=pass_record(MANIFESTS/"git_provenance_after.json")
    models=read(MODELS)
    smoke=pass_record(PREFLIGHT)
    reset=pass_record(OWNER/"reset_validation/independent_complete.json")
    require(sc["baseline_sha256"]==sha(MANIFESTS/"scientific_before.json")
            and sc["files"]==len(read(MANIFESTS/"scientific_before.json")["files"])
            and not any(value for sub in sc["changes"].values() for value in sub.values())
            and git["baseline_sha256"]==sha(MANIFESTS/"git_before.json"),"Required final protected-file comparison is incomplete.")
    require(smoke["one_vs_eight_matches"]==48 and smoke["unit_tests"]==11
            and reset["native_reset_only"]==2000 and reset["execution_orders"]==reset["full_episodes"]==0,
            "Missing requested independent reset, unit-test or replay coverage.")
    complete=[read(x) for x in (OWNER/"attempts").glob("execution_*.json")]
    successful=[x for x in complete if x["status"]=="rollouts_complete"]
    require(successful and all(x["committed_native_episodes"]==TOTAL and x["protocol_sha256"]==sha(PROTOCOL)
                             and x["frozen_after"]==models["identity"]["in_memory"] for x in successful),
            "Frozen-state and execution completion receipts did not validate.")
    for name,digest in a["artifact_sha256"].items():
        verified(OWNER,name,digest)
    required_decisions={f.relative_to(OWNER).as_posix() for _,f in entries()}
    require({p for p in a["artifact_sha256"] if p.startswith("decisions/")}==required_decisions
            and len(required_decisions)==474,"Native decision archive count or ownership mismatch.")
    exact_counts,steps=check_new_episodes()
    bridges=check_bridges()
    require(bridges==60000 and steps==sum(v["decisions"] for v in a["proof"].values()),
            "Independent episode archive and analyzed decision count do not reconcile.")
    contrasts=list(csv_rows(OWNER/"statistics/reward_comparisons.csv"))
    family={(f"{l}/{s}",f"C{i}") for l,s in CELLS for i in range(1,7)}
    require(len(contrasts)==len(family)==36 and {(x["condition"],x["id"]) for x in contrasts}==family
            and all(int(x["matched_seeds"])==10000 and int(x["bootstrap_replicates"])==20000
                    and x["simultaneous_ci_low"] and x["simultaneous_ci_high"] for x in contrasts),
            "Primary statistical contrasts are incomplete.")
    links,figs=report()
    seal(MANIFESTS/"archive_schema.json",dict(partitions=474,byte_order="little endian",compression="ZIP_DEFLATED",
        identity_header="identity.json with exact seeds, protocol hash, policy order and one SHA-256 per array",
        arrays={name:{"dtype":dt.descr if dt.names else dt.str,"comments":{
            "episodes":"one row per seed × policy in exact manifest order; decision offset and count",
            "decisions":"native 5s pre-action time, actual observed regime, P(BUY), nomination, activation, pending and native action",
            "observations":"unaltered native float32 67D/147D vectors",
            "reset_features":"separate restored classifier-only float32 MOF, short drift and cumulative drift",
            "events":"actual executed Strategic reversals, requested and effective times",
            "routing":"binary decision diagnostics, actual switches and reset phase flag; decisions.nomination preserves abstention",
            "reference_bid":"native shared reset price reference for each policy",
            "fills":"actual native price, volume, timestamp, active/passive and terminal liquidation"
        }[name]} for name,dt in ARRAYS.items()},
        profile_archive="execution_windows_* in episodes carries matched G/Binary/FixedReset/Oracle clocks, fields, cumulative settlements and reset actions"))
    seal(MANIFESTS/"integrity_audit.json",dict(status="PASS",protected_scientific_files=sc["files"],
        scientific_baseline_sha256=sha(MANIFESTS/"scientific_before.json"),scientific_final_sha256=sha(MANIFESTS/"scientific_after.json"),
        git_provenance_sha256=sha(MANIFESTS/"git_provenance_after.json"),frozen_identity_sha256=sha(MODELS),
        frozen_tensors_match_benchmark=True))
    seal(DIAG/"independent_readback.json",dict(status="PASS",new_episode_counts=exact_counts,native_decisions=steps,
         exact_reward_bridge_rows=bridges,simultaneous_comparisons_verified=36,figures_verified=figs,
         verified_report_links=links,checked_at=now()))
    out={}
    for dirname in ("code","tests","manifests","reset_validation","episodes","decisions","routing","statistics","figures","diagnostics","attempts"):
        for f in sorted((OWNER/dirname).iterdir()):
            require(f.is_file() and not f.is_symlink(),f"Unexpected alias or partial output in {dirname}: {f.name}")
            name=f.relative_to(OWNER).as_posix()
            out[name]=a["artifact_sha256"].get(name) or sha(f)
    out.update({"protocol.json":sha(PROTOCOL),"REPORT.md":sha(OWNER/"REPORT.md")})
    seal(OWNER/"complete.json",dict(status="complete",new_native_episodes=TOTAL,new_policy_counts={p:60000 for p in NEW},
        archived_matched_controls=300000,per_cell=exact_counts,reset_only_diagnostic_count=2000,
        smoke_replay_native_episodes=smoke["smoke_episodes"],new_native_decisions=steps,primary_inference_family=36,
        bootstrap_replicates=20000,frozen_integrity_passed=True,scientific_files_preserved=sc["files"],global_history="unverified",
        independent_readback=sha(DIAG/"independent_readback.json"),artifact_sha256=out,completed_at=now()))
    done=read(OWNER/"complete.json")
    require(done["artifact_sha256"]==out and done["new_native_episodes"]==TOTAL,"Completed receipt did not read back.")
    print(f"[complete] 120,000 native episodes and {len(out)} checked output artifacts; receipt {sha(OWNER/'complete.json')}",flush=True)


if __name__=="__main__":
    require(sys.dont_write_bytecode,"Use -B for independent verification.")
    with lock():
        main()

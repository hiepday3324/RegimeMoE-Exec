
"""Independent metric read-back and fail-closed publication."""
from collections import defaultdict
import csv
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
from PIL import Image

from audit_reset_io import DIAG, MANIFESTS, OWNER, TABLES, now, read, require, seal, sha, verified


def rows(name):
    with (TABLES/(name+".csv")).open(encoding="utf-8",newline="") as f:
        yield from csv.DictReader(f)


def pass_record(path):
    rec=read(path)
    require(rec["status"]=="PASS",f"Unverified required evidence at {path.name}.")
    return rec


def independent_cross_evaluation():
    joint=defaultdict(list)
    for r in rows("classifier_input_comparison"):
        key=(r["inventory"],r["model"],r["representation"])
        joint[key].append(r)
    m={(r["inventory"],r["model"],r["representation"]):r for r in rows("classifier_cross_evaluation")}
    require(m.keys()==joint.keys() and len(m)==16,"Missing frozen model and clock cases.")
    for key,pred in joint.items():
        r=m[key]
        labels=np.asarray([int(x["true_BUY"]) for x in pred],bool)
        prob=np.asarray([float(x["probability_buy"]) for x in pred])
        seed={int(x["seed"]) for x in pred}
        require(len(seed)==len(pred)==int(r["n"])==256 and (labels.sum()==int(r["buy"])), "Seed- or class-count mismatch.")
        pairs=prob[labels,None]-prob[None,~labels]
        auc=(np.count_nonzero(pairs>0)+.5*np.count_nonzero(pairs==0))/pairs.size
        brier=float(np.dot(prob-labels,prob-labels)/len(prob))
        exact=float(np.count_nonzero(np.where(prob<.5,False,True)==labels)/len(prob))
        routes=np.asarray([x["initial_hybrid_expert"] for x in pred])
        for k,val in (("auc",auc),("brier",brier),("accuracy",exact)):
            require(abs(float(r[k])-val)<3e-15,f"Independent recomputation differs: {key} / {k}.")
        expected=np.where(labels,"F","A")
        require(int(r["abstain"])==int((routes=="G").sum()) and int(r["correct_specialist"])==int((routes==expected).sum())
                and int(r["wrong_specialist"])==int(((routes!="G")&(routes!=expected)).sum()),
                "Independent reconstruction of ternary reset assignment differs.")
    return len(m)


def inspect_report():
    file=OWNER/"REPORT.md"
    text=file.read_text(encoding="utf-8")
    require(all(term in text for term in ("FEATURE LOOKBACK MISMATCH","0.973718","0.812546","0.959615","2,048")),
            "Report needs the verified diagnosis and sample decisions.")
    target=re.findall(r"\[[^\]]+\]\(([^)]+)\)",text)
    for link in target:
        local=link.split("#",1)[0]
        require((OWNER/local).is_file(),f"Broken report link: {link}.")
    figs=list((OWNER/"figures").glob("*.png"))
    require(len(figs)==2,"Controlled ROC or probability contribution figure missing.")
    for f in figs:
        with Image.open(f) as im:
            require(im.format=="PNG" and min(im.size)>600,"Figure is incomplete.")
            im.verify()
    return len(target),len(figs)


def evidence_index():
    items={
      "archived_matched_pilot_resets.csv":("one matched seed per scenario",1536,"both native clock representations, Static-Old per inventory"),
      "archived_auc_metrics.csv":("archive cohort and model; n column is distinct seeds",25,"native representation and frozen hash on each row"),
      "archived_probability_calibration.csv":("10 bins for each archive metric cohort/model",250,"native representation and same checkpoint as corresponding archived_auc_metrics.csv row"),
      "label_alignment_audit.csv":("one roster summary per cohort and inventory","see distinct_seeds","same native t=0 BUY label; model-independent join"),
      "reset_timeline_comparison.csv":("four official factories and one source-only default note",5,"warmup-relative and native episode clocks, before model inference"),
      "reset_native_state_comparison.csv":("four separate state comparisons per matched seed across two inventories",2048,"state before classifier inference, one SHA per native state component"),
      "raw_observation_comparison.csv":("per-coordinate matched native pre-action feature differences",856,"four pairs per inventory, 256 seeds per coordinate; classifier-independent native vectors"),
      "feature_lookback_comparison.csv":("per-seed native reset clock windows, two representations per seed",1024,"[t−delta,t] requested flows and first/last processed timestamps"),
      "classifier_cross_evaluation.csv":("four representations per frozen model, per inventory",16,"original model and normalizer SHA; same 256 seeds and t=0 label"),
      "classifier_calibration_by_window.csv":("10 bins per frozen matrix cell, entries include both counts",160,"source cell and model/normalizer SHA on each row"),
      "classifier_input_comparison.csv":("per-seed raw/standardized features, score and route across representations",4096,"same warmup and native t=0; model and normalizer SHA on each row"),
      "probability_divergence.csv":("one per-seed probability/logit bridge per frozen model/inventory",1024,"fixed-model 15s to 5s feature change at matched t=0"),
      "feature_effect_on_frozen_probability.csv":("feature contributions per model, inventory and true-label stratum",36,"planned paired reset-only cohort, subset sizes shown per label"),
    }
    out={}
    for name,(unit,expected,contract) in items.items():
        n=sum(1 for _ in rows(name.removesuffix(".csv")))
        require(not isinstance(expected,int) or n==expected,f"Table length did not verify for {name}: {n} expected {expected}.")
        out[name]=dict(unit=unit,records=n,native_time_convention="RLTE t=0 equals 15 seconds since book start; no execution action",
            diagnostic_roster="manifests/matched_seed_manifest.json",archived_seed_roles="manifests/original_auc_provenance.json",
            contract=contract,sha256=sha(TABLES/name))
    return out


def main():
    require(sys.dont_write_bytecode,"Use -B for all audit read-back.")
    receipt=OWNER/"complete.json"
    require(not receipt.exists(),"A success receipt already exists.")
    a=pass_record(MANIFESTS/"original_auc_provenance.json")
    r=pass_record(DIAG/"root_cause_evidence.json")
    p=pass_record(DIAG/"probe_complete.json")
    historic=pass_record(DIAG/"matched_archive_evidence.json")
    preserve=pass_record(MANIFESTS/"scientific_after.json")
    git=pass_record(MANIFESTS/"git_provenance_after.json")
    baseline=read(MANIFESTS/"scientific_before.json")
    require(preserve["files"]==len(baseline["files"]) and preserve["baseline_sha256"]==sha(MANIFESTS/"scientific_before.json")
            and not any(value for sub in preserve["changes"].values() for value in sub.values())
            and git["baseline_sha256"]==sha(MANIFESTS/"git_before.json"),
            "Pre-existing scientific or Git identity did not verify.")
    require(p["probe_roster_sha256"]==sha(MANIFESTS/"matched_seed_manifest.json") and p["native_reset_only_initializations"]==2048
            and p["matched_seed_pairs"]==512 and p["execution_agent_steps"]==p["execution_agent_orders"]==p["new_native_episodes"]==0
            and p["reset_snapshots_sha256"]==sha(DIAG/"native_reset_snapshots.jsonl.gz") and not p["market_state_discrepancies"]
            and historic["matched_seeds"]==1536 and len(a["archival_metrics"])==25,
            "Native state evidence, reset-only constraints or archived metric count did not pass.")
    for name,hash_expected in r["tables_sha256"].items():
        verified(TABLES,name,hash_expected)
    test=subprocess.run([sys.executable,"-B",str(OWNER/"tests"/"test_reset_audit.py")],
                        cwd=OWNER,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,check=False)
    require(test.returncode==0 and "Ran 5 tests" in test.stdout, "Independent unit and read-back test failed.")
    contrasts=independent_cross_evaluation()
    links,figures=inspect_report()
    tables=evidence_index()
    require(r["primary_controlled_diagnosis"]=="FEATURE LOOKBACK MISMATCH","Unverified root-cause decision.")
    seal(MANIFESTS/"table_index.json",dict(status="PASS",table_index=tables))
    seal(MANIFESTS/"integrity_audit.json",dict(status="PASS",protected_pre_existing_scientific_files=preserve["files"],
        scientific_before_sha256=sha(MANIFESTS/"scientific_before.json"),
        scientific_after_sha256=sha(MANIFESTS/"scientific_after.json"),
        scoped_git_start_sha256=sha(MANIFESTS/"git_provenance_start.json"),
        scoped_git_final_sha256=sha(MANIFESTS/"git_provenance_after.json")))
    seal(DIAG/"independent_readback.json",dict(status="PASS",unit_tests=5,unit_test_log=test.stdout,
        independently_scored_model_window_combinations=contrasts,report_sha256=sha(OWNER/"REPORT.md"),
        checked_links=links,readable_figures=figures,tables_verified=len(tables)))
    outputs={}
    for directory in ("code","tests","manifests","tables","figures","diagnostics"):
        for path in sorted((OWNER/directory).iterdir()):
            require(path.is_file() and not path.is_symlink(), f"Unexpected alias or partial output in {directory}.")
            outputs[path.relative_to(OWNER).as_posix()]=sha(path)
    outputs["REPORT.md"]=sha(OWNER/"REPORT.md")
    seal(receipt,dict(status="complete",decision=r["primary_controlled_diagnosis"],completed_at=now(),protected_files=preserve["files"],
        native_resets=2048,matched_probe_seeds=512,matched_archival_pilot_seeds=1536,archival_metric_rows=25,matched_pilot_metric_rows=12,
        new_native_execution_episodes=0,execution_agent_orders=0,training_fits=0,unit_tests_passed=5,
        independent_model_window_recomputations=contrasts,scoped_git_provenance_status=git["status"],
        figures_verified=figures,tables_verified=len(tables),reports_verified=1,artifact_sha256=outputs))
    loaded=read(receipt)
    require(loaded["status"]=="complete" and loaded["artifact_sha256"]==outputs,"Completion receipt did not read back.")
    for name,digest in loaded["artifact_sha256"].items():
        verified(OWNER,name,digest)
    print(f"[complete] Verified {len(outputs)} sealed artifacts, {len(tables)} tables, {figures} figures and 5 tests.",flush=True)
    print(f"[receipt] {sha(receipt)}",flush=True)


if __name__=="__main__":
    main()

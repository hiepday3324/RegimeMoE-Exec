
"""Archive-only comparison before committing the raw-state reset probe cohort."""
import json

import numpy as np

from audit_reset_io import DIAG, MANIFESTS, PILOT15, PILOT5, TABLES, read, require, seal, sha
from reset_static_models import artifact, check_receipt, classify, csv_rows, csv_write, load_models, metrics

POLICIES = {"G", "F", "A", "Static-Old", "Hybrid-Temporal"}
STEPS = {"Static-Old", "Hybrid-Temporal"}
PER_SCENARIO_PROBES = {"one":86, "two":85, "three":85}


def pilot(owner):
    names = ["episodes.csv", "steps.csv", "seed_manifest.json", "schedule_manifest.json", "input_identity.json"]
    if owner == PILOT5:
        names += ["classifier_diagnostics.json", "smoke_verification.json", "config_v2.json"]
    receipt = check_receipt(owner, names)
    require(receipt["native_episodes"] == 7680 and receipt["status"] == "PASS"
            and receipt["matched_seeds_per_cell"] == 256 and not receipt["phase2b_run"],"Unsealed pilot.")
    plan = artifact(owner/"schedule_manifest.json")
    roster = {(int(cell.split("/")[0]),cell.split("/")[1],row["seed"]):row
              for cell, rows in plan["cells"].items() for row in rows}
    require(len(roster) == 1536 and plan["natural_initial_direction"],"Pilot roster changed.")
    episodes = {}
    unique = set()
    for r in csv_rows(owner/"episodes.csv"):
        k = (int(r["lots"]),r["scenario"],int(r["seed"]))
        p = r["policy"]
        memo = (r["initial_direction"], r["initial_observation_sha256"], r["schedule_sha256"])
        require(k in roster and (k,p) not in unique and p in POLICIES and memo[2] == roster[k]["sha256"]
                and memo[0] in ("buy","sell") and episodes.setdefault(k,memo) == memo,"Initial policy states or schedule mismatch.")
        unique.add((k,p))
    require(len(unique)==7680,"Pilot episode ledger is incomplete.")
    resets = {}
    for r in csv_rows(owner/"steps.csv"):
        if r["policy"] not in STEPS or r["decision_index"] != "0":
            continue
        k = (int(r["lots"]),r["scenario"],int(r["seed"]))
        label, obs_hash, _ = episodes[k]
        # The lot60 standalone evaluator's historical schema has no source label.
        # Its reset features, probability and nomination must match labeled Hybrid.
        source = "Static-Old20" if k[0] == 20 else ("Static-Old" if r["policy"] == "Hybrid-Temporal" else "")
        require(float(r["time_before"])==0 and float(r["inventory_before"])==k[0] and r["observed_direction"]==label
                and r["observation_sha256"]==obs_hash and r["classifier_source"]==source
                and (k,r["policy"]) not in resets,f"Pilot reset row is not first pre-action Static-Old {k}.")
        resets[k,r["policy"]] = (float(r["probability_buy"]), r["nominee"], json.loads(r["features"]), float(r["routing_probability_buy"]))
    for k in roster:
        a, b = (resets[k,p] for p in ("Static-Old","Hybrid-Temporal"))
        require(a==b and a[0]==a[3], "Static and Hybrid reset inference differed in archived same-clock observation.")
    return roster, episodes, {k:resets[k,"Hybrid-Temporal"] for k in roster}, names


def main():
    require((MANIFESTS/"scientific_before.json").is_file() and (MANIFESTS/"git_provenance_start.json").is_file(),
            "Record the protected baseline first.")
    models = load_models()
    a_plans, a_episodes, a_reset, names_a = pilot(PILOT15)
    b_plans, b_episodes, b_reset, names_b = pilot(PILOT5)
    require(a_plans==b_plans,"Historical 15s and 5s pilot cohorts or schedules are unmatched.")
    require(sha(PILOT15/"seed_manifest.json")==read(PILOT5/"seed_manifest.json")["source_sha256"],"Source seed-manifest identity changed.")
    expected = artifact(PILOT5/"classifier_diagnostics.json")
    ledger,statistics,planned = [],[],[]
    for lots in (20,60):
        for scenario,take in PER_SCENARIO_PROBES.items():
            key = f"{lots}/{scenario}"
            cohort = sorted(k for k in a_plans if k[:2]==(lots,scenario))
            require(len(cohort)==256,"Pilot cell not complete.")
            row_map={}
            for k in cohort:
                seed=k[2]
                true, hash15, schedule = a_episodes[k]
                ntrue, hash5, nschedule=b_episodes[k]
                require(true==ntrue and schedule==nschedule,"Archived initial regime or schedule differs by clock.")
                rows={}
                for sec, v in ((15,a_reset[k]),(5,b_reset[k])):
                    p,r,x,_=v
                    z,score,replay=models[lots,"Static-Old"].predict(x)
                    require(abs(float(replay)-p)<2e-15 and str(classify(p))==r,"Frozen pipeline contradicts archived BUY score.")
                    rows[sec]=dict(probability=p,expert=r,features=x,normalized=z.tolist(),score=float(score))
                ledger.append(dict(inventory=lots,scenario=scenario,seed=seed,native_time=0,episode_relative_time=0,
                                   pre_action=True,initial_regime=true,seed_population="matched Phase 2A pilot",cohort_n=256,
                                   model="Static-Old",classifier_sha256=models[lots,"Static-Old"].classifier,
                                   normalizer_sha256=models[lots,"Static-Old"].normalizer,
                                   observation_sha256_15s=hash15,observation_sha256_5s=hash5,schedule_sha256=schedule,
                                   **{f"{name}_{sec}s":json.dumps(rows[sec][name],separators=(",",":"))
                                      for sec in (15,5) for name in rows[sec]}))
                row_map[seed]=dict(inventory=lots,scenario=scenario,seed=seed,direction=true,
                    requested_times=a_plans[k]["requested_times"],schedule_sha256=schedule,
                    reset15_sha256=hash15,reset5_sha256=hash5,
                    archive15=rows[15],archive5=rows[5])
            for sec,resets,name in ((15,a_reset,"fifteen_seconds"),(5,b_reset,"five_seconds")):
                y=np.asarray([a_episodes[k][0]=="buy" for k in cohort])
                p=np.asarray([resets[k][0] for k in cohort])
                m,_=metrics(y,p)
                archive=expected[key][name]["initial"]
                require(abs(m["auc"]-archive["roc_auc"])<2e-15 and abs(m["brier"]-archive["brier"])<2e-15
                        and m["buy"]==archive["buy_decisions"] and m["sell"]==archive["sell_decisions"],"Archived pilot metric mismatch.")
                statistics.append(dict(inventory=lots,scenario=scenario,cohort=key,clock=sec,**m))
            planned.extend(row_map[k[2]] for k in cohort[:take])
    require(len(planned)==512 and len({r["seed"] for r in planned})==512,"Diagnostic matched seed count changed.")
    csv_write(TABLES/"archived_matched_pilot_resets.csv",ledger)
    seal(DIAG/"matched_archive_evidence.json",dict(status="PASS",matched_seeds=1536,settings_per_seed=2,
        init_labels_and_schedules_exact=1536,clock_specific_reset_hashes_unequal=sum(
            a_episodes[k][1]!=b_episodes[k][1] for k in a_episodes),
        raw_capture_limitation="pilot episode and batch step archives retain hashes and engineered features; 5s smoke stores six compact parity receipts; complete raw LOB, clock-window event rows, and same-seed stationary comparators are unavailable there",
        input_sha256={f"{owner.name}/{f}":sha(owner/f) for owner,files in ((PILOT15,names_a),(PILOT5,names_b)) for f in [*files,"complete.json"]},
        independent_metrics=statistics))
    seal(MANIFESTS/"matched_seed_manifest.json",dict(purpose="diagnostic reuse of previously inspected pilot seeds only",
        seed_selection="first ascending 86 one-reversal seeds and 85 each two- and three-reversal seeds per inventory; outcome independent",
        global_history="unverified",new_seed_registrations=0,paired_inventories={"20":256,"60":256},
        planned_native_resets=2048,conditions=["stationary15","dynamic15","stationary5","dynamic5"],
        required_simulation_scope="only native env.reset warmup until first returned observation, no step or execution-agent order",
        day_clock="native clock observation t=0; elapsed 15 seconds since the initial book event",
        records=planned, archive_evidence_sha256=sha(DIAG/"matched_archive_evidence.json")))
    print("[archives] 1,536 same-seed pilot resets verified, including 12 independent AUC/Brier recomputations",flush=True)
    print("[protocol] 256 previously inspected seeds per inventory committed for exactly four reset-only configurations",flush=True)


if __name__ == "__main__":
    main()

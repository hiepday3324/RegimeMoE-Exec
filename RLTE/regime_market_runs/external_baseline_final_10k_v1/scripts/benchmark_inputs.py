
"""Authenticate sealed artifacts, archive meanings, exact seeds and analysis registration."""
from collections import Counter
from fractions import Fraction
import csv
import math
import sys

from benchmark_integrity import DIAG, MAN, OWNER, POV, REPO, ROOT, RUNS, SL, now, read, require, seal, sha
from benchmark_protocol import (
    BOOT_SEEDS, CELLS, CONTROL_OWNERS, CLOCK, DYNAMIC, DYNAMIC_OWNER, EXTERNAL, FROZEN, HORIZON,
    LOTS, MATCHED, N_MAIN, ORIGINAL_STATIONARY, POV_RECEIPT, RATES, RESAMPLES,
    SCENARIOS, SL_RECEIPT, STATIONARY, WORKERS, cohort, primary,
)


def rows(path):
    with path.open(newline="",encoding="utf-8") as stream:
        yield from csv.DictReader(stream)


def artifact_hashes(receipt):
    return receipt.get("artifact_sha256") or receipt["artifacts_sha256"]


def native_ticks(reward,lots):
    scaled = float(reward)*lots
    integral = round(scaled)
    require(math.isfinite(scaled) and abs(scaled-integral)<1e-8,
            "An archived native reward is incompatible with priced integer ticks.")
    return integral


def validate_stationary(owner,lot,policies,seeds):
    expected = {(seed,policy) for seed in seeds for policy in policies}
    result = {}
    for row in rows(owner/"episodes.csv"):
        seed = int(row["seed"])
        label = row["policy"]
        require(label.endswith(str(lot)),f"Incorrect inventory in archive: {owner.name}")
        policy = label.removesuffix(str(lot))
        key = (seed,policy)
        require(key in expected and key not in result and row["episode_id"]==f"{label}:{seed}",
                f"Missing, extra or duplicate Stationary control identity: {owner.name}/{key}")
        direction = row["native_direction"].upper()
        reward = float(row["reward"])
        settled = float(row["completion_time"])
        passive = float(row["passive_fill_share"])
        natural = row["completed_before_horizon"]
        require(direction in ("BUY","SELL") and 0<=settled<=HORIZON and float(row["remaining_inventory"])==0
                and natural==str(settled<HORIZON) and 0<=passive<=1
                and abs(lot*passive-round(lot*passive))<1e-8,
                "Unsupported original Stationary accounting fields.")
        result[key] = (direction,reward,settled,passive,natural)
        native_ticks(reward,lot)
    require(result.keys()==expected, f"Incorrect exact seed coverage: {owner.name}")
    return result


def validate_dynamic(seeds):
    archive = DYNAMIC_OWNER/"episodes/native_episode_summary.csv"
    expected = {(q,s) for q,s in CELLS if s!="Stationary"}
    seeds = set(seeds)
    seen = set()
    initial = {}
    counts = Counter()
    for row in rows(archive):
        lot,scenario,seed,policy = int(row["inventory"]),row["scenario"],int(row["seed"]),row["policy"]
        key = (lot,scenario,seed,policy)
        require((lot,scenario) in expected and seed in seeds and policy in DYNAMIC and key not in seen,
                f"Invalid Dynamic archive coverage: {key}")
        seen.add(key)
        counts[(lot,scenario,policy)] += 1
        direction,bid = row["initial_regime"],float(row["reference_bid_at_reset"])
        ref = (direction,bid)
        require(direction in ("BUY","SELL") and math.isfinite(bid) and initial.setdefault(seed,ref)==ref
                and int(row["scheduled_turns"])==len(SCENARIOS[scenario])
                and 0<=int(row["observed_turns"])<=int(row["executed_turns"])<=len(SCENARIOS[scenario]),
                "The matched Dynamic initial direction, bid or scenario differs.")
        terminal = int(row["liquidated_lots"])
        passive = float(row["passive_fill_share"])*lot
        settle = float(row["completion_s"])
        require(int(row["executed_lots"])==lot and 0<=terminal<=lot and row["terminal_liquidation"]==str(terminal>0)
                and (settle==HORIZON)==(terminal>0) and 0<=settle<=HORIZON
                and abs(passive-round(passive))<1e-8 and 0<=round(passive)<=lot-terminal,
                "Dynamic archived fill or terminal accounting is inconsistent.")
        native_ticks(row["native_reward"],lot)
    require(len(initial)==MATCHED and len(seen)==300000 and counts==
            {(q,s,p):MATCHED for q,s in expected for p in DYNAMIC},"Incomplete exact Dynamic archived cohorts.")
    return initial


def register():
    baseline = read(MAN/"scientific_before.json")["files"]
    require(read(MAN/"git_provenance_start.json")["status"]=="PASS","Missing entry scoped Git proof.")

    def pin(path,expected=None):
        relative = path.relative_to(REPO).as_posix()
        value = baseline[relative]
        require(expected is None or value==expected, f"Sealed SHA-256 differs: {relative}")
        return value

    references = {}

    def closed(owner,expected=None):
        path = owner/"complete.json"
        digest = pin(path,expected)
        require(sha(path)==digest,"Completion record changed after snapshot.")
        receipt = read(path)
        require(receipt["status"]=="complete",f"Incomplete required source {owner.name}")
        artifacts = artifact_hashes(receipt)
        for rel,expected_artifact in artifacts.items():
            item = owner/rel
            require(item.resolve().is_relative_to(owner),"Unexpected reference artifact path.")
            pin(item,expected_artifact)
        references[owner.name] = {"receipt_sha256":digest,"authenticated_artifacts":len(artifacts)}
        return receipt

    adapter,pov = closed(SL,SL_RECEIPT),closed(POV,POV_RECEIPT)
    require(all(r["integrity"]==r["independent_readback"]=="PASS" and r["sealed_stationary_dynamic_controls_reusable"]
                for r in (adapter,pov)) and pov["development_completed"]==6144
                and all(state=="READY FOR MATCHED-SEED EVALUATION" for state in adapter["readiness"].values())
                and pov["readiness"]=="READY FOR MATCHED-SEED EVALUATION","Only validated frozen heuristics may run.")
    prior = read(SL/"manifests/source_identity.json")
    feasibility = RUNS/"external_baseline_feasibility_audit_v1"
    pin(feasibility/"REPORT.md",prior["feasibility_report_sha256"])
    for rel,digest in prior["feasibility_evidence_sha256"].items():
        pin(feasibility/"evidence"/rel,digest)
    for rel,digest in prior["original_native_files"].items():
        pin(ROOT/rel,digest)
    for entry in prior["frozen_inputs"].values():
        for rel in entry["paths"]:
            pin(REPO/rel,entry["sha256"])

    for check_file in (SL/"diagnostics/market_transition_parity.json",SL/"diagnostics/native_strategy_equivalence.json",
                       SL/"diagnostics/observation_parity.json",POV/"diagnostics/market_transition_parity.json",
                       POV/"diagnostics/ledger_correctness.json",POV/"diagnostics/validation_receipt.json"):
        require(read(check_file)["status"]=="PASS",f"Required archived validation evidence failed: {check_file.name}")

    selection = read(POV/"calibration/selection_receipt.json")
    rate_id = {}
    require(selection["status"]=="PASS" and selection["started"]==selection["completed"]==6144,
            "The pre-existing POV selection scope differs.")
    for lot,(p,n,d) in RATES.items():
        name = f"frozen_config/pov_strategic{lot}.json"
        frozen_hash = pin(POV/name,FROZEN[lot])
        frozen = read(POV/name)
        require(frozen["status"]=="FROZEN" and frozen["inventory"]==lot and
                frozen["total_volume_participation_percent"]==selection["selected"][str(lot)]["total_percent"]==p and
                Fraction(frozen["external_volume_coefficient"])==Fraction(n,d) and
                frozen["sealed_adapter_receipt_sha256"]==SL_RECEIPT and
                pov["frozen_config_sha256"][name]==frozen_hash and
                frozen["development_selection_receipt_sha256"]==sha(POV/"calibration/selection_receipt.json"),
                "The fixed participation parameter or selection identity differs.")
        rate_id[str(lot)] = dict(total_volume_percent=p,external_numerator=n,external_denominator=d,file=name,sha256=frozen_hash)

    station_config = read(SL/"manifests/configuration_manifest.json")
    dyn_config = read(DYNAMIC_OWNER/"manifests/configuration_manifest.json")
    pov_config = read(POV/"manifests/configuration_manifest.json")
    require(station_config["scenarios"]==pov_config["scenarios"]=={s:list(t) for s,t in SCENARIOS.items()} and
            station_config["native_pressure"]==dyn_config["native_pressure"]==pov_config["native_pressure"]
            and (station_config["horizon_s"],station_config["execution_grid_s"],station_config["warmup_s"],
                 station_config["direction"],station_config["lots"])==(HORIZON,CLOCK,15,"SELL",list(LOTS)),
            "Market, clocks or pressure differ between archived methods and this benchmark.")
    pressure = station_config["native_pressure"]
    require((pressure["strategic_market_lots"],pressure["strategic_limit_lots"],pressure["strategic_cadence_s"],
             pressure["strategic_forced_direction"])==(1,2,3,None),"Strategic market pressure differs.")

    seeds = {}
    dirs = {}
    cohort_pins = {}
    stations = {}
    for lot,expected_start in ((20,3330000000),(60,3260000000)):
        owner = RUNS/CONTROL_OWNERS[lot]
        earlier = prior["archived_controls"][f"Strategic{lot} Stationary"]
        receipt = closed(owner,earlier["receipt_sha256"])
        config = read(owner/"config.json")["market"]
        comparison = read(owner/"comparison.json")
        require(receipt["native_episodes"]==comparison["native_episodes"]==50000 and
                receipt["verdict"]==comparison["verdict"]=="EXACT PASS" and
                all(not r["mismatched_fields"] and not r["non_numeric_mismatches"] for r in comparison["policies"].values()) and
                (config["execution_direction"],config["terminal_time"],config["time_delta"],config["forced_direction"],
                 config["obs_size"] if "obs_size" in config else config["observation_dim"])==("sell",150,15,None,27+2*lot),
                "The post-migration Stationary reproduction is incompatible.")
        name = cohort(lot,"Stationary")
        path = owner/"seed_manifest.json"
        seeds[name] = read(path)["seeds"]
        cohort_pins[name] = dict(path=path.relative_to(ROOT).as_posix(),sha256=pin(path))
        require(seeds[name]==list(range(expected_start,expected_start+MATCHED)),"Statutory Stationary seed cohort differs.")
        stations[lot] = validate_stationary(owner,lot,STATIONARY,seeds[name])
        dirs[lot,"Stationary"] = {seed:(stations[lot][seed,"G"][0],None) for seed in seeds[name]}
        require(all(stations[lot][s,p][0]==dirs[lot,"Stationary"][s][0] for s in seeds[name] for p in STATIONARY),
                "Stationary control directions disagree within matched seed.")

    for owner_name,lot,policies,count in ORIGINAL_STATIONARY:
        owner = RUNS/owner_name
        receipt = closed(owner)
        require(receipt["native_episodes"]==count,"Historical Stationary baseline count differs.")
        older = read(owner/"seed_manifest.json")["seed_blocks"]["evaluation"]
        actual = seeds[cohort(lot,"Stationary")]
        require(older["start"]==min(actual) and older["count"]==len(actual) and older["seed_end"]==max(actual),
                "Historical Stationary seed roster differs from its exact reproduction.")
        older_rows = validate_stationary(owner,lot,policies,actual)
        require(all(stations[lot][k]==v for k,v in older_rows.items()),
                "A Stationary reproduced reward or execution record differs from its original.")

    earlier = prior["archived_controls"]["Dynamic final"]
    dyn = closed(DYNAMIC_OWNER,earlier["receipt_sha256"])
    path = DYNAMIC_OWNER/"manifests/seed_manifest.json"
    dynamic_spec = read(path)
    seeds["Dynamic"] = dynamic_spec["seed_blocks"]["evaluation"]["seeds"]
    cohort_pins["Dynamic"] = dict(path=path.relative_to(ROOT).as_posix(),sha256=pin(path))
    require(len(seeds["Dynamic"])==len(set(seeds["Dynamic"]))==MATCHED
            and dynamic_spec["shared_across_inventories"] and dynamic_spec["shared_across_scenarios"]
            and dynamic_spec["shared_across_policies"] and dyn["main_episodes"]==300000
            and dynamic_spec["global_history"]=="unverified","Unexpected Dynamic pairing structure.")
    dynamic_initial = validate_dynamic(seeds["Dynamic"])
    dirs.update({(q,s):dynamic_initial for q,s in CELLS if s!="Stationary"})

    dev = read(POV/"manifests/development_seed_manifest.json")
    smoke_manifest = SL/"manifests/validation_seed_manifest.json"
    smoke_info = read(smoke_manifest)
    smoke = smoke_info["seeds"][0]
    final_ids = set().union(*map(set,seeds.values()))
    require(sum(map(len,seeds.values()))==len(final_ids)==30000 and len(set(dev["seeds"]))==128
            and not set(dev["seeds"]).intersection(final_ids) and smoke not in final_ids and smoke not in dev["seeds"]
            and smoke_info["known_local_overlap"]==0,
            "Main, development or independent smoke cohorts overlap unexpectedly.")
    with (DIAG/"archived_initial.csv").open("x",encoding="utf-8",newline="") as stream:
        output = csv.writer(stream,lineterminator="\n")
        output.writerow(("inventory","scenario","seed","initial_regime","reference_bid"))
        for lot,scenario in CELLS:
            output.writerows((lot,scenario,seed,*dirs[lot,scenario][seed]) for seed in seeds[cohort(lot,scenario)])

    seal(MAN/"matched_seed_manifest.json",dict(status="LOCKED",authoritative_sources=cohort_pins,seeds=seeds,
         cell_assignment={f"{q}/{s}":cohort(q,s) for q,s in CELLS},stationary_seed_overlap=0,
         dynamic_common_across_inventories_scenarios_and_policies=True,development_seed_count=len(dev["seeds"]),
         pov_development_seed_manifest_sha256=sha(POV/"manifests/development_seed_manifest.json"),
         pov_development_final_intersection=0,smoke_seed=smoke,
         smoke_seed_source=dict(path=smoke_manifest.relative_to(ROOT).as_posix(),sha256=pin(smoke_manifest),
                                design="Reuse one earlier diagnostic identity separated from all main and POV development seeds."),
         global_history="unverified",evaluation_seed_reuse_authorized=True,registered_at=now()))
    seal(MAN/"source_identity.json",dict(status="PASS",source_receipts=references,
         feasibility_report_sha256=prior["feasibility_report_sha256"],original_native_files=prior["original_native_files"],
         protected_model_and_normalizer_files=prior["frozen_inputs"],
         authoritative_stationary={str(q):f"{path}/episodes.csv" for q,path in CONTROL_OWNERS.items()},
         authoritative_dynamic=f"{DYNAMIC_OWNER.name}/episodes/native_episode_summary.csv",
         original_stationary_episode_readbacks=100000,unique_archived_stationary=100000,unique_archived_dynamic=300000,
         archived_initial_sha256=sha(DIAG/"archived_initial.csv"),duplicate_historical_reproduction_rows_counted=0,
         frozen_development_selection_sha256=sha(POV/"calibration/selection_receipt.json"),verified_at=now()))
    pinfiles = {str(owner.name)+"/"+p:h for owner,receipt in ((SL,adapter),(POV,pov))
                for p,h in artifact_hashes(receipt).items() if p.startswith(("src/","frozen_config/"))}
    seal(MAN/"frozen_policy_identity.json",dict(status="PASS",policies=list(EXTERNAL),pov=rate_id,
         receipt_sha256={SL.name:SL_RECEIPT,POV.name:POV_RECEIPT},runtime_files_sha256=pinfiles,
         native_implementation_sha256=prior["original_native_files"],
         observation_compatibility="Sealed native 15s marker and normalized depth effect, with the original account and event priorities.",
         training_jobs=0,calibration_jobs=0))
    seal(MAN/"configuration_manifest.json",dict(status="LOCKED",markets={s:list(t) for s,t in SCENARIOS.items()},
         inventories=list(LOTS),main_episodes=N_MAIN,main_stationary=60000,main_dynamic=180000,
         matches_per_cell_policy=MATCHED,initial_workers=WORKERS,smoke_starts=24,smoke_cap=192,
         policy_side="SELL",horizon_s=HORIZON,execution_clock_s=CLOCK,warmup_s=15,initial_direction="unforced seeded",
         reward="Native (priced fill proceeds minus warmed reference bid times realized lots) / parent lots.",
         native_terminal_liquidation=True,natural_completion_preserved=True,native_pressure=pressure))
    seal(MAN/"statistical_registration.json",dict(status="LOCKED",families=primary(),resamples=RESAMPLES,pcg64_seeds=BOOT_SEEDS,
         stationarity="Independent within-inventory counts for disjoint historical cohorts, shared across policies within each inventory.",
         dynamic="One shared multiplicity vector over the common evaluation seeds for all policies, scenarios and inventories.",
         method="Center bootstrap paired means at the observed mean, standardize by the fixed observed paired sample SD / sqrt(n), "
                "take the replicate maximum absolute statistic, and use its 0.95 empirical higher quantile separately per family.",
         tie="Exact zero difference in integer native priced reward ticks (before dividing by parent size).",
         conclusion="Interval wholly positive means supported superiority; wholly negative means supported lower reward; otherwise inconclusive.",
         lower_tail="Linear fifth percentile; arithmetic mean of the 500 smallest observed rewards in each 10,000-episode cell.",
         conditional="BUY/SELL descriptive matched subgroup means and counts, outside primary inference.",registered_at=now()))
    print("[inputs] Exact 30,000 unique historical seeds, accepted 400,000 archived control rows, locked the two comparison families",flush=True)


def guard_runtime():
    identity = read(MAN/"frozen_policy_identity.json")
    for folder,digest in identity["receipt_sha256"].items():
        require(sha(RUNS/folder/"complete.json")==digest,"A frozen baseline receipt changed.")
    for rel,digest in identity["runtime_files_sha256"].items():
        require(sha(RUNS/rel)==digest,f"Frozen execution source differs: {rel}")
    for rel,digest in identity["native_implementation_sha256"].items():
        require(sha(ROOT/rel)==digest,f"Native simulator source differs: {rel}")
    require(sha(DIAG/"archived_initial.csv")==read(MAN/"source_identity.json")["archived_initial_sha256"],
            "Validated archive matching evidence changed.")


if __name__=="__main__":
    require(sys.dont_write_bytecode and len(sys.argv)==1,"Use Python -B for input registration.")
    register()

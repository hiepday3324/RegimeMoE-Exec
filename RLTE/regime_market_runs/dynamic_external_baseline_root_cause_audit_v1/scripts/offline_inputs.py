"""Read-only archive identity, matching and predeclared analysis definitions."""
import csv
import json
import math
from pathlib import Path
import sqlite3
from zipfile import ZipFile

import numpy as np

from audit_integrity_gate import MAN, OWNER, ROOT, RUNS, read, require, seal, sha

EXTERNAL = RUNS / "external_baseline_final_10k_v1"
DYNAMIC = RUNS / "dynamic_dual_clock_final_10k_v1"
CONTROL = RUNS / "stationary_dynamic_reward_root_cause_audit_v1"
STATS = OWNER / "statistics"
DIAG = OWNER / "diagnostics"
FIG = OWNER / "figures"
RL = ("G15", "F15", "A15", "DualClock MoE", "Oracle15")
HEUR = ("SL", "TWAP", "Heuristic POV")
POLICIES = RL + HEUR
SCHEDULES = {"S1": (75,), "S4": (36, 111), "S5": (36, 75, 114), "Stationary": ()}
CELLS = tuple((q, s) for q in (20, 60) for s in SCHEDULES if s != "Stationary")
STATIONARY = {q: RUNS / f"strategic{q}_10k_reproduction_postmigration_v1" for q in (20, 60)}
N, HORIZON, CLOCK, RESAMPLES, BOOT_SEED = 10_000, 150, 15, 20_000, 80430629
SOURCES = MAN / "source_artifact_identity.json"
REGISTRATION = MAN / "analysis_registration.json"
UNAVAILABLE = "NOT AVAILABLE"

OWNERS = (
    DYNAMIC, EXTERNAL, *STATIONARY.values(),
    *(RUNS / name for name in (
        "strategic20_five_policy_10k_v1", "strategic60_hybrid_vs_static_10k_v1",
        "strategic60_gfa_10k_v1", "external_baseline_sl_twap_adapter_v1",
        "external_baseline_pov_v1", "dynamic_dual_clock_pilot_v1",
        "dynamic_horizon_persistence_pilot_v1", "stationary_dynamic_reward_root_cause_audit_v1",
    )),
)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def table(name, records):
    records = iter(records)
    first = next(records)
    with (STATS / name).open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, tuple(first), lineterminator="\n")
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(records)


def relative(path):
    return path.relative_to(ROOT).as_posix()


def db_read(path):
    # Immutable opens prevent journal, lock and shared-memory writes.
    require(not path.with_name(path.name + "-wal").exists()
            or path.with_name(path.name + "-wal").stat().st_size == 0,
            f"Unread committed WAL for {path}")
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)


def scalar(row, field):
    return row[field].item()


def cohort():
    seed = read(DYNAMIC / "manifests/seed_manifest.json")["seed_blocks"]["evaluation"]["seeds"]
    matches = read(EXTERNAL / "manifests/matched_seed_manifest.json")["seeds"]
    require(seed == matches["Dynamic"] and len(set(seed)) == N, "Dynamic matching differs.")
    others = {q: matches[f"Stationary{q}"] for q in STATIONARY}
    require(all(len(set(x)) == N for x in others.values()) and
            not set(others[20]).intersection(others[60]) and
            not any(set(seed).intersection(x) for x in others.values()),
            "Stationary and Dynamic populations overlap or are incomplete.")
    return seed, others


def archive_meta(path):
    with ZipFile(path) as archive:
        return json.loads(archive.read("identity.json"))


def sign_conclusion(low, high):
    return "higher" if low > 0 else "lower" if high < 0 else "inconclusive"


def exact_ticks(reward, q):
    tick = round(float(reward) * q)
    require(abs(float(reward) * q - tick) < 1e-8, "Non-integral archived proceeds.")
    return tick


def describe(values):
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if not x.size:
        return dict(n=0, mean=UNAVAILABLE, sd=UNAVAILABLE, p05=UNAVAILABLE,
                    p25=UNAVAILABLE, median=UNAVAILABLE, p75=UNAVAILABLE, p95=UNAVAILABLE)
    p05, p25, median, p75, p95 = (float(i) for i in np.quantile(x,[.05,.25,.5,.75,.95]))
    return dict(n=len(x), mean=math.fsum(x) / len(x), sd=float(x.std(ddof=1)) if len(x)>1 else UNAVAILABLE,
                p05=p05, p25=p25, median=median, p75=p75, p95=p95)


def authenticate():
    manifests = {}
    checked = {}
    for owner in OWNERS:
        path = owner / "complete.json"
        receipt = read(path)
        require(receipt["status"] == "complete", f"Unsealed source {owner.name}.")
        entries = receipt.get("artifact_sha256", receipt.get("artifacts_sha256", {}))
        entries = {key: value for key, value in entries.items() if isinstance(value, str)}
        require(entries, f"No archived identities for {owner.name}.")
        # Match exact sealed identities for evidence used in this audit.
        prefixes = ("statistics/", "manifests/", "episodes/", "code/", "src/", "scripts/")
        targets = {key: value for key, value in entries.items() if key in
                   ("REPORT.md", "episodes.csv", "steps.csv", "config.json", "seed_manifest.json", "protocol.json")
                   or key.startswith(prefixes)
                   or (owner in (DYNAMIC, CONTROL) and key.startswith("decisions/"))
                   or (owner == CONTROL and key.startswith("diagnostics/market_only"))
                   or (owner.name in {"external_baseline_pov_v1","external_baseline_sl_twap_adapter_v1"}
                       and key.startswith(("diagnostics/", "frozen_config/", "calibration/")))}
        mine = {}
        for name, digest in sorted(targets.items()):
            p = (owner / name).resolve()
            require(p.is_relative_to(owner), f"Unsafe receipt link {p}.")
            actual = sha(p)
            require(actual == digest, f"Historical seal differs for {relative(p)}.")
            mine[name] = actual
        manifests[owner.name] = {
            "receipt": relative(path), "receipt_sha256": sha(path), "verified_entries": mine,
            "role": ("final archive" if owner in (DYNAMIC, EXTERNAL, *STATIONARY.values()) else
                     "Stationary identity source" if "10k" in owner.name else "diagnostic or validation only"),
        }
        checked.update({owner / key: val for key, val in mine.items()})

    prior = read(EXTERNAL / "manifests/source_identity.json")
    source_hashes = {}
    for name, digest in prior["original_native_files"].items():
        source_hashes[name] = sha(ROOT / name)
        require(source_hashes[name] == digest, f"Frozen native source changed: {name}")
    models = {}
    for k, ref in prior["protected_model_and_normalizer_files"].items():
        models[k] = ref
        for name in ref["paths"]:
            require(sha(ROOT.parent / name) == ref["sha256"], f"Frozen model changed: {name}")
    provenance = (
        "strategic20_FA300_from_G400_seed0/run_config.json", "strategic60_FA300_from_G400_seed0/run_config.json",
        "strategic20_FA300_from_G400_seed0/complete.json", "strategic60_FA300_from_G400_seed0/complete.json",
        "external_baseline_feasibility_audit_v1/REPORT.md",
    )
    extra = {relative(RUNS / p): sha(RUNS / p) for p in provenance}
    require(extra["regime_market_runs/external_baseline_feasibility_audit_v1/REPORT.md"]
            == prior["feasibility_report_sha256"], "Historical feasibility report identity changed.")
    for name, data in manifests.items():
        if name in prior["source_receipts"]:
            require(data["receipt_sha256"] == prior["source_receipts"][name]["receipt_sha256"],
                    f"Cross-receipt identity differs for {name}.")
    cfg = read(DYNAMIC / "manifests/configuration_manifest.json")
    ext = read(EXTERNAL / "manifests/configuration_manifest.json")
    for q,s in CELLS:
        clock = cfg["cells"][f"{q}/{s}"]
        require(clock["schedule"] == list(SCHEDULES[s]) and clock["horizon_s"] == HORIZON
                and clock["decision_interval_s"] == CLOCK and clock["warmup_s"] == 15,
                f"Final Dynamic configuration mismatch for {q}/{s}")
    require(cfg["side"] == "SELL" and cfg["strategic_cadence_s"] == 3
            and cfg["native_pressure"]["strategic_market_lots"] == 1
            and cfg["native_pressure"]["strategic_limit_lots"] == 2,
            "Original Dynamic market pressure changed.")
    require(ext["markets"] == {k: list(v) for k, v in SCHEDULES.items()}
            and ext["policy_side"] == cfg["side"] and ext["horizon_s"] == HORIZON
            and ext["execution_clock_s"] == CLOCK and ext["warmup_s"] == 15
            and ext["native_pressure"] == cfg["native_pressure"],
            "External and Dynamic market/timing configuration differ.")
    for q, owner in STATIONARY.items():
        market = read(owner / "config.json")["market"]
        require(market["execution_direction"] == "sell" and market["num_lots"] == q
                and market["terminal_time"] == HORIZON and market["time_delta"] == CLOCK
                and market["forced_direction"] is None, "Stationary sealed configuration changed.")
    dynamic, stationary = cohort()
    require(read(DYNAMIC / "complete.json")["main_episodes"] == 300000
            and read(EXTERNAL / "complete.json")["main_completed"] == 240000,
            "Source receipt population size differs.")
    seal(SOURCES, {
        "status": "PASS", "receipts": manifests, "verified_artifact_count": len(checked),
        "native_source_hashes": source_hashes, "frozen_model_and_normalizer_hashes": models,
        "extra_hashed_provenance": extra,
        "dynamic_seed_count": len(dynamic), "stationary_seed_counts": {str(q):len(s) for q,s in stationary.items()},
        "authoritative_stationary": [relative(p / "episodes.csv") for p in STATIONARY.values()],
        "stationary_double_counting": False, "diagnostic_seeds_pooled": False,
    })


def register():
    seal(REGISTRATION, {
        "primary": [{"inventory": q, "scenario": s, "contrast": "Oracle15 minus " + p}
                    for q, s in CELLS for p in HEUR],
        "primary_method": "centered maximum absolute standardized paired bootstrap statistic; higher .95 quantile",
        "bootstrap_replicates": RESAMPLES, "pcg64_seed": BOOT_SEED,
        "bootstrap_unit": "same sampled seed multiplicities in all 18 columns including across inventories",
        "secondary_intervals": "unadjusted exploratory 95% seed-bootstrap within each observed initial direction",
        "tie": "exact zero in signed integer proceeds before normalization",
        "bridge": "strongest observed external mean per cell; descriptive choice and identity, no selection-adjusted claim",
        "trajectory_rules": "for each inventory, use S1 seed closest to median Oracle-TWAP within strict negative, strict positive, BUY negative, SELL negative respectively; lower seed breaks ties",
        "terminal_patterns": {
            "twap_higher_reward_and_more_terminal": "TWAP-Oracle reward>0 and TWAP residual>Oracle residual",
            "oracle_higher_reward_and_earlier": "Oracle-TWAP reward>0 and Oracle completion earlier",
            "ordinary_passive_dominates": "TWAP wins and signed regular passive contribution difference is positive and exceeds half the total advantage, with the terminal contribution no larger",
            "late_price_dominates": "TWAP wins and the signed at/after-120s contribution difference is positive and exceeds half the total advantage, and each policy has late fills with TWAP higher mean priced offset",
            "post_first_reversal": "actual processed turn; baseline priority convention used for tie allocations",
        },
        "regime_tie": "regular aggressive fills at nominal turn time occur before the strategic event. External passive fills from the strategic agent at a tie are after; known other passive ties are before. Anonymous RL passive ties bound immediately-before inventory and are assigned to the later segment in central descriptive tables.",
        "state_comparison": "final native RL decisions and independent controlled E1 Stationary evaluation, same expert/regime and 45 second time bins; train-state range unavailable unless verified",
    })


if __name__ == "__main__":
    register()
    authenticate()
    print("[inputs] Authenticated source receipts, frozen identities and matched cohorts", flush=True)

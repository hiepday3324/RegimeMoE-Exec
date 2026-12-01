
"""Independently reconcile archives and publish the frozen baseline, report and receipt."""
from fractions import Fraction
import csv
import gzip
import hashlib
import json
import math
import sys

from pov_integrity import CAL, DIAG, FROZEN, MAN, OWNER, REPO, SEALED, now, read, require, seal, sha
from pov_calibration_math import analyze
from pov_inputs import RATES, SCORE, SCENARIOS, SL_TWAP_SHA, TIE

RECEIPT = OWNER/"complete.json"
REPORT = OWNER/"REPORT.md"


def records(path):
    with path.open(encoding="utf-8",newline="") as stream:
        return list(csv.DictReader(stream))


def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(",",":")).encode()


def key(row):
    return tuple(str(row[k]) for k in ("inventory","scenario","total_percent","seed"))


def recheck_calibration():
    result = read(CAL/"selection_receipt.json")
    dev = read(MAN/"development_seed_manifest.json")
    qualification = read(DIAG/"validation_receipt.json")
    require(result["status"]=="PASS" and result["started"]==result["completed"]==6144
            and result["unique_development_seeds"]==len(set(dev["seeds"]))==128 and result["conditions"]==48
            and result["selection"]==SCORE and result["tie_break"]==TIE and result["grid"]==list(RATES) and
            result["preregistered_jobs_sha256"]==sha(MAN/"calibration_jobs.json") and
            result["development_seed_manifest_sha256"]==sha(MAN/"development_seed_manifest.json") and
            result["validation_receipt_sha256"]==sha(DIAG/"validation_receipt.json"),
            "Candidate selection did not follow the validated development plan.")
    require(all(sha(CAL/p)==h for p,h in result["artifact_sha256"].items()),"Candidate archives changed.")
    rows = records(CAL/"candidate_episode_records.csv")
    scores_file = records(CAL/"selection_scores.csv")
    performance_file = records(CAL/"candidate_performance.csv")
    require(len(rows)==len({key(r) for r in rows})==6144,"Calibration episodes are missing or duplicated.")
    journals = sorted((CAL/"worker_journals").glob("worker_*.jsonl"))
    journal_keys, journal_rows = set(), {}
    for path in journals:
        worker_started = set()
        with path.open("rb") as stream:
            for line in stream:
                record = json.loads(line)
                require(record["status"] in ("start","complete"),"Unexpected journal failure.")
                if record["status"]=="start":
                    k = key(record["job"])
                    require(k not in journal_keys,"Duplicate worker start.")
                    journal_keys.add(k)
                    worker_started.add(k)
                else:
                    item = record["record"]
                    k = key(item)
                    require(k in worker_started and k not in journal_rows,"Missing start or repeated completion.")
                    journal_rows[k] = item
    require(len(journals)==result["workers"]==8 and journal_keys==set(journal_rows)=={key(r) for r in rows},
            "The saved development CSV and worker starts differ.")
    for row in rows:
        original = journal_rows[key(row)]
        require(row=={k:"" if v is None else str(v) for k,v in original.items()},
                f"Candidate outcome differs from the original native journal: {key(row)}")
        parent,regular,terminal = (int(row[k]) for k in ("inventory","realized_regular_lots","terminal_liquidation_lots"))
        rate = int(row["total_percent"])
        external,clock = int(row["external_lots_before_settlement"]),float(row["completion_time_s"])
        reward = (float(row["proceeds_ticks"])-parent*float(row["reference_bid"]))/parent
        expected_frac = str(regular/external) if external else ""
        expected_share = str(regular/(external+regular)) if external+regular else ""
        require(regular>=0 and terminal>=0 and external>=0 and regular+terminal==parent==int(row["parent_lots"])
                and regular*(100-rate)<=external*rate
                and row["regular_to_external"]==expected_frac and row["regular_share_total"]==expected_share
                and math.isclose(reward,float(row["reward"]),rel_tol=0,abs_tol=1e-12)
                and 0<clock<=150 and (clock==150)==(terminal>0)
                and row["natural_completion"]==str(clock<150), "Independent reward or participation reconciliation failed.")
    performance,scores,selected = analyze(rows,dev["seeds"])
    # With the equal cell sizes, the registered four-scenario mean has the
    # same exact value as the pooled 512-reward mean for each candidate.
    for inv in (20,60):
        pooled = {p:sum((Fraction(float(r["reward"])) for r in rows if
                        int(r["inventory"])==inv and int(r["total_percent"])==p),Fraction())/512 for p in RATES}
        published = {r["total_percent"]:Fraction(r["score_exact"]) for r in scores if r["inventory"]==inv}
        require(pooled==published and min(p for p in RATES if pooled[p]==max(pooled.values()))==
                selected[str(inv)]["total_percent"], "Independent equal-weight selection check failed.")
    for original,calc in ((performance_file,performance),(scores_file,scores)):
        require(original==[{k:"" if v is None else str(v) for k,v in r.items()} for r in calc],
                "Published group averages or scores do not reproduce from episode records.")
    require(selected==result["selected"] and all(sha(OWNER/k)==h for k,h in qualification["qualified_source_sha256"].items()),
            "The frozen selection or validated runtime source differs.")
    print("[readback] All 6,144 native development starts, priced rewards and candidate scores reproduced",flush=True)
    return result,performance,scores,selected


def verify_validation():
    gate = read(DIAG/"validation_receipt.json")
    admitted = read(MAN/"validation_jobs.json")
    seeds = read(MAN/"validation_seed_manifest.json")
    require(gate["status"]=="PASS" and gate["starts"]==gate["completed"]==320<=gate["cap"]==512
            and admitted["status"]=="LOCKED" and admitted["starts"]==len(seeds["seeds"])*40==320
            and gate["validation_seeds_sha256"]==sha(MAN/"validation_seed_manifest.json")
            and gate["registered_jobs_sha256"]==sha(MAN/"validation_jobs.json")
            and all(sha(DIAG/k)==h for k,h in gate["evidence_sha256"].items()),"Validation evidence mismatch.")

    def code(job):
        return "_".join(str(job[k]) for k in ("role","policy","lots","scenario","seed","rate"))

    allowed = {code(row):row for group in admitted["registered"].values() for row in group}
    archive = DIAG/"tapes"
    starts = DIAG/"episode_start_ledger"
    totals = records(DIAG/"validation_episode_summary.csv")
    require(len(totals)==len(allowed)==320 and set(code(row) for row in totals)==set(allowed)
            and set(p.stem for p in starts.glob("*.json"))==set(allowed) and not list(archive.glob("*.failed.json"))
            and {p.name.removesuffix(".json.gz") for p in archive.glob("*.json.gz")}==set(allowed),
            "Validation journal, episode summary and tape IDs do not match.")
    for row in totals:
        name = code(row)
        start = json.loads((starts/f"{name}.json").read_bytes())
        with gzip.open(archive/f"{name}.json.gz","rb") as stream:
            data = json.load(stream)
        tape = data["record"]["tape"]
        require(start["job"]==data["job"]==allowed[name] and start["pid"]==data["pid"]
                and hashlib.sha256(canonical(data["record"])).hexdigest()==data["digest"]==row["tape_sha256"],
                "Saved validation tape does not reproduce its digest and job identity.")
        fills = tape["priced_parent_fills"]
        parent = int(row["lots"])
        reward = math.fsum(f["lots"]*(f["price"]-f["reference_bid"]) for f in fills)/parent
        require(tape["done"] and len({tuple(f["key"]) for f in fills})==len(fills)
                and sum(f["lots"] for f in fills)==tape["filled_lots"]==parent
                and math.isclose(reward,tape["reward"],abs_tol=1e-12,rel_tol=0)
                and tape["reward"]==float(row["reward"]), "Validation priced fill readback failed.")
    print("[readback] All 320 validation tapes and their priced account summaries reconciled",flush=True)
    return gate


def audit_integrity():
    before,after = MAN/"scientific_before.json",MAN/"scientific_after.json"
    provenance_before,provenance_after = MAN/"git_provenance_start.json",MAN/"git_provenance_after.json"
    a,b,g0,g1 = (read(p) for p in (before,after,provenance_before,provenance_after))
    require(a["files"] and b["status"]==g0["status"]==g1["status"]=="PASS"
            and b["files"]==len(a["files"]) and b["baseline_sha256"]==sha(before)
            and not any(changes for group in b["changes"].values() for changes in group.values())
            and g1["baseline_sha256"]==sha(MAN/"git_before.json") and g0["state"]==g1["state"]
            and g1["strict_git_fsck"]=="PASS","Scientific or scoped Git integrity failed.")
    source = read(MAN/"source_identity.json")
    require(sha(SEALED/"complete.json")==SL_TWAP_SHA and
            all(sha(SEALED/name)==expected for name,expected in source["authenticated_adapter_artifacts"].items()),
            "The sealed SL/TWAP adapter changed.")
    model_inputs = source["reference"]["frozen_inputs"]
    for group in model_inputs.values():
        require(all(sha(REPO/p)==group["sha256"] for p in group["paths"]),"A frozen model or normalizer changed.")
    require(OWNER.name not in source["preexisting_run_owners"] and not any(p.is_symlink() for p in OWNER.rglob("*")),
            "The new result includes an unowned or linked path.")
    evidence = dict(status="PASS",unchanged_scientific_files=b["files"],modified_deleted_or_renamed=0,
           added_scientific_files_outside_owner=0,unchanged_frozen_identities=len(model_inputs),
           sealed_sl_twap_artifacts_unchanged=len(source["authenticated_adapter_artifacts"]),
           sealed_sl_twap_receipt_sha256=SL_TWAP_SHA,git_paths_compared=g1["files_compared"],
           scoped_git_refs_and_index="PASS",git_integrity=g1["strict_git_fsck"],git_state=g1["state"],
           verified_new_codex_snapshot_changes=len(g1["snapshot_ref_audit"]),
           preexisting_run_owners=len(source["preexisting_run_owners"]),
           preexisting_receipts=len(source["preexisting_complete_receipts"]),
           scientific_before_sha256=sha(before),scientific_after_sha256=sha(after),
           git_after_sha256=sha(provenance_after),checked_at=now())
    seal(DIAG/"integrity_report.json",evidence)
    return evidence


def freeze(selected,gate):
    config = read(MAN/"configuration_manifest.json")
    output = {}
    for key,info in selected.items():
        path = FROZEN/f"pov_strategic{key}.json"
        rate = info["total_percent"]
        seal(path,dict(status="FROZEN",schema="heuristic_pov_native_limit_book_v1",inventory=int(key),
            direction=config["direction"],total_volume_participation_percent=rate,
            total_volume_share=info["total_volume_share"],external_volume_coefficient=info["external_coefficient"],
            participation_relationship="p = rho / (1 + rho), rho = p / (1 - p)",
            score_native_reward=info["score"],score_exact=info["score_exact"],selected_at_grid_boundary=info["grid_boundary"],
            selection_rule=SCORE,tie_break=TIE,approved_total_volume_grid_percent=list(RATES),
            development_seed_manifest_sha256=sha(MAN/"development_seed_manifest.json"),
            development_selection_receipt_sha256=sha(CAL/"selection_receipt.json"),
            sealed_adapter_receipt_sha256=SL_TWAP_SHA,policy_sources_sha256=gate["qualified_source_sha256"],
            development_analysis_sha256=sha(OWNER/"scripts/pov_calibration_math.py"),
            configuration_manifest_sha256=sha(MAN/"configuration_manifest.json"),
            environment={k:config[k] for k in ("direction","scenarios","horizon_s","warmup_s","decision_grid_s",
                                                "observation_grid_s","native_pressure")},
            causal_ledger=config["ledger"],integer_rounding=config["rounding"],
            initialization=config["initialization"],child_order=config["child_order"],liquidation=config["liquidation"],
            rate_shared_over_all_frozen_market_scenarios=True,frozen_at=now()))
        output[path.relative_to(OWNER).as_posix()] = sha(path)
    return output


def report(validation,calibration,performance,scores,selected,frozen,integrity):
    led,pol,ca = [read(DIAG/f"{name}.json") for name in ("ledger_correctness","policy_correctness","causality_validation")]
    dev = read(MAN/"development_seed_manifest.json")
    table = []
    for row in scores:
        marker = " **selected**" if row["selected"] else ""
        market = " | ".join(f"{row[s]:+.6f}" for s in SCENARIOS)
        table.append(f"| {row['inventory']} | {row['total_percent']}%{marker} | {market} | {row['mean_native_reward']:+.6f} |")
    detail = []
    for row in performance:
        if row["total_percent"]!=selected[str(row["inventory"])]["total_percent"]:
            continue
        participation = row["mean_realized_regular_share_total"]
        part = f"{participation:.2%}" if participation is not None else "Undefined"
        detail.append(f"| {row['inventory']} | {row['scenario']} | {row['mean_native_reward']:+.5f} | "
                      f"{row['sample_reward_sd']:.5f} | {row['natural_completion_rate']:.2%} | "
                      f"{row['mean_regular_lots']:.2f} | {row['mean_terminal_liquidation_lots']:.2f} | "
                      f"{part} | {row['mean_completion_time_s']:.2f} | {row['reward_p05']:+.5f} | "
                      f"{row['worst_5pct_mean_reward']:+.5f} |")
    choices = " and ".join(
        f"**{item['total_percent']}% of total volume for Strategic{inv}** (external coefficient {item['external_coefficient']})"
        for inv,item in selected.items())
    boundary = [f"Strategic{inv} ({item['total_percent']}%)" for inv,item in selected.items() if item["grid_boundary"]]
    boundary_text = ("The highest score was at a tested grid boundary for " + " and ".join(boundary)
                     + ". The preferred rate beyond this fixed grid is unmeasured." if boundary else
                     "Both selected rates lie within the endpoints of the prespecified grid.")
    hashes = "\n".join(f"- [{p.split('/')[-1]}]({p}) has SHA-256 {h}." for p,h in frozen.items())
    fmt = f"""# Isolated Heuristic POV validation and development calibration

**READY FOR MATCHED-SEED EVALUATION.** The development selection froze {choices}. These inventory-specific rates apply to Stationary and Dynamic S1, S4 and S5. The original sealed controls can be reused.

## A. Implementation

The independent POV account uses native market orders and inherits RLTE inventory, reward and settlement handling. The environment reuses the sealed SL/TWAP compatibility adapter, including the native 15s observation markers and depth-log divisions. The factory substitutes the POV account before reset. The simulator retains its original event order, warmup, quotes, NoiseAgent RNG, StrategicAgent cadence and reversals. The deterministic policy receives its own realized fills and a cumulative external volume scalar. The scenario and regime are environment state and are saved only for validation or reporting. [Account](src/pov_agent.py) · [Environment](src/pov_environment.py) · [Qualified configuration](manifests/configuration_manifest.json) · [SL/TWAP report](../external_baseline_sl_twap_adapter_v1/REPORT.md)

The market uses SELL parent orders of 20 or 60 lots, 15s warmup, a 15s decision grid and a 150s horizon. Strategic orders remain 1 market lot and 2 limit lots every 3s. Initial strategic direction is native and seeded. Stationary has no reversal. S1 turns at 75s, S4 at 36s and 111s, and S5 at 36s, 75s and 114s, subject to early completion. [Verified control manifests and frozen identities](manifests/source_identity.json)

## B. Trade-volume ledger

The native loop processes an order batch with the full LOB, then passes its returned fill messages to the execution account before advancing to the next event. The ledger reads each MarketOrderFill and its PassiveFill entries without changing the order book or messages. It reconciles quantities and cash, recovers native price/FIFO ordering from match price and resting order ID, and records the actual aggressor timestamp. Each leg has a unique episode-local batch, message and leg key. The stable batch key makes exact redelivery idempotent. Conflicting reuse and repeated native market messages are rejected. [Market loop](../../simulation/market_gym.py#L236) · [Native match and price/time rules](../../limit_order_book/limit_order_book.py#L389) · [Native fill message fields](../../limit_order_book/limit_order_book.py#L96) · [Ledger source](src/pov_ledger.py)

A matched lot accrues external volume only if neither counterparty is the execution account. Market orders that sweep multiple levels and partially fill a resting order contribute their realized leg quantities. Placements, unfilled quantity and cancellation messages contribute zero. Warmup matches remain available in diagnostic tapes and accrue zero eligible volume. The cutoff is the queue sequence before the current execution event. Native priorities are initial liquidity −2, observation −1, execution 0, NoiseAgent 1 and StrategicAgent 2. A StrategicAgent event tied with execution follows the pre-action observation and POV decision. [Independent leg reconciliation](diagnostics/ledger_correctness.json) · [Causal event evidence](diagnostics/causality_validation.json)

## C. Execution rule

At each 15s decision before settlement, the agent computes the cumulative target T = min(Q, floor(rho × V_ext)). It requests one native SELL market order for min(Q − X, max(0, T − X)) lots when that number is positive. V_ext is the eligible external volume already processed and X is realized parent execution. Applying an exact rational coefficient to cumulative integer lots carries fractional entitlement across decisions and leaves a short-fill deficit outstanding. The initial action records the warmed reference bid and requests zero lots. At 150s the native routine liquidates any residual. Regular fills and terminal liquidation are counted separately. [Policy source](src/pov_agent.py) · [Policy cases and live decisions](diagnostics/policy_correctness.json)

The target uses the external-volume coefficient rho. The corresponding total-volume share p is rho / (1 + rho), and rho = p / (1 − p). For example, a total-volume target of 20% uses rho = 1/4. The policy is a deterministic heuristic. The ICAIF reference evaluates a separately learned POV policy. [Feasibility report](../external_baseline_feasibility_audit_v1/REPORT.md)

## D. Validation

| Gate | Status | Evidence |
|---|---|---|
| Ledger correctness | PASS | Six unit fixtures and {led['native_trade_legs_reconciled']:,} exactly reconstructed native trade legs in 128 primary episodes |
| Policy correctness | PASS | Four unit fixtures, 128 opening no-ops and {pol['causal_decisions']:,} actual decisions checked against their native event prefixes |
| Causality | PASS | {ca['future_schedule_prefix_pairs']} same-seed stationary/dynamic prefix pairs and {ca['reversal_execution_ties']} observed reversal ties. {ca['warmup_legs_excluded']:,} warmup trade legs excluded from primary target accounting |
| Market transitions | PASS | 32 same-order native reference pairs with exact initial state, observations, RNG draws, event order, fills and reward |
| Inventory conservation | PASS | All 320 validation episodes settled the parent without negative inventory or overselling |
| Reward accounting | PASS | All 320 validation episodes independently reproduced reward from unique priced legs within 10⁻¹² |
| Regression isolation | PASS | 16 live SL/TWAP regression pairs across both inventories and all four markets, with interleaved construction |
| Parallel determinism | PASS | 128 exact one-worker versus eight-worker pairs for the ledger, decisions, fills, reward and settlement |

Validation used **{validation['starts']} simulator starts**, all completed, against the 512-start cap. The starts comprise 128 primary POV episodes, 128 serial POV replays, 32 native reference episodes with the same orders and 32 SL/TWAP regression episodes. The 10 unit tests are counted separately. Primary validation saw {pol['natural_completions']} natural completions and {pol['native_terminal_liquidations']} residual liquidations. [Validation receipt](diagnostics/validation_receipt.json) · [Episode summary](diagnostics/validation_episode_summary.csv) · [Transition evidence](diagnostics/market_transition_parity.json) · [Replay evidence](diagnostics/deterministic_replay.json)

## E. Development calibration

Exactly **{calibration['completed']:,} development episodes** ran after qualification. The 128 seeds were matched across all six rates, both inventories and all four scenarios. Validation used a separate set of eight seeds. The local audit found zero known overlaps and checked {dev['nested_historical_manifests']} historical seed manifests. It lists {dev['coverage_gaps']} coverage gaps. Global seed history remains unverified. The highest equally weighted mean native reward across the four scenarios selects one candidate per inventory. Exact ties select the lower rate.

| Inventory | Total-volume p | Stationary | S1 | S4 | S5 | Selection score |
|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(table)}

{boundary_text} Absolute reward values use native price ticks per initial parent lot. Development scores are calibration outcomes. Matched benchmark performance remains unmeasured.

### Execution statistics at the frozen rates

| Inventory | Scenario | Mean reward | Sample SD | Natural completion | Mean regular lots | Mean terminal lots | Mean realized regular share of total | Mean completion seconds | Reward P05 | Mean worst 5% |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(detail)}

Every scenario and candidate has 128 episodes. The realized share is the mean of defined episode ratios X_regular / (V_ext + X_regular). The external-ratio column in the full table uses X_regular / V_ext. Each denominator excludes the terminal execution volume and zero-denominator cases are excluded from that ratio mean. External volume stops when active execution settles. The fifth percentile uses linear interpolation, and the worst-5% mean averages the seven lowest rewards in each 128-seed cohort. [All 48 candidate conditions](calibration/candidate_performance.csv) · [Exact scores](calibration/selection_scores.csv) · [Individual native episodes](calibration/candidate_episode_records.csv) · [Selection receipt](calibration/selection_receipt.json) · [Development seed manifest](manifests/development_seed_manifest.json) · [Validation seed manifest](manifests/validation_seed_manifest.json)

## F. Frozen configurations

{hashes}

The factory loads the sealed rate and authenticates its source identities before building the chosen inventory and market. The same rate applies to all scenarios for an inventory. [Frozen factory](src/pov_frozen.py)

## G. Integrity

**PASS.** All {integrity['unchanged_scientific_files']:,} protected SHA-256 file hashes matched. The {integrity['sealed_sl_twap_artifacts_unchanged']} sealed adapter artifacts and {integrity['unchanged_frozen_identities']} frozen checkpoint and normalizer identities matched. The scoped Git check verified {integrity['git_paths_compared']:,} paths, with unchanged branch, HEAD, index and protected worktree status. All new scientific artifacts are inside this owner. [Integrity summary](diagnostics/integrity_report.json) · [Scoped Git provenance](manifests/git_provenance_after.json)

## H. Final readiness

**READY FOR MATCHED-SEED EVALUATION.** The sealed Stationary Strategic20/60 and Dynamic Strategic20/60 S1/S4/S5 controls can be reused for a later matched comparison. The native held-order checks establish identical transition mechanics for identical actions. POV and the other strategies can generate different trajectories through their execution decisions.
"""
    with REPORT.open("x",encoding="utf-8",newline="\n") as stream:
        stream.write(fmt)


def publish():
    require(not RECEIPT.exists() and not REPORT.exists() and not any(FROZEN.iterdir()),"Keep the existing publication.")
    gate = verify_validation()
    cal,performance,scores,selected = recheck_calibration()
    integrity = audit_integrity()
    frozen = freeze(selected,gate)
    report(gate,cal,performance,scores,selected,frozen,integrity)
    files = {path.relative_to(OWNER).as_posix():sha(path) for path in sorted(OWNER.rglob("*"))
             if path.is_file() and "runtime" not in path.relative_to(OWNER).parts}
    seal(RECEIPT,dict(status="complete",readiness="READY FOR MATCHED-SEED EVALUATION",
         sealed_stationary_dynamic_controls_reusable=True,validation_starts=gate["starts"],validation_cap=gate["cap"],
         development_started=cal["started"],development_completed=cal["completed"],completed_final_evaluation_episodes=0,
         selected=selected,frozen_config_sha256=frozen,protected_scientific_files=integrity["unchanged_scientific_files"],
         integrity="PASS",independent_readback="PASS",artifact_sha256=files,published_at=now()))
    print(f"[publication] Frozen both inventory rates; {len(files)} files sealed",flush=True)


def verify():
    result = read(RECEIPT)
    require(result["status"]=="complete" and result["integrity"]==result["independent_readback"]=="PASS",
            "The completion receipt is incomplete.")
    for path,digest in result["artifact_sha256"].items():
        source = (OWNER/path).resolve()
        require(source.is_relative_to(OWNER) and sha(source)==digest,f"Published artifact changed: {path}")
    for path,digest in result["frozen_config_sha256"].items():
        require(result["artifact_sha256"][path]==digest and read(OWNER/path)["status"]=="FROZEN",
                "A frozen configuration is missing or changed.")
    print(f"[verified] Completion receipt and all {len(result['artifact_sha256'])} sealed file identities verified",flush=True)


if __name__=="__main__":
    require(sys.dont_write_bytecode and len(sys.argv)==2,"Use Python -B and one publication stage.")
    {"publish":publish,"verify":verify}[sys.argv[1]]()

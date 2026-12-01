
"""Validate saved evidence before publishing the isolated readiness report."""
from collections import Counter
from pathlib import Path
import csv
import gzip
import hashlib
import json
import math
import sys

from preservation import DIAG, MAN, OWNER, REPO, now, read, require, seal, sha

RECEIPT = OWNER / "complete.json"
REPORT = OWNER / "REPORT.md"


def triplets(job):
    return job["policy"], job["lots"], job["scenario"], job["seed"]


def key(job):
    return "_".join(str(job[k]) for k in ("role","policy","lots","scenario","seed"))


def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(",",":")).encode("utf-8")


def reload_archives():
    plan = read(MAN/"admitted_jobs.json")
    status = read(DIAG/"validation_run.json")
    seeds = read(MAN/"validation_seed_manifest.json")["seeds"]
    all_jobs = [j for group in plan["grouped_jobs"].values() for j in group]
    roster = {key(job): job for job in all_jobs}
    require(len(roster)==len(all_jobs)==plan["starts"]==status["starts"]==328 and
            plan["cap"]==status["cap"]==512 and status["completed"]==320, "Invalid diagnostic episode count.")
    require(len({triplets(j) for j in plan["grouped_jobs"]["primary"]})==128 and
            Counter((j["policy"],j["lots"],j["scenario"]) for j in plan["grouped_jobs"]["primary"]) ==
            {(p,l,s):8 for p in ("SL","TWAP") for l in (20,60) for s in ("Stationary","S1","S4","S5")},
            "There are missing or duplicate primary cell assignments.")
    require(set(j["seed"] for j in all_jobs)==set(seeds) and len(seeds)==8 and
            plan["known_cohort_sha256"]==sha(MAN/"validation_seed_manifest.json"), "Seed roster is inconsistent.")
    queue = DIAG/"episode_start_ledger"
    tapes = DIAG/"tapes"
    require(set(p.stem for p in queue.glob("*.json"))==set(roster) and
            set(p.name.removesuffix(".json.gz") for p in tapes.glob("*.json.gz"))==set(roster) and
            not list(tapes.glob("*.failed.json")), "Saved startup ledger and tape IDs do not match.")
    with (DIAG/"validation_episode_summary.csv").open(encoding="utf-8",newline="") as stream:
        summary = list(csv.DictReader(stream))
    indexed = {key(row):row for row in summary}
    require(set(indexed)==set(roster) and len(indexed)==len(summary),"Summary keys omit or repeat episodes.")
    for name,job in roster.items():
        start = json.loads((queue/f"{name}.json").read_bytes())
        with gzip.open(tapes/f"{name}.json.gz","rb") as stream:
            row = json.load(stream)
        tape = row["tape"]
        saved = indexed[name]
        require(start["job"]==row["job"]==job and start["pid"]==row["pid"] and
                hashlib.sha256(canonical(tape)).hexdigest()==row["tape_sha256"]==saved["tape_sha256"],
                f"Invalid startup or tape identity: {name}")
        require((not tape["done"])==(job["role"]=="negative") and
                (saved["completed"]=="True")==tape["done"] and float(saved["settled_t"])==tape["settled_t"] and
                float(saved["reward"])==tape["reward"], f"Saved endpoint mismatch: {name}")
        fills = tape["priced_parent_fills"]
        lots = sum(f["lots"] for f in fills)
        terminals = sum(f["lots"] for f in fills if f["terminal"])
        reward = math.fsum(f["lots"]*(f["price"]-f["reference_bid"]) for f in fills)/job["lots"]
        require(lots==int(float(saved["native_parent_lots_filled"]))==tape["filled_lots"] and
                len(fills)==int(saved["realized_parent_fill_legs"]) and
                terminals==int(float(saved["terminal_market_lots"]))==tape["terminal_lots"] and
                len(fills)==len({tuple(f["key"]) for f in fills}) and
                math.isclose(reward,tape["reward"],rel_tol=0,abs_tol=1e-12), f"Independent fill reconciliation failed: {name}")
        require(0<=tape["settled_t"]<=150 and
                ((tape["done"] and lots==job["lots"]) or (not tape["done"] and lots==0 and tape["settled_t"]==0)),
                f"Invalid execution endpoint: {name}")
    print(f"[readback] all {len(roster)} saved episode starts and their compressed tapes reconciled",flush=True)
    return status


def integrity():
    initial, final = MAN/"scientific_before.json", MAN/"scientific_after.json"
    git_start, git_end = MAN/"git_provenance_start.json", MAN/"git_provenance_after.json"
    a,b,c,d = (read(path) for path in (initial,final,git_start,git_end))
    require(b["status"]==c["status"]==d["status"]=="PASS" and d["strict_git_fsck"]=="PASS" and
            sha(initial)==b["baseline_sha256"] and sha(MAN/"git_before.json")==d["baseline_sha256"] and
            len(a["files"])==b["files"] and not any(rows for group in b["changes"].values() for rows in group.values()) and
            c["state"]==d["state"], "Protected scientific or scoped Git identity failed.")
    sources = read(MAN/"source_identity.json")
    for group in sources["frozen_inputs"].values():
        require(all(sha(REPO/relative)==group["sha256"] for relative in group["paths"]),"Protected model identity changed.")
    owners = sources["preexisting_run_owners"]
    require(OWNER.name not in owners,"The output path already existed in the protected baseline.")
    require(not any(p.is_symlink() for p in OWNER.rglob("*")),"The new owner contains a linked output path.")
    summary = dict(status="PASS", unchanged_scientific_files=b["files"], modified_files=0, deleted_files=0,
                   renamed_files=0, added_scientific_files_outside_owner=0, preexisting_run_owners=len(owners),
                   recorded_preexisting_run_receipts=len(sources["preexisting_receipts"]), changed_frozen_artifacts=0,
                   frozen_identities=len(sources["frozen_inputs"]), git_paths_compared=d["files_compared"],
                   verified_codex_snapshot_changes=len(d["snapshot_ref_audit"]), strict_git_fsck=d["strict_git_fsck"],
                   git_state=d["state"], scientific_before_sha256=sha(initial), scientific_after_sha256=sha(final),
                   git_provenance_after_sha256=sha(git_end), checked_at=now())
    seal(DIAG/"integrity_report.json",summary)
    return summary


def make_report(status, guard):
    gates = {name:read(DIAG/f"{name}.json") for name in (
        "native_strategy_equivalence","live_configuration","reset_parity","observation_parity",
        "market_transition_parity","existing_control_regression","dynamic_reversal_parity","execution_accounting",
        "cross_episode_isolation","deterministic_replay","frozen_runtime_identity")}
    require(all(record["status"]=="PASS" for record in gates.values()),"A required readiness gate failed.")
    require(gates["deterministic_replay"]["detached_probes_exact"] and
            gates["market_transition_parity"]["matched_full_trajectories"]==32 and
            gates["existing_control_regression"]["matched_live_G15_pairs"]==16 and
            gates["deterministic_replay"]["pairs"]==128, "A required parity comparison is missing.")
    seed = read(MAN/"validation_seed_manifest.json")
    obs = gates["observation_parity"]
    ex = gates["execution_accounting"]
    rv = gates["dynamic_reversal_parity"]["primary_cells"]
    covered = {k:sum(cell[k] for cell in rv.values()) for k in
               ("scheduled","executed","censored","tied_execution_observations","remaining_orders_on_reversal")}
    fmt = f"""# Isolated SL and native limit-order TWAP validation

**SL and native limit-order TWAP are READY FOR MATCHED-SEED EVALUATION.** Both can be compared with the sealed Stationary and Dynamic controls using the adapter in this owner. On held-order tapes, the adapter reproduced the reference market’s observation effects, event ordering, NoiseAgent draws, fills and reward. The live G15 regression also reproduced the original reference exactly.

## A. Implementation

- [compatibility_adapter.py](src/compatibility_adapter.py) uses the native SL and TWAP classes and the native Market reset, queue, step, matching and accounting logic. Its factory accepts either strategy, 20 or 60 parent lots, and Stationary, S1, S4 or S5. Its native constructor runs with private copies of the imported configuration dictionaries and their mutable contents.
- Stationary uses the original StrategicAgent. Dynamic uses the existing DynamicStrategicAgent and the sealed S1 [75s], S4 [36s, 111s] and S5 [36s, 75s, 114s] plans. Direction and schedule stay in the market layer. The heuristic receives the same native book argument and event time as its original method.
- [sl_twap_trace.py](src/sl_twap_trace.py) records market events, native order requests, priced fills, observation writes and account state using validation-only instance taps. [validation_checks.py](src/validation_checks.py) defines exact trajectory comparisons. [run_validation.py](scripts/run_validation.py) controls the 512-start cap. [publish.py](scripts/publish.py) independently rereads the trace files and reconciles the saved episode summaries.
- The fixed configuration is SELL, parent 20 or 60 lots, 15s warmup, a 15s native observation grid and a 150s horizon. StrategicAgent submits 1 market lot plus 2 limit lots every 3s, with the unforced seeded initial direction and the original background market. [Configuration manifest](manifests/configuration_manifest.json) · [Live configuration](diagnostics/live_configuration.json) · [Pinned source and archived-control identities](manifests/source_identity.json)

The local strategy classes match the Python AST of RLTE release [1d0f5d3a096ca4616d6114c5855156a862a51fbf](https://github.com/moritzweiss/rlte/tree/1d0f5d3a096ca4616d6114c5855156a862a51fbf). [Feasibility audit](../external_baseline_feasibility_audit_v1/REPORT.md) · [Strategy source](../../simulation/agents.py#L765) · [TWAP source](../../simulation/agents.py#L803) · [Native Dynamic implementation](../../regimemoe/environments/dynamic/dynamic_strategic.py#L139)

## B. Native strategy equivalence

| Test | SL | Native limit-order TWAP | Evidence |
|---|---|---|---|
| Order placement | Full parent order at the best ask at t=0 | First slice at the best ask, later slices at best bid + 1 tick | Initial spread fixture and saved execution-call tapes |
| Quantity | 20 or 60 lots in the initial order | Ten scheduled 2- or 6-lot slices | Native orders and event clocks checked in all primary and held-order episodes |
| Resting orders | Initial order rests until filled or terminal cancellation | Existing slices remain active when another slice is placed | Exact outstanding order IDs and native cancellation messages |
| Passive partial fills | {ex['primary_partial_fill_legs']['SL']} partial resting-order fill legs | {ex['primary_partial_fill_legs']['TWAP']} partial resting-order fill legs | Priced match messages and native account reconciliation |
| Terminal liquidation | {ex['primary_terminal_liquidations']['SL']} of 64 primary episodes liquidated residual lots | {ex['primary_terminal_liquidations']['TWAP']} of 64 primary episodes liquidated residual lots | All native outstanding orders cancelled before the residual market sell |
| Natural completion before 150s | {ex['primary_early_completion_episodes']['SL']} of 64 | {ex['primary_early_completion_episodes']['TWAP']} of 64 | Terminal callback after the last fill and no later processing |

The synthetic empty-ask fixture reproduces SL’s native LOB rejection when the bid side is populated. TWAP retains the native best-bid-plus-one fallback in that fixture. A separate low-liquidity fixture reproduces a partially filled residual with remaining inventory for both strategies. All live validation episodes retained valid observation quotes and settled the full parent. The adapter preserves the native RL callback’s finite-quote requirement. [Native edge and equivalence fixtures](diagnostics/native_strategy_equivalence.json) · [Priced fill and reward accounting](diagnostics/execution_accounting.json)

## C. Market compatibility

The native heuristic path lacks the ObservationAgent that pauses the sealed RL market. At an observation, the native RL callback divides views of the first five levels of each current logged depth row in place. Those rows are inputs to the NoiseAgent’s cancellation intensities, imbalance calculation and next waiting-time draw. The physical order maps are unchanged by the callback. [Native queue](../../simulation/market_gym.py#L195) · [Depth views and divisions](../../simulation/agents.py#L1076) · [NoiseAgent depth access](../../simulation/agents.py#L145)

The adapter attaches the native observation marker at 0, 15, …, 135s, priority −1, and applies the original division after each native transition. The final callback follows either natural completion or terminal liquidation, even if completion occurs off-grid. No extra market events or execution actions are scheduled by this callback. The native heuristic still initializes its reference bid in its first order call using the verified warmed best bid. Market priorities are initial liquidity −2, observation −1, execution 0, NoiseAgent 1 and StrategicAgent 2. Accordingly, on a shared timestamp the observation and any due execution occur before the reversal.

The {gates['market_transition_parity']['matched_full_trajectories']} held-order comparisons used every policy, inventory and scenario with two matched seeds per cell. The reference used an original native RL market with its real observation callback and sole execution account. The reference account replayed exactly the submitted native order batches at their original timestamps. Comparing tapes canonicalized only the execution-account identifier and excluded the RL-only returned feature vector. The background inputs, queue, RNG states, order and fill tape, execution accounting and rewards matched.

In eight held-state negative prefixes, one shared seed covered both inventories and all four markets. Omitting the reset division kept the original stored depth. Identical detached NoiseAgent RNG states and sampling times then produced {obs['negative_changed_wait']} different waits and {obs['negative_changed_order']} different order draws. This isolates the callback’s possible influence before intervening order events overwrite the observed depth. The measured changes apply to the detached draw. Policies with different orders can generate different realized trajectories under the verified common mechanics. [Observation parity and omitted-effect evidence](diagnostics/observation_parity.json) · [Original-transition held-order evidence](diagnostics/market_transition_parity.json)

## D. Bounded validation

| Category | Status | Tests or episodes | Evidence |
|---|---|---|---|
| Native strategy equivalence | PASS | {status['units']} simulator-free unit tests | [Fixture transcript](diagnostics/native_strategy_equivalence.json) |
| Reset and warmup parity | PASS | 128 primary episodes across eight seeds. Same initialized state across inventories, schedules and strategies | [Warmup digests and reference bids](diagnostics/reset_parity.json) |
| Observation parity | PASS | {obs['primary_callbacks']:,} primary callbacks including {obs['primary_terminal_callbacks']} terminal callbacks. {obs['held_order_callback_pairs']:,} held-order callback pairs and eight omitted-effect prefixes | [Observation evidence](diagnostics/observation_parity.json) |
| Market-transition parity | PASS | 32 exact live held-order reference pairs | [Transition tape checksums](diagnostics/market_transition_parity.json) |
| Existing G15 regression | PASS | 16 live matched pairs, 32 complete G15 diagnostic episodes | [G15 fingerprints](diagnostics/existing_control_regression.json) |
| Dynamic reversals | PASS | {covered['executed']} of {covered['scheduled']} scheduled primary reversals executed. {covered['censored']} were censored. {covered['tied_execution_observations']} executed at an observation tie, and {covered['remaining_orders_on_reversal']} executed while the parent still had resting orders | [Actual reversal inventory and timing](diagnostics/dynamic_reversal_parity.json) |
| Inventory and reward | PASS | All {status['completed']} completed validation episodes. {ex['primary_parent_fill_legs']:,} uniquely identified primary fill legs | [Accounting evidence](diagnostics/execution_accounting.json) |
| Cross-episode isolation | PASS | Interleaved constructors and reverse-order serial replays checked against eight-worker trials | [Configuration identity and replay design](diagnostics/cross_episode_isolation.json) |
| Parallel determinism | PASS | 128 exact one-worker versus eight-worker replay pairs | [Replay checksums and worker identities](diagnostics/deterministic_replay.json) |

There were **{status['starts']} simulator starts**, consisting of {status['completed']} completed episodes and eight reset-only prefixes, within the 512-start cap. The complete episodes included 128 primary, 128 replay, 32 held-order reference and 32 G15 regression episodes. The seven unit tests started no simulator episodes. The eight diagnostic seeds range from {seed['seeds'][0]} to {seed['seeds'][-1]}. The local audit found zero overlaps after inventorying {seed['scanned_files']:,} files and inspecting {seed['nested_manifests']} historical seed manifests. It records {seed['local_coverage_gaps']} parser or file-type gaps and global history remains unverified. [Seed mandate and evidence](manifests/validation_seed_manifest.json) · [Registered starts](manifests/admitted_jobs.json) · [Episode summary](diagnostics/validation_episode_summary.csv)

The live G15 reference used the original Market code, sealed market and model configuration, native 15s observations and the frozen deterministic CUDA actor. Fresh validation seeds make these paired live regressions. The archived controls were authenticated by configuration, seed manifest, archive schema and receipt. A row-for-row historical G15 trace replay was outside the fresh-seed design. [Archived identities](manifests/source_identity.json) · [Frozen runtime check](diagnostics/frozen_runtime_identity.json)

An import-name collision paused the G15 loader before its first start. The validation module was renamed inside this owner, and recovery authenticated the 296 prior start records and tapes before proceeding with the 32 G15 controls. [Interruption and recovery record](diagnostics/validation_interruption.md)

## E. Integrity

**PASS.** All {guard['unchanged_scientific_files']:,} protected pre-existing scientific files retained their SHA-256 hashes. There were zero modifications, deletions, renames or added scientific files outside this owner. The {guard['frozen_identities']} separately pinned model and normalizer identities matched. The runtime frozen model check passed before and after inference. The scoped Git check compared {guard['git_paths_compared']:,} paths with unchanged HEAD, branch, index, non-Codex refs and protected worktree status. Any permitted scope exceptions are recorded in the provenance evidence. All source, tests, seed evidence, compressed diagnostic tapes and report files are inside this owner. [Integrity summary](diagnostics/integrity_report.json) · [Entry scientific SHA-256 inventory](manifests/scientific_before.json) · [Exit comparison](manifests/scientific_after.json) · [Scoped Git provenance](manifests/git_provenance_after.json)

## F. Readiness

| Baseline | Decision | Sealed Stationary and Dynamic controls reusable? |
|---|---|---|
| Submit and Leave | **READY FOR MATCHED-SEED EVALUATION** | Yes, for the tested inventory, clock and scenario definitions |
| Native limit-order TWAP | **READY FOR MATCHED-SEED EVALUATION** | Yes, for the tested inventory, clock and scenario definitions |

Future evaluation can import `make_market(policy, lots, scenario, seed)` from [compatibility_adapter.py](src/compatibility_adapter.py), call the native `reset()`, then `step()` without an action until the native terminal flag. Match Stationary by inventory and seed, and Dynamic by inventory, scenario and seed. Validation assesses implementation compatibility. Benchmark-sized reward effects remain unmeasured here.
"""
    with REPORT.open("x",newline="\n",encoding="utf-8") as stream:
        stream.write(fmt)


def publish():
    require(not RECEIPT.exists() and not REPORT.exists(),"An existing result is already published.")
    counts = reload_archives()
    verified = integrity()
    make_report(counts,verified)
    artifacts = {file.relative_to(OWNER).as_posix():sha(file) for file in sorted(OWNER.rglob("*"))
                 if file.is_file() and "runtime" not in file.relative_to(OWNER).parts}
    ready = "READY FOR MATCHED-SEED EVALUATION"
    seal(RECEIPT,dict(status="complete",schema="native_sl_twap_market_compatibility_validation_v1",
         readiness={"SL":ready,"TWAP":ready}, sealed_stationary_dynamic_controls_reusable=True,
         simulator_episode_starts=counts["starts"],completed_validation_episodes=counts["completed"],
         reset_prefixes=counts["reset_only_prefixes"],validation_cap=counts["cap"],unit_tests=counts["units"],
         count_by_role=counts["count_by_role"],full_benchmark_episodes=0,
         protected_scientific_files=verified["unchanged_scientific_files"],integrity="PASS",independent_readback="PASS",
         artifacts_sha256=artifacts,completed_at=now()))
    print(f"[publish] readiness report and receipt sealed with {len(artifacts)} file identities",flush=True)


def verify():
    receipt = read(RECEIPT)
    require(receipt["status"]=="complete" and receipt["integrity"]=="PASS" and receipt["independent_readback"]=="PASS",
            "The readiness receipt is incomplete.")
    for file,digest in receipt["artifacts_sha256"].items():
        target = OWNER/file
        require(target.resolve().is_relative_to(OWNER) and sha(target)==digest,f"Published SHA-256 changed: {file}")
    print(f"[verified] complete.json and all {len(receipt['artifacts_sha256'])} sealed file hashes match",flush=True)


if __name__=="__main__":
    require(sys.dont_write_bytecode and len(sys.argv)==2,"Use Python -B and select publish or verify.")
    {"publish":publish,"verify":verify}[sys.argv[1]]()

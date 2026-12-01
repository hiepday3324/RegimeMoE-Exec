
"""Reproduce final estimates from the archives and seal the manuscript experiment."""
from collections import Counter
from fractions import Fraction
import math
import sys
import xml.etree.ElementTree as ET

import numpy as np

from benchmark_integrity import DIAG, EP, FIG, MAN, OWNER, REPO, RUNS, STATS, now, read, require, seal, sha
from benchmark_inputs import guard_runtime, rows
from benchmark_protocol import CELLS, EXTERNAL, FROZEN, MATCHED, N_MAIN, RESAMPLES, family, primary
from benchmark_results import policies, prepare

REPORT = OWNER/"REPORT.md"
RECEIPT = OWNER/"complete.json"
AUDIT = MAN/"integrity_audit.json"


def checked_tables():
    science = read(MAN/"analysis_complete.json")
    figures = read(MAN/"figures_manifest.json")
    require(science["status"]==figures["status"]=="PASS" and science["main_episode_rows"]==N_MAIN
            and science["archived_controls"]==400000 and science["bootstrap_resamples_per_family"]==20000
            and science["primary_contrasts"]==24 and figures["analytical_tables_sha256"]==sha(MAN/"analysis_complete.json")
            and science["accounting_readback_sha256"]==sha(DIAG/"native_accounting_readback.json")
            and all(sha(OWNER/"scripts"/p)==h for p,h in science["calculation_sources_sha256"].items()),
            "Analytical or figure milestone identities differ.")
    for directory,items in ((STATS,science["table_files_sha256"]),(FIG,figures["artifact_sha256"])):
        require(all(sha(directory/f)==digest for f,digest in items.items()),"A sealed table or figure changed.")
    require(figures["svg_figures"]==figures["png_figures"]==4 and figures["raster_dpi"]==300,
            "The complete publication figure set is missing.")
    for name in figures["artifact_sha256"]:
        path = FIG/name
        if name.endswith(".svg"):
            require(ET.parse(path).getroot().tag=="{http://www.w3.org/2000/svg}svg","Invalid vector figure.")
        if name.endswith(".png"):
            data = path.read_bytes()
            require(data[:8]==b"\x89PNG\r\n\x1a\n" and
                    int.from_bytes(data[16:20],"big")>=2000 and int.from_bytes(data[20:24],"big")>=850,
                    "A publication PNG has an invalid signature or pixel dimensions.")
    return science,figures


def numeric_close(a,b):
    return math.isclose(float(a),float(b),rel_tol=1e-12,abs_tol=1e-12)


def readback():
    checked_tables()
    bank = prepare(write=False)
    data = read(STATS/"bootstrap_intervals.json")["families"]
    verified = Counter()
    for group,registered in primary().items():
        sheet = list(rows(STATS/f"{group.lower()}_primary_paired_comparisons.csv"))
        require(len(sheet)==len(registered),"Missing or unused registered contrast.")
        critical = data[group]["critical_value"]
        for saved,r in zip(sheet,registered,strict=True):
            q,s,a,b = (r[k] for k in ("inventory","scenario","candidate","comparator"))
            require(all(saved[k]==str(v) for k,v in r.items()) and int(saved["matched_n"])==MATCHED
                    and int(saved["bootstrap_resamples"])==RESAMPLES,"Primary contrast roster changed.")
            observed = np.rint(bank[q,s,a]["reward_ticks"]-bank[q,s,b]["reward_ticks"]).astype(np.int64)
            tick_sum = int(observed.sum())
            tick_square_sum = int(np.dot(observed,observed))
            n = len(observed)
            paired_mean = float(Fraction(tick_sum,q*n))
            sd = math.sqrt(float(Fraction(tick_square_sum*n-tick_sum*tick_sum,n*(n-1)*q*q)))
            low = paired_mean-critical*sd/math.sqrt(n)
            high = paired_mean+critical*sd/math.sqrt(n)
            counts = tuple(int((observed==0).sum()) if sign==0 else int((sign*observed>0).sum()) for sign in (1,0,-1))
            verdict = "supported superiority" if low>0 else "supported lower reward" if high<0 else "inconclusive"
            require(all(numeric_close(saved[key],value) for key,value in
                        (("mean_paired_gap",paired_mean),("sample_sd_paired",sd),("simultaneous_ci95_low",low),
                         ("simultaneous_ci95_high",high)))
                    and tuple(int(saved[k]) for k in ("wins","ties","losses"))==counts
                    and all(numeric_close(saved[f"{n}_rate"],c/len(observed)) for n,c in zip(("win","tie","loss"),counts))
                    and saved["adjusted_conclusion"]==verdict
                    and numeric_close(float(saved["mean_candidate"])-float(saved["mean_comparator"]),paired_mean),
                    "Paired arithmetic, simultaneous interval, sign or exact tie count changed.")
            verified["paired_contrasts"]+=1
        for row in rows(STATS/f"{group.lower()}_paper_results_table.csv"):
            q,s,p = int(row["inventory"]),row["scenario"],row["policy"]
            y = bank[q,s,p]["reward"]
            avg = math.fsum(y)/len(y)
            sd = math.sqrt(math.fsum((float(v)-avg)**2 for v in y)/(len(y)-1))
            require(numeric_close(avg,row["mean_reward"]) and numeric_close(sd,row["sample_sd"]) and len(y)==int(row["n"])==MATCHED,
                    "An absolute result differs from the exact-cohort archived outcomes.")
            verified["absolute_cells"]+=1
        for row in rows(STATS/f"{group.lower()}_direction_analysis.csv"):
            q,s,p = int(row["inventory"]),row["scenario"],row["policy"]
            d = bank[q,s,p]
            selected = d["reward"][d["initial_buy"]==(row["initial_regime"]=="BUY")]
            require(row["initial_regime"] in ("BUY","SELL") and len(selected)==int(row["n"])
                    and numeric_close(math.fsum(selected)/len(selected),row["mean_reward"]),
                    "A matched directional sample size or mean differs.")
            verified["direction_cells"]+=1
    require(verified=={"paired_contrasts":24,"absolute_cells":64,"direction_cells":128},
            "Independent publication readback lacks exact analytical coverage.")
    seal(DIAG/"independent_readback.json",dict(status="PASS",all_unique_main_outcomes=N_MAIN,
        preserved_archival_controls=400000,all_price_and_inventory_traces_reconciled=True,**verified,checked_at=now()))
    print("[publication] Independent reward, paired interval and subgroup arithmetic reproduced",flush=True)


def preservation():
    before,after = MAN/"scientific_before.json", MAN/"scientific_after.json"
    start,ending = MAN/"git_provenance_start.json",MAN/"git_provenance_after.json"
    b,a,g0,g1 = (read(p) for p in (before,after,start,ending))
    require(a["status"]==g0["status"]==g1["status"]=="PASS" and len(b["files"])==a["files"] and
            a["baseline_sha256"]==sha(before) and not any(v for group in a["changes"].values() for v in group.values())
            and g1["state"]==g0["state"] and g1["strict_git_fsck"]=="PASS" and
            g1["baseline_sha256"]==sha(MAN/"git_before.json") and a["files"]>0,"Scientific or scoped Git integrity failed.")
    guard_runtime()
    old = read(MAN/"source_identity.json")
    for item in old["protected_model_and_normalizer_files"].values():
        require(all(sha(REPO/file)==item["sha256"] for file in item["paths"]),"A protected model or normalizer changed.")
    require(not any(path.is_symlink() for path in OWNER.rglob("*")),"An experimental file links outside the owner.")
    evidence = dict(status="PASS",protected_files_verified=a["files"],protected_file_changes=0,
         added_files_outside_owner=0,scoped_git_paths_verified=g1["files_compared"],
         strict_git_fsck=g1["strict_git_fsck"],git_state=g1["state"],scoped_codex_changes=len(g1["snapshot_ref_audit"]),
         frozen_policy_identity_sha256=sha(MAN/"frozen_policy_identity.json"),
         scientifically_protected_before_sha256=sha(before),scientifically_protected_after_sha256=sha(after),
         git_after_sha256=sha(ending),checked_at=now())
    seal(AUDIT,evidence)
    return evidence


def md(headers,body):
    return "\n".join(("| "+" | ".join(headers)+" |","|"+"---|"*len(headers),
                         *("| "+" | ".join(str(x) for x in row)+" |" for row in body)))


def as_pct(value):
    return str(value) if value=="NOT AVAILABLE" else f"{float(value):.1%}"


def amount(value):
    return str(value) if value=="NOT AVAILABLE" else f"{float(value):.2f}"


def location(q,s):
    return f"Strategic{q}" + ("" if s=="Stationary" else f" {s}")


def paired_md(items):
    return md(("Condition","External method","Mean gap","Paired SD","Simultaneous 95% CI","Win / tie / loss","Conclusion"),
            ((location(r["inventory"],r["scenario"]),r["comparator"],f"{float(r['mean_paired_gap']):+.4f}",
              f"{float(r['sample_sd_paired']):.4f}",
              f"[{float(r['simultaneous_ci95_low']):+.4f}, {float(r['simultaneous_ci95_high']):+.4f}]",
              " / ".join(as_pct(r[k]) for k in ("win_rate","tie_rate","loss_rate")),r["adjusted_conclusion"]) for r in items))


def summary_text(group,paired):
    wins = sum(r["adjusted_conclusion"]=="supported superiority" for r in paired)
    lowers = [r for r in paired if r["adjusted_conclusion"]=="supported lower reward"]
    unresolved = len(paired)-wins-len(lowers)
    out = (f"The proposed {group} method had supported higher reward in **{wins} of {len(paired)}** primary comparisons. "
           f"{len(lowers)} showed supported lower reward and {unresolved} were inconclusive.")
    if lowers:
        out += " External baselines with supported higher reward were " + ", ".join(
            f"{r['comparator']} in {location(r['inventory'],r['scenario'])}" for r in lowers) + "."
    return out


def report(integrity):
    absolute = {}
    directions = {}
    groups = {}
    contrasts = {}
    for name in ("Stationary","Dynamic"):
        prefix = name.lower()
        absolute[name] = {(int(r["inventory"]),r["scenario"],r["policy"]):r for r in
                          rows(STATS/f"{prefix}_paper_results_table.csv")}
        groups[name] = list(rows(STATS/f"{prefix}_primary_paired_comparisons.csv"))
        directions[name] = list(rows(STATS/f"{prefix}_direction_paired.csv"))
        contrasts.update({(int(r["inventory"]),r["scenario"],r["comparator"]):r for r in groups[name]})
    execution = {(int(r["inventory"]),r["scenario"],r["policy"]):r for r in rows(STATS/"execution_metrics.csv")}
    tail = {(int(r["inventory"]),r["scenario"],r["policy"]):r for r in rows(STATS/"lower_tail_metrics.csv")}

    def native_table(name):
        cases = [(q,s) for q,s in CELLS if family(s)==name]
        def fmt(r):
            return f"{float(r['mean_reward']):+.4f} ± {float(r['sample_sd']):.4f}"
        return md(("Policy","Source",*(location(q,s) for q,s in cases)),
                  ((p,"New" if p in EXTERNAL else "Archived",*(fmt(absolute[name][q,s,p]) for q,s in cases))
                   for p in policies(cases[0][1])))

    def conditional_table(name):
        pairs = {}
        for row in directions[name]:
            key = (int(row["inventory"]),row["scenario"],row["comparator"])
            pairs.setdefault(key,{})[row["initial_regime"]] = row
        same = sum(float(d["BUY"]["mean_paired_gap"])*float(d["SELL"]["mean_paired_gap"])>0 for d in pairs.values())
        table = md(("Condition","External method","BUY-start mean gap (n)","SELL-start mean gap (n)"),
                 ((location(q,s),p,*(
                     f"{float(d[side]['mean_paired_gap']):+.4f} ({int(d[side]['matched_n']):,})"
                     for side in ("BUY","SELL"))) for (q,s,p),d in pairs.items()))
        return f"{same} of {len(pairs)} paired comparisons had the same directional sign in both starting-regime groups.\n\n"+table

    # Select the strongest external baseline descriptively by matched mean within each cell.
    strongest = {}
    rank = []
    eff = []
    downside = []
    for q,s in CELLS:
        group = family(s)
        candidate = "Hybrid-Temporal" if group=="Stationary" else "DualClock MoE"
        best = max(EXTERNAL,key=lambda p:float(absolute[group][q,s,p]["mean_reward"]))
        strongest[q,s] = best
        pm,em = absolute[group][q,s,candidate],absolute[group][q,s,best]
        c = contrasts[q,s,best]
        rank.append((location(q,s),best,f"{float(em['mean_reward']):+.4f}",f"{float(pm['mean_reward']):+.4f}",
                     f"{float(c['mean_paired_gap']):+.4f}",c["adjusted_conclusion"]))
        pt,et = tail[q,s,candidate],tail[q,s,best]
        downside.append((location(q,s),best,f"{float(pt['p05_reward']):+.4f}",f"{float(et['p05_reward']):+.4f}",
                         f"{float(pt['worst_5pct_mean_reward']):+.4f}",f"{float(et['worst_5pct_mean_reward']):+.4f}"))
        for p in (*EXTERNAL,candidate):
            r = execution[q,s,p]
            eff.append((location(q,s),p,as_pct(r["natural_completion_rate"]),
                        amount(r["mean_completion_time_s"]),amount(r["median_completion_time_s"]),
                        as_pct(r["terminal_liquidation_rate"]),amount(r["mean_terminal_liquidation_lots"]),
                        as_pct(r["passive_fill_share"])))
    supported = [r for r in groups["Dynamic"] if r["adjusted_conclusion"]=="supported superiority"]
    weak_terminal = sum(all(float(execution[int(r["inventory"]),r["scenario"],r["candidate"]][k]) <=
                            float(execution[int(r["inventory"]),r["scenario"],r["comparator"]][k])+1e-12
                            for k in ("terminal_liquidation_rate","mean_terminal_liquidation_lots")) for r in supported)
    has_lower_tail = sum(float(tail[q,s,"Hybrid-Temporal" if s=="Stationary" else "DualClock MoE"]["worst_5pct_mean_reward"])>
                         float(tail[q,s,p]["worst_5pct_mean_reward"]) for (q,s),p in strongest.items())
    best_gaps = {name:[float(contrasts[q,s,p]["mean_paired_gap"]) for (q,s),p in strongest.items() if family(s)==name]
                 for name in ("Stationary","Dynamic")}
    best_simple = []
    for q,s in CELLS:
        name = family(s)
        method = "Hybrid-Temporal" if name=="Stationary" else "DualClock MoE"
        choices = ("G","F","A","Static-Old") if name=="Stationary" else ("G15","F15","A15")
        best = max(choices,key=lambda p:float(absolute[name][q,s,p]["mean_reward"]))
        if float(absolute[name][q,s,best]["mean_reward"])>float(absolute[name][q,s,method]["mean_reward"]):
            best_simple.append(f"{best} in {location(q,s)}")
    simple = ("The strongest simpler archived control had a higher mean than the proposed method for "
              + ", ".join(best_simple) + ". These comparisons describe the observed means."
              if best_simple else "The proposed method had the highest mean among the archived non-Oracle controls in all eight cells.")
    participation = list(rows(STATS/"pov_participation_metrics.csv"))
    parts = md(("Condition","Frozen total share","External coefficient","Observed total share","External-volume ratio",
                "Mean external lots","Mean regular fill","Mean terminal lots"),
         ((location(r["inventory"],r["scenario"]),as_pct(r["frozen_total_share"]),r["frozen_external_coefficient"],
           as_pct(r["mean_realized_total_share"]),as_pct(r["mean_realized_external_ratio"]),amount(r["mean_external_lots"]),
           amount(r["mean_regular_filled_lots"]),amount(r["mean_terminal_liquidation_lots"])) for r in participation))
    extrema = md(("Condition","Strongest external","External mean","RegimeMoE mean","Paired gap","Adjusted conclusion"),rank)
    prov = read(MAN/"matched_seed_manifest.json")
    boot = read(STATS/"bootstrap_intervals.json")["families"]
    station_seeds = prov["seeds"]["Stationary20"],prov["seeds"]["Stationary60"]
    dyn = prov["seeds"]["Dynamic"]
    account = read(DIAG/"native_accounting_readback.json")

    text = f"""# Final external execution baseline benchmark

## A. Benchmark provenance

The benchmark ran **240,000 new main episodes**, with 10,000 in each of the 24 policy-by-condition cells. Stationary contributes 60,000 new episodes and Dynamic contributes 180,000. SL, native limit-order TWAP and frozen Heuristic POV contribute 80,000 each. A separate commissioning smoke check used 24 starts across all 24 cells. It reused one established diagnostic seed outside the final cohorts and the POV development cohort.

Each episode uses a native 20- or 60-lot SELL parent, a 150-second horizon, a 15-second warmup, 15-second execution and observation intervals, the unforced initial direction, and the original StrategicAgent cadence and order sizes of 3 seconds and 1 market lot plus 2 limit lots. Stationary keeps its initial regime. Dynamic S1 turns at 75 seconds, S4 at 36 and 111 seconds, and S5 at 36, 75 and 114 seconds if the episode remains active. Tied StrategicAgent events follow observation and execution. Original terminal liquidation and natural completion remain in effect. [Exact configuration](manifests/configuration_manifest.json) · [Frozen baseline identities](manifests/frozen_policy_identity.json)

The authoritative Stationary cohorts are {station_seeds[0][0]} through {station_seeds[0][-1]} for Strategic20 and {station_seeds[1][0]} through {station_seeds[1][-1]} for Strategic60. The 10,000 archived Dynamic identities, {dyn[0]} through {dyn[-1]}, are shared across both inventories, all three scenarios and every policy. We reused 100,000 authoritative Stationary controls from their exact reproductions and 300,000 sealed Dynamic controls. Original Stationary records were used to authenticate the reproductions and counted once. The primary Stationary method is Hybrid-Temporal and the primary Dynamic method is DualClock MoE. [Seed manifest and source hashes](manifests/matched_seed_manifest.json) · [Archived control lineage](manifests/source_identity.json)

Rewards are native price ticks per initial parent-order lot. Every primary comparison uses 10,000 matched seeds. The two-sided centered maximum absolute standardized bootstrap with 20,000 whole-seed resamples uses separate 95% simultaneous coverage within the six Stationary contrasts and within the eighteen Dynamic contrasts. The Stationary inventories use independent seed draws. Dynamic shares the same seed multiplicities across both inventories and all scenarios. The critical values were {boot['Stationary']['critical_value']:.5f} and {boot['Dynamic']['critical_value']:.5f}, respectively. Exact zero differences in native priced reward ticks define ties. Intervals containing zero are inconclusive. Initial-direction comparisons are descriptive. [Prespecified families](manifests/statistical_registration.json) · [Bootstrap evidence](statistics/bootstrap_intervals.json)

## B. Stationary performance

{summary_text("Stationary",groups["Stationary"])}

{native_table("Stationary")}

### Hybrid-Temporal minus each external baseline

{paired_md(groups["Stationary"])}

### Starting-direction results

{conditional_table("Stationary")}

All policy-specific reward means, sample SDs and lower tails for the two initial directions are available with their exact counts. [Stationary subgroup results](statistics/stationary_direction_analysis.csv)

## C. Dynamic performance

{summary_text("Dynamic",groups["Dynamic"])}

{native_table("Dynamic")}

### DualClock MoE minus each external baseline

{paired_md(groups["Dynamic"])}

### Starting-direction results

{conditional_table("Dynamic")}

All policy-specific reward means, sample SDs and lower tails for the two initial directions are available with their exact counts. [Dynamic subgroup results](statistics/dynamic_direction_analysis.csv)

### Strongest external baseline in each matched cell

{extrema}

The strongest external baseline is selected here for description by its observed mean. Its paired inference still uses the original family adjustment.

## D. Execution efficiency

Of {len(supported)} supported Dynamic reward advantages, **{weak_terminal}** also had both a lower or equal terminal-liquidation rate and lower or equal mean liquidation quantity than the external comparator. These are descriptive execution outcomes. For the Stationary controls, archived natural completion and completion times support timing comparisons. Exact terminal quantities and flags are unavailable in those tapes.

{md(("Condition","Policy","Natural","Mean seconds","Median seconds","Liquidation rate","Mean terminal lots","Passive share"),eff)}

Passive share divides regular passive lots by all executed lots, including native terminal fills. The complete execution table separates ordinary passive and aggressive volume, total aggressive volume, and requested versus realized quantities where available. [Execution metrics for all methods](statistics/execution_metrics.csv) · [Natural completion figure](figures/natural_completion_comparison.svg)

## E. Robustness

The proposed method had a higher empirical worst-5% mean reward than the strongest external baseline in **{has_lower_tail} of eight** cells. The fifth percentile uses linear interpolation and the lower-tail mean averages the 500 smallest rewards in the full cell. Paired win, tie and loss rates appear in both primary comparison tables.

{md(("Condition","Strongest external by mean","RegimeMoE P05","External P05","RegimeMoE worst 5%","External worst 5%"),downside)}

[All policy medians, fifth percentiles and empirical lower-tail means](statistics/lower_tail_metrics.csv)

## F. Frozen POV participation

The frozen target shares are 10% for Strategic20 and 30% for Strategic60. Ordinary execution uses cumulative realized external volume with neither leg belonging to the execution agent, beginning at the initial execution boundary. The observed total-volume share averages defined episode ratios using ordinary executed lots over external plus ordinary executed lots. The external-volume ratio averages defined episode ratios using ordinary executed lots over external lots. Terminal liquidation contributes to native reward and has its own volume column.

{parts}

[Defined denominators, order requests and terminal liquidation statistics](statistics/pov_participation_metrics.csv)

## G. Manuscript-ready findings

**Section 5.1.** The observed Hybrid-Temporal gaps against the leading external method by mean were {best_gaps['Stationary'][0]:+.4f} for Strategic20 and {best_gaps['Stationary'][1]:+.4f} for Strategic60. The Stationary table supplies each contrast’s simultaneous interval and the distribution of seed-level wins and losses.

**Section 5.2.** DualClock MoE’s mean gaps against the highest-mean external baselines ranged from {min(best_gaps['Dynamic']):+.4f} to {max(best_gaps['Dynamic']):+.4f}. The six individual Dynamic conditions retain the paired seed structure across inventories and reversal schedules.

The strongest-external table identifies where a simple order schedule is competitive with adaptive routing. {simple} The existing internal comparisons remain in their original archives. [Stationary Strategic20 internal results](../strategic20_five_policy_10k_v1/REPORT.md) · [Stationary Strategic60 Hybrid results](../strategic60_hybrid_vs_static_10k_v1/REPORT.md) · [Dynamic internal comparisons](../dynamic_dual_clock_final_10k_v1/statistics/primary_paired_comparisons.csv)

## H. Limitations

Simultaneous coverage applies separately to the Stationary and Dynamic families. An inconclusive interval leaves the direction of the paired reward difference unresolved. BUY-start and SELL-start breakdowns are descriptive and share the same historical initialization calls within a condition. Differences in actions also change the subsequent market trajectory, which limits causal interpretation of differences in timing, liquidity and reward.

Legacy Stationary control tapes omit exact terminal liquidation quantities, so their terminal quantities and liquidation rates are marked NOT AVAILABLE. Horizon completion remains documented separately. The POV policy here is the validated deterministic volume heuristic. The reference ICAIF strategy is learned under a separate procedure. This evaluation uses archived final seeds that are disjoint from known POV development seeds. Global historical seed coverage remains unverified. [Matched cohort checks](manifests/matched_seed_manifest.json) · [Feasibility report](../external_baseline_feasibility_audit_v1/REPORT.md)

## I. Integrity and reproducibility

All 240,000 completed main episodes have unique durable start records and cover the exact 24 matched cells. The archive readback reconciled **{account['priced_parent_fills']:,}** priced fill legs to the native reward and parent inventory. SQLite worker archives retain the order calls, fills, remaining-inventory boundaries, actual reversals and causal POV decisions. The Stationary and Dynamic episode CSVs link each result to its archive row. A graceful pause drains active workers, and an unresolved start after an abrupt stop requires review. The bootstrap registration, plotting data and statistical code are included.

All **{integrity['protected_files_verified']:,}** pre-existing scientific file hashes matched. The frozen policy files and previously sealed model and normalizer identities matched. The scoped Git check verified {integrity['scoped_git_paths_verified']:,} paths and unchanged protected refs, index and worktree state. [Native receipt](manifests/native_complete.json) · [Trace schema](manifests/archive_schema.json) · [Independent readback](diagnostics/independent_readback.json) · [Scientific integrity](manifests/integrity_audit.json)

[Stationary reward figure](figures/stationary_reward_comparison.svg) · [Dynamic reward figure](figures/dynamic_reward_comparison.svg) · [Paired forest plot](figures/primary_paired_forest.svg) · [Publication figure hashes](manifests/figures_manifest.json)
"""
    with REPORT.open("x",encoding="utf-8",newline="\n") as f:
        f.write(text)


def publish():
    require(not RECEIPT.exists() and not REPORT.exists(),"Keep the existing final publication.")
    native = read(MAN/"native_complete.json")
    account = read(DIAG/"native_accounting_readback.json")
    pre = read(MAN/"preflight_results.json")
    require(native["status"]==account["status"]==pre["status"]=="PASS" and
            native["main_completed"]==native["main_started"]==account["new_completed"]==N_MAIN and
            native["validation_smoke_starts"]==pre["native_smoke_starts"]==24 and
            account["stationary"]==60000 and account["dynamic"]==180000 and
            len(account["cell_counts"])==24 and all(n==10000 for n in account["cell_counts"].values()),
            "Main, smoke and exact cell budgets differ.")
    readback()
    integrity = preservation()
    report(integrity)
    artifact = {p.relative_to(OWNER).as_posix():sha(p) for p in sorted(OWNER.rglob("*")) if p.is_file()
                and "runtime" not in p.relative_to(OWNER).parts and not p.name.endswith(("-wal","-shm"))}
    source = read(MAN/"source_identity.json")
    seal(RECEIPT,dict(status="complete",main_starts=N_MAIN,main_completed=N_MAIN,stationary_main=60000,dynamic_main=180000,
         native_smoke_starts=24,main_policies=list(EXTERNAL),main_per_policy={p:80000 for p in EXTERNAL},
         validation_failed=0,main_failed=0,duplicates=0,cell_counts=account["cell_counts"],archived_controls=400000,
         archived_control_sources=dict(stationary=source["authoritative_stationary"],dynamic=source["authoritative_dynamic"]),
         matched_seed_manifest_sha256=sha(MAN/"matched_seed_manifest.json"),source_identity_sha256=sha(MAN/"source_identity.json"),
         frozen_pov_sha256={str(q):d for q,d in FROZEN.items()},frozen_policy_identity_sha256=sha(MAN/"frozen_policy_identity.json"),
         primary_families={"Stationary":6,"Dynamic":18},whole_seed_bootstrap_resamples=RESAMPLES,
         statistical_registration_sha256=sha(MAN/"statistical_registration.json"),scientific_and_git_integrity="PASS",
         preexisting_scientific_files_unchanged=integrity["protected_files_verified"],independent_readback="PASS",
         limitations=["Stationary archival terminal quantities and exact liquidation flags unavailable",
                      "Global historical seed coverage unverified", "Simultaneous coverage is separate within each comparison family"],
         artifact_sha256=artifact,completed_at=now()))
    print(f"[publication] Final report, frozen identities and {len(artifact)} file hashes sealed",flush=True)


def verify():
    final = read(RECEIPT)
    require(final["status"]=="complete" and final["main_completed"]==N_MAIN,"Final seal is incomplete.")
    for path,digest in final["artifact_sha256"].items():
        p = (OWNER/path).resolve()
        require(p.is_relative_to(OWNER) and sha(p)==digest,f"Published artifact SHA-256 differs: {path}")
    print(f"[verified] Completion receipt and {len(final['artifact_sha256'])} result/artifact identities reproduced",flush=True)


if __name__=="__main__":
    require(sys.dont_write_bytecode and len(sys.argv)==2 and sys.argv[1] in ("publish","verify"),"Use Python -B and one publication stage.")
    {"publish":publish,"verify":verify}[sys.argv[1]]()

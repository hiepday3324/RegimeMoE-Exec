"""Render the numerical audit followed by reviewed conclusions and limitations."""
import sys

from analyze_dual_clock import EQUIV,csv_rows
from dc_io import (ANALYSIS, BOOTSTRAPS, B15, B5, CONFIG, DUAL, G15, G5, LOTS, MODELS, O15, O5,
                   OWNER, PARITY, POLICIES, PREFLIGHT, SCENARIOS, SEEDS, SOURCE, STATS, TOTAL, read, require)
from dc_store import atomic
from plot_dual_clock import FIG_RECEIPT

INTEGRITY=OWNER/"diagnostics/integrity_audit.json"


def md(head,rows):
    def line(xs):
        return "| "+" | ".join(str(x).replace("|","\\|").replace("\n","<br>") for x in xs)+" |"
    return "\n".join((line(head),line(["---"]*len(head)),*(line(x) for x in rows)))


def f(v,d=4,sign=False):
    return "—" if v is None or v=="" else format(float(v),f"{'+' if sign else ''}.{d}f").replace("-","−")


def perc(v):
    return "—" if v is None or v=="" else f"{100*float(v):.1f}%"


def c(row,k="simultaneous_ci95"):
    bounds=[float(row[k+suffix]) for suffix in ("_low","_high")]
    lo,hi=(f(x,7 if 0<abs(x)<.0001 else 4,True) for x in bounds)
    return f"{f(row['mean'],sign=True)} [{lo}, {hi}]"


def pp(row):
    keys=("accuracy_difference","difference_ci95_low","difference_ci95_high")
    x=[f(float(row[k])*100,2,True) if row[k]!="" else "—" for k in keys]
    return f"{x[0]} [{x[1]}, {x[2]}] pp"


def keyed(rows,*k):
    return {tuple(x[y] for y in k):x for x in rows}


def main():
    science,figures,evidence=(read(p) for p in (INTEGRITY,FIG_RECEIPT,ANALYSIS))
    require(science["status"]==figures["status"]==evidence["status"]=="PASS","Read-back gates have not passed.")
    pre,par,seed,model,eq=(read(p) for p in (PREFLIGHT,PARITY,SEEDS,MODELS,EQUIV))
    absolute=keyed(csv_rows(STATS/"absolute_rewards.csv"),"inventory","scenario","policy")
    raw=csv_rows(STATS/"paired_comparisons.csv")
    paired=keyed(raw,"inventory","scenario","candidate","comparator")
    recognized=keyed(csv_rows(STATS/"temporal_recognition.csv"),"inventory","scenario","architecture","scope","period")
    active=keyed(csv_rows(STATS/"execution_boundary_accuracy.csv"),"inventory","scenario","policy","period")
    matched=keyed(csv_rows(STATS/"matched_boundary_recognition_comparison.csv"),"inventory","scenario","period")
    delays=keyed(csv_rows(STATS/"adaptation_timing.csv"),"inventory","scenario","policy","direction")
    gap=keyed(csv_rows(STATS/"exploratory_cross_clock_bridges.csv"),"inventory","scenario","contrast")
    config=read(CONFIG)["market"]
    lots=tuple(map(str,LOTS))
    earlier_attempts=[]
    for path in sorted((OWNER/"attempts").glob("preflight_*.json")):
        a=read(path)
        completed=sum(a[k] for k in ("one_worker_completed","eight_worker_completed","probed_control_completed"))
        detail=a["error"].strip().splitlines()[-1]
        earlier_attempts.append((path.name,a["status"],completed,detail))
    result=[
        "# Dual-Clock RegimeMoE pilot",
        "## Absolute native reward",
        f"All {TOTAL:,} native evaluation episodes finished. Every row uses the same 256 matched initialization seeds per condition. "
        f"Results are in native price ticks per initial parent-order lot. Completion is elapsed native seconds. "
        f"Filled quantity includes native terminal liquidation when applicable.",
        md(("Inventory","Scenario","Policy","Mean reward","Sample SD","Median reward","Mean completion (s)","Mean executed lots"),[
            (l,s,p,f(a["mean"]),f(a["sample_sd"]),f(a["median"]),f(a["mean_completion_time_s"],2),a["mean_executed_lots"])
            for l in lots for s in SCENARIOS for p in POLICIES for a in (absolute[l,s,p],)]),
        (OWNER/"diagnostics/findings.md").read_text(encoding="utf-8").strip(),
        "## Matched reward comparisons",
        "DualClock is execution-matched to G15, Oracle15 and Binary15. Comparison with Binary5-FixedReset captures a change in the complete native execution clock. "
        "Each seed retains its full native outcome, including episodes completed before a scheduled reversal.",
        md(("Inventory","Scenario","DualClock − G15","DualClock − Binary15","DualClock − Binary5","Oracle15 − G15","Oracle5 − G5"),[
            (l,s,*(c(paired[l,s,a,b]) for a,b in ((DUAL,G15),(DUAL,B15),(DUAL,B5),(O15,G15),(O5,G5))))
            for l in lots for s in SCENARIOS]),
        f"All 54 primary intervals are simultaneous 95% intervals. The prespecified procedure used {BOOTSTRAPS:,} shared whole-seed draws "
        f"and the maximum absolute centered standardized statistic across the full family. W/L/T count the exact paired tick signs.",
        md(("Inventory","Scenario","Candidate − comparator","Estimate [simultaneous 95% CI]","W / L / T"),[
           (x["inventory"],x["scenario"],x["contrast"],c(x),f"{x['wins']} / {x['losses']} / {x['ties']}") for x in raw]),
        md(("Inventory","Scenario","G15 − G5, marginal CI","Oracle15 − Oracle5, marginal CI",
            "Difference in Oracle advantages, marginal CI"),[
          (l,s,*(c(gap[l,s,label],"ci95") for label in ("G15 − G5","Oracle15 − Oracle5","(Oracle15 − G15) − (Oracle5 − G5)")))
          for l in lots for s in SCENARIOS]),
        "## Temporal recognition and actual activation",
        "The reset decision uses Static-Old in all three practical architectures and is excluded from Temporal metrics. "
        "Accuracy and AUC describe the pooled valid decision rows. Accuracy intervals resample whole initialization seeds. "
        "The two single-clock routers nominate only at native execution boundaries. An intermediate DualClock nomination leaves the currently working orders in place.",
        md(("Inventory","Scenario","Architecture","All Temporal ticks / accuracy","Temporal AUC","BUY / SELL recall",
            "Post-turn accuracy","Execution boundary accuracy","Wrong active specialist / mean inventory"),[
            (l,s,p,f"{a['ticks']} / {perc(a['accuracy'])}",f(a["auc"]),
             f"{perc(a['BUY_recall'])} / {perc(a['SELL_recall'])}",perc(k["accuracy"]),perc(b["accuracy"]),
             f"{perc(v['wrong_specialist_rate'])} / {f(v['wrong_specialist_mean_remaining_lots'],2)} lots")
            for l in lots for s in SCENARIOS for p in (B15,B5,DUAL)
            for a in (recognized[l,s,p,"all_nomination_ticks","all_temporal"],)
            for k in (recognized[l,s,p,"all_nomination_ticks","post_any_executed_turn"],)
            for b in (recognized[l,s,p,"execution_boundaries","all_temporal"],)
            for v in (active[l,s,p,"later_excludes_static"],)]),
        "The next comparison holds observed market and account states fixed on actual DualClock trajectories. "
        "It evaluates Temporal-15s with the original saved 15s native observations and Temporal-5s with the separate six-field causal 5s tape. "
        "Each model uses its frozen scaler and its own original three-observation history. The history spans 30s for Temporal-15s and 10s for Temporal-5s. "
        "The results compare model plus representation. They do not isolate the contribution of observation history alone.",
        md(("Inventory","Scenario","Matched later boundaries","Temporal-15s","Temporal-5s","5s minus 15s [marginal CI]",
            "First 15s after turn, accuracy change","Only 5s / only 15s right","Earlier correct nomination overwritten"),[
            (l,s,x["matched_boundary_ticks"],perc(x["temporal15_accuracy"]),perc(x["temporal5_accuracy"]),pp(x),
             pp(y),f"{x['only_temporal5_correct']} / {x['only_temporal15_correct']}",x["earlier_correct_nomination_overwritten"])
             for l in lots for s in SCENARIOS for x in (matched[l,s,"all_temporal"],)
             for y in (matched[l,s,"first_15s_after_turn"],)]),
        f"The exact inference-cadence check replayed {eq['boundary_only_temporal_scores']:,} later DualClock boundaries. "
        f"With identical causal 5s histories, skipping {eq['saved_intermediate_inference_calls']:,} intermediate score calls preserved "
        f"every boundary probability, nomination and deterministic expert action bit for bit. The observation history is the only carried state. "
        f"Additional score calls leave execution unchanged.",
        "## Nomination lead and execution timing",
        "A post-turn opportunity is a valid observation after the actual Strategic event and through the next true regime change. "
        "Nomination and execution delays use distinct observed grids. The medians below condition on a correct outcome; completion or another reversal can censor an opportunity.",
        md(("Inventory","Scenario","Architecture","Executed reversals","Router / execution opportunities","Correct nomination / activation counts",
            "Median nomination / activation delay","Earlier correct nomination when correct execution also observed"),[
            (l,s,p,x["executed_reversal_events"],f"{x['events_with_router_opportunity']} / {x['events_with_execution_opportunity']}",
             f"{x['correct_nominations']} / {x['correct_executions']}",
             f"{f(x['conditional_median_nomination_delay_s'],1)}s / {f(x['conditional_median_execution_delay_s'],1)}s",
             f"{x['earlier_correct_nomination_before_correct_execution']} / {x['both_observed_delay_pairs']}")
             for l in lots for s in SCENARIOS for p in (B15,B5,DUAL) for x in (delays[l,s,p,"ALL"],)]),
        "## Experimental implementation and integrity",
        f"The original Stationary market pressure was verified in each native configuration. StrategicAgent used {config['strategic_market_lots']} market lot and "
        f"{config['strategic_limit_lots']} limit lots every {config['strategic_cadence_s']}s, with 15s warmup and a 150s horizon. "
        f"The initial book, background agent parameters and RNG initialization matched. Requested schedules were S1 [75], S4 [36, 111] and S5 [36, 75, 114]. "
        f"Both expert clocks preserve the native reward reference bid, active and passive matching, constraints and forced terminal liquidation.",
        f"Virtual ticks peek at the next event on the live native queue. They read only processed market data and do not add an event. "
        f"At a tied reversal timestamp the pre-action sample still sees the old regime. The original native expert getter runs once at its ordinary boundary "
        f"and retains its established native depth-log effect. The virtual branch adds no invocation of that live getter. "
        f"In preflight, {par['verified_intermediate_state_guards']:,} virtual ticks passed full market, depth, queue, account and RNG equality, "
        f"and {par['exact_compact_vs_detached_native5_calls']:,} compact vectors matched the original native 5s extractor on independent copies.",
        f"The pilot uses six original frozen expert checkpoints and the paired archived classifier/scaler sets. "
        f"All nine isolated tests and {pre['one_vs_eight_pairs']:,} native one-versus-eight-worker pairs matched exactly. "
        f"Another {pre['extra_observer_probe_episodes']:,} G15/Oracle15 probe episodes had identical native paths, actions, order and fill tapes, and rewards. "
        f"The {pre['smoke_episodes']:,} preflight episodes are separate from the main count. Deterministic expert inference used {model['device']} and eight simulator workers.",
        f"The first registered evaluation seed is {seed['seed_blocks']['evaluation']['seeds'][0]} and the last is {seed['seed_blocks']['evaluation']['seeds'][-1]}. "
        f"No known local seed collision was found. Global seed history remains unverified. "
        f"All {science['protected_scientific_files']:,} pre-existing scientific files passed exact SHA-256 comparison. "
        f"Scoped Git provenance passed on {science['branch']} at {science['head'][:12]}. All model memory identities match. "
        f"The archive independently reconciled {evidence['fills']:,} priced native fill legs with step and terminal reward, "
        f"{evidence['router']:,} router ticks and {evidence['decisions']:,} execution decisions. All six registered cells are supported.",
        *([
            "### Preserved preflight attempts",
            md(("Attempt evidence","Recorded state","Completed smoke episodes in attempt","Error"),earlier_attempts),
            "The first reset probe exposed that the native midpoint reference does not exist until the native observation getter runs. "
            "The isolated router now returns the native zero cumulative drift at t=0 before reading that reference. "
            "The full preflight ran again before any main rollout.",
        ] if earlier_attempts else []),
        "\n".join((
            "- [Matched seed manifest](manifests/seed_manifest.json) and [registered protocol](protocol.json)",
            "- [Native episode index](episodes/native_episode_summary.csv) and [all primary paired comparisons](statistics/paired_comparisons.csv)",
            "- [Temporal recognition](statistics/temporal_recognition.csv), [active specialist fidelity](statistics/execution_boundary_accuracy.csv) and [same-state boundary replay](statistics/matched_boundary_recognition_comparison.csv)",
            "- [Native timing evidence](diagnostics/dual_clock_timing.json), [side-effect parity](diagnostics/observation_side_effect_parity.json) and [inference-cadence equivalence](diagnostics/inference_frequency_equivalence.json)",
            "- [Frozen input identities](diagnostics/frozen_model_identity.json) and [workspace integrity](diagnostics/integrity_audit.json)",
        )),
        "## Figures",
        "\n".join(f"- [{name[11:-4].replace('_',' ').capitalize()}]({name})" for name in figures["artifacts"]),
    ]
    with atomic(OWNER/"REPORT.md",text=True) as f0:
        f0.write("\n\n".join(result)+"\n")


if __name__=="__main__":
    require(sys.dont_write_bytecode,"Run Python -B.")
    main()


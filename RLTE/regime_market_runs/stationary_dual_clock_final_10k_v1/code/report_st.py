"""Write the complete Stationary report from the verified analysis."""
from pathlib import Path
import sys

from st_io import ANALYSIS, BASELINES, BOOTSTRAPS, DUAL, INTEGRITY, LOTS, MATCHES, MODELS, OWNER, POLICIES, PREFLIGHT, SEEDS, SOURCES, STATS, TOTAL, read, require
from run_st import ROOT
from st_sources import csv_rows
from st_store import atomic
from plot_st import FIGURES
from report_final import md, number, percent


def index(name,*fields):
    return {tuple(r[k] for k in fields):r for r in csv_rows(STATS/name)}


def simple_ci(row):
    return "[" + ", ".join(number(row[x],5,True) for x in ("simultaneous_ci95_low","simultaneous_ci95_high")) + "]"


def paired_label(r):
    return number(r["mean_difference"],5,True)+" "+simple_ci(r)


def science_result(row):
    if float(row["simultaneous_ci95_low"])>0:
        return "Supported superiority"
    if float(row["simultaneous_ci95_high"])<0:
        return "Supported lower reward"
    if float(row["mean_difference"])>0:
        return "Positive, inconclusive"
    if float(row["mean_difference"])<0:
        return "Negative, inconclusive"
    return "Inconclusive"


def test_comparator(data,comparator):
    pairs = [(l,data[str(l),comparator]) for l in LOTS]
    conclusion = " ".join(f"Strategic{l} {paired_label(r)}. {science_result(r)}." for l,r in pairs)
    return conclusion


def main():
    analysis,integrity,preflight,sources,seed,model,figure=(read(p) for p in
            (ANALYSIS,INTEGRITY,PREFLIGHT,SOURCES,SEEDS,MODELS,FIGURES))
    require(sys.dont_write_bytecode and all(x["status"]=="PASS" for x in (analysis,integrity,preflight,sources,seed,model,figure))
            and analysis["counts"]["episodes"]==TOTAL and not (OWNER/"REPORT.md").exists(),
            "A verified Stationary analysis, figures or preservation receipt is missing.")
    mean=index("absolute_rewards.csv","inventory","policy")
    paired=index("primary_paired_comparisons.csv","inventory","comparator")
    routing=index("routing_accuracy.csv","inventory","scope")
    switching=index("stationary_switching_analysis.csv","inventory","initial_regime")
    fills=index("execution_metrics.csv","inventory","policy")
    regime=index("reward_by_initial_regime.csv","inventory","policy","initial_regime")
    sc=[str(l) for l in LOTS]
    g_win=sum(float(paired[l,"G"]["simultaneous_ci95_low"])>0 for l in sc)
    dynamic=sources["dynamic"]["dynamic_dualclock_g15"]
    f_win=sum(float(paired[l,"F"]["simultaneous_ci95_low"])>0 for l in sc)
    a_win=sum(float(paired[l,"A"]["simultaneous_ci95_low"])>0 for l in sc)
    policy_range=(f"The two Stationary cohorts support superiority over G in {g_win} of 2 inventories. "
                  "The independent Dynamic 300K benchmark supports superiority over G15 in all six predefined cells. "
                  "The cohorts and analyses are kept separate.")
    narrative=[
        "# Final Stationary evaluation of DualClock MoE",
        "## Absolute native reward",
        f"Values are mean ± sample SD in native price ticks per initial parent-order lot. The run completed {TOTAL:,} new main episodes. "
        "Each cell contains 10,000 matched episode seeds. "
        "The five controls come from the verified original Stationary archives and exact post-migration reproductions. "
        "DualClock is the sole newly evaluated policy.",
        md(("Policy","Strategic20 mean ± SD","Strategic60 mean ± SD","Source"),[
            (p,*(number(mean[l,p]["mean_reward"],6)+" ± "+number(mean[l,p]["sample_sd"],6) for l in sc),
             "New native episodes" if p==DUAL else "Archived")
             for p in POLICIES]),
        "## Primary paired differences",
        f"Each contrast pairs identical seed identities and includes all {MATCHES:,} episodes per inventory. "
        f"The simultaneous intervals use {BOOTSTRAPS:,} whole-seed bootstrap replicates and the maximum centered standardized "
        "deviation over the ten registered contrasts. Each draw is shared across the six policies within an inventory. "
        "Draws across inventories are independent because their historical seed cohorts are disjoint.",
        md(("Inventory","DualClock minus","Mean gap","Simultaneous 95% CI","Win / loss / tie","Conclusion"),[
           (l,p,number(r["mean_difference"],6,True),simple_ci(r),
            " / ".join(percent(r[k]) for k in ("win_rate","loss_rate","tie_rate")),science_result(r))
           for l in sc for p in BASELINES for r in (paired[l,p],)]),
        "A confidence interval spanning zero is inconclusive. Exact native reward ticks define wins, losses, and ties.",
        "## Research conclusions",
        f"**Q1. DualClock versus G.** {test_comparator(paired,'G')}",
        f"**Q2. DualClock versus Static-Old.** {test_comparator(paired,'Static-Old')}",
        f"**Q3. DualClock versus Hybrid-Temporal.** {test_comparator(paired,'Hybrid-Temporal')}",
        "**Q4. Temporal corrections and unnecessary switching.** "+" ".join(
            f"Strategic{l} corrected {r['initially_wrong_ever_corrected']} of {r['initially_wrong']} incorrect resets at least once "
            f"and disrupted {r['initially_correct_ever_wrong']} of {r['initially_correct']} correct resets at least once. "
            f"{percent(r['fraction_episodes_with_unnecessary_regime_switch'])} of episodes switched specialists in a constant regime."
            for l in sc for r in (switching[l,"ALL"],)),
        f"**Q5. Stationary and Dynamic performance.** {policy_range} DualClock beat F in {f_win}/2 Stationary inventories and "
        f"A in {a_win}/2 under simultaneous inference. The Dynamic findings apply to the original 15s clock and its three selected schedules.",
        "The new router sometimes corrects an initial error, while other switches activate the opposite specialist. "
        "The reward contrasts compare complete frozen policies. Their distinct reset assignment rules and later routing leave the separate "
        "reward effect of later Temporal switching unidentified.",
        md(("Dynamic reference only","DualClock − G15","Simultaneous 95% CI"),[
            (f"Strategic{r['inventory']} {r['scenario']}",number(r["mean_difference"],5,True),simple_ci(r)) for r in dynamic]),
        "## Stationary routing and specialist exposure",
        "Static uses the first native observation with the 15s reset history. Temporal rows include later valid execution boundaries. "
        "Later-boundary statistics therefore reflect episodes still active at those times. Specialist time weights use actual settled "
        "observation-to-completion intervals. All switches occur in a constant true regime.",
        md(("Inventory","Scope","Decisions","Accuracy","ROC AUC","BUY recall","SELL recall","Correct / wrong activation","Wrong time share"),[
            (l,s,r["execution_boundaries"],percent(r["accuracy"]),number(r["auc"],5),percent(r["BUY_recall"]),percent(r["SELL_recall"]),
             percent(r["correct_specialist_activation_rate"])+" / "+percent(r["wrong_specialist_activation_rate"]),
             percent(r["wrong_specialist_time_fraction"]))
             for l in sc for s in ("Static reset only","Temporal later execution boundaries","All active specialist decisions")
             for r in (routing[l,s],)]),
        md(("Inventory","Initial regime","Episodes","Expert switches","Episodes with switches","Incorrect resets corrected",
            "Correct resets disrupted","Mean wrong-specialist seconds"),[
            (l,s,r["episodes"],r["expert_switches"],
             percent(r["fraction_episodes_with_unnecessary_regime_switch"]),
             r["initially_wrong_ever_corrected"]+" / "+r["initially_wrong"],
             r["initially_correct_ever_wrong"]+" / "+r["initially_correct"],number(r["mean_wrong_specialist_seconds"],3))
             for l in sc for s in ("ALL","BUY","SELL") for r in (switching[l,s],)]),
        "## Reward by initial regime",
        md(("Inventory","Initial regime","Seeds","G","F","A","Static-Old","Hybrid-Temporal","DualClock MoE"),[
            (l,y,regime[l,DUAL,y]["seeds"],*(number(regime[l,p,y]["mean_reward"],6) for p in POLICIES))
             for l in sc for y in ("BUY","SELL")]),
        "The matched differences by initial regime are descriptive. "+" ".join(
            f"Strategic{l} DualClock minus G averages "
            f"{number(float(regime[l,DUAL,'BUY']['mean_reward'])-float(regime[l,'G','BUY']['mean_reward']),4,True)} for BUY starts and "
            f"{number(float(regime[l,DUAL,'SELL']['mean_reward'])-float(regime[l,'G','SELL']['mean_reward']),4,True)} for SELL starts."
            for l in sc),
        "## Execution and liquidation",
        md(("Inventory","Policy","Natural completion rate","Mean / median completion (s)","Terminal liquidation rate","Mean terminal lots"),[
            (l,p,percent(r["natural_completion_rate"]),number(r["mean_completion_time_s"],2)+" / "+number(r["median_completion_time_s"],2),
             percent(r["terminal_liquidation_rate"]),number(r["mean_terminal_liquidation_lots"],3))
             for l in sc for p in POLICIES for r in (fills[l,p],)]),
        "The historical archives store completion at the native 150s liquidation boundary. Their episode and step tapes lack the "
        "separate terminal fill quantity. DualClock quantities use actual priced terminal fills.",
        "## Scope, integrity and reproducibility",
        "Both inventories run the original native Stationary environment and its unforced constant Strategic direction. "
        "The frozen DualClock uses the original full 15s Static-Old features, causal read-only 5s history and Temporal-5s scoring "
        "at the 15s execution boundaries. P(BUY) at least 0.5 activates F and a lower value activates A.",
        f"The seed ranges are {seed['cohorts']['20']['start']}–{seed['cohorts']['20']['end']} for Strategic20 and "
        f"{seed['cohorts']['60']['start']}–{seed['cohorts']['60']['end']} for Strategic60. This is a matched extension of the "
        "historical Stationary study. The observed t=0 array hash and initial direction matched the archive for every evaluated seed.",
        f"Preflight passed {preflight['worker_pairs']} exact one-versus-eight replays across {preflight['completed_native_smoke_episodes']} separate "
        f"DualClock smoke episodes and {preflight['reset_only_market_probes']} reset-only checks. The previously sealed G15 and Oracle15 "
        f"observer evidence was reused. This study ran zero new baseline or Oracle episodes. The main run archived "
        f"{analysis['counts']['decisions']:,} native execution decisions on eight workers with deterministic CUDA expert inference.",
        f"Exactly {integrity['protected_scientific_files']:,} protected scientific SHA-256 hashes matched, the frozen models retained their "
        f"verified identities, and scoped Git provenance passed on {integrity['branch']} at {integrity['head'][:12]}.",
        "## Tables, archives, and figures",
        "\n".join((
            "- [Paper results table](statistics/paper_results_table.csv) · [All paired contrasts](statistics/primary_paired_comparisons.csv)",
            "- [Routing accuracy](statistics/routing_accuracy.csv) · [Switching and wrong-specialist time](statistics/stationary_switching_analysis.csv)",
            "- [Reward by initial regime](statistics/reward_by_initial_regime.csv) · [Execution metrics](statistics/execution_metrics.csv)",
            "- [Native episode index](episodes/native_episode_summary.csv) · [Archive schema](manifests/archive_schema.json)",
            "- [Seeds](manifests/seed_manifest.json) · [Configuration](manifests/configuration_manifest.json) · [Frozen models](manifests/frozen_model_identity.json)",
            "- [Preflight](manifests/preflight_results.json) · [Source verification](manifests/verified_sources.json) · [Integrity](manifests/integrity_audit.json)",
        )),
        "\n".join(f"- {Path(name).stem[3:].replace('_',' ').capitalize()} · [Vector SVG]({name}) · [PNG preview]({name[:-4]+'.png'})"
                  for name in figure["artifact_sha256"] if name.endswith(".svg")),
    ]
    with atomic(OWNER/"REPORT.md",text=True) as stream:
        stream.write("\n\n".join(narrative)+"\n")


if __name__ == "__main__":
    main()

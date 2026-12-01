"""Render absolute reward first, then the exact confirmatory conclusions and evidence."""
from pathlib import Path
import sys

from analyze_final import csv_rows
from df_io import (A, ANALYSIS, BOOTSTRAPS, CELLS, DUAL, F, G, INTEGRITY, MODELS, O, OWNER, P, PREFLIGHT,
                   SCENARIOS, SEEDS, SOURCE, STATS, TOTAL, read, require)
from df_store import atomic
from plot_final import FIGURES


def md(headers,rows):
    def line(xs):
        return "| "+" | ".join(str(x).replace("|","\\|").replace("\n","<br>") for x in xs)+" |"
    return "\n".join((line(headers),line(["---"]*len(headers)),*(line(x) for x in rows)))


def number(x,places=4,sign=False):
    if x is None or x=="":
        return "—"
    return format(float(x),f"{'+' if sign else ''}.{places}f").replace("-","−")


def percent(x):
    return "—" if x is None or x=="" else f"{100*float(x):.2f}%"


def bounds(row,lo,hi,sign=False):
    vals=[float(row[x]) for x in (lo,hi)]
    return "["+", ".join(number(x,7 if 0<abs(x)<.0001 else 4,sign) for x in vals)+"]"


def paired(row):
    return number(row["mean_difference"],sign=True)+" "+bounds(row,"simultaneous_ci95_low","simultaneous_ci95_high",True)


def rate_direction(row):
    if float(row["simultaneous_ci95_low"])>0:
        return "Supported superiority"
    if float(row["simultaneous_ci95_high"])<0:
        return "Supported lower reward"
    estimate=float(row["mean_difference"])
    if estimate>0:
        return "Positive, inconclusive"
    if estimate<0:
        return "Negative, inconclusive"
    return "Inconclusive"


def table_data(name,*keys):
    raw=csv_rows(STATS/name)
    result={tuple(x[y] for y in keys):x for x in raw}
    require(len(raw)==len(result),f"Duplicate result identity in {name}.")
    return result


def answer_generalist(lookup,l):
    q=[(sc,lookup[str(l),sc,DUAL,G]) for sc in SCENARIOS]
    win=sum(float(r["simultaneous_ci95_low"])>0 for _,r in q)
    if win==len(q):
        result="Yes, the simultaneous interval is above zero in all three scenarios."
    elif win:
        result=f"Superiority is supported in {win} of the three scenarios."
    else:
        result="No scenario establishes superiority at the adjusted confidence level."
    by_schedule=" ".join(f"**{s}** {paired(r)}. {rate_direction(r)}." for s,r in q)
    return f"{result} {by_schedule}"


def status(row):
    return float(row["simultaneous_ci95_low"])>0


def main():
    require(sys.dont_write_bytecode,"Use Python -B.")
    integrity,analysis,fig,pre,source,seed,models=(read(p) for p in (INTEGRITY,ANALYSIS,FIGURES,PREFLIGHT,SOURCE,SEEDS,MODELS))
    require(all(x["status"]=="PASS" for x in (integrity,analysis,fig,pre,source,seed,models))
            and analysis["counts"]["episodes"]==TOTAL and not (OWNER/"REPORT.md").exists(),
            "The final report requires the complete verified run.")
    abs_rows=table_data("absolute_rewards.csv","inventory","scenario","policy")
    paired_rows=table_data("primary_paired_comparisons.csv","inventory","scenario","candidate","comparator")
    exec_rows=table_data("execution_metrics.csv","inventory","scenario","policy")
    routes=table_data("routing_accuracy.csv","inventory","scenario","scope")
    ratios=table_data("oracle_advantage_analysis.csv","inventory","scenario")
    pilot=table_data("pilot_vs_final_comparison.csv","inventory","scenario")
    focus=[(str(l),s) for l,s in CELLS]
    confirmed=sum(status(paired_rows[l,s,DUAL,G]) for l,s in focus)
    f_win=sum(status(paired_rows[l,s,DUAL,F]) for l,s in focus)
    a_win=sum(status(paired_rows[l,s,DUAL,A]) for l,s in focus)
    both=[(l,s) for l,s in focus if all(status(paired_rows[l,s,DUAL,expert]) for expert in (F,A))]
    oracle_vals=[float(paired_rows[l,s,O,DUAL]["mean_difference"]) for l,s in focus]
    o_wins=sum(status(paired_rows[l,s,O,DUAL]) for l,s in focus)
    gap_min=number(min(oracle_vals),sign=True)
    gap_max=number(max(oracle_vals),sign=True)
    niches=", ".join(f"Strategic{lot} {sc}" for lot,sc in both)
    if both:
        adaptation=f"DualClock beats both fixed specialists within {len(both)} cells. Evidence for adaptation beyond fixed specialization is supported in {niches}."
    else:
        adaptation="None of the six cells demonstrates superiority over both fixed specialists simultaneously."
    by_lot=[]
    for lot in (20,60):
        estimates=[(s,float(paired_rows[str(lot),s,DUAL,G]["mean_difference"])) for s in SCENARIOS]
        lo=min(estimates,key=lambda x:x[1])
        hi=max(estimates,key=lambda x:x[1])
        by_lot.append(f"Strategic{lot} spans {number(lo[1],sign=True)} in {lo[0]} to {number(hi[1],sign=True)} in {hi[0]}.")
    results=[
        "# Final Dynamic RegimeMoE benchmark",
        "## Absolute native reward",
        f"The report covers all {TOTAL:,} new native episodes. Each policy row uses 10,000 matched initialization seeds. "
        "The unit is native price ticks per initial parent-order lot. Larger values are better and the intervals here are marginal whole-seed 95% intervals.",
        md(("Inventory","Scenario","Policy","Mean absolute reward","Sample SD","Median","Marginal 95% CI"),[
            (l,s,p,number(r["mean_reward"]),number(r["sample_sd"]),number(r["median_reward"]),
             bounds(r,"marginal_ci95_low","marginal_ci95_high"))
            for l,s in focus for p in P for r in (abs_rows[l,s,p],)]),
        "## Primary paired reward differences",
        f"The preregistered family contains 30 contrasts and uses {BOOTSTRAPS:,} whole-seed bootstrap draws. Each draw reuses the same selected "
        "seed multiplicities across policies, all reversal scenarios and both inventory sizes. The simultaneous intervals use the centered "
        "maximum absolute standardized statistic across the family. W/L/T classify exact paired native reward signs. "
        "An interval spanning zero is inconclusive.",
        md(("Inventory","Scenario","Paired contrast","Mean [simultaneous 95% CI]","Paired SD","Win / loss / tie rate","Seeds","Adjusted conclusion"),[
            (l,s,r["contrast"],paired(r),number(r["sample_sd_paired"]),
             " / ".join(percent(r[k]) for k in ("win_rate","loss_rate","tie_rate")),r["seeds"],rate_direction(r))
            for l,s in focus for r in (v for (a,b,_,_),v in paired_rows.items() if (a,b)==(l,s))]),
        "## Confirmatory answers",
        f"**Q1. DualClock versus G15 in Strategic20.** {answer_generalist(paired_rows,20)}",
        f"**Q2. DualClock versus G15 in Strategic60.** {answer_generalist(paired_rows,60)}",
        f"**Q3. DualClock versus fixed specialists.** Superiority is supported against F15 in {f_win}/6 cells and against A15 in {a_win}/6 cells. "
        "The paired table identifies the conditions where either comparison is negative or inconclusive.",
        f"**Q4. Oracle15 gap.** Oracle15 − DualClock ranges from {gap_min} to {gap_max}. "
        f"Oracle15 has supported superiority over DualClock in {o_wins}/6 cells. Its input is privileged current regime information "
        "at native boundaries, so the result is a perfect-current-regime control within the tested F/A mapping.",
        f"**Q5. Independent confirmation of the pilot.** The final cohort confirms DualClock's gain over G15 in {confirmed}/6 cells. "
        "The pilot estimates below use their original 256 seeds. The final simultaneous intervals use the fresh 10,000 seeds only.",
        md(("Inventory","Scenario","Pilot DualClock − G15","Final DualClock − G15","Final simultaneous 95% CI","Confirmed superiority?"),[
          (l,s,number(v["pilot_dual_minus_g"],sign=True),number(v["final_dual_minus_g"],sign=True),
           bounds(v,"final_simultaneous_ci95_low","final_simultaneous_ci95_high",True),
           "Yes" if v["supported_superiority"]=="True" else v["confirmatory_result"])
          for l,s in focus for v in (pilot[l,s],)]),
        f"**Q6. Consistency across reversal schedules.** {' '.join(by_lot)} "
        "These estimates compare the three registered schedules with matched seeds and naturally varying reversal exposure. "
        "Schedule, reversal count, duration and remaining inventory can interact.",
        f"**Q7. Supported specialization and adaptation.** {adaptation} "
        "The routing tables document recognition at observed regime changes and the active specialist at each native action. "
        "Oracle-relative gaps and routing error rates describe outcomes under the tested policies. They do not isolate the reward effect of any individual switch.",
        "Earlier experiments found better absolute reward under 5s execution. This benchmark holds native expert execution at 15s "
        "to compare regime-aware routing consistently with the stationary experiments. The confirmatory conclusion applies to these three "
        "selected schedules, these two inventories and the frozen inputs. It does not generalize to untested schedules or rank execution clocks globally.",
        "## Execution and lower-tail diagnostics",
        md(("Inventory","Scenario","Policy","Natural completion","Median / mean completion (s)","Mean filled lots",
            "Mean terminal liquidation lots","Average native fill price","Reward q05","Mean of lowest 5%"),[
          (l,s,p,percent(r["natural_completion_rate"]),number(r["median_completion_time_s"],2)+" / "+number(r["mean_completion_time_s"],2),
           number(r["mean_executed_lots"],2),number(r["mean_terminal_liquidation_lots"],3),
           number(r["volume_weighted_average_native_fill_price"],3),number(r["native_reward_q05"]),number(r["worst_five_percent_mean"]))
          for l,s in focus for p in P for r in (exec_rows[l,s,p],)]),
        "Prices are quantity-weighted actual native execution prices. Terminal liquidation is part of the original native reward and "
        "its lot quantities are shown averaged over all 10,000 matched seeds. The worst 5% uses exactly 500 outcomes in each cell/policy.",
        "## DualClock recognition and actual reversal exposure",
        md(("Inventory","Scenario","Static reset accuracy","Temporal later accuracy / AUC","Temporal BUY / SELL recall","Post-reversal accuracy",
           "First boundary accuracy","Scheduled / executed / observed turns","All correct / wrong activations",
           "Switches","Mean lots on a wrong later route"),[
          (l,s,percent(a["accuracy"]),percent(b["accuracy"])+" / "+number(b["auc"]),
           percent(b["BUY_recall"])+" / "+percent(b["SELL_recall"]),percent(post["accuracy"]),percent(first["accuracy"]),
           " / ".join(a[k] for k in ("scheduled_events","executed_events","observed_events_at_active_boundary")),
           percent(active["correct_specialist_rate"])+" / "+percent(active["wrong_specialist_rate"]),
           active["total_specialist_switches_in_cell"],number(b["mean_remaining_lots_on_wrong_route"],2))
          for l,s in focus for a in (routes[l,s,"Static reset only"],) for b in (routes[l,s,"Temporal all later boundaries"],)
          for post in (routes[l,s,"Temporal after any observed reversal"],)
          for first in (routes[l,s,"Temporal first boundary after reversal"],)
          for active in (routes[l,s,"All active routing including Static"],)]),
        "Temporal metrics exclude the Static reset. These rates use actual observed decisions. An actual StrategicAgent turn can occur "
        "without a subsequent active execution boundary. First-boundary accuracy includes only episodes with that valid boundary. "
        "At a coincident timestamp, the pre-action label still reflects the regime before the scheduled turn.",
        md(("Inventory","Scenario","Oracle15 − G15","DualClock − G15","Oracle15 − DualClock","Oracle advantage captured"),[
          (l,s,number(a["oracle_minus_g"],sign=True),number(a["dual_minus_g"],sign=True),
           number(a["oracle_minus_dual"],sign=True),percent(a["fraction_of_oracle_advantage_captured"]))
          for l,s in focus for a in (ratios[l,s],)]),
        "The captured share is descriptive and is reported only when the simultaneous Oracle15 − G15 lower endpoint is positive. "
        "The share is left unclipped.",
        "## Configuration, provenance and reproducibility",
        "All five policies preserve native SELL execution with a 150s horizon, 15s warmup, and up to ten original 15s expert decisions. "
        "The original market uses 1-lot market and 2-lot limit StrategicAgent submissions every 3s. The only requested reversals are "
        "S1 [75], S4 [36, 111] and S5 [36, 75, 114]. Original background market behavior, book initialization, frozen expert inputs, filled accounts "
        "and native reward passed validation. Oracle uses the actual current direction at each execution boundary.",
        "DualClock uses Static-Old on the full 15s reset input. Intermediate 5s observations update the independently verified causal feature history, "
        "and Temporal-5s scores that history at native 15s execution boundaries. BUY probability at least 0.5 selects F and a lower value selects A. "
        "Existing orders continue operating between execution calls.",
        f"The new seed block runs from {seed['seed_blocks']['evaluation']['seeds'][0]} to {seed['seed_blocks']['evaluation']['seeds'][-1]}. "
        f"Both inventories and all scenarios share the same new initialization identities. Local audit verified disjointness from known populations, "
        f"including the sealed pilot. Global seed history remains unverified.",
        f"Preflight passed {pre['unit_tests']} isolated tests, {pre['worker_pairs']} one-versus-eight worker replays, "
        f"{pre['probed_control_pairs']} exact G15/Oracle15 read-only observer comparisons, and {pre['continuous_scoring_parity_pairs']} "
        f"continuous-versus-boundary DualClock checks. The {pre['completed_native_smoke_episodes']} completed smoke episodes are separate. "
        f"The independent native audit checked {analysis['counts']['decisions']:,} executed decisions and {analysis['counts']['fills']:,} actual priced fill legs. "
        f"All supported cells completed, with zero missing or failed main jobs.",
        f"All {integrity['protected_scientific_files']:,} pre-existing scientific files retained exact hashes. Model files and memory identities "
        f"reconcile with the sealed original. Scoped Git provenance passed on {integrity['branch']} at {integrity['head'][:12]}. "
        f"Native rollout used eight workers and deterministic CUDA expert actions on {models['device']}.",
        "\n".join((
            "- [Paper results table](statistics/paper_results_table.csv) and [paired confirmatory estimates](statistics/primary_paired_comparisons.csv)",
            "- [Episode index](episodes/native_episode_summary.csv) and [native archive schema](manifests/archive_schema.json)",
            "- [Routing accuracy](statistics/routing_accuracy.csv), [post-reversal support](statistics/post_reversal_accuracy.csv) and [execution metrics](statistics/execution_metrics.csv)",
            "- [Seed manifest](manifests/seed_manifest.json), [configuration manifest](manifests/configuration_manifest.json) and [frozen model identity](manifests/frozen_model_identity.json)",
            "- [Preflight](manifests/preflight_results.json), [boundary-only equivalence](diagnostics/boundary_only_parity.json) and [integrity audit](manifests/integrity_audit.json)",
        )),
        "## Figures for publication",
        "\n".join(f"- {Path(name).stem[3:].replace('_',' ').capitalize()} · [Vector SVG]({name}) · [PNG preview]({name[:-4]+'.png'})"
                 for name in fig["artifacts"] if name.endswith(".svg")),
    ]
    with atomic(OWNER/"REPORT.md",text=True) as f:
        f.write("\n\n".join(results)+"\n")


if __name__=="__main__":
    main()



"""Render and seal the diagnosis from validated, independently computed tables."""
from __future__ import annotations

import csv
import sys

from audit_integrity import BENCHMARK, MANIFESTS, OWNER, now, read, require, seal, sha

CELLS=("20/single","20/double","20/triple","60/single","60/double","60/triple")
HG="Hybrid-5s minus G"
HS="Hybrid-5s minus Static-5s"
SG="Static-5s minus G"
ALL_CORRECT="at least one later decision; all later binary labels correct"


def grid(headers,rows):
    return ["| "+" | ".join(headers)+" |","|"+"|".join("---" for _ in headers)+"|",
            *["| "+" | ".join(map(str,row))+" |" for row in rows],""]


def one(rows,**keys):
    matched=[r for r in rows if all(r[k]==str(v) for k,v in keys.items())]
    require(len(matched)==1,f"Expected one row for {keys}, got {len(matched)}")
    return matched[0]


def value(row,key="mean"):
    return float(row[key]) if row[key]!="" else None


def signed(x,digits=4):
    return f"{x:+.{digits}f}" if x is not None else "—"


def percent(x):
    return f"{x:.1%}" if x is not None else "—"


def with_ci(row):
    return f"{signed(value(row))} [{signed(value(row,'ci_low'))}, {signed(value(row,'ci_high'))}]"


def report(t,study,science,git):
    def bridge(c,k,pop="ALL"):
        return one(t["reward_bridge_by_condition"],condition=c,contrast=k,cohort=pop)
    def experts(c,k,pop="ALL"):
        return one(t["paired_expert_comparisons"],condition=c,contrast=k,cohort=pop)
    def assigned(c,e,k,pop="ALL"):
        return one(t["initial_assignment_analysis"],condition=c,dimension="initial_expert",group=e,contrast=k,cohort=pop)
    def timing(c,p,pop="ALL"):
        return one(t["policy_execution_profile"],condition=c,policy=p,cohort=pop)
    def switch(c,p):
        return one(t["switching_counts"],condition=c,policy=p,cohort="ALL")
    def assoc(c,k):
        return one(t["switching_reward_associations"],condition=c,cohort="ALL",group=k)
    def overlap(c,k):
        return one(t["switching_overlap_adjustment"],condition=c,cohort=k)
    def recognition(c,k):
        return one(t["regime_recognition_vs_reward"],condition=c,group=k)
    def tail(c,k,pop="ALL"):
        return one(t["tail_loss_analysis"],condition=c,cohort=pop,group=k)

    traces=[study["checks"][c]["trace"] for c in CELLS]
    coupled=lambda key:sum(item.get(key,0) for item in traces)
    temporal_up=[c for c in CELLS if value(bridge(c,HS))>0]
    temporal_down=[c for c in CELLS if value(bridge(c,HS))<0]
    static_down=[c for c in CELLS if value(bridge(c,SG))<0]
    correct_negative=[c for c in CELLS if value(recognition(c,ALL_CORRECT))<0]
    repeat_tag="repeat vs no repeat, at least two switches"
    repeats=[value(overlap(c,repeat_tag),"difference") for c in CELLS]
    old_repeat,new_repeat=[sum(int(switch(c,p)["repeated_switches"]) for c in CELLS) for p in ("Hybrid-Old","Hybrid-5s")]
    old_switch,new_switch=[sum(int(switch(c,p)["confirmed_switches"]) for c in CELLS) for p in ("Hybrid-Old","Hybrid-5s")]
    r=[
        "# Hybrid-5s reward loss attribution audit","",
        "## Executive summary","",
        f"- Static-5s was below G in {len(static_down)} of six conditions. Hybrid-5s recovered some of the gap in {', '.join(temporal_up)}. "
        "It widened the gap in Strategic60 double and triple, and reversed Static-5s's positive result in Strategic20 double.",
        "- The largest overall gaps occurred in Strategic60. Its BUY-start Hybrid−G gaps, in schedule order, were "
        f"{', '.join(signed(value(bridge(c,HG,'BUY'))) for c in CELLS[3:])}. The SELL-start gaps were "
        f"{', '.join(signed(value(bridge(c,HG,'SELL'))) for c in CELLS[3:])}. Initial policy deficits were larger for Strategic60 in the "
        "double-reversal comparison. Strategic20 had larger static deficits in single and triple, with greater recovery from temporal routing.",
        f"- Switching grew from {old_switch:,} to {new_switch:,} confirmations and from {old_repeat:,} to {new_repeat:,} repeats. Among episodes "
        f"with at least two switches, repeat episodes had a more negative overlap-weighted gap in {sum(x<0 for x in repeats)} conditions and a "
        f"more positive gap in {sum(x>0 for x in repeats)}. Exposure and inventory are affected by prior actions.",
        f"- Hybrid still trailed G by point estimate in {len(correct_negative)} conditions among seeds with every later binary prediction correct. "
        "Pure A led all Strategic20 conditions, and pure G led all Strategic60 conditions. Expert suitability, inventory timing and switch "
        "stability are the first research priorities.","",
        "## Coverage and statistical scope","",
        f"The audit reconciled {study['audited_episodes']:,} episodes, {study['audited_decisions']:,} decisions and the routing-event CSV across "
        f"{study['source_archives']} native archives. Each cell has 10,000 matched initialization seeds. An independent replay of the statistical "
        "resampling reproduced the original 24 raw and simultaneous intervals with the original draw stream. Each new interval is exploratory "
        "and uses 20,000 whole-seed draws. Native tick equality and the original floating-point win/loss/tie convention are both recorded. "
        "Initial BUY/SELL groups refer to the seeded regime at reset. Decision-event groups use the native direction visible at that decision.","",
        "## Exact reward bridges","",
        "The three identities hold for every seed in exact arithmetic on the recorded binary64 inputs and independently on verified native "
        "integer tick numerators. Raw floating-point subtraction residuals are recorded in the diagnostics. Hybrid-5s and Static-5s start with "
        "the same probabilities, expert and action. Their whole-policy contrast includes the later changes to execution and market states.",""]
    r+=grid(("Condition","Hybrid-5s − G","Hybrid-5s − Static-5s","Static-5s − G"),[
        (c,*(with_ci(bridge(c,k)) for k in (HG,HS,SG))) for c in CELLS])
    r+=["These are exploratory intervals. The original simultaneous family still has five negative Hybrid-5s − G contrasts and one "
        "inconclusive contrast in Strategic20 double.",""]
    extras=("Hybrid-5s minus Hybrid-Old","Hybrid-Old minus G","Static-5s minus Static-Old","Static-Old minus G")
    r+=grid(("Condition",*extras),[(c,*(signed(value(bridge(c,k)),6) for k in extras)) for c in CELLS])
    r+=["![Observed reward bridge](figures/02_reward_bridge.png)","",
        "## Frozen expert suitability","",
        "These comparisons use separately executed full expert policies on matched seeds. Initial BUY or SELL conditions the full-episode "
        "result. Subsequent exposure, inventory, and LOB state can diverge.",""]
    r+=grid(("Condition","F−G overall","F−G BUY start","F−G SELL start","A−G overall","A−G BUY start","A−G SELL start","F−A overall"),[
        (c,*(signed(value(experts(c,k,p))) for k,p in (("F minus G","ALL"),("F minus G","BUY"),("F minus G","SELL"),
                                                      ("A minus G","ALL"),("A minus G","BUY"),("A minus G","SELL"),("F minus A","ALL"))))
        for c in CELLS])
    hist=lambda lots,k,p: signed(value(one(t["stationary_15s_context"],condition=f"{lots}/stationary15s",contrast=k,cohort=p)))
    r+=["In separate stationary 15-second cohorts using the same verified checkpoints, F−G on BUY starts was "
        f"{hist(20,'F minus G','BUY')} for Strategic20 and {hist(60,'F minus G','BUY')} for Strategic60. "
        f"A−G on SELL starts was {hist(20,'A minus G','SELL')} and {hist(60,'A minus G','SELL')}. "
        "In the dynamic 5-second cohorts, F on BUY starts exceeded G only in Strategic20 double. A kept a positive SELL-start mean in all six "
        "conditions. The cohorts differ in clock, reversals and seed population. Each of these differences can affect relative performance.","",
        "![Frozen expert reward by initial regime](figures/03_frozen_experts_by_regime.png)","",
        "## Initial expert selection","",
        f"All reset probabilities were independently reconstructed from the archived observations and the frozen Static-5s parameters. "
        f"Static-5s matched its separately executed initial expert on {coupled('static_exact_selected_pure_episode'):,} of 60,000 seeds using "
        f"observations, actions, rewards, inventory and terminal records. Hybrid-5s matched Static-5s throughout "
        f"{coupled('hybrid_no_switch_exact_static_episode'):,} of {coupled('hybrid_no_switch'):,} zero-switch episodes and through the "
        f"first switch observation on {coupled('hybrid_equal_static_until_first_switch'):,} of {coupled('hybrid_with_switch'):,} switching seeds.","",
        "Each entry gives seed count and the Static-5s − G and Hybrid-5s − G means for that initial assignment.",""]
    r+=grid(("Condition","Initially G · n / Static / Hybrid","Initially F · n / Static / Hybrid","Initially A · n / Static / Hybrid"),[
        (c,*[f"{int(assigned(c,p,SG)['n']):,} / {signed(value(assigned(c,p,SG)))} / {signed(value(assigned(c,p,HG)))}" for p in ("G","F","A")])
        for c in CELLS])
    r+=["Initial G has a zero Static-5s gap. F and A subgroup contributions to the all-seed gap are stored alongside their denominators, "
        "native-tick win/loss/tie rates, tails, and intervals. The router defines these strata at reset. Conditioning on them compares observed "
        "whole policies. These results do not assign a reward value to an individual label error.",""]
    r+=grid(("Strategic60 condition","Correct initial F on BUY · n / Hybrid−G / whole-cohort contribution",
             "Wrong initial A on BUY · n / Hybrid−G / whole-cohort contribution"),[
        (c,*[f"{int(row['n']):,} / {signed(value(row))} / {signed(value(row,'net_contribution_per_all_seeds'))}"
             for row in (assigned(c,"F",HG,"BUY"),assigned(c,"A",HG,"BUY"))]) for c in CELLS[3:]])
    r+=["Wrong A assignments on BUY carried larger losses per episode. Correct F assignments on BUY contributed more to the "
        "all-seed mean gap in each Strategic60 condition because they were much more common.","",
        "## Switching and recognition","",
        "The overlap tables compare seeds within strata of initial regime, realized Hybrid reversal count, duration, number of decisions and "
        "remaining inventory at 30 seconds. The repeat comparison is among episodes with two or more switches and also controls descriptively "
        "for switch-count bands. A positive adjusted association means a less negative or more positive Hybrid−G gap among repeat episodes. "
        "The strata and the presence of a repeat both depend on realized execution.",""]
    r+=grid(("Condition","Zero switches","One switch","Two switches","Three or more","Repeat vs no repeat, overlap-weighted"),[
        (c,*[f"{signed(value(assoc(c,k)))} (n={int(assoc(c,k)['n']):,})"
              for k in ("zero switches","one switch","two switches","three or more")],
         signed(value(overlap(c,repeat_tag),"difference"))) for c in CELLS])
    r+=["Any-switch episodes had a more negative overlap-weighted gap than zero-switch episodes in all six conditions. The observed count "
        "relationship was nonmonotone. For Strategic60 triple the raw gap was −0.1992 with two switches and +0.0221 with three or more. "
        "The three-or-more versus zero overlap comparisons had fewer than 300 zero-switch seeds in each cell, which limits extrapolation.","",
        "![Reward distribution by switch count](figures/04_switch_count_and_reward.png)","",
        "Independent reconstruction from archived nominations and pending state reproduced the two-confirmation decisions. The transition "
        "matrix reports each observed path by origin, destination, regime, time since reversal, remaining lots, and spacing between switches. "
        "Counts are also normalized by eligible post-reset decisions, realized seconds, and reversal exposure. A switch to G is abstention.",""]
    r+=grid(("Condition","Old → new switch rate per 100 later decisions","Old → new repeats","Old → new wrong-specialist switches",
             "Old → new censored reversals"),[
        (c,f"{float(switch(c,'Hybrid-Old')['switch_rate_per_100_later_decisions']):.2f} → {float(switch(c,'Hybrid-5s')['switch_rate_per_100_later_decisions']):.2f}",
         *[f"{int(switch(c,'Hybrid-Old')[key]):,} → {int(switch(c,'Hybrid-5s')[key]):,}"
           for key in ("repeated_switches","incorrect_specialist_switches","censored_reversals")]) for c in CELLS])
    r+=["The right columns below compare rewards in the same decision interval among seeds with both policies still active. Equal seed weights "
        "are used within each group. The groups are defined on the Hybrid trajectory, and the G observation and execution state can differ.",""]
    r+=grid(("Condition","All later binary predictions correct · whole-episode Hybrid−G","Correct F · interval gap","Correct A · interval gap"),[
        (c,f"{with_ci(recognition(c,ALL_CORRECT))} (n={int(recognition(c,ALL_CORRECT)['n']):,})",
         *[signed(value(recognition(c,k),"mean_same_interval_gap_both_active_equal_seed_weight"))
           for k in ("correct binary / matching active F","correct binary / matching active A")]) for c in CELLS])
    r+=["The detailed recognition table includes wrong directions and nominations, pending confirmation on a correct nomination, G abstention, "
        "missed opportunities with and without a correct nomination, later confirmation, and censoring. The source common-state classification "
        "table preserves the seed-balanced AUC and calibration context. A correct direction, the matching active expert, and economic suitability "
        "are distinct outcomes.",""]
    opportunities=t["adaptation_opportunity_breakdown"]
    new=[row for row in opportunities if row["policy"]=="Hybrid-5s"]
    total=lambda tag:sum(int(row["n"]) for row in new if row["group"]==tag)
    no=total("missed, no correct nomination")
    last=total("missed, correct nomination only at final observation")
    unstable=total("missed, correct nomination with another observation remaining")
    strict=[one(t["correctness_exposure_profile"],condition=c,cohort="matching specialist active at every decision") for c in CELLS]
    n_strict=sum(int(row["n"]) for row in strict)
    observed=sum(int(row["seeds_with_observed_reversal"]) for row in strict)
    fully_correct_reversals=[one(t["correctness_exposure_profile"],condition=c,
        cohort="all directions right from reset, at least one observed reversal") for c in CELLS[3:]]
    old_confirm=sum(int(row["n"]) for row in opportunities if row["policy"]=="Hybrid-Old" and
                    row["group"]=="confirmed within the observed epoch")
    old_opportunities=sum(int(row["n"]) for row in opportunities if row["policy"]=="Hybrid-Old")
    new_confirm=total("confirmed within the observed epoch")
    new_opportunities=sum(int(row["n"]) for row in new)
    r+=[f"Of {no+last+unstable:,} missed Hybrid-5s opportunities with at least two post-event observations, {no:,} never had a matching "
        f"nomination, {last:,} first nominated the matching specialist at the final observation, and {unstable:,} had a matching nomination "
        f"with another observation available but no confirmation. The observed opportunity-confirmation rate went from {old_confirm:,}/"
        f"{old_opportunities:,} to {new_confirm:,}/{new_opportunities:,}. The policy routes had different exposure denominators.","",
        "For Strategic60, even the subgroup that classified every observation correctly from reset and observed at least one reversal had "
        f"mean Hybrid−G gaps of {', '.join(signed(value(row)) for row in fully_correct_reversals)} in schedule order. "
        "Correct probabilities alone leave nomination thresholds, confirmation state, execution and censoring in the comparison.","",
        f"The stricter subgroup with the matching specialist active at every decision had a positive mean gap in "
        f"{sum(value(row)>0 for row in strict)}/6 conditions. Only {observed:,} of these {n_strict:,} seeds had any observed reversal. "
        "This subgroup is selected on the entire Hybrid path and gives little evidence about sustained matching through reversals.","",
        "## Reward timing, inventory and liquidation","",
        "The native sale-fill formula is (proceeds − filled lots × reset bid reference) / initial lots. Market execution_price accumulates "
        "proceeds across matched levels, and passive fills sum volume times price. All episodes sold their full initial inventory. The common "
        "reset bid therefore cancels from a matched full-episode contrast. The archive lacks absolute reset bids and trade-level cash, "
        "so interim raw cash differences are unavailable when sold quantities differ. "
        "[ExecutionAgent reward](../../simulation/agents.py#L617) · [Reset reference](../../simulation/agents.py#L1063) · "
        "[LOB proceeds](../../limit_order_book/limit_order_book.py#L427)","",
        "The clock view credits each native transition once. It holds cumulative reward constant after completion and records zero remaining "
        "inventory. The first-reversal split uses the pre-action clock before the same-time Strategic event. The native-event view separately "
        "accounts for intervals straddling reversals. The 145–150 second contribution can include routine fills as well as the forced order. "
        "The immediate pre-liquidation quantity and the isolated liquidation reward are unavailable. "
        "[Transition reward](../../simulation/market_gym.py#L245) · [Forced order](../../simulation/agents.py#L1051)",""]
    def prepost(c):
        rows=[x for x in t["reward_phase_analysis"] if x["condition"]==c and x["contrast"]==HG and
              x["window_family"]=="split at first reversal time, before its same-timestamp event"]
        require(len(rows)==2,"Missing first reversal clock split.")
        return [signed(value(x)) for x in rows]
    r+=grid(("Condition","Hybrid−G through first reversal clock","Hybrid−G after that clock","Completion seconds H / G",
             "Forced-liquidation rate H / G","Mean lots at 145s H / G","Hybrid−G in 145–150s window"),[
        (c,*prepost(c),
         f"{value(timing(c,'Hybrid-5s'),'average_completion_seconds'):.1f} / {value(timing(c,'G'),'average_completion_seconds'):.1f}",
         f"{percent(value(timing(c,'Hybrid-5s'),'forced_liquidation_fraction'))} / {percent(value(timing(c,'G'),'forced_liquidation_fraction'))}",
         f"{value(timing(c,'Hybrid-5s'),'mean_inventory_t145_lots'):.2f} / {value(timing(c,'G'),'mean_inventory_t145_lots'):.2f}",
         signed(value(timing(c,'Hybrid-5s'),'mean_145_150_reward')-value(timing(c,'G'),'mean_145_150_reward'))) for c in CELLS])
    early=[one(t["reward_clock_profile"],condition=c,cohort="ALL",contrast=HG,time_seconds=5) for c in CELLS[3:]]
    r+=["In Strategic60 the first settled interval already showed Hybrid−G gaps of "
        f"{', '.join(signed(value(row)) for row in early)} in schedule order, before any confirmed switch. Hybrid and Static had identical "
        "realized rewards through 10 seconds in all six conditions. Hybrid had sold about 4.4–4.5 more lots than G by 5 seconds in Strategic60, "
        "so the early gap compares different realized amounts of execution. It narrowed by 10 seconds and later grew again.","",
        "Strategic60's deficit was already substantial before the first reversal. The final "
        "five-second window added only −0.0178, −0.0036 and −0.0070 in schedule order. Strategic20 was near zero or ahead at its first "
        "reversal boundary, and the subsequent clock contribution was negative in each case.","",
        "Pure A20 completed in 42–60 seconds on average across scenarios, compared with 55–77 for G20, and had about 21% passive fills "
        "compared with 11–12% for G20. A60 completed in 17–18 seconds on average with 4–6% passive fills, compared with 40–63 seconds and "
        "7–23% for G60. A60's speed and limited exposure did not offset its poor BUY-start prices relative to G over the full episode. "
        "These inventory and fill profiles support a timing mechanism without isolating its reward effect.","",
        "![Cumulative reward difference by decision clock](figures/05_reward_gap_by_clock.png)","",
        "## Loss concentration","",
        "Bottom shares are measured against the gross negative Hybrid−G mass. Gains partially offset that mass. The tails table also records "
        "1% and 10% cutoffs and each initial regime's net contribution to the overall mean.",""]
    r+=grid(("Condition","Negative seeds","Bottom 5% share of gross losses","BUY starts' share of gross losses","Worst paired result"),[
        (c,f"{int(tail(c,'bottom 100% by paired reward')['negative_seeds']):,}/10,000",
         percent(value(tail(c,"bottom 5% by paired reward"),"share_all_gross_losses")),
         percent(value(tail(c,"initial regime","BUY"),"share_all_gross_losses")),
         signed(value(tail(c,"bottom 5% by paired reward"),"worst_delta"))) for c in CELLS])
    r+=["In Strategic20, Hybrid won on more seeds than it lost in every condition. Loss magnitudes outweighed those gains. In Strategic60 "
        "it lost on roughly 45–47% of seeds, compared with 27–29% wins, and the bottom 5% supplied roughly 38–40% of gross losses. "
        "Both moderately frequent losses and large downside outcomes contributed.","",
        "![Distribution across matched seeds](figures/01_hybrid_minus_g_distribution.png)","",
        "## Priorities for a separately authorized follow-up","",
        "1. **Expert suitability.** Compare behavior of the frozen specialists in shared causal states during dynamic 5-second execution, especially "
        "after correct BUY recognition at Strategic60. Preserve the regime-recognition objective and symbolic mapping.",
        "2. **Inventory and liquidation.** Log proceeds, reset bid, passive fills, and immediate pre-liquidation residual to identify which fills "
        "produce phase-level deficits under comparable timing and exposure.",
        "3. **Hysteresis stability.** Hold classifier probabilities, initial expert, and symbolic mapping fixed in a preregistered confirmation "
        "comparison. To identify local effects, fork the simulator at a prespecified eligible switch and use matched exogenous random streams.",
        "4. **Static recognition.** Compare reset calibration and opposite-specialist assignments on an independent cohort with the same clock. "
        "Stratify correctly and incorrectly assigned specialists because matching the label can still produce poor execution.",
        "5. **Temporal recognition.** Diagnose the interval from first eligible observation to sustained correct nominations, especially "
        "missed confirmations and abstention. Common-state post-reversal quality already improved relative to the old classifier.","",
        "## Integrity and reproducibility","",
        f"All {science['files']:,} pre-existing scientific/workspace files matched SHA-256. Git provenance was audited independently with "
        f"strict object checks on {git['files_compared']} metadata files, branch {git['state']['branch']} and HEAD {git['state']['head'][:12]}. "
        "The audit read stored runs and executed zero simulator episodes or training jobs. Global seed history remains unverified.",
        "",
        "[Table catalog](diagnostics/analysis_summary.json) · [Statistical protocol](manifests/analysis_protocol.json) · "
        "[Causal limitations](causal_limitations.md) · [Integrity audit](manifests/integrity_audit.json)","",
        "The compressed per-seed bridge and reset tables cover all 10,000 matched seeds in each condition. Each row represents one seed. "
        "All summary tables carry their comparison cohort, analysis unit, and denominator with the estimate.","",
        "## Attribution verdict",""]
    r+=grid(("Suspected loss mechanism","Supporting evidence","Contradicting evidence or limits","Confidence","Causally identified?"),[
        ("Initial assignment","Static-5s fell below G in five conditions and matched its chosen pure expert.",
         "Static-5s beat G in Strategic20 double. Initial policy comparisons include frozen expert suitability.","Confirmed policy contrast","Whole-policy contrast only"),
        ("Temporal switching",f"Three negative increments in {', '.join(temporal_down)} with identical initial choices.",
         f"Positive increments in {', '.join(temporal_up)}.","Confirmed policy contrast","Whole temporal increment only"),
        ("Regime misclassification","Wrong assignments and misses are measurable on the realized trace.",
         f"Hybrid trailed G in {len(correct_negative)}/6 among seeds with all later binary predictions correct. Post-reversal discrimination improved.",
         "Confirmed classification patterns","No local reward effect"),
        ("Repeated switching",f"Repeats rose from {old_repeat:,} to {new_repeat:,}.",
         f"Overlap-weighted repeat associations are negative in {sum(x<0 for x in repeats)} conditions and positive in {sum(x>0 for x in repeats)}.",
         "Descriptive association","No"),
        ("F/A suitability","G led Strategic60 overall. F lagged G overall in every condition.",
         "A led Strategic20 overall and improved on G in every SELL-start stratum.",
         "Confirmed full-episode expert performance","Full-policy contrast only"),
        ("Inventory and liquidation","Censoring, residual inventory and phase accounting are measured.",
         "Execution affects when an episode ends. Terminal fills are mixed within the last archived reward window.",
         "Timing confirmed, liquidation mechanism unverified","No isolated liquidation effect")])
    return "\n".join(r)


LIMITS="""# Causal and measurement limits

The primary estimand is the native full-episode policy reward difference at a matched initialization seed. The three algebraic bridges conserve the paired realized differences. Static-5s and Hybrid-5s share their initial decisions. Full-trajectory parity with a separately executed pure expert can be checked for the observed static choice. The temporal contrast includes changes to execution and subsequent market states.

Initial assignment defines an observation-dependent stratum. Switch count, decision opportunity, realized direction exposure, correctness, inventory and termination arise within the policy trajectory. Descriptive overlap weighting uses only strata represented in both groups and does not remove post-treatment selection. A repeat may reflect conditions that also change reward. Same-clock decisions of different policies can occur in different market and order-book states.

Direction classification, nomination, confirmed expert identity and economic suitability are separate endpoints. The archive cannot identify a counterfactual reward from a different expert at one historical state, a penalty per switch, or additive causal percentages for the entire Hybrid deficit. The new intervals are exploratory. The original familywise conclusions remain the primary benchmark inference.

The step-level reward already nets filled lots against the reset bid. With matched initial inventory and full liquidation, the reference cancels from a complete paired difference. Absolute proceeds, per-fill prices and immediately pre-liquidation quantities are unavailable. The final decision window may mix regular execution and the forced fill. No counterfactual or fill-level trajectories were reconstructed.

The historical stationary context uses separate 15-second cohorts with the same frozen checkpoints. It cannot distinguish the effects of the decision interval, market reversals and seed population. A future separately authorized experiment could capture fuller state and fill messages and fork prespecified eligible decisions with matched exogenous streams.
"""


def main():
    require(sys.dont_write_bytecode and not (OWNER/"complete.json").exists(),"Use -B and the independent unsealed owner.")
    source=read(MANIFESTS/"source_verification.json")
    study=read(OWNER/"diagnostics/analysis_summary.json")
    followup=read(OWNER/"diagnostics/opportunity_followup.json")
    science=read(MANIFESTS/"scientific_after.json")
    git=read(MANIFESTS/"git_provenance_after.json")
    require(all(v["status"]=="PASS" for v in (source,study,followup,science,git))
            and study["audited_episodes"]==420000 and study["matched_seeds"]==60000
            and study["audited_decisions"]==5177698 and study["source_primary_family_reproduced"]==24
            and source["benchmark_receipt_sha256"]==sha(BENCHMARK/"complete.json")
            and len(list((OWNER/"figures").glob("*.png")))==5,"Publication evidence incomplete.")
    tables={}
    for name,entry in {**study["tables"],**followup["tables"]}.items():
        path=OWNER/entry["path"]
        require(sha(path)==entry["sha256"],f"Derived table changed: {path}")
        if name in ("seed_bridges","initial_predictions","switching_strata"):
            continue
        with path.open(encoding="utf-8",newline="") as stream:
            tables[name]=list(csv.DictReader(stream))
        require(len(tables[name])==entry["records"],f"Derived table row count changed: {path}")
    for file,text in (("REPORT.md",report(tables,study,science,git)),("causal_limitations.md",LIMITS)):
        with (OWNER/file).open("x",encoding="utf-8",newline="\n") as stream:
            stream.write(text)
    seal(MANIFESTS/"integrity_audit.json",dict(status="PASS",verified_at=now(),protected_files=science["files"],
        scientific_before_sha256=sha(MANIFESTS/"scientific_before.json"),scientific_after_sha256=sha(MANIFESTS/"scientific_after.json"),
        git_before_sha256=sha(MANIFESTS/"git_before.json"),git_start_sha256=sha(MANIFESTS/"git_provenance_start.json"),
        git_after_sha256=sha(MANIFESTS/"git_provenance_after.json"),source_sha256=sha(MANIFESTS/"source_verification.json"),
        n_native_rollouts_launched=0,n_training_runs=0))
    hashes={p.relative_to(OWNER).as_posix():sha(p) for p in sorted(OWNER.rglob("*")) if p.is_file()}
    seal(OWNER/"complete.json",dict(status="complete",mode="read-only archived reward loss attribution",
        audited_native_episodes=420000,audited_decisions=5177698,matched_seeds=60000,new_native_rollouts=0,
        protected_scientific_files=science["files"],source_receipt_sha256=source["benchmark_receipt_sha256"],
        original_primary_comparisons_reproduced=24,original_global_seed_history=source["original_global_seed_history"],
        artifacts_sha256=hashes,completed_at_utc=now()))
    print(f"[complete] archived audit sealed with {len(hashes)} verified output files",flush=True)


if __name__=="__main__":
    main()

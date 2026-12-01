"""Write the evidence matrix, data lineage, report and completion receipt."""
import re
import sys

from offline_inputs import (
    CELLS, CONTROL, DIAG, DYNAMIC, EXTERNAL, FIG, HEUR, MAN, OWNER, POLICIES, REGISTRATION, ROOT,
    SOURCES, STATS, UNAVAILABLE, read, require, rows, seal, sha, table,
)
from audit_integrity_gate import now
from verify_and_context import index


def fmt(value,digits=4):
    return f"{float(value):+.{digits}f}" if value!=UNAVAILABLE else value


def pct(value):
    return f"{100*float(value):.1f}%" if value!=UNAVAILABLE else value


def plain(value,digits=2):
    return f"{float(value):.{digits}f}" if value!=UNAVAILABLE else value


def md(headers, values):
    return "\n".join(("| "+" | ".join(headers)+" |","| "+" | ".join(["---"]*len(headers))+" |",
                      *("| "+" | ".join(str(k).replace("|","\\|") for k in row)+" |" for row in values)))


def interval(row,is_primary=True):
    name="simultaneous" if is_primary else "exploratory"
    return f"[{fmt(row[name+'_ci95_low'])}, {fmt(row[name+'_ci95_high'])}]"


def load_tables():
    return {
        "absolute":index("final_reward_comparison",("inventory","scenario","policy")),
        "relative":index("oracle_external_paired_comparisons",("inventory","scenario","comparator")),
        "bridge":index("oracle_reward_bridge",("inventory","scenario")),
        "directions":index("direction_specific_results",("inventory","scenario","initial_regime","policy")),
        "sides":index("direction_specific_paired_comparisons",("inventory","scenario","initial_regime","candidate","comparator")),
        "inv":index("inventory_at_reversals",("inventory","scenario","policy","initial_regime","turn_index","scope")),
        "component":index("paired_reward_components",("inventory","scenario","initial_regime","candidate","comparator","category")),
        "terminal":index("terminal_liquidation_analysis",("inventory","scenario","policy","initial_regime")),
        "patterns":index("matched_terminal_patterns",("inventory","scenario","initial_regime","pattern")),
        "order":index("passive_aggressive_analysis",("inventory","scenario","policy","initial_regime")),
        "prior":index("prior_controlled_stationary_dynamic_contrasts",("inventory","policy","initial_regime")),
        "st_external":index("external_stationary_dynamic_behavior",("inventory","scenario","policy","initial_regime","category")),
        "st_models":index("stationary_reference_behavior",("inventory","policy","initial_regime")),
    }


def write_matrix():
    candidates=[
     ("Reward-accounting inconsistency","Same warmed bid by Dynamic seed, integer proceeds and completed parent reconcile.",
      "No evidence of a policy-specific reference, unpriced terminal leg, duplicate external fill, or artificial terminal liquidity.",
      "540,000 final archived episodes, zero integral proceeds errors and zero volume errors.","CONTRADICTED"),
     ("Premature execution","On SELL starts, both A15 and Oracle sold almost the entire parent well before the first turn. TWAP kept inventory into the next segment.",
      "On BUY starts F and Oracle often waited too long. Some earlier Oracle completions beat TWAP, and Strategic60 S1 TWAP post-turn fills were lower-priced than early Oracle fills.",
      "Strategic60 SELL Oracle completed before the first turn in 95.5–99.5% of seeds; the TWAP parent fraction then remaining was 86.6–93.8%.","STRONGLY SUPPORTED ASSOCIATION"),
     ("Excessive aggressive execution","Strategic60 Oracle used 57.30–59.57 regular market lots. Replacing its negative arithmetic contribution with the TWAP contribution accounts for most of the positive gross differences.",
      "Oracle regular aggressive reward was positive in Strategic20 S1, and passive SL lost to Oracle in every Strategic60 condition.",
      "Strategic60 avoided aggressive contribution +1.1620 to +1.5573; net TWAP advantage +0.1970 to +0.7253 per initial lot.","STRONGLY SUPPORTED ASSOCIATION"),
     ("Insufficient passive-order persistence","SL and TWAP keep orders at original prices across reversals. Both realized more cross-turn passive lots than Oracle realized ordinary passive lots of any age in all six cells.",
      "SL loses to Oracle at 60 lots. Native RL retains unchanged allocations when possible, including some fills across turns. Exact RL single-order histories are absent.",
      "Strategic20 SL cross-turn fills 4.13–9.54 lots; Oracle total passive volume 3.08–3.85 lots. The passive contribution explains the Strategic20 SL gap in the account.","STRONGLY SUPPORTED ASSOCIATION"),
     ("Terminal liquidation incentives","The shared native terminal sweep makes delayed liquidation feasible at realized late prices and costs depend on remaining depth and size.",
      "TWAP's terminal contribution was below Oracle's in all six cells. Native liquidation uses the ordinary book, including multi-level slippage.",
      "TWAP minus Oracle terminal contribution −0.931 to −0.195 ticks per initial lot; observed terminal sweeps crossed as many as seven bid levels.","PARTIALLY SUPPORTED"),
     ("Favorable late price opportunities","After SELL→BUY, the independent order-free S1 probe recovers relative to Stationary. S4 and S5 SELL-start TWAP can execute more at improved observed prices.",
      "BUY→SELL often ends a favorable opportunity. The strict favorable-at/after-120s pattern is uncommon and price paths depend on policy.",
      "Prior no-parent-order SELL start midpoint at 90s is −0.903 in E3 versus −1.944 in E1 relative to warmed bid. Strict late-price pattern 0–264 of 10,000 seeds per cell.","PARTIALLY SUPPORTED"),
     ("Frozen expert distribution shift","Post-turn inventory, cumulative drift, resting inventory and desired market fractions differ from the same-expert Stationary reference.",
      "Before-turn S1 inputs are compatible with persistent training setup. Exact raw training support and shifts on a common counterfactual LOB are unavailable.",
      "Strategic20 S1 Oracle A after F at 90–135s has mean remaining fraction 48.1%, compared with 9.4% for late active Stationary A; the reference has 21 surviving seeds.","STRONGLY SUPPORTED ASSOCIATION"),
     ("Current-regime routing limitation","Oracle matches every true pre-action regime and shares the original F/A policies. Its choices act on the present direction and cannot change the trained action mapping.",
      "Oracle exceeded each fixed RL expert in mean in all cells. The evidence establishes the scope of this router, while the value of explicit persistence or alternative routing remains unidentified.",
      "Oracle minus TWAP was −0.1658 to −0.7253 with all simultaneous intervals below zero.","VERIFIED MECHANISM"),
     ("Classifier errors","Oracle exceeds DualClock in all six original matched cells. Wrong specialist selections remain common after reversals.",
      "Perfect current-regime routing still trails TWAP and the strongest external in every cell. Recognition cannot explain the residual Oracle gap.",
      "Oracle minus DualClock +0.0895 to +0.1946. Static and Temporal errors do not enter the Oracle execution path.","PARTIALLY SUPPORTED"),
     ("Dynamic schedule construction","The controlled E1/E3 comparison isolates addition of the S1 reversal at the same 15s clock. Final S4/S5 scheduled prefixes match by seed.",
      "No measured difference in pressure, warmup or reward code across policies. Controlled external reruns across regimes are unavailable; schedule and subsequent path effects cannot be separated from each other.",
      "Historical E3−E1 Oracle −1.4354 and −1.5397 ticks/lot, with preserved simultaneous CIs wholly below zero.","VERIFIED MECHANISM"),
    ]
    table("root_cause_evidence_matrix.csv",(
        dict(hypothesis=h,evidence_supporting=a,evidence_contradicting=b,quantified_effect_or_association=c,status=s)
        for h,a,b,c,s in candidates))
    return candidates


def lineage():
    tape="regime_market_runs/dynamic_dual_clock_final_10k_v1/decisions/*.npz"
    hev="regime_market_runs/external_baseline_final_10k_v1/episodes/execution_archives/*.sqlite3"
    cols={
      "reward":"episodes.reward, reference_bid, fills.{lots,price,time,mode,liquidation}; SQL summary_json.native_reward, reward_ticks, reference_bid and trace.fills indexes 3–10",
      "timing":"episodes.completion_seconds, decisions.{time,volume_before}, events.effective_seconds, fills.{time,lots}; SQL calls, boundaries, realized_reversals and trace.fills",
      "request":"decisions.action, decisions.expert, expert_observations columns 2,4,22; order_requests.{time,kind,lots,price,order_id}; SQL calls.requests, fills.resting_order_id",
      "state":"expert_observations (columns documented below), decisions.{buy,time,expert,action,recent_reversal}, episodes.{first_decision,decisions,policy}",
    }
    mapping={}
    def add(names,src,fields,filter_rule,script):
        for name in names:
            mapping[name]=dict(source=src,columns=fields,filter_rule=filter_rule,calculation="scripts/"+script)
    add(["final_reward_comparison.csv","oracle_external_paired_comparisons.csv","secondary_paired_differences.csv",
         "oracle_reward_bridge.csv","oracle_primary_bootstrap.json"],[tape,hev],cols["reward"],
        "exact final Dynamic seed x inventory x S1/S4/S5 x policy; 18 primary paired Oracle contrasts; shared whole-seed draws",
        "analyze_execution.py")
    add(["direction_specific_results.csv","direction_specific_paired_comparisons.csv"],[tape,hev],cols["reward"]+
        "; initial_buy / summary_json.initial_regime","same seed, group by common initial direction; subgroup bootstrap is exploratory","analyze_execution.py")
    add(["reward_decomposition.csv","paired_reward_components.csv","terminal_liquidation_analysis.csv",
         "matched_terminal_patterns.csv","stationary_external_fill_components.csv"],[tape,hev],cols["reward"]+"; "+cols["timing"],
        "split by ordinary passive, ordinary market and terminal. Price denominators are component lots. Terminal patterns use prespecified signed gaps.",
        "analyze_execution.py")
    add(["execution_timing.csv","inventory_at_reversals.csv","actual_regime_segments.csv"],[tape,hev],cols["timing"],
        "all matched episodes or explicitly conditional live subset. Censored after completion. Anonymous RL passive turn ties bounded.",
        "analyze_execution.py")
    add(["passive_aggressive_analysis.csv","specialist_cancel_analysis.csv"],[tape,hev],cols["request"]+"; "+cols["reward"],
        "regular orders separated from terminal requests, native switch strata only when outstanding lots positive, no inferred RL resting IDs",
        "analyze_execution.py")
    add(["persistent_passive_reward.csv","persistent_passive_submission_and_fill_times.csv"],[hev],
        "trace.calls.requests, fills.resting_id and aggressor, realized_reversals and reference_bid",
        "SL and TWAP Dynamic only, monotone-ID feasible submit intervals, actual reversal between submit and fill; signed-tick bounds",
        "measure_persistence.py")
    add(["regular_aggressive_price_vs_quotes.csv"],[tape,hev],
        "priced market fill price and lots, original decision-time quote from expert_observations [2,4] and reference_bid or SQL calls",
        "only regular aggressive fills with fill timestamp equal to execution call; lot-weighted offset to bid, ask or midpoint",
        "quote_slippage.py")
    add(["state_distribution_comparison.csv","native_decision_quote_paths.csv"],[tape,"regime_market_runs/stationary_dynamic_reward_root_cause_audit_v1/decisions/audit_*_E[13]_*.npz"],
        cols["state"]+"; prior native_observations","active 15s boundaries. State comparison takes one per-episode average per group/bin, quote table observes only survivors",
        "state_history.py")
    add(["prior_market_only_price_paths.csv"],["regime_market_runs/stationary_dynamic_reward_root_cause_audit_v1/diagnostics/market_only_paths.csv"],
        "bid,ask,mid,bid_depth_5,ask_depth_5,original_reference_bid,native_pre_action_seconds,initial_regime","only E1/E3 prior no-parent-order observations",
        "state_history.py")
    add(["prior_controlled_stationary_dynamic_contrasts.csv"],["regime_market_runs/stationary_dynamic_reward_root_cause_audit_v1/statistics/factorial_reward_contrasts.csv"],
        "mean, sample_sd, simultaneous_ci95_low, simultaneous_ci95_high; contrast,policy,inventory","locked contrast E3−E1 only; prior interval preserved",
        "state_history.py")
    add(["stationary_reference_behavior.csv"],["regime_market_runs/strategic*_10k_reproduction_postmigration_v1/{episodes.csv,steps.csv,rollouts.sqlite3}"],
        "episode reward, completion_time, passive_fill_share, native_direction, step action","authoritative reproduced seed records counted once, split by policy and starting direction",
        "state_history.py")
    add(["prior_controlled_reversal_readback.csv"],["regime_market_runs/stationary_dynamic_reward_root_cause_audit_v1/decisions/audit_*_E[13]_*.npz"],
        "episodes, native_observations, decisions.action, reference_bid, priced fills","512 matched seeds per inventory; 15s E1 versus E3, excluded from final estimate",
        "verify_and_context.py")
    add(["external_stationary_dynamic_behavior.csv"],["statistics/reward_decomposition.csv","statistics/stationary_external_fill_components.csv"],
        "means per component, total reward, component lots, subgroup n","unmatched Stationary/Dynamic final cohorts by separately labeled starting direction",
        "verify_and_context.py")
    add(["dynamic_s4_s5_prefix_check.csv"],[tape,hev],"segment_lots, segment_ticks, pre_turn_remaining and its lower bound derived from fills/events",
        "same policy, seed and inventory at common first Strategic event t=36","verify_and_context.py")
    add(["representative_seed_selection.csv","representative_trajectory_events.csv","heuristic_order_call_quote_paths.csv"],
        [tape,hev],cols["reward"]+"; "+cols["timing"]+"; "+cols["state"]+" and native order requests",
        "S1 exact signed median within predeclared groups; actual recorded quotes only; arithmetic paths stop at own completion",
        "plot_and_examples.py")
    add(["root_cause_evidence_matrix.csv"],["statistics/*"],"comparison estimates and directional timing/action evidence described in the report",
        "evidence strength depends on whether the mechanism was isolated, directly inspected or observed across endogenous paths",
        "write_report.py")
    seal(MAN/"data_lineage.json",dict(status="PASS",tables_and_group_definitions=mapping,
         unit="native price ticks per initial lot, seconds, integer lots",
         native_observation_indices={"elapsed_fraction":0,"remaining_fraction":1,"bid_drift_over_10":2,
           "mid_drift_over_10":3,"spread_over_10":4,"book_imbalance":5,"normalized_bid_depth":"6:11",
           "normalized_ask_depth":"11:16","own_ladder_fraction":"16:21","outside_ladder_fraction":21,
           "unposted_fraction":22,"parent_lot_level_and_queue_encodings":"23:23+Q, 23+Q:23+2Q",
           "market_limit_cancel_imbalances_and_short_mid_drift":"last four"},
         directions="all final policies match on seed, initial direction and warmed reference bid; realized path endogenous",
         optional_fields="NOT AVAILABLE indicates no archive support or no eligible observations. Diagnostic terminal-free reward is only an arithmetic component."))


def generate(t,mat):
    abs0=t["absolute"]
    absolute=md(("Condition",*POLICIES),(
        (f"Strategic{q} {s}",*(f"{fmt(abs0[str(q),s,p]['mean_reward'])} ± {plain(abs0[str(q),s,p]['sample_sd'],4)}"
          for p in POLICIES)) for q,s in CELLS))
    contrast=md(("Condition","External","Oracle − external","Simultaneous 95% CI","Win / tie / loss","Direction"),(
        (f"Strategic{q} {s}",p,fmt(r["mean_paired_difference"]),interval(r),
         " / ".join(pct(r[k]) for k in ("win_rate","tie_rate","loss_rate")),r["conclusion"])
          for q,s in CELLS for p in HEUR for r in (t["relative"][str(q),s,p],)))
    bridge0=md(("Condition","Leading external","DualClock − external","DualClock − Oracle","External − Oracle"),(
        (f"Strategic{q} {s}",r["strongest_external"],fmt(-float(r["external_minus_MoE"])),
         fmt(-float(r["Oracle_minus_MoE"])),fmt(r["external_minus_Oracle"]))
        for q,s in CELLS for r in (t["bridge"][str(q),s],)))
    subgroup=md(("Condition","Start","N",*POLICIES),(
        (f"Strategic{q} {s}",side,t["directions"][str(q),s,side,"Oracle15"]["n"],
         *(fmt(t["directions"][str(q),s,side,p]["mean_reward"]) for p in POLICIES))
        for q,s in CELLS for side in ("BUY","SELL")))
    subgroup_cis=md(("Condition","Start","Oracle − SL","Oracle − TWAP","DualClock − TWAP"),(
        (f"Strategic{q} {s}",side,*(f"{fmt(r['mean_paired_difference'])} {interval(r,False)}"
          for r in (t["sides"][str(q),s,side,"Oracle15","SL"],t["sides"][str(q),s,side,"Oracle15","TWAP"],
                    t["sides"][str(q),s,side,"DualClock MoE","TWAP"])))
        for q,s in CELLS for side in ("BUY","SELL")))
    qty=md(("Condition","Start","F15","A15","Oracle15","DualClock","SL","TWAP","Oracle completed before turn"),(
        (f"Strategic{q} {s}",side,*(pct(t["inv"][str(q),s,p,side,"1","all_matched"]["mean_remaining_parent_frac"])
             for p in ("F15","A15","Oracle15","DualClock MoE","SL","TWAP")),
             pct(t["inv"][str(q),s,"Oracle15",side,"1","all_matched"]["completed_strictly_before_rate"]))
        for q,s in CELLS for side in ("BUY","SELL")))
    comps=md(("Condition","External","Passive","Regular aggressive","Terminal","Total"),(
        (f"Strategic{q} {s}",p,*(fmt(v) for v in z),fmt(sum(z)))
        for q,s in CELLS for p in ("SL","TWAP")
        for z in ([float(t["component"][str(q),s,"ALL",p,"Oracle15",c]["mean_paired_difference"])
                   for c in ("regular_passive","regular_aggressive","terminal")],)))
    terminal0=md(("Condition","Policy","Liquidated","Mean lots","Median lots","Terminal VWAP vs reset bid","Terminal reward"),(
        (f"Strategic{q} {s}",p,pct(v["liquidation_rate"]),plain(v["mean"]),plain(v["median"]),
         fmt(v["terminal_fill_vwap_relative_to_each_reference"]),fmt(v["mean_terminal_reward_contribution"]))
        for q,s in CELLS for p in ("Oracle15","TWAP")
        for v in (t["terminal"][str(q),s,p,"ALL"],)))
    prior=md(("Inventory","Policy","E3 − E1","Archived simultaneous 95% CI"),(
        (q,p,fmt(r["mean"]),f"[{fmt(r['simultaneous_ci95_low'])}, {fmt(r['simultaneous_ci95_high'])}]")
        for q in ("20","60") for p in ("G","F","A","Oracle-Immediate")
        for r in (t["prior"][q,p,"ALL"],)))
    rep=md(("Condition","Group","Seed","Oracle − TWAP","Plot"),(
        (f"Strategic{r['inventory']} {r['scenario']}",r["role"],r["seed"],fmt(r["selected_oracle_minus_twap"]),
         f"[SVG](figures/matched_trajectory_{r['example_id']}.svg)")
        for r in rows(STATS/"representative_seed_selection.csv")))
    a=read(DIAG/"reward_reconstruction.json")
    ins=read(MAN/"integrity_audit.json")
    independent=read(DIAG/"independent_analysis_readback.json")
    residuals=sum(v["nonzero_float_residuals"] for v in a["stats_by_policy_cell"].values())
    max_res=max(v["max_abs_residual"] for v in a["stats_by_policy_cell"].values())
    psp=index("persistent_passive_reward",("inventory","scenario","policy","initial_regime"))
    sl_phase=[float(psp["20",s,"SL","ALL"]["reward_per_parent_low"]) for s in ("S1","S4","S5")]
    twap_phase60=[float(psp["60",s,"TWAP","ALL"]["reward_per_parent_low"]) for s in ("S1","S4","S5")]
    st_key=([t["st_external"][str(q),"S1",p,"SELL","terminal"] for q,p in ((20,"SL"),(60,"TWAP"))])
    evidence=md(("Hypothesis","Supporting evidence","Contradicting or limiting evidence","Quantified evidence","Status"),mat)
    report=f"""# Dynamic execution underperformance audit

## A. Executive diagnosis

**Perfect current-regime recognition improves the frozen expert mixture, but it leaves the execution behavior that matters most for this comparison.** Oracle15 beat G15, F15 and A15 by mean reward in every final Dynamic cell. It still trailed native limit-order TWAP in all six cells by **0.1658–0.7253 native ticks per initial lot**. Every simultaneous interval was below zero. The highest-mean external baseline also beat Oracle in every cell. [Paired estimates](statistics/oracle_external_paired_comparisons.csv) · [Fixed-expert comparisons](statistics/secondary_paired_differences.csv)

- **Strategic20.** Regular passive fills distinguish SL from Oracle. SL earned **0.8889–1.1411** more ticks per initial lot from these fills and placed one order that could persist through a turn. Its total advantage was **0.6971–1.2682**, even after its larger terminal costs. On BUY starts, Oracle held nearly the whole parent through the first favorable segment while SL was already filling at the ask. On SELL starts, Oracle had little inventory left for the subsequent BUY segment. [Reward components](statistics/paired_reward_components.csv) · [Starting-direction exposure](statistics/inventory_at_reversals.csv)
- **Strategic60.** Oracle sold **57.30–59.57 of 60 lots** in regular market orders on average. On SELL starts it completed before the first turn in **95.5–99.5%** of episodes, while TWAP retained **86.6–93.8%** of the parent. TWAP's advantage shows up mainly in avoiding Oracle's negative regular aggressive contribution. TWAP paid more in terminal liquidation in every cell. SL also avoided aggressive orders but lost to Oracle in all three Strategic60 cells, which limits a general explanation based on passivity alone. [Execution mix](statistics/passive_aggressive_analysis.csv) · [Terminal accounting](statistics/terminal_liquidation_analysis.csv)

These are observed differences between complete execution policies. The archives establish where the reward gaps accrue and show which orders persist. They cannot identify how much reward Oracle would recover from changing a single behavior. [Evidence matrix](statistics/root_cause_evidence_matrix.csv)

## B. Benchmark and reward-accounting verification

The final Dynamic join has 10,000 identical seeds per cell, including across inventories and scenarios. All eight policies share the warmed reference bid and initial direction for each seed. There are 5,010 BUY starts and 4,990 SELL starts per cell. Observation and execution occur at native 15-second boundaries with the 150-second horizon, 15-second warmup and unchanged market pressure. The StrategicAgent submits one market lot and two limit lots on its original three-second cadence. The compatibility validation demonstrated matching market transitions, including the observation normalization side effect, for fixed identical orders. The actual later paths may differ because the strategies send different orders. The Stationary reproductions were counted once. Final Stationary and Dynamic cohorts and the older experimental pilots remain separate. [Sealed source identities](manifests/source_artifact_identity.json) · [SL/TWAP compatibility](../external_baseline_sl_twap_adapter_v1/REPORT.md) · [POV compatibility](../external_baseline_pov_v1/REPORT.md) · [Validated Dynamic market parameters](../dynamic_dual_clock_final_10k_v1/manifests/configuration_manifest.json)

All eight policies use the same native ExecutionAgent accounting. RL initializes the reference bid in its first observation. SL, TWAP and POV initialize it in the first execution call, including POV's no-op. A market fill is credited at its realized cash proceeds, and passive fills use the resting price times the matched lots. Partial fills reduce remaining volume by the realized amount and reduce outstanding lots for passive fills. Dividing signed proceeds relative to the warmed bid by the initial parent makes one unit a native price tick per initial lot. [Reference and account updates](../../simulation/agents.py#L617) · [SL and TWAP reset](../../simulation/agents.py#L765) · [RL reference initialization](../../simulation/agents.py#L1056) · [Frozen POV action](../external_baseline_pov_v1/src/pov_agent.py)

For every priced main tape used here, the reconstruction was **sum of fill lots × (fill price − initial bid) divided by initial lots**. The 300,000 Dynamic RL episodes, 180,000 Dynamic external episodes and 60,000 Stationary external episodes yielded **{a['aggregate_priced_legs']:,}** priced parent legs. There were zero integer-proceeds mismatches and zero inventory mismatches. {residuals:,} episode floats differed from the exact ratio only at rounding precision. The largest absolute residual was **{max_res:.2e}** and zero residuals exceeded 1e-10. The independent historical readback also reconciled {independent['controlled_E1_E3_archived_episodes']:,} controlled E1/E3 episodes on {independent['controlled_E1_E3_archived_priced_legs']:,} legs. The legacy final Stationary G/F/A and router tapes store step rewards and action metadata without the underlying priced legs. [Reward reconstruction by source and cell](diagnostics/reward_reconstruction.json) · [Independent arithmetic](diagnostics/independent_analysis_readback.json)

At the terminal horizon all strategies that still hold inventory use the same routine. It cancels the parent's outstanding orders and sells the remaining quantity against bids actually in the book. Matching walks existing price levels and reports the filled amount, including partial fills if depth is insufficient. There is no special terminal price or terminal-only liquidity insertion. The usual background agent can place fallback orders when the book is thin under its native rules, including before the horizon. Execution priority 0 comes before Noise priority 1 and Strategic priority 2, and completion breaks the transition loop. All observed episodes settled the entire parent. The tape records sweeps across up to seven bid price levels. This marketable finish gives the policies a common way to carry exposure late at the cost of uncertain prices and depth. The data contradict an accounting artifact in favor of SL or TWAP. [Residual routine](../../simulation/agents.py#L698) · [Native matching](../../limit_order_book/limit_order_book.py#L389) · [Event loop](../../simulation/market_gym.py#L215) · [Native priorities](../../config/config.py#L61)

## C. Oracle versus external baseline performance

### Final Dynamic rewards

Mean ± sample SD in native ticks per initial parent lot. Each cell and policy has 10,000 episodes.

{absolute}

### Oracle paired comparisons

The 18 new contrasts comprise one family. The centered maximum absolute standardized statistic uses 20,000 whole-seed bootstrap draws. Each draw applies the same multiplicities across all policies, inventories and schedules. Wins, ties and losses use exact signed integer proceeds before normalization. [Bootstrap settings and vector](statistics/oracle_primary_bootstrap.json) · [Registered contrasts](manifests/analysis_registration.json)

{contrast}

The leading external baseline is chosen descriptively by the largest observed mean. In each matched seed, external minus DualClock equals external minus Oracle plus Oracle minus DualClock. The identity is arithmetic. A change in routing also changes execution and the later market path, so neither term identifies the cause of the gap.

{bridge0}

Oracle used the same frozen F/A policies throughout. At all **{a['archived_decisions']['Oracle15']:,}** archived 15s boundaries it selected F for the true BUY direction and A for SELL. Its rule uses the current direction. DualClock kept its existing causal history and boundary scores. Its Temporal boundary mismatch rate after a processed turn was 24.1–30.0% across the six cells. Oracle's observed reward gain over DualClock was 0.0895–0.1946, smaller than the residual against the leading external in every cell. Future-regime awareness and best-expert selection remain open questions. [Oracle selection code](../dynamic_dual_clock_pilot_v1/code/dc_native.py#L100) · [Frozen final route](../dynamic_dual_clock_final_10k_v1/code/df_native.py) · [Sealed routing accuracy](../dynamic_dual_clock_final_10k_v1/statistics/routing_accuracy.csv)

## D. Direction-specific execution behavior

The intended sequences are BUY→SELL and SELL→BUY for S1, BUY→SELL→BUY and SELL→BUY→SELL for S4, and BUY→SELL→BUY→SELL and SELL→BUY→SELL→BUY for S5. Turns are realized only while the parent remains active. The table gives mean native reward by starting direction. [All direction outcomes with completion, passive share and terminal lots](statistics/direction_specific_results.csv)

{subgroup}

These 95% whole-seed intervals are exploratory and marginal within starting direction. The primary simultaneous family is the pooled analysis above.

{subgroup_cis}

**SELL starts.** Strategic60 Oracle executed almost all of the parent before SELL→BUY, consistent with its initial A15 selection. In S4 the mean first-segment Oracle price was **−1.602 ticks versus its warmed bid**. TWAP still held 93.8% and its realized second-segment fills averaged **+0.084** versus its own warmed bid. Strategic20 S4 has the same timing pattern with different realized prices. Its Oracle pre-turn average fill was −0.534 versus its bid and TWAP's second-segment average was +0.804. S1 Strategic60 is a counterexample to a universal price recovery explanation. TWAP's second-segment fill average was −1.693, below Oracle's pre-turn −1.603, and its full-episode advantage was +0.0951 in the SELL-start subgroup. SL lost to Oracle on Strategic60 SELL starts in every schedule. [Segment-level price, volume and reward](statistics/actual_regime_segments.csv)

**BUY starts.** Oracle and F15 held 99.8–99.9% in Strategic20 and 94.4–99.0% in Strategic60 at the first turn. In Strategic20 S1, SL filled 99.3% before the turn in the unconditional fill partition and the ordinary first-segment price averaged +1.143 ticks. Oracle's first segment contributed +0.001 and its next segment contributed +0.391. Thus the shortfall in this cell includes foregoing favorable passive fills during the initial BUY segment. In Strategic60 S4, Oracle realized only +0.010 reward before the turn and −1.507 in the next segment. TWAP realized +0.226 and +0.030, respectively, then lost part of the gain later. This supports delayed monetization of the initial BUY segment. The Strategic20 S1 counterexample shows that post-turn Oracle prices and contributions need not be negative. [Native segment accounting](statistics/actual_regime_segments.csv) · [Conditional reward contrasts](statistics/direction_specific_paired_comparisons.csv)

## E. Reward decomposition

The table shows **external minus Oracle**. Signed realized proceeds are split into ordinary passive, ordinary aggressive and t=150 terminal fills. They reconcile to the full award. An absent component contributes zero to the award. Its price is undefined. The component price uses pooled matched lots as the denominator and excludes zero-volume episodes from the price denominator. Totals and contribution means include all matched episodes. The component table includes the corresponding comparisons against DualClock, volume-weighted execution prices, and a symmetric quantity/price product split. [All policy components](statistics/reward_decomposition.csv) · [Paired components and volume/price split](statistics/paired_reward_components.csv)

{comps}

Strategic20 SL's positive passive term exceeds its net advantage in all three schedules. Strategic20 S1 Oracle's ordinary market contribution was actually **+0.0374**, so avoiding negative ordinary market proceeds cannot account for SL's S1 advantage. For Strategic60 the largest positive difference in the TWAP bridge is the **+1.1620 to +1.5573** contribution from the absence of Oracle's regular market fills. TWAP's exact ordinary passive contributions relative to Oracle range from −0.0522 to +0.0485. This can happen despite much greater passive execution volume because price offsets may be negative. The bridge supplies realized reward differences between full order paths. Component sums are accounting. The signed partial sum obtained by excluding terminal fills is a timing diagnostic for an incompletely executed parent. [Reward component figure](figures/paired_reward_decomposition.svg)

## F. Inventory timing and reversal exposure

The first-turn table gives unconditional mean remaining parent fractions. It assigns zero inventory to episodes that already completed. The full tables give time to 25%, 50%, 75%, and 90%, completion distributions, all scheduled turns, realized turns, and subsequent fills. Each turn has unconditional, still-holding and realized-event views. The still-holding comparison conditions on a policy outcome and may select different episodes for each strategy. [Milestones and natural completion](statistics/execution_timing.csv) · [All scheduled and realized exposures](statistics/inventory_at_reversals.csv)

{qty}

Schedule, realized direction, and subsequent observation are distinct. A turn happens only when its Strategic event is processed. At t=75 the native action precedes that event. The next opportunity to react is t=90 if inventory remains. The off-boundary turns at t=36, 111 and 114 can first enter a decision at 45, 120 and 120, respectively, when there is a next valid decision. A heuristic compatibility marker after a turn does not indicate regime recognition. For ambiguous passive fills at exactly the turn timestamp, RL tapes omit the aggressor ID. Central estimates put those lots after the turn, and the table also gives the immediately-before lower bound. Every identifiably timed market fill at a tied action precedes the turn. [Inventory exposure figure](figures/inventory_exposure_by_initial_direction.svg) · [Event priority and direction](../../regimemoe/environments/dynamic/dynamic_strategic.py#L139)

## G. Passive-order behavior and execution aggressiveness

SL places its full parent once at the ask. TWAP places the first slice at the ask and later slices at best bid plus one tick. It does not withdraw older slices on subsequent decisions. For those two strategies, priced fills retain resting IDs and the audit links them to request time with monotone IDs, price, quantity and terminal cancel constraints. The resting duration per filled SL lot was 46.2–54.2 seconds for Strategic20 and 47.3–57.6 seconds for Strategic60 across scenarios. For TWAP the corresponding ranges were 15.5–19.5 and 17.7–19.3 seconds. The cross-turn passive fills in the external tapes exceed **all** Oracle passive fills by count of lots in every cell. For example, Strategic60 S5 TWAP filled **16.11 lots** resting since before an actual turn, whereas Oracle filled **0.57 passive lots** of any age. The RL source tapes support some provable persistence between a turn and the next decision. Their missing resting IDs prevent reporting exact RL order-level fill probabilities or lifetimes. [Passive order counts, matched ages and persistence](statistics/passive_aggressive_analysis.csv) · [Native SL and TWAP rules](../../simulation/agents.py#L765)

Cross-turn resting fills contributed **{fmt(min(sl_phase))} to {fmt(max(sl_phase))}** native ticks per initial lot to Strategic20 SL across schedules. For Strategic60 TWAP the corresponding range was **{fmt(min(twap_phase60))} to {fmt(max(twap_phase60))}**. The exact assigned contribution is reported when the low and high bounds agree. This quantity values the realized passive lots at their original prices relative to the reference bid. It can be negative even when a persistent order provides liquidity. [Signed persistent-order contribution](statistics/persistent_passive_reward.csv) · [Submit and fill time disaggregation](statistics/persistent_passive_submission_and_fill_times.csv)

The native RL action specifies target fractions for the market, five limit levels and inactive inventory. It rounds to integer lots, cancels orders outside the current ladder or above the target on a level, and places new orders for deficits. A switch supplies a different action vector to the same account. It has no dedicated flush. With resting inventory, Strategic20 S1 Oracle issued a cancel on **99.5%** of switch decisions and **66.1%** of retain decisions. Strategic60 S1 had **100.0%** and **94.2%**, respectively. Already-live orders therefore face considerable turnover even without a switch. A cancel plus a limit placement at the same timestamp does not establish which order was repriced. The decision tables report submitted market and limit lots, cancellation counts, and regular realized volumes separately. [Native action-to-order code](../../simulation/agents.py#L961) · [Switch-associated cancellations](statistics/specialist_cancel_analysis.csv)

The Stationary historical steps preserve the actor fractions and the realized passive share. For Strategic60 F, the mean action fraction targeting market orders rose from **16.0%** in Stationary to **22.1%** in Dynamic S1, while its passive share fell from **26.7%** to **6.0%**. Strategic60 A's intended market fractions were **47.2%** and **47.7%**, with passive shares **5.1%** and **4.5%**. A different distribution of F/G inputs and selection of an already aggressive A can both contribute. The recordings cannot isolate passive fill probability from order placement and cancellation. All regular aggressive Dynamic fills can be priced against the bid, ask and midpoint of the simultaneous pre-action quote. Most asynchronous passive fills lack a full contemporaneous quote. [Stationary actor fractions](statistics/stationary_reference_behavior.csv) · [Dynamic orders](statistics/passive_aggressive_analysis.csv) · [Matched aggressive prices and quotes](statistics/regular_aggressive_price_vs_quotes.csv)

## H. Terminal liquidation and market opportunities

{terminal0}

TWAP's mean terminal reward contribution was lower than Oracle's in all six conditions. It still beat Oracle while liquidating more lots in **40.95–83.91% of all matched episodes**, depending on the cell. Conversely, Oracle won while completing earlier in **10.80–36.24%**. The registered ordinary-passive contribution screen explains over half of the episode advantage in 680–5,904 of the 10,000 seeds per cell. The strict screen for a majority late contribution and a higher observed late per-lot price for TWAP, both policies having fills from 120s onward, holds in 0–264 seeds per cell. These overlapping accounting screens give no matched waiting counterfactual. Residual quantiles, conditional terminal means and comparisons with earlier regular VWAP appear in the full tables. [Matched terminal patterns](statistics/matched_terminal_patterns.csv) · [Liquidation and depth costs](statistics/terminal_liquidation_analysis.csv)

The original Dynamic class changes only the StrategicAgent direction at the requested native event. It uses the same initialization, noise flows, cadence and order sizes and does not reset the LOB, inventory or open orders. Before their common first turn at 36s, all 160,000 same-seed policy pairs in S4/S5 match in inventory and classified fill lots and proceeds. The archived no-parent-order S1 probe separately shows a price reversal opportunity. After a SELL start its mean midpoint relative to the warmed bid rose from **−1.778 at 75s** to **−0.903 at 90s**, while the persistent SELL path moved to **−1.944**. On a BUY start the midpoint at 90s was **+1.946** following the SELL turn versus **+3.143** under persistence. Quote paths are policy-dependent after execution. Final RL diagnostics retain live pre-action bids, asks, midpoints, spread, normalized depth and native lookback imbalance. Heuristic quotes are available only at recorded order calls. The combined tapes lack a complete policy-independent market path and all-agent order flow. Native market imbalance can include the policy's own orders. [Prior order-free price paths](statistics/prior_market_only_price_paths.csv) · [Live RL quotes and features](statistics/native_decision_quote_paths.csv) · [Live heuristic calls](statistics/heuristic_order_call_quote_paths.csv) · [S4/S5 prefix verification](statistics/dynamic_s4_s5_prefix_check.csv)

### Archived matched trajectories

Within each registered S1 subgroup, the seed closest to the subgroup's median Oracle−TWAP reward was selected. Ties use the lowest seed. The plots end each policy at its own completion and show only recorded quotes. G15, Oracle15 and DualClock trajectories include active experts. SL and TWAP have no expert choice. Figure data retain the quantity and price of each filled leg, actual reversals, remaining inventory, available resting-lot snapshots and terminal flags. These examples illustrate, rather than estimate, the effects measured in the full sample. [Exact selection rules and counts](statistics/representative_seed_selection.csv) · [Trajectory data](statistics/representative_trajectory_events.csv)

{rep}

## I. Frozen expert distribution shift and Stationary reconciliation

F and A were trained from the corresponding G checkpoints using complete native 150s trajectories at 15s with naturally sampled reset directions. F accepted persistent BUY and A accepted persistent SELL. The original training describes a latent direction that stays fixed even when observable order-flow features change. Dynamic uses the same native expert representation and clock. The audit compares archived inputs at matching decision-time bins and regime with equal weight per episode within each group. Quantiles, standardized mean differences and Wasserstein distances therefore describe changes in encountered states among surviving episodes. They do not treat decision rows as independent data or establish training-support bounds. The final Stationary archives hash the full observation without retaining its value, so the raw comparison uses the standalone native-15s controlled E1 evaluation. [Strategic20 training provenance](../strategic20_FA300_from_G400_seed0/run_config.json) · [Strategic60 training provenance](../strategic60_FA300_from_G400_seed0/run_config.json) · [State distributions](statistics/state_distribution_comparison.csv)

For Strategic20 S1 at 90–135s, Oracle A after F held **48.1%** of the parent on average, compared with **9.4%** for stationary A still active in SELL. Its mean cumulative midpoint drift was **−0.041** versus **−3.710** ticks. This is 5,010 Oracle seeds versus 21 Stationary survivors. Strategic60 S1 Oracle A after F retained **46.2%** in the same bin, with **zero** native E1 Stationary A survivors available as a late comparison. In Strategic20 S1 fixed F after entering BUY, the comparable inventory fraction was **31.4%** versus **100.0%** for persistent BUY F, and cumulative midpoint drift was **−1.477** versus **+3.036**. The state data show a different execution problem after a turn, including interactions with inventory and earlier expert actions. The recordings cannot separate a model error on a common LOB from selection and trajectory effects. [State comparison and supported denominators](statistics/state_distribution_comparison.csv) · [Archive coverage](diagnostics/state_archive_coverage.json)

The separate controlled fixed-clock S1 experiment isolates adding a reversal while market and execution timing remain fixed. In the readback, native observations and actions through the pre-turn t=75 boundary match exactly, as do priced fills before t=75 and tied regular market fills. The older simultaneous intervals are preserved below. The large loss for F and smaller effect for A are consistent with the advantages and limitations of waiting for persistent favorable pressure. A retained its advantage on Stationary SELL relative to G and often finished early enough for a first turn to have little effect. These data verify the effect of this reversal intervention for the RL policies in the earlier cohort. [Paired controlled results](statistics/prior_controlled_stationary_dynamic_contrasts.csv) · [Priced E1/E3 readback](statistics/prior_controlled_reversal_readback.csv)

{prior}

In the final Stationary reference, F BUY averaged +3.2705 and +2.4504 at 20 and 60 lots while F SELL averaged −1.7032 and −2.2698. A SELL averaged −0.5994 and −1.6054 while A BUY averaged +0.3890 and −1.5231. The Stationary rewards and execution styles already favor markedly different timing by side. The descriptive Stationary-to-Dynamic comparison also changes the external returns. In Strategic20 SELL starts, SL goes from **{fmt(st_key[0]['station_mean_total'])}** in Stationary to **{fmt(st_key[0]['dynamic_mean_total'])}** in S1. Strategic60 SELL-start TWAP moves from **{fmt(st_key[1]['station_mean_total'])}** to **{fmt(st_key[1]['dynamic_mean_total'])}**. Their Stationary terminal contributions were −4.5343 and −4.4058. Persistent SELL punished waiting much more severely in these observed cohorts. Conversely, Strategic60 BUY-start TWAP went from +1.9192 in Stationary to −0.2809 in Dynamic S1. The external advantage does not come from uniformly better market outcomes after adding a reversal. [Authoritative Stationary rewards and actions](statistics/stationary_reference_behavior.csv) · [External component comparison on separate cohorts](statistics/external_stationary_dynamic_behavior.csv)

## J. Root-cause evidence matrix

{evidence}

Strategic20 evidence points first to passive execution and timing on both sides of the first turn. Strategic60 evidence points first to regular market allocation and depletion of inventory while A is active, with the strongest SELL-start shortfall in S4. The current-regime restriction and reversal effects are directly established. The independent reward impact of each execution behavior remains unresolved. [Machine-readable matrix](statistics/root_cause_evidence_matrix.csv)

## K. Recommended next step

Run one separately authorized, small matched execution-pacing test on fresh seeds. Keep the 15s policy clock, frozen experts, Oracle's true-current-regime selection, native market settings, schedules and reward fixed. Prespecify one cap on each regular market child order, redirecting the excess to inactive inventory while keeping the passive target fractions and terminal execution rule. Compare with unmodified Oracle15 on the same seeds. The Strategic60 SELL-start exposure gap and the large negative regular market contribution motivate this intervention. It tests whether limiting aggressive pacing raises realized reward and preserves inventory into the next regime. A result would identify the effect of that action transformation in the tested cells, including downstream responses to changed inventory and price paths. It would leave the independent effect of resting-order persistence open. The test would require new evaluation and no training. Nothing from this proposal was executed.

## L. Integrity and limitations

This audit started **zero simulator episodes and zero training jobs**. It made no model, strategy, router, or environment changes. All **{ins['protected_scientific_files']:,}** protected file hashes matched. The scoped Git audit checked **{ins['git_paths_verified']:,}** paths, including the existing index and branch, and found **{ins['allowed_codex_changes']}** verified snapshot changes. Frozen expert, classifier, normalizer and external implementation hashes were checked against the earlier seals. The source population excludes prior pilots from final inference, and global seed history remains unverified. Only new audit files are included in the completion receipt. [Scientific and Git integrity](manifests/integrity_audit.json) · [Source artifact identities](manifests/source_artifact_identity.json) · [Column-level provenance and rules](manifests/data_lineage.json)

Missing archive evidence includes exact final Stationary priced legs and terminal liquidations, original training-state coverage, full price paths beyond natural completion, complete passive-order identity for native RL and exact contemporaneous quotes for many asynchronous fills. A fixed baseline's realized price path cannot supply the counterfactual price for another policy. All reported paired results use original observed rewards. The available fields, censoring rules and missingness are reflected in the linked CSVs and source scripts.
"""
    with (OWNER/"REPORT.md").open("x",encoding="utf-8",newline="\n") as f:
        f.write(report)


def path_identity():
    p=read(MAN/"scientific_after.json")
    g=read(MAN/"git_provenance_after.json")
    read(MAN/"scientific_before.json")
    git_initial=read(MAN/"git_provenance_start.json")
    require(p["status"]==g["status"]==git_initial["status"]=="PASS","Scientific/Git integrity incomplete.")
    keys={"head","branch","index_sha256","status"}
    require(all(g["state"][k]==git_initial["state"][k] for k in keys),"Scoped Git provenance differs.")
    require(p["baseline_sha256"]==sha(MAN/"scientific_before.json"),"Wrong scientific before baseline.")
    require(all(not changes for d in p["changes"].values() for changes in d.values()),"Protected workspace changed.")
    # The established scoped verifier authenticates these identities independently before the report stage.
    source=read(SOURCES)
    for name,digest in source["native_source_hashes"].items():
        require(sha(ROOT/name)==digest,"Protected native source changed.")
    for ref in source["frozen_model_and_normalizer_hashes"].values():
        for name in ref["paths"]:
            require(sha(ROOT.parent/name)==ref["sha256"],"Frozen model or normalizer identity changed.")
    completion0=read(EXTERNAL/"complete.json")
    validation_roots=("external_baseline_sl_twap_adapter_v1","external_baseline_pov_v1")
    for name in validation_roots:
        s=source["receipts"][name]
        require(sha(OWNER.parent/name/"complete.json")==s["receipt_sha256"],"External adapter receipt changed.")
        for entry,digest in s["verified_entries"].items():
            if entry.startswith(("src/","frozen_config/")):
                require(sha(OWNER.parent/name/entry)==digest,"External strategy identity changed.")
    summary=dict(status="PASS",protected_scientific_files=p["files"],
        scientific_before_sha256=sha(MAN/"scientific_before.json"),scientific_after_sha256=sha(MAN/"scientific_after.json"),
        scoped_git_before_sha256=sha(MAN/"git_before.json"),scoped_git_after_sha256=sha(MAN/"git_provenance_after.json"),
        branch=g["state"]["branch"],head=g["state"]["head"],index_sha256=g["state"]["index_sha256"],
        git_paths_verified=g["files_compared"],
        allowed_codex_changes=len(g["verified_snapshots"]),zero_program_launches_for_execution_or_training=True,
        earlier_external_run_integrity=completion0["scientific_and_git_integrity"],
        source_identity_sha256=sha(SOURCES),frozen_strategies_and_models="PASS")
    seal(MAN/"integrity_audit.json",summary)


def test_links():
    report=(OWNER/"REPORT.md").read_text(encoding="utf-8")
    refs=re.findall(r"\]\(([^)]+)\)",report)
    require(all((OWNER/ref.split("#",1)[0]).is_file() for ref in refs),"Report contains an unresolved local link.")
    return len(refs)


def seal_outputs():
    verify_fig=read(DIAG/"figure_sha256.json")["figures"]
    require(len(verify_fig)==22 and all(sha(FIG/name)==digest for name,digest in verify_fig.items()),
            "Figure outputs changed after rendering.")
    mapped=read(MAN/"data_lineage.json")["tables_and_group_definitions"]
    require(all((STATS/p).is_file() for p in mapped),"A documented statistics output is missing.")
    require(len(list(rows(STATS/"oracle_external_paired_comparisons.csv")))==18,"Incomplete paired results.")
    require(read(DIAG/"independent_analysis_readback.json")["status"]=="PASS" and
            read(DIAG/"reward_reconstruction.json")["status"]=="PASS" and
            read(DIAG/"state_archive_coverage.json")["status"]=="PASS","Incomplete scientific analysis.")
    n_links=test_links()
    artifacts={p.relative_to(OWNER).as_posix():sha(p) for p in sorted(OWNER.rglob("*"))
               if p.is_file() and "runtime" not in p.relative_to(OWNER).parts}
    seal(OWNER/"complete.json",dict(status="complete",study_type="offline archival audit",simulator_episodes_started=0,
        training_jobs_started=0,dynamic_final_episodes=480000,stationary_external_priced_episodes=60000,
        controlled_archived_E1_E3_episodes=8192,main_dynamic_primary_contrasts=18,whole_seed_bootstrap_replicates=20000,
        report_local_links_checked=n_links,source_shas=sha(SOURCES),global_history="unverified",
        integrity="PASS",limited_fields=["exact final Stationary RL fill prices/terminal lots","complete external market-flow paths",
           "native RL passive fill order IDs", "full original training observations", "counterfactual paths"],
        created_at=now(),artifact_sha256=artifacts))
    print(f"[publication] Complete report and {len(artifacts)} artifact hashes sealed",flush=True)


def verify():
    d=read(OWNER/"complete.json")
    require(d["status"]=="complete" and d["simulator_episodes_started"]==0
            and d["training_jobs_started"]==0,"Wrong offline completion status.")
    for path,h in d["artifact_sha256"].items():
        candidate=(OWNER/path).resolve()
        require(candidate.is_relative_to(OWNER) and sha(candidate)==h,f"Incorrect artifact SHA-256 for {path}")
    require(test_links()==d["report_local_links_checked"],"Report links changed.")
    print(f"[verified] Offline completion receipt and {len(d['artifact_sha256'])} artifact hashes match",flush=True)


if __name__=="__main__":
    require(len(sys.argv)==2 and sys.argv[1] in {"publish","verify"},"Select publish or verify.")
    if sys.argv[1]=="verify":
        verify()
    else:
        require(not (OWNER/"complete.json").exists() and not (OWNER/"REPORT.md").exists(),"Keep the prior final audit.")
        path_identity()
        lineage()
        generate(load_tables(),write_matrix())
        seal_outputs()

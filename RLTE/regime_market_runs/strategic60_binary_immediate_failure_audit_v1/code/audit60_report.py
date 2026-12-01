
"""Write the complete Strategic60 diagnosis from the independently archived data."""
import sys

from audit60_io import ANALYSIS, OWNER, PROTOCOL, read, require
from audit60_report_data import (B, BG, BO, G, NAMES, O, OG, PERFECT, POLICIES, SCENARIOS, TWO, dif, execution, f,
                                  initial, n, outcomes, pair, pc, pick, qty, revision, table, v, window)
from audit60_report_sections import early_execution, reversal_summary, rewards_and_initial, stratified_rewards


def triples(values,fmt):
    return ", ".join(fmt(x) for x in values)


def executive():
    trials=[initial(s) for s in SCENARIOS]
    nwrong=sum(n(r,"buy_as_sell")+n(r,"sell_as_buy") for r in trials)
    buy_error=sum(n(r,"buy_as_sell") for r in trials)
    sell_error=nwrong-buy_error
    wrong=[outcomes(s,"Wrong reset",BO) for s in SCENARIOS]
    parent=[outcomes(s,"All seeds",BO) for s in SCENARIOS]
    shares=[v(a,"contribution_to_cell_mean")/v(b,"mean") for a,b in zip(wrong,parent,strict=True)]
    excess=[v(execution(s,B),"mean_filled_lots_minus_g") for s in SCENARIOS]
    correctly=[outcomes(s,"Correct reset") for s in SCENARIOS]
    perfectly=[outcomes(s,PERFECT) for s in SCENARIOS]
    exposed=[outcomes(s,TWO) for s in SCENARIOS]
    later=[dif(s,"first_action_diff_s","Correct reset") for s in SCENARIOS]
    sell=[pick("temporal_error_by_true_regime",s,true_regime="SELL") for s in SCENARIOS]
    buy=[pick("temporal_error_by_true_regime",s,true_regime="BUY") for s in SCENARIOS]
    after=[revision(s,"BUY→SELL") for s in SCENARIOS]
    mb=[v(execution(s,B),"mean_market_submitted_lots") for s in SCENARIOS]
    mg=[v(execution(s,G),"mean_market_submitted_lots") for s in SCENARIOS]
    price=[v(execution(s,B),"volume_weighted_vwap_relative_to_native_reference") for s in SCENARIOS]
    lower=[v(execution(s,G),"volume_weighted_vwap_relative_to_native_reference") for s in SCENARIOS]
    bplus=lambda x:f(x,4,True)
    return [
      "# Strategic60 Binary-Immediate failure diagnosis",
      "**Q1. Is initial regime recognition a major source of failure?** "
      f"Yes. The reset classifier was wrong on {qty(nwrong)}/30,000 seeds ({pc(nwrong/30000)}), including {qty(buy_error)} true BUYs routed to A and {qty(sell_error)} true SELLs routed to F. "
      f"Among wrong-reset seeds, the mean Binary−Oracle differences were {triples([v(x,'mean') for x in wrong],bplus)} for single, double and triple reversal. "
      f"Their seed-weighted contributions account for {triples(shares,pc)} of the corresponding full-cohort Binary−Oracle gaps. "
      "True BUY routed to A contributes more loss than true SELL routed to F in every cell. The percentages describe the observed cohorts and their subsequent trajectories.",
      "**Q2. Why did Binary sell more in the first five seconds?** "
      f"It sold {triples(excess,lambda x:f(x,3))} more lots than G across single, double and triple. "
      f"Mean initial market submissions were {min(mb):.2f}–{max(mb):.2f} lots for Binary and {min(mg):.2f}–{max(mg):.2f} for G. "
      f"Binary’s first-window VWAP was {min(price):.3f} to {max(price):.3f} price levels relative to its native reset bid, versus {min(lower):.3f} to {max(lower):.3f} for G. "
      "The priced Binary tape shows almost all first-window fills were market sells. "
      f"With correct reset assignments Binary still sold {triples([v(execution(s,B,'Correct reset'),'mean_filled_lots_minus_g') for s in SCENARIOS],lambda x:f(x,2))} more lots than G and matched Oracle’s first-window execution. "
      f"Wrong-reset cohorts sold {triples([v(execution(s,B,'Wrong reset'),'mean_filled_lots_minus_g') for s in SCENARIOS],lambda x:f(x,2))} more than G. This first-window execution pattern is present even under perfect reset information.",
      "**Q3. What happens when Binary and Oracle choose the same expert at reset?** "
      f"All {qty(sum(n(r,'n') for r in correctly))} correct-reset paths had bit-identical initial actions and identical first settled quantities and rewards. "
      f"On the {qty(sum(n(r,'count') for r in later))} that later diverged, the first differing action coincided with the first wrong prediction. "
      f"The median first action differences were {triples([v(r,'median_s') for r in later],lambda x:f(x,0))} seconds. "
      f"There were {qty(sum(n(dif(s,'unexplained_execution_divergence_before_prediction_error'),'count') for s in SCENARIOS))} observed execution differences preceding the first error. "
      f"All {qty(sum(n(r,'n') for r in perfectly))} error-free Binary paths matched the full available Oracle execution record.",
      "**Q4. How often did Temporal-5s call true SELL a BUY?** "
      f"The rates across all later true SELL decisions were {triples([v(r,'temporal_error_rate') for r in sell],pc)}. True BUY had {triples([v(r,'temporal_error_rate') for r in buy],pc)} incorrect SELL calls. "
      f"After actual BUY→SELL events, the false-BUY rates were {triples([v(r,'false_decision_rate') for r in after],pc)}. "
      f"The first correct SELL call had median delay {triples([v(r,'median_first_delay_seconds') for r in after],lambda x:f(x,0))} seconds among eventual successes. "
      f"Only {triples([n(r,'persistent_with_two') for r in after],qty)} epochs stayed wrong throughout two or more observed decisions. "
      "Multi-decision runs that corrected later were much more common. No Strategic60 single-reversal Binary path executed SELL→BUY.",
      "**Q5. Did correctly classified episodes still underperform G?** "
      f"With correct reset alone, Binary−G was {triples([v(r,'mean') for r in correctly],bplus)} across the scenarios. "
      f"With every observed prediction correct it was {triples([v(r,'mean') for r in perfectly],bplus)} on {triples([n(r,'n') for r in perfectly],qty)} seeds. "
      f"Requiring an actual reversal with at least two observed decisions left {triples([n(r,'n') for r in exposed],qty)} seeds with differences {triples([v(r,'mean') for r in exposed],bplus)}. "
      "These selected groups establish what happened on those paths. They give no estimate of the outcome from correcting every prediction in the full practical cohort.",
      "**Q6. What is the strongest explanation?** "
      "Wrong reset recognition is the largest observed source of the Binary–Oracle shortfall, especially true BUY routed to A. "
      "The leading later-error origin is before the first reversal in single, and after BUY→SELL in double and triple. "
      "Later false-BUY streaks are consequential descriptive signals. Whole-epoch persistence with several observations is rare and its paired intervals are broad. "
      "Aggressive early execution amplifies the consequences of route choice and is also present on correctly routed Oracle paths. "
      "The archives support exact execution agreement before disagreement on the regime and no persistent Binary–Oracle shortfall with correct observed predictions. They do not identify a unique causal loss for a reset error, a reversal error or the resulting inventory path.",
    ]


def account():
    timeline=[]
    native=[]
    tail=[]
    for sc in SCENARIOS:
        for ts in (5,10,15,{"single":75,"double":45,"triple":30}[sc],150):
            x,y,z=(window(sc,ts,k) for k in (BG,BO,OG))
            timeline.append((sc,ts,*(f(r["mean_cumulative_reward_gap"],4,True) for r in (x,y,z)),
                             f(x["mean_cumulative_filled_gap_lots"],2,True),f(y["mean_cumulative_filled_gap_lots"],2,True)))
        for policy in POLICIES:
            r=pick("native_reward_and_liquidation",sc,reset_stratum="All seeds",policy=policy)
            native.append((sc,NAMES[policy],f(r["mean_completion_s"],2),f(r["mean_remaining_lots_at_15s"],2),
                           pc(r["mean_passive_fill_share"]),qty(r["native_forced_liquidation_episodes"]),
                           f(r["binary_mean_forced_quantity_all_seeds"],4),f(r["binary_mean_forced_reward_contribution"],5,True)))
        for k in (BG,BO):
            r=pick("tail_concentration",sc,comparison=k,group="All seeds",domain="matched seed",window="complete episode",fraction="0.05")
            tail.append((sc,k,qty(r["lowest_number"]),pc(r["fraction_of_gross_adverse_in_lowest"]),
                         f(r["lowest_mean"],4,True),f(r["mean_excluding_lowest"],4,True)))
    out=["## E. Reward, pricing and inventory accounting",
       "For SELL execution, native reward sums quantity × (matched price − fixed reset bid) over all fills and divides by initial inventory. Active messages settle actual trade proceeds and passive messages aggregate quantity × resting price. The Binary priced tape reconciles **each native interval** through terminal inventory zero. For G and Oracle the archive carries reward, filled lots and fill share, so matched interval relative VWAP is exact on positive-volume intervals. Absolute fill legs, quote-by-quote depth and separately priced terminal fills are unavailable for those two policies. Native reference and transition timing are set in RLAgent.get_observation and Market.transition. [Native reward source](../../simulation/agents.py#L617) · [Clock and execution source](../../simulation/market_gym.py#L217)",
       "The cumulative curves use all matched seeds and carry completed balances forward. Each listed clock includes settled prior intervals, and t=150 is the final balance. The scheduled first-event row uses the same cross-policy calendar cutoff for all seeds. The executed-reversal ledger supplies policy-specific exposure separately. This avoids treating observed-at-time or reversal-surviving seeds as the primary sample.",
       table(("Condition","Settled clock s","B−G reward","B−O reward","O−G reward","B−G sold lots","B−O sold lots"),timeline),
       "At five seconds Oracle also trails G in every scenario. The later path reverses that early Oracle deficit. Binary has already accumulated most or more than its eventual B−Oracle difference by 15 seconds in the double and triple scenarios, before either first planned event. Thus BUY→SELL errors can explain later divergence patterns without accounting for the entire gap.",
       table(("Condition","Policy","Mean completion s","Mean lots left at 15s","Passive share","Forced liquidation count","Mean forced lots, Binary only","Mean native forced reward, Binary only"),native),
       "All 90,000 primary episodes finish with zero inventory and native final reward equality against the archives. Binary’s separately priced forced liquidation term is small in overall mean units. Horizon flags and combined last-step reward are available for G and Oracle, without ability to split their horizon event from other fills in the last window.",
       table(("Condition","Full-episode contrast","Bottom-5% seeds","Share of gross adverse magnitude","Bottom-5% mean","Mean excluding that tail, descriptive"),tail),
       "The lowest 5% of Binary−G differences comprise roughly a third of adverse magnitude. The remaining mean stays negative in single and double and is near zero in triple. This is a concentration measure on the full cohort, with no removal from the original analyses. Individual Binary fill leg tails are in the diagnostic table, while a large adverse priced fill cannot be assigned a cross-policy causal contribution.",
       "[Cumulative paired paths](tables/cumulative_reward_gap.csv) · [Cumulative reward plot](figures/cumulative_paired_native_reward.png) · [Native inventory and liquidation](tables/native_reward_and_liquidation.csv) · [Tail concentration](tables/tail_concentration.csv) · [First-window quantity/price bridge](tables/first_window_quantity_price_accounting.csv)"]
    return out


def control_comparison():
    control=[]
    for lots in (20,60):
        for sc in SCENARIOS:
            r=pick("strategic20_vs_60_diagnostics",sc,lots)
            sell=pick("temporal_error_by_true_regime",sc,lots,true_regime="SELL")
            e=pick("sell_error_persistence",sc,lots,reversal_direction="BUY→SELL")
            control.append((f"{lots}/{sc}",pc(r["reset_accuracy"]),pc(r["true_sell_reset_predicted_buy_rate"]),
                           pc(sell["temporal_error_rate"]),pc(r["buy_to_sell_false_buy_rate"]),
                           pc(r["buy_to_sell_wrong_time_rate"]),qty(e["three_or_more_error_runs"]),
                           f(r["buy_to_sell_max_wrong_streak_mean_among_observed"],2),
                           f(r["mean_binary_excess_vs_g_first_lots"],2),pc(r["mean_binary_excess_vs_g_first_parent_fraction"]),
                           f(r["mean_binary_minus_oracle_final"],4,True)))
    return ["## F. Strategic20 control",
        "Each control row uses its own 10,000 matched archived seeds. Strategic60 has slightly **higher** reset accuracy and fewer false BUYs at reset under true SELL than Strategic20. Its worse later SELL recognition and greater early-handoff volume relative to the parent quantity therefore cannot be explained by a lower aggregate reset accuracy. Inventory, specialist checkpoint, feature distribution and the endogenous market states all differ between inventories.",
        table(("Condition","Reset accuracy","False BUY at SELL reset","All later SELL false BUY","After BUY→SELL false BUY",
               "Wrong clock share after BUY→SELL","≥3-error runs","Mean max wrong run, exposed seeds","B−G sold by 5s, lots",
               "B−G sold by 5s, % of parent","Final B−O"),control),
        "Both Binary and Oracle use each inventory’s own specialists and data. The observed contrast across inventories describes their frozen policy systems as tested. It cannot isolate the effect of increasing lots from 20 to 60 while holding every other factor fixed. [Cross-inventory diagnostic ledger](tables/strategic20_vs_60_diagnostics.csv)"]


def conclusions():
    return ["## Evidence ranking",
        table(("Candidate mechanism","Frequency / exposure","Associated reward gap","Evidence strength","Causally identified?"),[
        ("1. Wrong reset regime","28.34–29.00% of seeds per cell. False SELL at true BUY is more frequent and worse than the reverse error.",
         "Wrong-reset seeds contribute −0.3768, −0.2102 and −0.1357 to cell B−O. Their contributions account for 65–83% of the gap.",
         "Strong. Exact matched prefix and full partition. Correct-reset seeds can still lose to Oracle.","No separate reset-only intervention. Partitions are descriptive."),
        ("2. Incorrect BUY after BUY→SELL","25.43–37.52% of eligible post-event decisions. At least one delayed event on 1,338 / 1,830 / 2,030 seeds.",
         "Post-BUY→SELL first errors contribute −0.0163 / −0.0559 / −0.0726 to cell B−O. Some single-reversal losses first appear before the event.",
         "Strong for a meaningful later mechanism. The first error versus post-error market path is observable.","No per-decision or event-level reward counterfactual."),
        ("3. Persistent temporal error","9 / 25 / 49 BUY→SELL epochs were entirely wrong with ≥2 observations. ≥3 wrong decision runs are more common.",
         "For persistent ≥2 seeds B−O was −0.272 / −0.046 / −0.091 with wide intervals spanning zero. Observed ≥3-run subgroup means were −0.175 / −0.508 / −0.542.",
         "Strong for occurrence and timing. Association for long runs. Weak for full-epoch persistence as the dominant source.","No. Length and exposure depend on the realized path."),
        ("4. Correct prediction but poor execution","21,429 exact Binary/Oracle first windows on correct resets. 13,164 error-free paths have identical archived execution.",
         "B−O = 0 exactly when every observed prediction matches. Some correct-reset paths lose to G after later errors. Early losses versus G also exist on Oracle paths.",
         "No positive evidence for a distinct execution mismatch before a classification error in the available fields.","No identifiable extra Binary–Oracle deficit in matched visible execution before the first error."),
        ("5. Inventory and fill timing","Binary sells 15.54–16.19 more lots than G by 5s. Completion averages 24.53–41.44s.",
         "B−G at 5s is −0.537 to −0.561. Oracle’s early double and triple paths also trail G before recovering at completion.",
         "Strong accounting evidence. Changed order flow and reversal exposure are plausible mediators. G/Oracle terminal price legs are missing.","No isolated size, price-impact or liquidation intervention."),
        ]),
        "The comparison of two immediate F/A policies estimates the full policy-level consequence of replacing perfect available direction with the frozen causal classifier on this known cohort. Their pre-error equality and the exact perfect-prediction subset strengthen the evidence about when the gap starts. Once actions differ, reward differences also reflect different liquidity, remaining inventory, completion and opportunities to observe later reversals. Error-conditioned and survivor analyses cannot quantify a uniquely attributable causal reward loss.",
        "## Next research step",
        "Run one preregistered factorial information intervention on an untouched matched Strategic60 cohort. Cross frozen versus true **reset** direction with frozen versus true **later** direction under the same immediate F/A map, native 5-second clock and frozen experts. Estimate the reset and later-information policy effects and their interaction across the three schedules, keeping all seeds in the reward comparison. This would directly test whether correcting reset information recovers more reward than correcting later information. The present audit does not execute that experiment.",
        ]


def methods():
    a=read(ANALYSIS)
    primary=sum(v["archived_decisions"] for k,v in a["per_cell"].items() if k.startswith("60/"))
    control=sum(v["archived_decisions"] for k,v in a["per_cell"].items() if k.startswith("20/"))
    validated=sum(v["n"] for v in a["per_cell"].values())
    maximum=max(v["max_probability_error"] for v in a["per_cell"].values())
    return ["## Scope and reproducibility",
        f"Verified 30,000 Strategic60 matched seeds and 30,000 separate Strategic20 control seeds. Three archived policies per seed yielded 180,000 inspected episodes, including 90,000 primary. They contain {qty(primary)} primary and {qty(control)} control decisions. All matching reset observations, initial labels and schedules were exact. Positive class BUY, threshold ≥0.5 and F/A activation agree with every archived Binary decision. Replaying frozen features, preprocessing and logistic probabilities from {qty(validated)} archived Binary-Immediate observations produced maximum absolute probability difference {maximum:.2g}, with identical thresholded decisions. The expert identities include deterministic feed-forward Logistic-Normal inference with no recurrent expert state. The Oracle label adapter reads only the committed pre-action current regime. [Input identity and receipts](manifests/audit_inputs.json) · [Immutable cohort](manifests/source_seed_manifest.json) · [Registered audit protocol](manifests/audit_protocol.json) · [Archive verification](diagnostics/audit_analysis_complete.json)",
        "The preserved Binary price tap sees native fill messages after matching. The Oracle and Binary wrappers call the original native rollout and the same specialist action code. In the archive replay, actually executed Strategic reversals change the observed true regime only for decisions strictly later than that native event. Exact two-way joins verified seed, model, stored 5-second clock and observation widths before inspecting reward. [Binary routing](../dynamic_5s_binary_router_ablation_10k_v1/code/binary_policy.py) · [Oracle labels](../dynamic_5s_oracle_regime_10k_v1/code/oracle_policy.py) · [Native archived rollout contract](../dynamic_strategic_classifier5s_10k_v1/code/reward10k_native.py) · [Dynamic event timing](../../regimemoe/environments/dynamic/dynamic_strategic.py#L161)",
        "Whole-seed reward bridges reconcile exactly in native integer reward units and independently as exact rationals of stored binary64 inputs. Rounded display figures and native-tick tie counts may differ from comparisons using bitwise inequalities on floats. The first run’s read-back discovered that the published win/loss/tie signs use native ticks. The audit matches that existing convention and retains raw-float signs in the detailed table. No published results were changed.",
        "The five source experiment receipts and their frozen models were verified, with historical receipt checks and seed identities pinned in the new manifests. The cohort was previously inspected and global seed history remains unverified. The diagnostics use observed support and leave missing trade records unresolved. There were zero simulator episodes, training fits or policy changes during the audit. [Scientific SHA-256 verification](manifests/scientific_after.json) · [Scoped Git audit](manifests/git_provenance_after.json) · [Independent record read-back](diagnostics/independent_readback.json)",
        ]


if __name__=="__main__":
    require(sys.dont_write_bytecode and read(PROTOCOL)["native_rollouts"]==0 and read(ANALYSIS)["status"]=="PASS",
            "Publish the report only from verified offline analysis.")
    result=executive()+rewards_and_initial()+early_execution()+reversal_summary()+stratified_rewards()+account()+control_comparison()+conclusions()+methods()
    with (OWNER/"REPORT.md").open("x",encoding="utf-8",newline="\n") as f:
        f.write("\n\n".join(result)+"\n")
    print("[report] Full six-question audit report written",flush=True)

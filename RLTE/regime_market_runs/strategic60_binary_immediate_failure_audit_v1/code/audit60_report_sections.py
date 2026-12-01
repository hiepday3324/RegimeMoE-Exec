
"""Detailed diagnostic tables and denominator notes for the Markdown audit."""
from audit60_io import ANALYSIS, read
from audit60_report_data import (AFTER, B, BG, BO, G, NAMES, O, OG, PERFECT, POLICIES, RESET_GROUPS, SCENARIOS,
                                  TWO, dif, execution, f, find, initial, n, outcomes, pair, pc, pick, qty, revision, table, v, window)


def rewards_and_initial():
    out=["## A. Reproduced rewards and reset classification"]
    main=[]
    reset=[]
    groups=[]
    for sc in SCENARIOS:
        all_row=outcomes(sc,"All seeds")
        controls=[pick("verified_published_reward_comparisons",sc,contrast=k) for k in (BG,BO,OG)]
        ci=lambda x:f"{f(x['mean_difference'],6,True)} [{f(x['published_simultaneous_ci95_low'],4,True)}, {f(x['published_simultaneous_ci95_high'],4,True)}]"
        main.append((sc,*(f(all_row[k],6) for k in ("g_mean_reward","binary_mean_reward","oracle_mean_reward")),*(ci(x) for x in controls)))
        r=initial(sc)
        reset.append((sc,*(qty(r[k]) for k in ("true_buy","true_sell","buy_as_buy","buy_as_sell","sell_as_sell","sell_as_buy")),
                      pc(r["accuracy"]),f(r["auc"],4),f(r["brier"],4),qty(r["wrong_high_confidence_buy"]),qty(r["wrong_high_confidence_sell"])))
        for group in RESET_GROUPS:
            x=pick("reset_group_reward_comparisons",sc,group=group,contrast=BG)
            y=pick("reset_group_reward_comparisons",sc,group=group,contrast=BO)
            means=" / ".join(f(x[k],4) for k in ("binary_mean_reward","g_mean_reward","oracle_mean_reward"))
            groups.append((sc,group,f"{qty(x['n'])} ({pc(x['frequency'])})",means,pair(x),pair(y),
                           f(x["contribution_to_cell_mean"],4,True),f(y["contribution_to_cell_mean"],4,True),
                           " / ".join(f(x[k],2) for k in ("mean_binary_remaining_at_5s","mean_g_remaining_at_5s","mean_oracle_remaining_at_5s"))))
    out.append("Each row uses all **10,000** matched seeds. The intervals below are the original published simultaneous 95% intervals, with the Oracle−Binary direction reversed where displayed as Binary−Oracle. The two comparisons from the Binary study retain their 36-contrast family. Oracle−G retains the Oracle study’s 30-contrast family. A fresh extraction reproduced means, sample standard deviations and native-tick win/loss/tie counts.")
    out.append(table(("Condition","G mean","Binary mean","Oracle mean","Binary−G","Binary−Oracle","Oracle−G"),main))
    out.append("Reset uses the archived t=0 pre-action observation and the fixed BUY probability threshold ≥0.5. High-confidence errors are BUY→SELL predictions with P(BUY) ≤0.20 or SELL→BUY predictions with P(BUY) ≥0.80. AUC uses pairwise ranking with half credit for ties. Brier is the mean squared BUY probability error.")
    out.append(table(("Condition","True BUY","True SELL","BUY→BUY","BUY→SELL","SELL→SELL","SELL→BUY","Accuracy","AUC","Brier","High-confidence false SELL","High-confidence false BUY"),reset))
    out.append("The four reset groups partition each cell. The contribution equals the group fraction times its conditional paired mean. That identity was verified in native units for every cell. The within-group estimates and intervals describe observed trajectories selected by Binary’s own classifier.")
    out.append(table(("Condition","Reset group","Seeds","Mean reward B / G / O","B−G and CI95%","B−O and CI95%","Contribution to B−G","Contribution to B−O","Lots left at 5s B / G / O"),groups))
    out.append("The subgroup archive includes the median, quantiles, worst 5% mean, minimum, sample SD, win/loss/tie and policy-specific completion times. The reset seed ledger includes frozen P(BUY), initial F/A, all three action vectors, reconstructed submissions and Binary’s first native fill timestamps. [Reset subgroup rewards](tables/reset_group_reward_comparisons.csv) · [Seed ledger](tables/reset_seed_ledger.csv.gz) · [Reset probability distribution](figures/reset_probability_by_true_direction.png) · [Reward by reset correctness](figures/reward_gap_by_reset_correctness.png)")
    return out


def early_execution():
    out=["## B. First-window actions, fills and divergence"]
    fills=[]
    accounts=[]
    divergence=[]
    med=[]
    for sc in SCENARIOS:
        for p in POLICIES:
            r=execution(sc,p)
            fills.append((sc,NAMES[p],pc(r["mean_first_market_allocation"]),f(r["mean_market_submitted_lots"],2),
                          f(r["mean_limit_submitted_lots"],2),f(r["mean_filled_lots"],3),
                          f(r["mean_native_active_filled_lots"],3),f(r["mean_native_passive_filled_lots"],3),
                          f(r["volume_weighted_vwap_relative_to_native_reference"],4),f(r["mean_settled_reward"],4,True)))
        for group in ("All seeds","Correct reset","Wrong reset"):
            r=pick("first_window_quantity_price_accounting",sc,group=group,contrast=BG)
            b=pick("first_window_quantity_price_accounting",sc,group=group,contrast=BO)
            accounts.append((sc,group,qty(r["seeds"]),qty(r["both_fill_seeds"]),
                             *(f(r[k],4,True) for k in ("quantity_component_per_seed","relative_price_component_per_seed",
                                                        "one_sided_fill_residual_per_seed","observed_first_window_reward_gap")),
                             f(b["observed_first_window_reward_gap"],4,True)))
        for group in ("Correct reset","Wrong reset"):
            z=dif(sc,"exact_initial_action",group)
            s=dif(sc,"exact_initial_settlement",group)
            h=dif(sc,"unexplained_execution_divergence_before_prediction_error",group)
            divergence.append((sc,group,qty(z["cohort_seeds"]),qty(z["count"]),qty(s["count"]),qty(h["count"]),
               qty(dif(sc,"first_action_disagreement_at_first_error",group)["count"]),
               qty(dif(sc,"identical_complete_execution_on_archived_fields",group)["count"])))
        cols=("first_expert_diff_s","first_action_diff_s","first_fill_aggregate_comparable_by_s",
              "first_settled_clock_inventory_diff_s","first_settled_clock_reward_diff_s","first_observation_diff_s")
        entries=[dif(sc,k,"Correct reset") for k in cols]
        med.append((sc,*(f"{f(r['median_s'],2)} (n={qty(r['count'])})" for r in entries)))
    out.append("The initial action is submitted at t=0. The first settlement includes native events occurring before the next observation or earlier completion. These are parent-order lots per episode. Relative VWAP weights filled lots and subtracts the policy’s fixed native reset reference bid. Only Binary has priced fill legs for direct active/passive attribution in this window.")
    out.append(table(("Condition","Policy","Market allocation","Submitted market lots","Submitted limit lots","Settled lots","Active lots","Passive lots","VWAP − reset bid","Settled native reward"),fills))
    out.append("The quantity/price bridge compares policies only when both have positive filled quantity, using the symmetric average relative price and average quantity. Seeds where only one policy fills contribute their exact observed reward difference separately. The three terms add to the measured first-window gap per cell and reset stratum. These are bookkeeping contributions, with paired policies free to visit different books.")
    out.append(table(("Condition","Reset stratum","Seeds","Both filled","B−G quantity term","B−G relative price term","B−G one-side residual","B−G at 5s","B−O at 5s"),accounts))
    out.append("Strict comparison covers expert, exact action and observation float32 bits, available inventory, pre-action regime, native settlement timestamp, settled fill quantity, native tick proceeds and cumulative reward. If a common decision has different settlement clocks, the joint comparison becomes available at the later settlement. Tiny binary64 accumulation differences are recorded separately from native tick differences.")
    out.append(table(("Condition","Reset stratum","Seeds","Exact initial action","Exact first settlement","Unexplained divergence before first error","Action first differs at error","Exact full archived path"),divergence))
    out.append("Among seeds with **correct reset** and a difference on the named field, the following are medians in actual seconds. The fill column indicates the joint settlement at which aggregated quantity or relative proceeds first differ. Individual G/Oracle fill timestamps, depth legs and subsequent order submissions/cancellations were unavailable. They cannot be dated or decomposed more finely from these archives.")
    out.append(table(("Condition","First expert","First action","Fill aggregate known by","Different inventory at settled clock","Different reward at settled clock","First observation"),med))
    out.append("The seed-window ledger preserves the initial decision, prior settlement at 5/10/15s, the first actual Binary reversal clock where available, and each policy’s own terminal state. It marks whether that reversal executed on the comparator’s path. At an equal-timestamp reversal the recorded decision is still based on the old regime. [Fixed and event-aligned execution windows](tables/seed_settlement_windows.csv.gz) · [Earliest differences per seed](tables/first_divergence_by_seed.csv) · [First-window quantity and price](tables/first_5s_execution_comparison.csv) · [First 15 seconds](figures/cumulative_filled_first_15s.png)")
    return out


def lexical_post():
    post=[]
    duration=[]
    whole=[]
    age=[]
    for sc in SCENARIOS:
        for side in ("SELL","BUY"):
            r=pick("temporal_error_by_true_regime",sc,true_regime=side)
            whole.append((sc,side,qty(r["later_pre_action_decisions"]),qty(r["false_decisions"]),pc(r["temporal_error_rate"]),
                          pc(r["actual_wrong_specialist_time_rate"]),f(r["mean_confidence_when_wrong"],3)))
        for side in ("BUY→SELL","SELL→BUY"):
            r=revision(sc,side)
            post.append((sc,side,qty(r["executed"]),qty(r["observed"]),qty(r["observed_with_two"]),qty(r["first_observation_correct"]),
              qty(r["delayed"]),qty(r["persistent"]),qty(r["persistent_with_two"]),qty(r["false_returns"]),
              f(r["median_first_delay_seconds"],1),f(r["median_stable_delay_seconds"],1),qty(r["stable_delay_n"])))
            duration.append((sc,side,qty(r["decisions"]),pc(r["false_decision_rate"]),pc(r["wrong_seconds_rate"]),
                 pc(r["wrong_seconds_after_first_observation_rate"]),qty(r["isolated_runs"]),qty(r["two_error_runs"]),
                 qty(r["three_or_more_error_runs"]),qty(r["terminated_with_error"]),qty(r["reversed_with_error"])))
            bins=find("post_reversal_age_profiles",sc,reversal_direction=side)
            cells=[f"{pc(c['false_prediction_rate'])} ({qty(c['false_decisions'])}/{qty(c['observed_decisions'])})" for c in bins]
            age.append((sc,side,*cells))
    return whole,post,duration,age


def reversal_summary():
    whole,post,duration,age=lexical_post()
    return ["## C. True SELL misclassification and reversal exposure",
        "Decision rates in the first table use Temporal rows only (t>0) and include pre-first-reversal, post-reversal and no-reversal segments. Clock exposure intersects every holding interval with the actual BUY or SELL epoch and includes the reset interval. This includes unavoidable time between a reversal event and the first subsequent decision. Binary-Immediate’s F/A activation at a decision is exactly its thresholded classifier prediction.",
        table(("Condition","True regime","Temporal decisions","Wrong","Wrong decision rate","Wrong expert clock share","Mean confidence when wrong"),whole),
        "Each row below starts at an **executed** StrategicAgent event on the Binary path. Observed means at least one subsequent decision in the same epoch and opportunity ≥2 means at least two. Immediate correct means first eligible decision. Delayed means an initially wrong sequence eventually turns correct. Persistent means every observed decision in this epoch was wrong. The ≥2 subset avoids treating a single error before termination as strong evidence of persistence. Stable means the beginning of the final uninterrupted correct suffix of at least two observations. Medians use only successes and omit censored epochs, with explicit counts in the machine-readable table.",
        table(("Condition","Reversal","Executed","Observed","Opportunity ≥2","Immediate correct","Delay then correct","All observed wrong","All wrong and ≥2","False return after correct","First match median s","Stable median s","Stable n"),post),
        "The clock share after the first observation excludes the exposure when no decision could yet respond. Runs are counts of consecutive wrong decisions within an unchanged realized epoch. A wrong last observation is censored at the next reversal or at native termination/horizon. No missing observation is filled in.",
        table(("Condition","Reversal","Observed decisions","Wrong decisions","Wrong clock share","Wrong clock share after first observation","1-error runs","2-error runs","≥3-error runs","Ends wrong at close","Ends wrong at next event"),duration),
        "The elapsed bins use strictly post-event observations and show percent plus numerator/denominator. A decision at the exact event timestamp belongs to the earlier regime. Executed events with zero subsequent observations appear in the event ledger without predictions.",
        table(("Condition","Reversal","(0,5] s","(5,10] s","(10,15] s","(15,30] s",">30 s"),age),
        "[BUY→SELL event sequences](tables/buy_to_sell_error_sequences.csv) · [SELL→BUY event sequences](tables/sell_to_buy_error_sequences.csv) · [Reversal and streak denominators](tables/sell_error_persistence.csv) · [Probability after reversal](figures/temporal_probability_after_reversal.png)"]


def stratified_rewards():
    masks=("Correct reset, no later errors","Correct reset, later errors","Wrong reset, no later errors","Wrong reset, later errors",
           "BUY→SELL correct at first eligible decision","BUY→SELL delayed matching prediction","BUY→SELL persistent false BUY",
           "BUY→SELL persistent false BUY, ≥2 observations","Correct throughout observed BUY→SELL epochs",AFTER,TWO)
    groups=[]
    sources=[]
    for sc in SCENARIOS:
        for label in masks:
            x,y,z=(outcomes(sc,label,k) for k in (BG,BO,OG))
            groups.append((sc,label,qty(x["n"]),qty(x["observed_reversals"]),qty(x["meaningful_reversals"]),
                           pair(x),pair(y),pair(z),f(x["worst_5pct_mean"],3,True),f(y["worst_5pct_mean"],3,True)))
        for x in find("first_error_origin_reward_partition",sc,contrast=BO):
            y=pick("first_error_origin_reward_partition",sc,group=x["group"],contrast=BG)
            sources.append((sc,x["group"],qty(x["n"]),pair(x),f(x["contribution_to_cell_mean"],4,True),f(y["contribution_to_cell_mean"],4,True)))
    return ["## D. Which observed errors precede the reward gap?",
            "The first four rows per condition form an exhaustive partition by reset outcome and whether any later observed prediction was wrong. Having no later errors can include episodes that ended before the next decision. Reversal-defined groups overlap at seed level because one path can reach several reversals. The perfect groups require zero wrong observations on the entire Binary trajectory. The longer opportunity group also requires two or more observations in at least one actual post-reversal epoch.",
            table(("Condition","Binary seed subgroup","Seeds","Observed reversals","Reversals with ≥2 observations","B−G and CI95%","B−O and CI95%","O−G and CI95%","Worst 5% B−G","Worst 5% B−O"),groups),
            "The mutually exclusive origin partition uses the earliest wrong prediction on each Binary path. Before any executed reversal, the first temporal error belongs to the initial regime. The contribution columns are the exact seed-weighted components of the full-cell means. They include everything that follows the first error and support a temporal ordering and descriptive accounting.",
            table(("Condition","Earliest error location","Seeds","B−O and CI95%","Contribution to cell B−O","Contribution to cell B−G"),sources),
            "Resampling uses 20,000 whole matched seeds for each exploratory interval. Equal integer differences share a multinomial bin where efficient, which gives the same distribution as sampling seeds with replacement for a single paired mean. These intervals are raw exploratory diagnostics from the already-inspected cohort. Reward spreads, medians, quantiles, native-tick win/loss/ties, inventory and completion are in the tables. [Error-conditioned rewards](tables/classifier_error_reward_association.csv) · [Exact per-seed reward bridge](tables/binary_oracle_g_reward_bridge.csv) · [Reward by false-BUY streak](figures/sell_false_buy_run_reward.png)"]

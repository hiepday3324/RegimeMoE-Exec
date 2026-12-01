
"""Report tables and interpretations from the audited archived decisions."""


def activation_sections(r,d):
    n,pct,fmt=r.n,r.percentage,r.number
    C,N,A=r.CELLS,r.NEW,r.ALL
    f=lambda cell: d.row("routing_fidelity_by_condition",condition=cell,policy=N,**A)
    class_rows=d.rows("classifier_direction_metrics",policy=N)
    s=[]
    s.append("## Classifier direction versus the expert that actually acted\n\n"+r.table(
        ("Condition","Stage","N","Correct","Wrong","Accuracy","BUY recall","SELL recall","TP / FN / FP / TN","AUC","Brier"),
        [(x["condition"],x["classifier_stage"],n(r.count(x,"observed_decisions")),n(r.count(x,"correct_predictions")),
          n(r.count(x,"incorrect_predictions")),pct(x,"accuracy"),pct(x,"buy_recall"),pct(x,"sell_recall"),
          " / ".join(n(r.count(x,k)) for k in ("true_BUY_predicted_BUY","true_BUY_predicted_SELL",
                    "true_SELL_predicted_BUY","true_SELL_predicted_SELL")),
          fmt(r.result(x,"auc"),4),fmt(r.result(x,"brier"),4)) for x in class_rows]))
    s.append("BUY is the positive class. The binary accuracy, calibration scores and their denominator-specific intervals "
             f"are available in the classification table. {r.link(r.TABLES/'classifier_direction_metrics.csv')}")
    s.append("## How often the corresponding specialist is active\n\n"+r.table(
        ("Condition","Decisions","Seconds","Correct decisions","Wrong decisions","G decisions","Correct time","Wrong time","G time"),
        [(cell,n(r.count(x,"decisions")),fmt(r.result(x,"seconds"),1),
          *(pct(x,w+"_"+m) for w in ("decision","time") for m in ("CSAR","WSAR","GAR"))) for cell in C for x in [f(cell)]]))
    s.append("CSAR, WSAR and GAR divide matching specialist, opposite specialist and generalist exposure by all eligible observations "
             "or seconds. Each row partitions its denominator. Specialist precision divides matching exposure by F/A exposure only. "
             "The following BUY and SELL precisions condition on the actual regime; the CSV also reports the converse precision "
             "conditional on a named active expert. A bracketed interval in the full tables uses the same match seed for all of its decisions.")
    regimes=d.rows("routing_fidelity_by_regime",policy=N,phase="ALL")
    s.append(r.table(("Condition","Actual regime","Decisions","Seconds","Binary correct","Correct / Wrong / G decisions",
                     "Correct / Wrong / G time","F/A precision decisions","F/A precision seconds"),
        [(x["condition"],x["true_regime"],n(r.count(x,"decisions")),fmt(r.result(x,"seconds"),1),pct(x,"binary_accuracy"),
          " / ".join(pct(x,"decision_"+k) for k in ("CSAR","WSAR","GAR")),
          " / ".join(pct(x,"time_"+k) for k in ("CSAR","WSAR","GAR")),pct(x,"decision_specialist_precision"),
          pct(x,"time_specialist_precision")) for x in regimes]))
    wrong=r.csum(regimes,"wrong_specialist_decisions")
    wrong_time=r.fsum(regimes,"wrong_specialist_seconds")
    sell=[x for x in regimes if x["true_regime"]=="SELL"]
    s.append(f"SELL accounted for {r.pct(r.csum(sell,'wrong_specialist_decisions')/wrong)} of wrong decisions and "
        f"{r.pct(r.fsum(sell,'wrong_specialist_seconds')/wrong_time)} of wrong-specialist seconds. "
        "The pre- and post-reversal splits retain the actual regime and exclude nominal reversals that never executed. "
        "Strategic60 single had no BUY observations or elapsed BUY exposure after an executed reversal in Hybrid-5s. "
        f"Its post-reversal BUY rates are undefined. {r.link(r.TABLES/'routing_fidelity_by_regime.csv')}")
    s.append(r.table(("Condition","Regime","Before F/A precision decisions / time","After F/A precision decisions / time","After decisions"),
        [(cell,regime,*(" / ".join(pct(x[name],kind+"_specialist_precision") for kind in ("decision","time"))
             for name in ("before first executed reversal","after executed reversal")),
          n(r.count(x["after executed reversal"],"decisions"))) for cell in C for regime in ("BUY","SELL")
         for x in [{key:d.row("routing_fidelity_by_regime",policy=N,condition=cell,true_regime=regime,phase=key)
                   for key in ("before first executed reversal","after executed reversal")}] ]))
    indicators={cell:d.rows("episode_routing_indicators",condition=cell,policy=N) for cell in C}
    s.append(r.table(("Condition","No wrong decisions","No wrong seconds","≥80% correct time","≥90% correct time","≥95% correct time",
                     "Episode median correct-time share"),
        [(cell,*(f"{n(r.count(x,'numerator'))}/{n(r.count(x,'seeds'))} ({pct(x,'fraction')})" for x in indicators[cell]),
         pct(d.row("routing_duration_distribution",condition=cell,policy=N,weighting="actual regime seconds",metric="CSAR"),"median"))
         for cell in C]))
    s.append("Duration proportions use positive elapsed time. The duration table includes equal-episode means and quantiles "
             f"for each activation category. {r.link(r.TABLES/'routing_fidelity_by_condition.csv')} · "
             f"{r.link(r.TABLES/'episode_routing_indicators.csv')} · {r.link(r.TABLES/'routing_duration_distribution.csv')}")
    s.append("## What the classifier and router were doing when activation differed")

    cause=d.rows("wrong_specialist_cause_breakdown",policy=N,**A)
    categories=tuple(dict.fromkeys(x["proximal_cause"] for x in cause))
    lookup={(x["condition"],x["proximal_cause"]):x for x in cause}
    def causes(cell):
        return [n(r.count(lookup[cell,c],"decisions"))+" ("+pct(lookup[cell,c],"share_of_wrong")+")" for c in categories]
    s.append(r.table(("Condition","All wrong active","Opposite nominated","Matching pending",
                       "Stale on G pending","Earlier opposite on G pending","Unresolved"),
                      [(cell,n(r.count(f(cell),"wrong_specialist_decisions")),*causes(cell)) for cell in C]))
    s.append("The wrong-active table assigns each decision one proximal category. A matching challenger awaiting the second "
       "confirmation takes precedence over stale exposure. With a G challenger, stale denotes that the wrong specialist has "
       "been held continuously since the last true reversal. An opposite-specialist nomination can also occur while the "
       "previous-regime expert is stale. Pending interruptions, repeat switches and binary agreement remain separate flags. "
       f"These states are verified from the archive. Their associated reward effects remain unidentified. {r.link(r.TABLES/'wrong_specialist_cause_breakdown.csv')}")
    flags=d.rows("routing_event_flags",policy=N)
    fc=lambda name:r.csum([x for x in flags if x["event"]==name],"events")
    other=d.rows("decision_accounting",policy=N,phase="ALL")
    names=("G active · correct binary, neutral nominee","G active · incorrect binary, neutral nominee",
           "G active · matching nomination pending","G active · opposite nomination pending")
    n_right=fc("correct binary but opposite specialist active")
    n_right_g=fc("correct binary, active G")
    n_pending=fc("matching specialist pending")
    n_stale=fc("continuously retained prior regime specialist after reversal")
    s.append(f"Of the {n(wrong)} wrong-active decisions, {n(n_right)} had a correct binary direction prediction "
             f"({r.pct(n_right/wrong)}). The archive records {n(n_stale)} stale wrong-active decisions by the continuous-retention "
             f"definition, and {n(n_right_g)} decisions with correct binary direction and G active. Of {n(n_pending)} matching "
             f"challengers pending, {n(fc('confirmed next observation in current epoch'))} confirmed on the next observation "
             f"of that regime, {n(fc('interrupted by a different nomination'))} encountered a different nomination, "
             f"{n(fc('expired at next executed reversal'))} crossed a true reversal before confirmation within the old "
             f"regime and {n(fc('expired at termination or horizon'))} reached termination or horizon first. Scoring a streak "
             "as expired within an epoch leaves native pending state unchanged across the event.")
    s.append(r.table(("G-active source under the mutually exclusive table","Hybrid-5s decisions"),
        [(k.removeprefix("G active · "),n(r.csum([x for x in other if x["category"]==k],"decisions"))) for k in names]))
    s.append("The zero-unresolved balance covers the observed activation state machine. The joint binary, nominee and "
             "activated-expert table preserves ambiguous expert assignments as G, alongside the probability in each ledger row. "
             "Unchanged-regime repeat switches and stale exposure can overlap those entries. "
             f"{r.link(r.TABLES/'decision_accounting.csv')} · {r.link(r.TABLES/'classifier_vs_actual_expert.csv')} · "
             f"{r.link(r.TABLES/'routing_event_flags.csv')} · {r.link(r.TABLES/'hybrid5s_decision_ledger.csv.gz','Decision ledger')}")
    both=d.rows("routing_fidelity_by_condition",**A)
    s.append(r.table(("Inventory","Stack","Decisions","Binary correct","Correct specialist","Wrong specialist","G","Wrong-specialist time"),
        [(lot,policy,n(int(div)), *(r.pct(r.fsum(group,key)/div) for key in (
             "binary_correct_decisions","correct_specialist_decisions","wrong_specialist_decisions","g_decisions")),
            r.pct(r.fsum(group,"wrong_specialist_seconds")/r.fsum(group,"seconds")))
          for lot in (20,60) for policy in (r.OLD,N)
          for group in [[x for x in both if x["inventory"]==str(lot) and x["policy"]==policy]]
          for div in [r.fsum(group,"decisions")]]))
    s.append("Hybrid-5s made fewer wrong-specialist decisions proportionally than Hybrid-Old in both inventories. "
             "It also had a lower absolute correct-specialist activation rate because G absorbed more exposure. "
             "Relative to lot20, lot60's pooled CSAR is close, while its wrong-specialist time is higher. SELL specialist "
             "precision and SELL binary recognition deteriorate across corresponding scenarios. BUY remains the higher-fidelity "
             "regime in both inventories. The cross-stack table bootstraps each stack's separately realized exposure using "
             f"shared seeds. {r.link(r.TABLES/'hybrid_old_vs_new_routing.csv')}")
    return "\n\n".join(s)


def adaptation_section(r,d):
    n,pct,result=r.n,r.percentage,r.result
    a=d.rows("post_reversal_adaptation",reversal_direction="ALL")
    selected=[x for x in a if x["policy"]==r.NEW]
    def vector(row,keys):
        return tuple(n(r.count(row,k)) for k in keys.split())
    aggregate={policy:[x for x in a if x["policy"]==policy] for policy in (r.OLD,r.NEW)}
    counts=lambda policy,key:r.csum(aggregate[policy],key)
    lines=["## Adaptation after actual reversals",
           "An executed event is observed when the policy has at least one later decision before the next executed reversal "
           "or termination. A needed adaptation opportunity also requires at least two decisions in that epoch and a "
           "nonmatching expert at the event. Already-matching experts are included in observed coverage, rather than needed "
           "confirmations. A within-two confirmation may incorporate a challenger pending before the event. A delayed "
           "confirmation first arrives later than the second available observation. Stable activation is the first decision "
           "in an entirely correct suffix of at least two observed decisions. A later loss of correctness is an event flag, "
           "and can occur in an epoch that subsequently recovers a stable suffix.",
           r.table(("Condition","Requested","Executed","Observed","Observed ≥2","Needed ≥2","Confirmed","Delayed","Missed","Needed but <2",
                    "Correct coverage","Stale/opposite time"),
               [(x["condition"],*vector(x,"requested_reversals executed_reversals observed_reversals observed_with_two_decisions "
                 "eligible_needed_opportunities confirmed_needed_correct delayed_confirmations missed_with_sufficient_observations "
                 "observed_needed_but_insufficient"),pct(x,"all_observed_correct_activation_coverage"),pct(x,"previous_specialist_duration_fraction"))
                 for x in selected]),
           r.table(("Condition","Direction","Eligible","Confirmed","Missed","Wrong F/A changes","First nomination s","First active s",
                    "Confirm s","Stable suffix s","Stable / Observed","Later loss"),
               [(x["condition"],x["reversal_direction"],*vector(x,"eligible_needed_opportunities confirmed_needed_correct "
                 "missed_with_sufficient_observations wrong_direction_confirmed_switches"),
                 *(r.number(result(x,k),1) for k in ("first_correct_nomination_seconds","first_correct_active_seconds",
                  "confirmed_adaptation_seconds","stable_suffix_seconds")),
                 " / ".join(vector(x,"observed_stable_suffix observed_reversals")),n(r.count(x,"later_loss_of_correct_activation")))
                 for x in d.rows("post_reversal_adaptation",policy=r.NEW) if x["reversal_direction"]!="ALL"])]
    lines.append(r.table(("Stack","Never executed","Executed, unobserved","Observed","Correct nomination","Correct active",
                           "Confirmed / Needed ≥2","Stable suffix","Later loss","Wrong F/A changes after event","Repeats / All switches"),
        [(pol,*[n(counts(pol,k)) for k in ("never_executed","executed_unobserved","observed_reversals",
            "observed_correct_nomination","observed_correct_active")],
          f"{n(counts(pol,'confirmed_needed_correct'))}/{n(counts(pol,'eligible_needed_opportunities'))} "
          f"({r.pct(counts(pol,'confirmed_needed_correct')/counts(pol,'eligible_needed_opportunities'))})",
          *[n(counts(pol,k)) for k in ("observed_stable_suffix","later_loss_of_correct_activation","wrong_direction_confirmed_switches")],
          " / ".join(n(r.csum(d.rows('routing_event_flags',policy=pol,event=k),"events"))
                     for k in ("repeated switch in unchanged regime","all confirmed switches"))) for pol in (r.OLD,r.NEW)]))
    total=lambda key:counts(r.NEW,key)
    lines.append(f"Among {n(total('missed_with_sufficient_observations'))} misses, {n(total('missed_with_no_correct_nomination'))} "
         f"had no matching nomination and {n(total('missed_despite_nomination'))} had at least one. "
         f"The next reversal ended the scored epoch in {n(total('missed_ending_at_next_reversal'))} misses. "
         f"Termination or the horizon ended the other {n(total('missed_ending_at_termination'))}. "
         f"For all observed reversals, correct activation coverage was "
         f"{r.pct(total('observed_correct_active')/total('observed_reversals'))} with Hybrid-5s and "
         f"{r.pct(counts(r.OLD,'observed_correct_active')/counts(r.OLD,'observed_reversals'))} with Hybrid-Old. "
         "The stacks encountered different numbers of observable and needed reversals. "
         "The improvement in binary recognition coexists with more repeated switching, lower observed adaptation coverage "
         "and fewer reversals with a stable suffix. "
         f"{r.link(r.TABLES/'post_reversal_adaptation.csv')} · {r.link(r.TABLES/'executed_reversal_ledger.csv.gz','Executed-reversal ledger')}")
    lines.append(r.table(("Condition","Old → New eligible confirmation rate","Old → New median first matching nomination s",
                         "Old → New median confirmed adaptation s","Old → New stable suffix coverage"),
        [(cell,*(" → ".join(pct(x,k) for x in pair) if k in ("opportunity_confirmation_rate","stable_coverage") else
                  " → ".join(r.number(result(x,k),1) for x in pair) for k in ("opportunity_confirmation_rate",
                  "first_correct_nomination_seconds","confirmed_adaptation_seconds","stable_coverage"))) for cell in r.CELLS
         for pair in [[d.row("post_reversal_adaptation",condition=cell,policy=pol,reversal_direction="ALL")
                       for pol in (r.OLD,r.NEW)]]]))
    lines.append("SELL→BUY usually confirms sooner when there is an opportunity. BUY→SELL faces more wrong-specialist "
         "exposure and lower confirmation rates, particularly in lot60. The duration columns count time while the previous "
         "regime's specialist is active, including time before the first post-event observation. The ledger also records "
         "continuous retention separately from returning to that specialist later. "
         f"{r.link(r.TABLES/'post_reversal_fidelity_curve.csv','Observed-delay curve')} · "
         f"{r.link(r.OWNER/'figures/03_post_reversal_adaptation.png','Adaptation curves')}")
    return "\n\n".join(lines)

def reward_section(r,d):
    n,pct,number=r.n,r.percentage,r.number
    bank=r.read(r.BENCHMARK/"complete.json")
    original=r.read(r.BENCHMARK/bank["analysis_directory"]/"paired_comparisons.json")["results"]
    s=["## Hybrid−G rewards conditional on observed fidelity",
       "The first table reproduces the sealed all-seed contrast. The rest condition on the Hybrid trajectory. "
       "Intervals below are exploratory percentile intervals over 20,000 resamples of complete matched seeds. "
       "The worst-5% column is the mean of the lowest 5% of paired gaps in the subgroup. "
       "A single observed seed has a point interval and cannot establish population-level precision.",
       r.table(("Condition","Matched seeds","Hybrid−G","Original raw CI95","Original simultaneous CI95","Published direction"),
         [(cell,n(x["N"]),number(x["mean"]),
           "["+", ".join(number(y) for y in x["raw_ci95"])+"]",
           "["+", ".join(number(y) for y in x["simultaneous_ci95"])+"]",
           x["simultaneous_conclusion"]) for cell in r.CELLS for x in [original[cell]["ALL"]["Hybrid-5s minus G"]]])]
    filter_sets=(
        ("Group A · perfect binary classification",(
            ("Perfect binary, all observed decisions","perfect binary at every observation"),
            ("Perfect binary and a ≥2-observation reversal","perfect binary with enough post-reversal observations"))),
        ("Group B · a matching specialist on every decision",(
            ("Every decision matched","perfect specialist active at every decision"),
            ("Every decision matched and an observed reversal","perfect specialist with observed reversal"),
            ("Every decision matched and a ≥2-observation reversal","perfect specialist with enough post-reversal observations"),
            ("Every decision matched and a needed, eligible reversal","perfect specialist with eligible needed adaptation"))),
        ("Coverage, abstention, adaptation, and repeat groups",(
            ("No wrong specialist decision","no wrong specialist at any decision"),
            ("At least one wrong specialist decision","one or more wrong specialist decisions"),
            ("At least 90% correct-specialist seconds","90% or more correct-specialist time"),
            ("At least 90% correct time with eligible reversal","90% or more correct time and an eligible reversal opportunity"),
            ("G for at least half of elapsed time","G for at least half of elapsed time"),
            ("At least one ≥2-observation reversal","at least one observed reversal with two decisions"),
            ("An eligible adaptation confirmed","at least one eligible correct adaptation"),
            ("All eligible adaptations confirmed","all eligible adaptations confirmed"),
            ("An eligible adaptation missed","at least one missed eligible adaptation"),
            ("No repeat in unchanged regime","zero within-epoch repeats"),
            ("Two or more repeats in unchanged regimes","two or more within-epoch repeats"))),
        ("Fidelity within observed BUY and SELL periods",(
            ("Correct specialist on all observed BUY decisions","perfect specialist on observed BUY decisions"),
            ("Correct specialist on all observed SELL decisions","perfect specialist on observed SELL decisions"),
            ("At least 90% correct BUY time and a ≥2-observation reversal","90% or more correct time in actual BUY and enough reversal observations"),
            ("At least 90% correct SELL time and a ≥2-observation reversal","90% or more correct time in actual SELL and enough reversal observations")))
    )
    for title,cohorts in filter_sets:
        s.append("### "+title)
        s.append(r.table(("Hybrid path condition","Inventory/scenario","Seed n","Observed reversals","Reversals with ≥2 decisions",
                          "Observed epoch seconds","Gap","CI95","Win / Loss / Tie","Worst 5%"),
            [(shown,cell,n(r.count(x,"n")),n(r.count(x,"observed_reversals")),n(r.count(x,"enough_observation_reversals")),
              number(r.result(x,"total_observed_reversal_epoch_seconds"),1),r.gap(x),r.ci(x),
              " / ".join(pct(x,k) for k in ("win","loss","tie")),number(r.result(x,"worst_5pct_mean")))
               for shown,exact in cohorts for cell in r.CELLS for x in [r.episode(d,cell,exact)]]))
        if title.startswith("Group B"):
            related=[r.episode(d,cell,"perfect specialist active at every decision") for cell in r.CELLS]
            c_times=r.fsum(related,"total_observed_reversal_epoch_seconds")
            c_seeds=r.csum(related,"seeds_with_observed_reversal")
            c_turns=r.csum(related,"observed_reversals")
            continuous=[r.episode(d,cell,"perfect continuous specialist time with an observed reversal") for cell in r.CELLS]
            s.append(f"Only {n(c_seeds)} perfectly routed seeds observe a reversal. Their {n(c_turns)} "
                     f"observed reversal epochs total {number(c_times,1)} seconds from the Strategic event until the next event "
                     f"or closure. Only {n(r.csum(continuous,'n'))} episodes had both an observed reversal and correct-specialist "
                     "activation for every elapsed second. All six broad Group B point estimates are positive. "
                     "The small reversal-exposed group, particularly its singleton and empty cells, cannot establish that "
                     "correct dynamic expert activation beats or loses to G.")
    binary60=[r.episode(d,c,"perfect binary with enough post-reversal observations") for c in r.CELLS if c.startswith("60/")]
    adapting60=[r.episode(d,c,"all eligible adaptations confirmed") for c in r.CELLS if c.startswith("60/")]
    def intervals(vals):
        return ", ".join(f"{r.gap(x)} {r.ci(x)} (n={n(r.count(x,'n'))})" for x in vals)
    s.append(f"With perfect binary predictions and at least two post-reversal observations, the Strategic60 paired gaps in "
             f"schedule order are {intervals(binary60)}. When all eligible adaptations confirm, the corresponding gaps "
             f"are {intervals(adapting60)}. These results establish losses despite perfect observed binary classification or "
             "eventual correct adaptation for those selections. The classifier-perfect group can still abstain or activate "
             "the wrong specialist. The eventually adapted group can have wrong, neutral or delayed exposure elsewhere. "
             "Neither group supplies the reward of a correctly routed Hybrid at every visited state.")
    s.append("Wrong-specialist decisions are associated with worse paired gaps in all six conditions. Repeat-rich episodes do "
        "not show a consistent ordering across scenarios. In Strategic60 double and triple, their point gaps are less "
        "negative or positive relative to the corresponding zero-repeat subgroups. Initial regime, reversal exposure, "
        "episode duration and inventory differ across realized groups. "
        f"{r.link(r.TABLES/'routing_fidelity_reward_association.csv','Full conditional contrasts')} · "
        f"{r.link(r.TABLES/'perfect_prediction_reward.csv','Perfect-direction groups')} · "
        f"{r.link(r.TABLES/'perfect_routing_reward.csv','Perfect-active groups')} · "
        f"{r.link(r.TABLES/'episode_fidelity_ledger.csv.gz','Episode ledger')}")
    s.append("### Inventory, regime and execution")
    s.append("SELL contains most observed wrong-specialist exposure, especially after BUY→SELL. That placement does not locate "
        "the full-episode reward deficit. The prior audit shows Strategic60 losses concentrated on BUY-start seeds and "
        "already visible in the first five-second interval before any confirmed switch. The paired mean reward by start "
        "direction covers each policy's entire independently realized episode, including its later regimes and completion. "
        "In the frozen pure-policy comparison A leads all lot20 cells and G leads all lot60 cells overall. Pure F beat G on "
        "BUY-start seeds only in lot20 double, and A's mean exceeded G in every SELL-start cell. These are independent "
        "full-policy contrasts, which make specialist suitability a plausible contributor alongside observed routing errors. "
        "Neither the inventory comparison nor the perfect-prediction results identify an isolated expert-quality effect. "
        f"{r.link(r.LOSS/'REPORT.md','Pure-expert, initial-regime and reward-timing evidence')}")
    s.append("Native settled-interval totals can be assigned to each policy's entirely BUY, entirely SELL, or reversal-crossing "
        "intervals. The three ledger bins conserve each episode's reward, including archived terminal rewards. Straddling "
        "intervals cannot be split into exact pre/post proceeds from these archives. Observations, actions, execution amounts "
        "and termination can differ even on matched seeds. These bins are descriptive and provide no same-state counterfactual "
        f"reward. {r.link(r.TABLES/'regime_window_reward_accounting.csv')}")
    return "\n\n".join(s)


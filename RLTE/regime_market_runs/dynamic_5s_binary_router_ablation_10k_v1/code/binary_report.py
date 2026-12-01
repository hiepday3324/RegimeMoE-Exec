
"""Render the six-policy matched ablation and its realized routing diagnostics."""
from pathlib import Path

from binary_io import CELLS, MANIFESTS, NEW, OWNER, POLICIES, PREFLIGHT, PROTOCOL, SEEDS, read, require
from binary_diagnostics import csv_rows
from oracle_report import interval, label, link, md, num, pct

CONTRASTS=(
 ("C1","Binary-Hysteresis","Hybrid-5s"),
 ("C2","Binary-Immediate","Binary-Hysteresis"),
 ("C3","Oracle-Immediate","Binary-Immediate"),
 ("C4","Oracle-Hysteresis","Binary-Hysteresis"),
 ("C5","Binary-Immediate","G"),
 ("C6","Binary-Hysteresis","G"),
)
PALETTE=("#5c6979","#a4632d","#256eae","#1c8d91","#7b568b","#31764b")


class Study:
    def __init__(self,analysis):
        self.analysis=analysis
        self.paths={Path(k).name:OWNER/k for k in analysis["artifacts_sha256"]}
        self.cells=[f"{lot}/{scenario}" for lot,scenario in CELLS]
        self.pairs=csv_rows(self.paths["reward_comparisons.csv"])
        self.oracle=csv_rows(self.paths["archived_oracle_comparisons.csv"])
        self.rewards=csv_rows(self.paths["reward_by_initial_regime.csv"])
        self.routes=csv_rows(self.paths["routing_fidelity_by_condition.csv"])
        self.switches=csv_rows(self.paths["post_reversal_adaptation.csv"])
        self.classes=csv_rows(self.paths["binary_prediction_diagnostics.csv"])
        self.profile=csv_rows(self.paths["reward_inventory_diagnostics.csv"])

    def select(self,rows,cell,**fields):
        found=[r for r in rows if r["condition"]==cell and all(r[k]==str(v) for k,v in fields.items())]
        require(len(found)==1,f"One record is required for {cell}/{fields}.")
        return found[0]

    def choice(self,cell,key,regime="ALL"):
        _,a,b=next(v for v in CONTRASTS if v[0]==key)
        return self.select(self.pairs,cell,candidate=a,comparator=b,initial_regime=regime)

    def reward(self,cell,p,regime="ALL"):
        return self.select(self.rewards,cell,policy=p,initial_regime=regime)

    def route(self,cell,p,truth="ALL"):
        return self.select(self.routes,cell,policy=p,actual_regime=truth)

    def flip(self,cell,p,dir="ALL"):
        return self.select(self.switches,cell,policy=p,reversal_direction=dir)

    def pred(self,cell,p,truth="ALL",stage="Temporal later",band="ALL"):
        return self.select(self.classes,cell,policy=p,true_regime=truth,phase=stage,probability_range=band)

    def group(self,key,conclusion):
        return [label(c) for c in self.cells if self.choice(c,key)["conclusion"]==conclusion]

    def verdict(self):
        c=lambda key:len(self.group(key,"above zero"))
        binary=max(c("C5"),c("C6"))
        if binary>3:
            return "BINARY ROUTING SUFFICIENT"
        if min(c("C3"),c("C4"))>=4 and binary<=1:
            return "CLASSIFIER LIMITATION"
        if c("C2")>=4 and c("C5")>c("C6"):
            return "CONFIRMATION LIMITATION"
        if c("C1")>=4 and c("C6")>=4:
            return "TERNARY ROUTING LIMITATION"
        if all(not self.group(key,v) for key,_,_ in CONTRASTS for v in ("above zero","below zero")):
            return "INCONCLUSIVE"
        return "MIXED / CONDITION-DEPENDENT"


def display(positive,negative,total):
    details=[]
    if positive:
        details.append("above zero in "+", ".join(positive))
    if negative:
        details.append("below zero in "+", ".join(negative))
    n=total-len(positive)-len(negative)
    if n:
        details.append(f"includes zero in {n} condition{'s' if n!=1 else ''}")
    return ". ".join(x[0].upper()+x[1:] for x in details)+"."


def render(s,scientific,git):
    cells=s.cells
    route_policies=POLICIES[1:]
    f=lambda v:float(v) if v not in (None,"") else 0.
    names=("Condition",*POLICIES)
    parts=[md(names,[(label(c),*(num(s.reward(c,p)["mean_reward"],6) for p in POLICIES)) for c in cells])]
    parts.append(f"""## Decision

**{s.verdict()}**

The two Binary policies contributed {s.analysis['native_episodes']:,} independently executed episodes across six 10,000-seed matched conditions. G, Hybrid-5s and the two Oracles use 240,000 sealed archived outcomes. The evaluation retains episodes that closed before a requested reversal. These seeds were inspected in the earlier benchmark and Oracle study. This follow-up diagnoses implementations on that cohort. Global seed history remains **{read(SEEDS)['global_seed_history']}**.

Static-5s initializes the route and Temporal-5s supplies subsequent P(BUY). The Binary policies invoke the original logistic feature, normalization and probability code and nominate F at P(BUY) ≥ 0.5 and A otherwise. Binary-Hysteresis uses the original state-machine code with two confirmations. Binary-Immediate applies a single confirmation through a local binding. G cannot be nominated. BUY is the frozen positive class and the saved probabilities are decoded as fitted probabilities. The study uses the prespecified 0.5 cutoff without assuming empirical calibration is perfect. Unlike the archived Oracles, both Binary variants use only the pre-action observation and their episode-local history. The actors remain feed-forward deterministic Logistic-Normal experts without shared or expert-specific recurrent state. {link(PROTOCOL,'Registered protocol')} · {link(MANIFESTS/'model_identity_manifest.json','Frozen identities and probability meaning')}

## Paired reward comparisons

Within a cell, each of the 20,000 draws resamples complete matched seed vectors shared across contrasts. The 36 primary intervals are simultaneous at family-wise 95% using the maximum absolute centered bootstrap statistic over observed standard errors. The critical value was {s.analysis['bootstrap_critical']:.4f}. BUY-start and SELL-start intervals are exploratory. The prior 24-comparison Hybrid family and 30-comparison Oracle family retain their published uncertainty. Both reward bridges held on all 60,000 matched seeds in exact native ticks and exact arithmetic on the recorded binary64 values. {link(s.paths['bootstrap_intervals.json'],'Bootstrap and exact bridge verification')}""")
    calibration=read(MANIFESTS/"frozen_probability_evidence.json")["evidence"]
    parts.append("The frozen classifier's previously held-out reliability estimates show imperfect calibration. These are archived classifier diagnostics and have no role in selecting or tuning the ablation cutoff. "
         f"{link(MANIFESTS/'frozen_probability_evidence.json','Archived held-out calibration')}\n\n"+md(
         ("Inventory","Frozen classifier","Seeds","Brier","Expected calibration error"),
         [(x["inventory"],x["model"],x["unique_seeds"],num(x["brier"],4),num(x["expected_calibration_error"],4)) for x in calibration]))
    parts.append(md(("Condition","Contrast","Matched N","Mean Δ","Sample SD","Median Δ","Simultaneous 95% CI","Adjusted conclusion",
                     "Win / Loss / Tie","Worst 5% Δ"),
        [(label(c),f"{key} · {a} − {b}",v["matched_seeds"],num(v["mean_difference"]),num(v["sample_sd"]),num(v["median_difference"]),
          interval(v),v["conclusion"]," / ".join(pct(v[x]) for x in ("win_rate","loss_rate","tie_rate")),num(v["worst_5pct_mean"]))
          for c in cells for key,a,b in CONTRASTS for v in [s.choice(c,key)]]))
    parts.append(md(("Intervention","Family-wise evidence"),[(key+" "+a+" − "+b,
        display(s.group(key,"above zero"),s.group(key,"below zero"),6)) for key,a,b in CONTRASTS]))
    parts.append("### How much of the Oracle improvement is reproduced\n\n"+md(
       ("Condition","Binary-Hysteresis − Hybrid","Binary-Immediate − Hybrid","Oracle-Immediate − Hybrid",
        "Immediate share of Oracle−Hybrid improvement","Oracle-Immediate − Binary-Immediate"),
       [(label(c),num(bh),num(bi),num(o),pct(bi/o) if o else "—",num(f(s.choice(c,"C3")["mean_difference"])))
        for c in cells for bh in [f(s.choice(c,"C1")["mean_difference"])]
        for bi in [bh+f(s.choice(c,"C2")["mean_difference"])]
        for o in [f(s.select(s.oracle,c,candidate="Oracle-Immediate",comparator="Hybrid-5s",initial_regime="ALL")["mean_difference"])]
        ]))
    parts.append("This fraction compares differences in whole-policy means. A negative value indicates a move farther from the "
        "Oracle result. Different execution policies generate different realized market states and termination. The additive "
        "reward identities and the shared seeds do not identify a causal share of any individual routing mistake. "
        f"{link(s.paths['reward_comparisons.csv'],'Raw and adjusted intervals with lower tails')} · "
        f"{link(s.paths['archived_oracle_comparisons.csv'],'Original Oracle comparisons')}")
    parts.append("## Routing fidelity and the SELL asymmetry\n\n"+md(
        ("Condition","Policy","Decisions","Correct / wrong / G by decision","Correct / wrong / G by time",
         "BUY specialist precision","SELL specialist precision"),
        [(label(c),p,r["decisions"],
          *(" / ".join(pct(r[f"{key}_{weight}_share"]) for key in ("correct","wrong","generalist"))
            for weight in ("decision","time")),
          *(pct(s.route(c,p,q)["specialist_precision_by_decision"]) for q in ("BUY","SELL")))
          for c in cells for p in route_policies for r in [s.route(c,p)]]))
    parts.append("Elapsed active expert time is split at executed Strategic events. The correct Oracles and Binary predictions are "
       "evaluated against true direction at the pre-action pause. A Strategic event sharing the decision timestamp comes after "
       "that decision. Oracle-Immediate is 100% correct at decision boundaries and can hold the prior specialist between the "
       "event and the next observation. Both Binary variants have zero G exposure. "
       f"{link(s.paths['routing_fidelity_by_condition.csv'],'Regime-specific decision and duration denominators')}")
    parts.append(md(("Condition","Policy","Temporal SELL decisions","P(BUY) ≥ .5 during SELL","F active during SELL",
        "In old neutral band during SELL","F active within band","SELL share of wrong decisions","BUY→SELL share of wrong time"),
       [(label(c),p,q["decisions"],pct(q["predict_buy_share"]),pct(q["active_opposite_share"]),band["decisions"],
         pct(band["active_opposite_share"]),pct(f(s.route(c,p,"SELL")["wrong_decisions"])/f(s.route(c,p)["wrong_decisions"]))
           if f(s.route(c,p)["wrong_decisions"]) else "—",
         pct(f(s.flip(c,p,"BUY→SELL")["previous_specialist_seconds"])/f(s.route(c,p)["wrong_seconds"]))
           if f(s.route(c,p)["wrong_seconds"]) else "—")
        for c in cells for p in ("Hybrid-5s",*NEW)
        for q in [s.pred(c,p,"SELL")] for band in [s.pred(c,p,"SELL",band="prior Hybrid neutral band")]]))
    parts.append("The neutral-band column uses the original 0.20 < p < 0.60 interval as an offline description of uncertainty. "
        "It does not change either new policy. Binary-Immediate directly translates every false BUY during SELL into F. "
        "Binary-Hysteresis can have a different active expert while it holds a pending nomination. Each policy contributes its "
        "own observed states, so the within-band statistics cannot identify a reward effect of abstention on a shared market "
        "state. The BUY→SELL fraction measures the late wrong-expert time after an actual BUY→SELL event, excluding wrong time "
        f"from initial SELL episodes before their first reversal. {link(s.paths['binary_prediction_diagnostics.csv'])}")
    parts.append(md(("Condition","Policy","Static direction accuracy","Temporal direction accuracy","Post BUY→SELL direction accuracy",
                 "Post SELL→BUY direction accuracy"),
       [(label(c),p,pct(s.pred(c,p,stage="Static reset")["binary_accuracy"]),pct(s.pred(c,p)["binary_accuracy"]),
         pct(s.pred(c,p,"SELL","post BUY→SELL")["binary_accuracy"]),pct(s.pred(c,p,"BUY","post SELL→BUY")["binary_accuracy"]))
        for c in cells for p in ("Hybrid-5s",*NEW)]))
    parts.append("The two Oracles receive exact contemporaneous direction by design. Their information accuracy is 100% at valid "
        "decisions and has no estimated posterior or calibration score. Activation can still lag under Oracle-Hysteresis. "
        f"{link(s.paths['oracle_regime_information.csv'])}")
    parts.append("## Reversal coverage, censoring and realized adaptation\n\n"+md(
      ("Condition","Policy","Actual / observed","Rule eligible","Confirmed / missed","Unobserved / insufficient",
       "Median confirmed delay s","Wrong time after event","Switches / repeats"),
      [(label(c),p,f"{x['executed']} / {x['observed']}",x["eligible"],
        f"{x['confirmed_eligible']} / {x['missed_with_opportunity']}",
        f"{x['executed_unobserved']} / {x['observed_needed_insufficient']}",num(x["median_confirmed_delay_seconds"],1),
        pct(x["previous_specialist_fraction"]),f"{x['total_switches']} / {x['within_regime_repeat_switches']}")
       for c in cells for p in route_policies for x in [s.flip(c,p)]]))
    parts.append(md(("Condition","Binary variant","Actual reversal","Executed","Observed","Eligible / adapted",
                     "Nomination median s","Confirmed median s","Opposite-specialist time after event"),
       [(label(c),p,d,x["executed"],x["observed"],x["eligible"]+" / "+x["confirmed_eligible"],
         num(x["median_matching_nomination_delay_seconds"],1),num(x["median_confirmed_delay_seconds"],1),pct(x["previous_specialist_fraction"]))
        for c in cells for p in NEW for d in ("BUY→SELL","SELL→BUY") for x in [s.flip(c,p,d)]]))
    parts.append("Eligibility requires that a different specialist be needed at the executed event and that one later observation "
        "for immediate confirmation or two for hysteresis exist before the next reversal or closure. The linked adaptation table also "
        "supplies a common two-observation denominator. A confirmation within a short observed window can reflect a pending nomination "
        "from before the event, and this is recorded separately where applicable. Delays condition on observed nominations or "
        "successful activation, and case mixes can differ. "
        f"{link(s.paths['post_reversal_adaptation.csv'])} · {link(s.paths['executed_reversal_ledger.csv.gz'],'Actual Binary reversal ledger')}")
    parts.append("## Reward, fills and remaining inventory\n\n"+md(
        ("Condition","Policy","Sample SD","BUY N / mean","SELL N / mean","Mean completion s","Horizon liquidations",
         "Passive fill share","Worst 5% reward"),
        [(label(c),p,num(x["sample_sd"]),b["n"]+" / "+num(b["mean_reward"]),n["n"]+" / "+num(n["mean_reward"]),
          num(x["mean_completion_seconds"],2),x["horizon_liquidation_episodes"],pct(x["mean_passive_fill_share"]),num(x["worst_5pct_mean"]))
         for c in cells for p in POLICIES for x,b,n in [(s.reward(c,p,k) for k in ("ALL","BUY","SELL"))]]))
    parts.append(md(("Condition","Policy","Paired remaining lots − G at 5 s","At 5 s settled reward − G",
                     "Paired remaining lots − G at 15 s","Paired remaining lots − G at 75 s","Native liquidation lots"),
        [(label(c),p,num(t5["mean_paired_remaining_lots_minus_G"],3),num(t5["mean_gap_in_settled_interval_reward_vs_G"]),
          num(t15["mean_paired_remaining_lots_minus_G"],3),num(t75["mean_paired_remaining_lots_minus_G"],3),
          s.reward(c,p)["terminal_liquidation_lots"] or "—")
         for c in cells for p in POLICIES
         for t5,t15,t75 in [(s.select(s.profile,c,policy=p,initial_regime="ALL",native_clock_seconds=x) for x in (5,15,75))]]))
    parts.append("The time profile includes every matched seed, with zero remaining lots only after verified completion. Each "
        "policy filled its initial inventory through the native engine. Historical controls retain settled interval quantities, "
        "completion time and the horizon liquidation indicator. The historical archives do not contain individual matched prices "
        "or exact liquidation quantities. The new Binary tapes contain native matched leg price, quantity, liquidity and "
        "timestamp. The fill legs reconcile to every new interval reward and the terminal inventory and passive fill share. "
        f"{link(s.paths['reward_inventory_diagnostics.csv'])} · {link(s.paths['reward_by_initial_regime.csv'])}")
    parts.append("## Answers and research interpretation")
    c1=display(s.group("C1","above zero"),s.group("C1","below zero"),6)
    c2=display(s.group("C2","above zero"),s.group("C2","below zero"),6)
    c3=display(s.group("C3","above zero"),s.group("C3","below zero"),6)
    c4=display(s.group("C4","above zero"),s.group("C4","below zero"),6)
    c5=display(s.group("C5","above zero"),s.group("C5","below zero"),6)
    c6=display(s.group("C6","above zero"),s.group("C6","below zero"),6)
    majority=sum(f(s.flip(c,p,"BUY→SELL")["previous_specialist_seconds"])>.5*f(s.route(c,p)["wrong_seconds"])
                 for c in cells for p in NEW if f(s.route(c,p)["wrong_seconds"]))
    case=s.verdict()
    action={
      "BINARY ROUTING SUFFICIENT":"Test the supported binary rule on untouched cohorts before considering deployment. Use the matched Oracle gaps to judge the remaining value of better regime information.",
      "CLASSIFIER LIMITATION":"Prioritize practical regime recognition, especially the SELL and post-reversal error patterns below. Keep the frozen specialists fixed for that study and develop on an independent population.",
      "CONFIRMATION LIMITATION":"Study confirmation timing with the same binary mapping and frozen expert stack on independent development and evaluation seeds.",
      "TERNARY ROUTING LIMITATION":"Study the nomination and abstention behavior under the same confirmation rule on an independent population. The observed improvement concerns the combined nomination policy.",
      "MIXED / CONDITION-DEPENDENT":"Investigate the bottleneck separately by inventory and scenario. Compare the nomination, confirmation and regime-information contrasts before choosing the next independent test.",
      "INCONCLUSIVE":"Gather independent evidence on the same fixed policy contrasts before choosing a deployable routing change.",
    }[case]
    parts.append("\n".join((
      f"1. **Does binary nomination improve Hybrid-5s with confirmation held fixed?** {c1} It changes both the set of permissible nominees and the threshold boundaries.",
      f"2. **Does immediate activation improve Binary routing outcomes?** {c2} The independently published Oracle comparison favored immediate activation in all six conditions. Under imperfect predictions, the Binary comparison also includes any extra incorrect or repeated switches caused by acting on those predictions immediately.",
      f"3. **Can either Binary policy beat G?** Binary-Immediate {c5[0].lower()+c5[1:]} Binary-Hysteresis {c6[0].lower()+c6[1:]}",
      f"4. **How far are the policies from their Oracle controls?** Oracle-Immediate minus Binary-Immediate. {c3} Oracle-Hysteresis minus Binary-Hysteresis. {c4} The mean gaps and simultaneous intervals are in C3 and C4.",
      "5. **Does regime information remain a limitation?** C3 and C4 hold binary expert mapping and the respective confirmation rule fixed and substitute exact contemporaneous information. A supported Oracle advantage identifies an information limitation of the complete policy under those rules. The aggregate gap can include execution feedback and differing reversal exposure.",
      f"6. **Do BUY→SELL errors account for most wrong-specialist time?** They account for a majority in {majority} of the 12 Binary policy-by-condition observations. The table separates wrong time after an executed BUY→SELL from the broader SELL error rate. Actual realized exposure, particularly early closure, changes those denominators.",
      "7. **Why do the inventories differ?** The evidence below compares regime recognition, exposure and early execution by inventory. Inventory size, policy training and the resulting market paths all differ. The study identifies whole-policy differences within a matched condition.",
      f"8. **What is the strongest supported next intervention?** {action}",
    )))
    for lot in (20,60):
        group=[c for c in cells if c.startswith(f"{lot}/")]
        pairs=" · ".join(f"{c.split('/')[1]} {num(s.choice(c,'C5')['mean_difference'])} {interval(s.choice(c,'C5'))}" for c in group)
        error=s.pred(group[-1],NEW[1],"SELL")["predict_buy_share"]
        lag=s.flip(group[-1],NEW[0],"BUY→SELL")["median_confirmed_delay_seconds"]
        parts.append(f"Strategic{lot} Binary-Immediate − G by schedule ({pairs}). In the triple-reversal cell, Binary-Immediate "
                     f"predicted BUY on {pct(error)} of Temporal decisions during SELL. The Binary-Hysteresis median confirmed "
                     f"BUY→SELL delay in that cell was {num(lag,1)} seconds.")
    pf=read(PREFLIGHT)
    parts.append(f"""## Reproducibility and archive schema

The preflight reproduced all six previously reported Oracle−G and Hybrid−G contrasts from the archives. All {pf['unit_tests']} semantic tests passed, including the exact 0.5 tie rule, label-independent inputs and confirmation resets. {pf['one_vs_eight_matches']} Binary trajectories matched across one and eight native workers, including actions, routes, fills, timing and reward. {pf['archived_control_replays']} diagnostic archived control replays matched their traces. Smoke and replay episodes are accounted for separately.

The {s.analysis['partitions']} immutable NPZ partitions each store matched episode rows, decision rows, original float32 observations, explicit actual Strategic reversals, a routing array with predicted BUY and confirmed switch flags, exact fill prices and quantities, and the per-episode native reference bid. A fill identifies a local episode and decision index. Active legs use mode 0, passive legs use mode 1, and native terminal liquidation legs have their own flag. The Binary archive contains {s.analysis['native_decisions']:,} decisions and {s.analysis['priced_fill_legs']:,} priced native fill legs. The analysis verifies each step against native position and reward accounting. The full baseline inventory preserved {scientific['files']:,} protected hashes. The scoped Git audit verified {git['files_compared']:,} metadata paths. {link(s.paths['binary_episode_results.csv'])} · {link(MANIFESTS/'archive_schema.json','Exact storage schema')} · {link(MANIFESTS/'binary_preflight.json','Preflight evidence')} · {link(MANIFESTS/'integrity_audit.json','Integrity evidence')} · {link(OWNER/'complete.json','Completion receipt')}""")
    return "\n\n".join(parts)

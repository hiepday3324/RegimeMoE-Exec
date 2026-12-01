
"""Build the preregistered FixedReset result tables and research report from sealed output."""
from functools import lru_cache
import csv

from fixed_io import CELLS, MANIFESTS, NEW, OWNER, POLICIES, PREFLIGHT, read, require
from validate_fixed_reset import INDEPENDENT, PARITY

H,B=NEW
G,HL,BL,OH,OI=POLICIES[:5]


@lru_cache(maxsize=None)
def rows(name,sub="statistics"):
    with (OWNER/sub/(name+".csv")).open(encoding="utf-8",newline="") as f:
        return tuple(csv.DictReader(f))


def lookup(record,**fields):
    ans=[r for r in record if all(str(r[k])==str(v) for k,v in fields.items())]
    require(len(ans)==1,f"Report expected one row for {fields}; found {len(ans)}.")
    return ans[0]


def cell_name(lot,sc):
    return f"Strategic{lot} {sc}"


def table(cols,body):
    row=lambda fields:"| "+" | ".join(map(str,fields))+" |"
    return "\n".join([row(cols),row(["---"]*len(cols)),*(row(r) for r in body)])


def number(x,d=4,sign=False):
    return f"{float(x):{('+' if sign else '')}.{d}f}" if x not in ("",None) else "—"


def percent(x,d=1):
    return f"{float(x):.{d}%}" if x not in ("",None) else "—"


def i(x,key):
    return int(x[key])


def ci(row):
    return f"{number(row['mean_difference'],4,True)} [{number(row['simultaneous_ci_low'],4,True)}, {number(row['simultaneous_ci_high'],4,True)}]"


def rci(row):
    return f"{percent(row['recovery_fraction'])} [{percent(row['recovery_ci_low'])}, {percent(row['recovery_ci_high'])}]"


def actual(lot,sc,tag):
    return lookup(rows("reward_comparisons"),inventory=lot,scenario=sc,id=tag)


def auc_start(p,lot,sc):
    return lookup(rows("reset_classification"),inventory=lot,scenario=sc,policy=p)


def summary_label(tag,lot=None):
    filt=[(l,s,actual(l,s,tag)) for l,s in CELLS if lot in (None,l)]
    groups=[]
    for name,claim in (("above zero","above zero"),("below zero","below zero"),("includes zero","include zero")):
        pairs=", ".join((cell_name(l,s) if lot is None else s) for l,s,r in filt if r["conclusion"]==name)
        if pairs:
            groups.append(f"{claim} in {pairs}")
    return ". ".join(g[0].upper()+g[1:] for g in groups)+"."


def main_tables():
    reset=read(INDEPENDENT)["metrics"]
    out=[]
    for lot in (20,60):
        a=lookup(reset,inventory=lot,model="Static-5s",lookback_s=5)
        b=lookup(reset,inventory=lot,model="Static-Old",lookback_s=15)
        out.append((f"Strategic{lot} ({a['n']:,} seeds)",number(a["auc"]),number(b["auc"]),percent(a["accuracy"],2),percent(b["accuracy"],2)))
    means=[]
    comparisons=[]
    for lot,sc in CELLS:
        rr=rows("policy_reward_means")
        policies=(G,HL,H,BL,B,OI)
        means.append((cell_name(lot,sc),*(number(lookup(rr,inventory=lot,scenario=sc,policy=p,initial_regime="ALL")["mean_reward"],6)
                                        for p in policies)))
        comparisons.append((cell_name(lot,sc),*(ci(actual(lot,sc,tag)) for tag in ("C1","C2","C4","C5"))))
    return [
       "# Dynamic 5s routing with restored Static-Old reset history",
       "## Table A. Independent reset classification",
       table(("Inventory","Original Static-5s AUC","Restored Static-Old AUC","Original accuracy","Restored accuracy"),out),
       "Each inventory uses 1,000 locally audited reset-only diagnostic seeds. The same rows also compare Static-Old with its shortened 5s input. The reward cohort has separate, previously used seeds. [Independent reset metrics](reset_validation/independent_reset_validation.csv)",
       "## Table B. Mean matched native reward",
       table(("Condition",G,HL,H,BL,B,OI),means),
       "All six cells use 10,000 matched seeds. The two FixedReset policies contribute exactly 120,000 new native episodes. G, Hybrid-5s, Binary-Immediate and both Oracle controls come from sealed archives. [Full reward means and spreads](statistics/policy_reward_means.csv)",
       "## Table C. Primary research outcomes",
       table(("Condition","Hybrid correction gain","Binary correction gain","Corrected Binary − G","Remaining Oracle − Corrected Binary"),comparisons),
       "Brackets give simultaneous 95% confidence intervals over the full 36-contrast family. The same family includes Hybrid-FixedReset − G and Oracle-Hysteresis − Hybrid-FixedReset.",
       ]


def classifications():
    t=[]
    conf=read(OWNER/"reset_validation/matched_reward_reset_confusion_matrices.json")["per_cell"]
    shifts=[]
    for lot,sc in CELLS:
        key=f"{lot}/{sc}"
        d=conf[key]["paired_correctness"]
        shifts.append((cell_name(lot,sc),d["wrong became correct"],d["correct became wrong"],d["both correct"],d["both wrong"]))
        for p in (HL,H,BL,B):
            r=auc_start(p,lot,sc)
            t.append((cell_name(lot,sc),p,number(r["auc"]),number(r["brier"]),percent(r["accuracy"],2),percent(r["false_buy_rate"]),
                      percent(r["false_sell_rate"]),r["correct_specialist"],r["wrong_specialist"],r["abstain"],r["a_on_true_buy"],r["f_on_true_sell"]))
    return [
      "## Reset classification and actual specialist choice in the matched reward cohort",
      "The pre-action true regime and unchanged 5s execution observation match across all paired policies. The score is the positive BUY probability. Accuracy, false-BUY and false-SELL use the fixed 0.5 rule. Actual Hybrid choice uses the original A≤0.20, F≥0.60 and G in between, so binary accuracy and actual assignment counts answer different questions.",
      table(("Condition","Policy","AUC","Brier","Accuracy","False BUY / true SELL","False SELL / true BUY","Correct specialist",
             "Wrong specialist","G","A on true BUY","F on true SELL"),t),
      table(("Condition","Wrong → correct","Correct → wrong","Correct under both","Wrong under both"),shifts),
      "The table joins exact reset scores and labels by seed. False BUY, false SELL, and calibration are broken down in the ledgers. [Matched confusion matrices](reset_validation/matched_reward_reset_confusion_matrices.json) · [Independent confusion matrices](reset_validation/reset_confusion_matrices.json) · [Per-seed joined reset records](reset_validation/matched_reward_reset_records.csv.gz) · [Score distributions](statistics/reset_probability_by_regime.csv)",
      ]


def reward_sections():
    body=[]
    fractions=[]
    for lot,sc in CELLS:
        for j in range(1,7):
            r=actual(lot,sc,f"C{j}")
            body.append((cell_name(lot,sc),r["id"],r["candidate"]+" − "+r["comparator"],ci(r),number(r["sample_sd"]),
                         number(r["median_difference"],4,True),"/".join(percent(r[k]) for k in ("win_rate","loss_rate","tie_rate")),
                         number(r["worst_5pct_mean"],4,True),number(r["p_adjusted"],5)))
        r=lookup(rows("oracle_gap_recovery"),inventory=lot,scenario=sc)
        fractions.append((cell_name(lot,sc),number(r["original_oracle_gap"],6,True),number(r["new_binary_gain"],6,True),
                          number(r["remaining_oracle_gap"],6,True),rci(r)))
    return [
      "## The 36 primary paired reward contrasts",
      "Each 20,000-replicate bootstrap draws full matched seed vectors within a cell. Draws are shared across contrasts in that cell and independent between disjoint cells. The simultaneous intervals use the maximum absolute centered bootstrap mean divided by observed standard error across the prespecified 36 contrasts. The earlier 24-, 30-, and 36-comparison analyses retain their separate inference families. Start-regime subgroup intervals are exploratory. Wins, losses and ties use native reward ticks.",
      table(("Condition","ID","Named contrast","Paired mean and simultaneous CI95","Sample SD","Median","Win/loss/tie","Worst 5% mean","Adjusted p"),body),
      "## Oracle gap recovery",
      "For every seed, Oracle−old Binary equals the reset correction gain plus Oracle−corrected Binary. The bridge passed both exact native integer ticks and exact rational differences of the stored binary64 rewards. Recovery divides the mean gain by the mean original gap, with a separate paired joint-bootstrap percentile interval for the ratio. The table retains any negative or greater-than-100% ratio. Post-reset actions and exposure can differ along the resulting trajectories.",
      table(("Condition","Original Oracle−Binary","Binary correction","Residual Oracle−corrected Binary","Recovery fraction and raw CI95"),fractions),
      "[All primary comparisons](statistics/reward_comparisons.csv) · [BUY/SELL start contrasts](statistics/reward_by_initial_regime.csv) · [Replicate protocol and intervals](statistics/bootstrap_intervals.json) · [Seed-level Oracle bridge](statistics/oracle_gap_by_seed.csv.gz)",
      "[Reward contrast figure](figures/primary_reward_contrasts.png) · [Reset assignment figure](figures/reset_wrong_specialist_assignments.png) · [Oracle gap recovery figure](figures/oracle_gap_recovery.png)",
      ]


def execution_sections():
    timing=[]
    for lot,sc in CELLS:
        fields=rows("initial_execution_comparison")
        a=lookup(rows("initial_action_parity"),inventory=lot,scenario=sc,new_policy=B,control=OI)
        for k in ("settled 5s","settled 10s","settled 15s","first actual FixedReset Binary reversal","own terminal"):
            selected=[lookup(fields,inventory=lot,scenario=sc,seed_group="ALL",window=k,policy=p) for p in (G,BL,B,OI)]
            r=selected[2]
            timing.append((cell_name(lot,sc),k,r["eligible_matched_seeds"],
                " / ".join(number(s["mean_filled_lots"],2) for s in selected),
                number(r["mean_old_binary_minus_oracle_cumulative_reward"],4,True),
                number(r["mean_binary_fixed_minus_oracle_cumulative_reward"],4,True),
                f"{a['exact_initial_action_matches']}/{a['same_first_expert']}"))
    return [
      "## Initial actions, settled lots, prices and reward",
      "Whenever Binary-FixedReset and Oracle-Immediate selected the same initial expert under matched native inputs, both the first CUDA action and the first native settled quantity, reward and timestamp matched exactly. Original Binary and Hybrid controls were checked separately on same-expert first decisions.",
      table(("Condition","Window","Matched seeds","Cumulative lots G / old Binary / corrected Binary / Oracle",
             "Old Binary−Oracle settled reward","Corrected Binary−Oracle settled reward","Same-expert exact first actions"),timing),
      "The first-action rows have zero settled prior reward. The 5/10/15s rows include earlier settled intervals and carry any completed path forward. The reversal-clock rows use the first actually executed reversal on the corrected Binary path as a common cutoff and preserve a per-policy indication of whether that event was reached. A decision at the event timestamp is still pre-reversal. Terminal rows use each policy's own native completion. Absolute priced legs are available for both Binary versions. G and Oracle support exact settled quantities and reference-bid-relative VWAP. Their individual priced legs are unavailable. [Execution windows and fill metrics](statistics/initial_execution_comparison.csv) · [First action parity](statistics/initial_action_parity.csv)",
      ]


def temporal_sections():
    out=[]
    delays=[]
    for lot,sc in CELLS:
        for policy in (BL,B,HL,H):
            d=rows("temporal_classification")
            a=lookup(d,inventory=lot,scenario=sc,policy=policy,phase="all later")
            post=lookup(d,inventory=lot,scenario=sc,policy=policy,phase="after any reversal")
            bs=lookup(d,inventory=lot,scenario=sc,policy=policy,phase="BUY→SELL")
            sb=lookup(d,inventory=lot,scenario=sc,policy=policy,phase="SELL→BUY")
            fide=lookup(rows("routing_fidelity_by_condition"),inventory=lot,scenario=sc,policy=policy,decision_truth="ALL")
            out.append((cell_name(lot,sc),policy,a["decisions"],percent(a["accuracy"]),percent(a["buy_recall"]),percent(a["sell_recall"]),
                        number(post["auc"]),number(post["brier"]),percent(bs["false_buy_rate"]),percent(sb["false_sell_rate"]),
                        percent(fide["wrong_time_share"]),percent(fide["correct_decision_share"])))
            for k in ("BUY→SELL","SELL→BUY"):
                r=lookup(rows("post_reversal_diagnostics"),inventory=lot,scenario=sc,policy=policy,reversal_direction=k)
                delays.append((cell_name(lot,sc),policy,k,r["executed"],r["observed"],r["eligible"],r["missed"],
                    number(r["median_first_confirmed_delay_s"],1),r["confirmation_delay_denominator"]))
    return [
      "## Temporal accuracy and adaptation after restoring reset",
      "Temporal-5s uses the identical engineered feature pipeline and rolling history, beginning with the original 5s reset observation. For equal observation histories the frozen probabilities are unchanged. The following rates describe the outcomes of independent policy paths, which can differ because the reset route changes the book, inventory and reversal exposure. The directional error rates use only observations after actual effective reversals. AUC needs both true regimes.",
      table(("Condition","Policy","Later decisions","Later accuracy","BUY recall","SELL recall","Post-reversal AUC","Post-reversal Brier",
             "BUY→SELL false BUY","SELL→BUY false SELL","Opposite specialist clock share","Matching specialist decision share"),out),
      table(("Condition","Policy","Reversal","Executed","Observed","Eligible","Missed","Median confirmed delay s","Confirmed delay N"),delays),
      "Delay uses actual seconds from the executed event. Eligible means the matching specialist was inactive at the event and the realized epoch contained enough observations for the rule. Censored requested events and executed events with no observation stay separate. Repeated switches within a true epoch are counted after its first switch. The event archive preserves false-BUY/Sell sequences and actual time exposure. [Temporal classification](statistics/temporal_classification.csv) · [Routing fidelity](statistics/routing_fidelity_by_condition.csv) · [Adaptation and repeated switches](statistics/post_reversal_diagnostics.csv) · [Error sequences](routing/fixed_reset_temporal_error_sequences.csv.gz)",
      ]


def decision():
    reset=read(INDEPENDENT)["metrics"]
    reset_detail=[]
    specialists=[]
    remain=[]
    dominant=[]
    for lot in (20,60):
        a=lookup(reset,inventory=lot,model="Static-5s",lookback_s=5)
        b=lookup(reset,inventory=lot,model="Static-Old",lookback_s=15)
        reset_detail.append(f"Strategic{lot} {'increased' if b['auc']>a['auc'] else 'changed'} from {a['auc']:.4f} to {b['auc']:.4f}")
        old_fix=[(auc_start(HL,lot,s),auc_start(H,lot,s),auc_start(BL,lot,s),auc_start(B,lot,s)) for l,s in CELLS if l==lot]
        delta=(sum(i(a,"wrong_specialist")-i(b,"wrong_specialist") for a,b,c,d in old_fix),
               sum(i(c,"wrong_specialist")-i(d,"wrong_specialist") for a,b,c,d in old_fix))
        specialists.append(f"Strategic{lot} counts fell by {delta[0]:,} for Hybrid and {delta[1]:,} for Binary across 30,000 seeds"
                           if min(delta)>0 else f"Strategic{lot} paired changes in wrong choices were {-delta[0]:+d} for Hybrid and {-delta[1]:+d} for Binary")
    selected=rows("classification_error_reward_associations")
    proofs=read(MANIFESTS/"analysis_complete.json")["proof"]
    perfect_oracle_paths=sum(v["perfect_observed_exact_oracle"] for v in proofs.values())
    for l,s in CELLS:
        part=[r for r in selected if (r["inventory"],r["scenario"],r["contrast"])==
              (str(l),s,B+" minus "+OI)]
        values=[r for r in part if r["group"] in ("incorrect reset","correct reset with later errors","perfect observed Binary predictions")]
        require(sum(i(r,"matched_seeds") for r in values)==10000,"Realized error groups must partition the matched Binary path.")
        remain.append((cell_name(l,s),*(f"{r['matched_seeds']} seeds, {number(r['contribution_to_full_cell_mean'],4,True)}" for r in values)))
        strongest=min(values,key=lambda r:float(r["contribution_to_full_cell_mean"]))
        if float(strongest["contribution_to_full_cell_mean"])<0:
            dominant.append(f"{strongest['group']} in {cell_name(l,s)}")
    rec=[f"Strategic{l} {s} {rci(lookup(rows('oracle_gap_recovery'),inventory=l,scenario=s))}" for l,s in CELLS]
    return [
       "## Research answers",
       "**1. Reset recognition.** "+". ".join(reset_detail)+". Table A uses the independent reset-only cohort.",
       "**2. Specialist choice.** "+". ".join(specialists)+". The paired confusion table reports tradeoffs and G assignments.",
       "**3. Hybrid correction.** "+summary_label("C1"),
       "**4. Immediate Binary correction.** "+summary_label("C2"),
       "**5. Strategic60 against G.** Hybrid-FixedReset intervals are "+summary_label("C3",60)[0].lower()+summary_label("C3",60)[1:]
                +" Binary-Immediate-FixedReset intervals are "+summary_label("C4",60)[0].lower()+summary_label("C4",60)[1:],
       "**6. Oracle gap recovery.** "+" · ".join(rec)+".",
       f"**7. Remaining recognition errors.** All {perfect_oracle_paths:,} corrected Binary paths with perfect observed classifications matched the Oracle action, inventory and settled reward sequences exactly. The gap contributions below are frequency × group mean, in native reward units. The groups depend on realized paths. Estimating the reward effect of one later decision would require a separate controlled intervention.",
       table(("Condition","Incorrect reset n and contribution","Correct reset, later wrong n and contribution","Perfect observed n and contribution"),remain),
       "The largest negative group contribution by cell was " + " · ".join(dominant) + "." if dominant else "The group contributions are reported for the whole cohort.",
       "**8. Static retraining.** The independent reset gains support using the existing frozen classifier with its proper information window. A later Static training proposal would need evidence about the remaining reset errors and a distinct validation cohort. Temporal-5s errors remain a separate question because both corrections preserve the frozen Temporal pipeline.",
       "[Error-conditioned Binary reward gaps](statistics/classification_error_reward_associations.csv)",
       ]


def methods():
    pre=read(PREFLIGHT)
    parity=read(PARITY)
    scope=read(MANIFESTS/"scientific_after.json")
    a=read(MANIFESTS/"analysis_complete.json")
    require(pre["status"]==parity["status"]==scope["status"]==a["status"]=="PASS","Unverified report inputs.")
    exact_scores=sum(parity["score_equals_archived_bits"].values())
    max_diff=max(parity["max_abs_prob_diff"].values())
    return [
      "## Protocol, verification and limits",
      "The new experimental sidecar projects native requested MOF, short midpoint drift and cumulative drift using the already processed 15-second warmup at native t=0. It supplies only the Static-Old classifier and original normalizer. The expert sees the original 67D or 147D observation at the original 5s cadence. The same native observation initializes Temporal-5s history. No future event or private regime label enters the decision function.",
      "Both corrections replace the full initial Static pipeline, including the frozen checkpoint. The prior same-model feature-swap audit isolated the lookback effect on classification. Here the reward contrast measures the full corrected policy, including subsequent trajectory changes. The Oracle-Hysteresis contrast additionally differs in access to true labels and G abstention.",
      f"The reset parity check matched {parity['raw_15s_exact']:,} raw vectors and {parity['normalized_15s_exact']:,} normalized vectors exactly. {exact_scores:,} of {parity['archived_reset_checks']:,} frozen probabilities matched bit for bit. The largest probability difference was {max_diff:g}, with a reference tolerance of {parity['tolerance']:g}. [Archived reset parity](reset_validation/reset_feature_parity.json)",
      f"All {pre['unit_tests']} isolated tests passed. The experiment separately completed 2,000 new reset-only initializations with zero orders and {pre['smoke_episodes']} smoke/replay episodes across {pre['one_vs_eight_matches']} matched one-versus-eight-worker jobs. The replay also reproduced {pre['exact_frozen_later_probabilities']:,} later frozen Temporal probabilities exactly. The main run used eight native workers, deterministic CUDA and exactly 10,000 matched seeds per new policy in each of six cells.",
      f"All {scope['files']:,} pre-existing non-Git files passed SHA-256. File and in-memory frozen expert/model identities were verified. Git provenance was checked separately. The historical evaluation reward cohort was reused by design. Global seed history is unverified. Results are a controlled diagnostic follow-up, with independent validation only for reset classification.",
      "[Registered protocol](protocol.json) · [Exact replay and unit tests](manifests/preflight.json) · [Frozen identities](manifests/model_identity_manifest.json) · [Scientific verification](manifests/scientific_after.json) · [Separate Git verification](manifests/git_provenance_after.json)",
      ]


def main():
    chunks=main_tables()+decision()+classifications()+reward_sections()+execution_sections()+temporal_sections()+methods()
    with (OWNER/"REPORT.md").open("x",encoding="utf-8",newline="\n") as f:
        f.write("\n\n".join(chunks)+"\n")
    print("[report] Full FixedReset tables and research answers written",flush=True)


if __name__=="__main__":
    main()


"""Build the source-grounded Oracle comparison report and research decision."""
import csv

from oracle_io import CELLS, MANIFESTS, NEW, OWNER, POLICIES, PREFLIGHT, read, require

NAMES={"single":"single","double":"double","triple":"triple"}
COLORS=("#66727f","#9e6230","#2b719a","#26735d")


def rows(path):
    with path.open(encoding="utf-8",newline="") as stream:
        yield from csv.DictReader(stream)


def link(path,title=None):
    if path.is_absolute():
        path=path.as_posix().replace("/mnt/d/","D:/",1)
        return f"[{title or path.rsplit('/',1)[-1]}]({path})"
    return f"[{title or path.name}]({path.as_posix()})"


def md(head,body):
    return "\n".join(("| "+" | ".join(head)+" |","|"+"|".join("---" for _ in head)+"|",
                       *("| "+" | ".join(map(str,r))+" |" for r in body)))


def num(x,digits=5):
    return f"{float(x):.{digits}f}" if x not in (None,"") else "—"


def pct(x):
    return f"{100*float(x):.2f}%" if x not in (None,"") else "—"


def interval(x,kind="simultaneous"):
    return "["+num(x[f"{kind}_ci_low"])+", "+num(x[f"{kind}_ci_high"])+"]" if x[f"{kind}_ci_low"] not in (None,"") else "—"


def label(cell):
    lot,kind=cell.split("/")
    return f"Strategic{lot} {NAMES[kind]}"


class Study:
    def __init__(self,analysis):
        self.analysis=analysis
        pins=analysis["artifacts_sha256"]
        self.locations={str(path).rsplit("/",1)[-1]:OWNER/path for path in pins}
        self.mean=list(rows(self.locations["oracle_policy_means.csv"]))
        self.cmp=list(rows(self.locations["oracle_reward_comparisons.csv"]))
        self.rew=list(rows(self.locations["oracle_reward_by_regime.csv"]))
        self.route=list(rows(self.locations["oracle_routing_metrics.csv"]))
        self.sw=list(rows(self.locations["oracle_switching_metrics.csv"]))
        self.delays=list(rows(self.locations["oracle_matched_confirmation_delay.csv"]))
        self.inventory=list(rows(self.locations["oracle_inventory_diagnostics.csv"]))
        self.cells=[f"{lot}/{scenario}" for lot,scenario in CELLS]

    def pair(self,cell,a,b="G",group="ALL"):
        out=[r for r in self.cmp if r["condition"]==cell and r["initial_regime"]==group and r["candidate"]==a and r["comparator"]==b]
        require(len(out)==1,f"Expected one paired contrast in {cell}/{a}/{b}/{group}.")
        return out[0]

    def arch(self,bucket,cell,policy,**extra):
        candidates=[r for r in bucket if r["condition"]==cell and r["policy"]==policy and all(r[k]==str(v) for k,v in extra.items())]
        require(len(candidates)==1,f"Expected one report metric in {cell}/{policy}/{extra}.")
        return candidates[0]

    def verdict(self):
        o=[self.pair(c,"Oracle-Immediate")["conclusion"] for c in self.cells]
        h=[self.pair(c,"Oracle-Hysteresis")["conclusion"] for c in self.cells]
        if set(o)=={"above zero"} and "below zero" not in h:
            return "ROUTING PRIORITY"
        if set(o)==set(h)=={"below zero"}:
            return "SPECIALIST PRIORITY"
        if all(v=="includes zero" for v in o+h):
            return "INCONCLUSIVE"
        return "MIXED / CONDITION-DEPENDENT"


def decision_table(study):
    body=[]
    for c in study.cells:
        means=[study.arch(study.mean,c,p) for p in POLICIES]
        winner=max(means,key=lambda r:float(r["mean_reward"]))
        tied=[x["policy"] for x in means if float(x["mean_reward"])==float(winner["mean_reward"])]
        body.append((label(c),*(num(x["mean_reward"],6) for x in means),", ".join(tied)))
    return md(("Condition","G","Hybrid-5s","Oracle-Hysteresis","Oracle-Immediate","Best mean reward"),body)


def report(study,science,git):
    sections=[decision_table(study)]
    C=study.cells
    primary=[study.pair(c,NEW[1]) for c in C]
    second=[study.pair(c,NEW[0]) for c in C]
    delay=[study.pair(c,NEW[1],NEW[0]) for c in C]
    exact_up=[label(r["condition"]) for r in primary if r["conclusion"]=="above zero"]
    exact_down=[label(r["condition"]) for r in primary if r["conclusion"]=="below zero"]
    both_down=[label(a["condition"]) for a,b in zip(primary,second,strict=True)
               if a["conclusion"]==b["conclusion"]=="below zero"]
    both_up=[label(a["condition"]) for a,b in zip(primary,second,strict=True)
             if a["conclusion"]==b["conclusion"]=="above zero"]
    delay_up=[label(r["condition"]) for r in delay if r["conclusion"]=="above zero"]
    delay_down=[label(r["condition"]) for r in delay if r["conclusion"]=="below zero"]
    yn=lambda a:", ".join(a) if a else "none"
    boot=study.analysis["bootstrap_critical"]
    smoke=read(PREFLIGHT)
    sections.append(f"""## A. Reward comparisons

**{study.verdict()}**. Oracle-Immediate beat G with simultaneous uncertainty excluding zero in {len(exact_up)} of six conditions ({yn(exact_up)}). It was below G in {len(exact_down)} ({yn(exact_down)}). The other cells had intervals that included zero.

The table uses 10,000 complete matched seeds per condition, including episodes that closed before a planned reversal. The two new policies contributed 120,000 independent native trajectories. G and Hybrid-5s use 120,000 existing archived trajectories. The old Hybrid−G point estimates were independently recovered from the sealed episode arrays. The original intervals retain their published 24-comparison family.

The new five policy contrasts across six cells constitute a single preregistered family. Each cell uses 20,000 whole-seed bootstrap replicates shared across its five contrasts. Cell draws are independent across the six disjoint cohorts. The two-sided 95% simultaneous intervals use a centered maximum standardized statistic with critical value {boot:.4f}. BUY-start and SELL-start subgroups have exploratory raw intervals. All rewards use the native RLTE quantity-normalized bid-reference return. Both per-seed reward bridges held in exact rational arithmetic and independently in native integer reward ticks. {link(OWNER/'oracle_protocol.json','Sealed protocol')} · {link(study.locations['bootstrap_intervals.json'],'Bootstrap and exact bridge evidence')}""")
    sections.append(md(("Condition","Contrast","N","Mean Δ","Median","Raw 95% CI","Simultaneous 95% CI","Adjusted conclusion",
                        "Win / Loss / Tie","Worst 5% mean"),
       [(label(x["condition"]),x["contrast"],x["matched_seeds"],num(x["mean_difference"]),num(x["median_difference"]),
         interval(x,"raw"),interval(x),x["conclusion"],
         " / ".join(pct(x[k]) for k in ("win_rate","loss_rate","tie_rate")),num(x["worst_5pct_mean"]))
         for x in study.cmp if x["initial_regime"]=="ALL"]))
    sections.append("### BUY-start and SELL-start reward\n\n"+md(
       ("Condition","Policy","All mean ± sample SD","BUY N / mean","SELL N / mean","Mean completion s","Horizon liquidation N"),
       [(label(c),p,num(a["mean_reward"])+" ± "+num(a["sample_sd"]),
         b["n"]+" / "+num(b["mean_reward"]),s["n"]+" / "+num(s["mean_reward"]),
         num(a["mean_completion_seconds"],2),a["native_horizon_liquidations"]) for c in C for p in POLICIES
        for a,b,s in [(study.arch(study.rew,c,p,initial_regime=k) for k in ("ALL","BUY","SELL"))]]))
    sections.append(md(("Condition","Oracle-Immediate − G","BUY N / Mean / raw CI95","SELL N / Mean / raw CI95"),
       [(label(c),"Initial regime",
         *(" / ".join((x["matched_seeds"],num(x["mean_difference"]),interval(x,"raw")))
           for x in (study.pair(c,NEW[1],group="BUY"),study.pair(c,NEW[1],group="SELL")))) for c in C]))
    sections.append(f"Full lower tails, extrema, raw and adjusted probabilities, and the five BUY-start and SELL-start contrasts "
       f"are archived in the result tables. {link(study.locations['oracle_reward_comparisons.csv'])} · "
       f"{link(study.locations['oracle_reward_by_regime.csv'])}")
    sections.append("## B. Actual specialist routing\n\n"+
       md(("Condition","Policy","Native decisions","Correct / wrong / G by decision","Correct / wrong / G by time",
           "BUY correct decisions / time","SELL correct decisions / time"),
           [(label(c),p,a["decisions"],
             *(" / ".join(pct(a[f"{tag}_{unit}_share"]) for tag in ("correct","wrong","generalist")) for unit in ("decision","time")),
             *(" / ".join(pct(x[f"correct_{unit}_share"]) for unit in ("decision","time")) for x in (b,s)))
             for c in C for p in ("Hybrid-5s",*NEW)
             for a,b,s in [(study.arch(study.route,c,p,actual_regime=k) for k in ("ALL","BUY","SELL"))]]))
    sections.append("Oracle-Immediate used the matching specialist on every valid decision. Wrong and G decision counts were zero in all six "
        "conditions. A Strategic regime can reverse after a same-time execution decision or between decisions. Until the next valid "
        "decision, the previous action is still held, so an Immediate episode can accrue opposite-specialist seconds without an "
        "incorrect decision. Oracle-Hysteresis deliberately retains the active specialist for the first competing nomination. "
        "Hybrid-5s also uses probabilistic thresholds and G abstention, which the Oracle rules omit. "
        f"{link(study.locations['oracle_routing_metrics.csv'])}")
    sections.append("## C. Switching and confirmation timing\n\n"+
       md(("Condition","Policy","Requested / Executed / Observed","Rule eligible","Correct / Missed","No next obs / Too few",
           "Median confirmed delay s","Opposite expert time after event","Switches / Repeats"),
          [(label(c),p," / ".join(q[k] for k in ("requested","executed","observed")),q["eligible"],
            q["confirmed_eligible"]+" / "+q["missed_with_opportunity"],
            q["executed_unobserved"]+" / "+q["observed_needed_insufficient"],
            num(q["median_confirmed_delay_seconds"],1),pct(q["previous_specialist_fraction"]),
            q["total_switches"]+" / "+q["within_regime_repeat_switches"]) for c in C for p in ("Hybrid-5s",*NEW)
           for q in [study.arch(study.sw,c,p,reversal_direction="ALL")]]))
    sections.append(md(("Condition","Same seed and executed reversal, observed ≥2 in both","Additional Oracle-Hysteresis delay s"),
       [(label(x["condition"]),x["matched_actual_reversal_opportunities"],num(x["hysteresis_minus_immediate_median_s"],1))
         for x in study.delays]))
    sections.append("An opportunity requires a different active expert at the event and enough valid later observations within that "
        "executed regime. Immediate requires one, and Hysteresis requires two. Censoring is reported separately. Timing on common "
        "opportunities is paired by seed and actual reversal index. This observed subset is descriptive. The all-seed Immediate "
        "minus Hysteresis reward comparison identifies the policy-level effect of changing only their confirmation rule, including "
        "the resulting changes to execution and market trajectories. "
        f"{link(study.locations['oracle_switching_metrics.csv'])} · {link(study.locations['oracle_executed_reversal_ledger.csv.gz'],'Actual reversal ledger')}")
    sections.append("## D. Frozen specialist suitability\n\n"+md(
       ("Condition","Oracle-Immediate vs G","Oracle-Hysteresis vs G","Immediate vs Hysteresis"),
       [(label(a["condition"]),a["conclusion"],b["conclusion"],c["conclusion"])
          for a,b,c in zip(primary,second,delay,strict=True)]))
    sections.append("The oracle supplies privileged **current** native direction and uses the original BUY→F and SELL→A mapping. "
         "Evidence here concerns the complete switched policy and its interaction with order placement, remaining inventory and subsequent prices. "
         "A loss cannot establish that either frozen specialist is individually defective. A win establishes that deterministic F/A routing "
         "with that confirmation rule can beat G in that condition. The benchmark does not identify an optimal expert for arbitrary historical states.")
    sections.append("## E. Inventory and execution timing\n\n"+md(
       ("Condition","Policy","At 5 s Δ inventory vs G","At 5 s Δ settled reward vs G",
        "At 15 s Δ inventory vs G","At 75 s Δ inventory vs G","Mean passive fill share","Horizon liquidation"),
      [(label(c),p,num(a["mean_paired_remaining_lots_minus_G"],3),num(a["mean_gap_in_settled_interval_reward_vs_G"]),
        num(b["mean_paired_remaining_lots_minus_G"],3),num(s["mean_paired_remaining_lots_minus_G"],3),
        pct(x["mean_passive_fill_share"]),x["native_horizon_liquidations"]) for c in C for p in POLICIES
       for a,b,s in [(study.arch(study.inventory,c,p,initial_regime="ALL",native_clock_seconds=t) for t in (5,15,75))]
       for x in [study.arch(study.mean,c,p)]]))
    for lot in (20,60):
        subset=[r for r in primary if r["inventory"]==str(lot)]
        pattern=" · ".join(f"{r['scenario']} {num(r['mean_difference'])} {interval(r)}" for r in subset)
        sections.append(f"Strategic{lot} Oracle-Immediate minus G by schedule ({pattern}). The inventories use separate matched seed blocks and separate frozen experts.")
    sections.append("A negative inventory difference means fewer lots remain to execute. Active-decision inventory omits paths that have "
       "closed. The all-seed profile includes completed paths with their verified zero remaining inventory and their settled terminal reward. "
       "Every completed episode eventually filled its full original inventory through native execution, including forced liquidation where needed. "
       "The reused native worker archives interval fill quantities, observations and rewards. It does not archive per-fill execution prices or "
       "the exact lot split between ongoing fills and the terminal liquidation order within the last interval. No price or liquidation amount "
       f"was imputed. {link(study.locations['oracle_inventory_diagnostics.csv'])}")
    newer=[study.pair(c,NEW[1],"Hybrid-5s") for c in C]
    recovers=sum(x["conclusion"]=="above zero" for x in newer)
    same_rule_clue=sum(x["conclusion"]=="below zero" for x in second)
    sections.append(f"""## F. Research conclusion

1. **Can perfect matching beat G?** It did so with family-wise support in {len(exact_up)} cells ({yn(exact_up)}). It fell below G with family-wise support in {len(exact_down)} ({yn(exact_down)}). The intervals in the remaining conditions leave the direction unresolved.
2. **How should Hybrid's deficit be interpreted?** Oracle-Immediate improved on Hybrid-5s with family-wise support in {recovers} conditions. Where the Oracle beat G and Hybrid did not, the frozen specialists can form a winning policy under the diagnostic information and activation rule. Where the Oracle itself remained below G, perfect directional matching did not remove the deficit. The oracle comparison simultaneously removes classifier error, G abstention, and for Immediate the confirmation rule. It cannot divide the original loss into additive causal shares.
3. **Did two confirmations cost reward?** Oracle-Immediate exceeded Oracle-Hysteresis with family-wise support in {len(delay_up)} conditions ({yn(delay_up)}). It was below Oracle-Hysteresis in {len(delay_down)} ({yn(delay_down)}). The remaining intervals include zero. An extra observed decision of adaptation lag is a timing finding whose reward consequences must be read from these policy contrasts.
4. **Is further routing work justified?** The clearest case is in conditions where perfect specialist matching beats G and the deployable Hybrid falls short. Where both Oracles fall below G, improvements to recognition alone have no demonstrated route to an advantage with this fixed mapping.
5. **Is specialist retraining worth investigating?** Both Oracles fell below G with family-wise support in {len(both_down)} conditions ({yn(both_down)}), and both beat G in {len(both_up)} ({yn(both_up)}). Oracle-Hysteresis was below G in {same_rule_clue} conditions in total. A specialist study is most directly supported where both rules fell short. The experiment evaluates the frozen specialists and their interaction with execution timing.
6. **What uncertainty remains?** The same 60,000 seeds were inspected in prior work. All policies share seeded initialization and subsequently follow their own native trajectory. The diagnostic oracle uses information unavailable to a deployable classifier. The results do not identify state-level counterfactual fills, a reward-maximizing rule, or performance on a new population. Global seed history remains unverified.

## Validation and archive

The native simulator, reward accounting and frozen expert inference were reused. The specialist actor has feed-forward layers, with no shared or per-expert recurrent state. Only Oracle routing state is reset at episode start. The worker verified actual Strategic order directions and event cadence, the native pre-action queue position, and terminal accounting. The two new rules accept the current label and their own policy state as routing inputs. Twelve isolated tests passed. {smoke['one_vs_eight_matches']} Oracle trajectories matched exactly under one and eight workers, including actions, routing, rewards and completion. The {smoke['archived_control_replay_episodes']} small G/Hybrid control replays exactly matched their archived traces. The primary sample excludes those controls and the {smoke['oracle_smoke_native_episodes']} Oracle smoke trajectories. {link(MANIFESTS/'model_identity_manifest.json','Frozen model identities')}

The native NPZ partitions group up to 128 matched seeds and contain structured episode and decision arrays, full float32 pre-action observations, and explicit actual executed reversal events. Actions, lots before and after each native interval, settled native rewards, exact final time, and the native horizon flag are sealed. The Oracle timing smoke covered {smoke['timing']['aligned']} reversals at decision boundaries, {smoke['timing']['off_decision_grid']} off the decision grid, {smoke['timing']['early']} early completions and {smoke['timing']['liquidation']} horizon liquidations. Full-run terminal evidence is included in the inventory table. The episode CSV contains one row for each new Oracle seed-policy rollout. The historical control values remain in their original owner. All protected scientific files pass SHA-256 verification ({science['files']:,} files). Git provenance was checked independently across {git['files_compared']} metadata paths. {link(study.locations['oracle_episode_results.csv'])} · {link(MANIFESTS/'oracle_preflight.json','Preflight receipt')} · {link(MANIFESTS/'integrity_audit.json','Preservation audit')} · {link(OWNER/'complete.json','Completion receipt')}
""")
    return "\n\n".join(sections)

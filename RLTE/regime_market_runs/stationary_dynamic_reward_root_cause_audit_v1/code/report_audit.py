"""Render the requested report from verified audit outputs and reviewed interpretations."""
from pathlib import Path
import sys

from analyze_audit import rows
from audit_io import ANALYSIS, BOOTSTRAPS, CONDITIONS, CONFIG, LOTS, MANIFESTS, MODELS, ORACLE, OWNER, POLICIES, PREFLIGHT, SEEDS, STATS, TOTAL
from audit_io import read, require
from audit_metrics import PHASES
from audit_store import atomic
from market_probe import RECEIPT as MARKET
from plot_audit import RECEIPT as FIGURES
from run_audit import REGISTRATION


def md_table(cols,joints):
    def line(row):
        return "| "+" | ".join(str(x).replace("|","\\|").replace("\n","<br>") for x in row)+" |"
    return "\n".join((line(cols),line(["---"]*len(cols)),*(line(y) for y in joints)))


def key(rs,*names):
    return {tuple(r[n] for n in names):r for r in rs}


def n(x,d=4,sign=False):
    if x is None or x=="":
        return "—"
    return format(float(x),f"{'+' if sign else ''}.{d}f").replace("-","−")


def mu_sd(row):
    return f"{n(row['mean'])} ± {n(row['sample_sd'])}"


def estimate(row,kind="simultaneous_ci95"):
    return f"{n(row['mean'],sign=True)} [{n(row[kind+'_low'],sign=True)}, {n(row[kind+'_high'],sign=True)}]"


def interval_status(row):
    if float(row["simultaneous_ci95_low"])>0:
        return "positive"
    if float(row["simultaneous_ci95_high"])<0:
        return "negative"
    return "uncertain"


def load_tables():
    primary=rows(STATS/"primary_paired_comparisons.csv")
    absolute=key(rows(STATS/"absolute_reward_by_condition.csv"),"inventory","condition","policy","initial_regime")
    phase=key(rows(STATS/"native_regime_phase_execution.csv"),"inventory","condition","policy","initial_regime","phase")
    phasing=key(rows(STATS/"specialist_phase_matched_reward_gaps.csv"),"inventory","condition","policy","initial_regime","phase")
    inventory=key(rows(STATS/"inventory_and_completion_analysis.csv"),"inventory","condition","policy","initial_regime")
    moves=key(rows(STATS/"paired_reward_component_changes.csv"),"inventory","policy","initial_regime","phase","contrast")
    effects=key([r for r in primary if r["group"]=="factorial"],"inventory","policy","contrast")
    spec=key([r for r in primary if r["group"]=="specialization"],"inventory","contrast","conditions","initial_regime")
    spec_effect=key([r for r in primary if r["group"]=="specialist_clock_or_restoration"],
                    "inventory","policy","contrast","initial_regime")
    oracle=key([r for r in primary if r["group"]=="oracle_advantage"],"inventory","conditions")
    restore=key([r for r in primary if r["group"]=="oracle_advantage_change"],"inventory","contrast")
    return absolute,phase,phasing,inventory,moves,effects,spec,spec_effect,oracle,restore


def report():
    absolute,phase,phasing,inventory,moves,effect,spec,spec_effect,oracle,restore=load_tables()
    lot_keys=tuple(map(str,LOTS))
    science=read(MANIFESTS/"integrity_audit.json")
    analysis=read(ANALYSIS)
    model=read(MODELS)
    pre=read(PREFLIGHT)
    market=read(MARKET)
    seeds=read(SEEDS)
    pressure=read(CONFIG)["market"]
    registry=read(REGISTRATION)
    archive=read(MANIFESTS/"archived_reward_reconstruction.json")
    old={(r["inventory"],r["dataset"],r["policy"]):r for r in archive["rows"] if r["initial_regime"]=="ALL"}
    stationary="sealed stationary 10K"
    dynamic="sealed Dynamic 5s horizon pilot"
    buy_n=int(absolute["20","E1","G","BUY"]["seeds"])
    sell_n=int(absolute["20","E1","G","SELL"]["seeds"])
    require(buy_n+sell_n==512,"Initial direction counts do not account for the cohort.")
    mixture=key(rows(STATS/"initial_regime_reward_mixture.csv"),"inventory","policy","contrast","initial_regime")
    findings=(OWNER/"diagnostics"/"interpretation.md").read_text(encoding="utf-8").strip()
    result=[
        "# Why absolute reward changes from Stationary 15s to Dynamic 5s",
        findings,
        "## Design and archival provenance",
        f"The same 512 fresh seeds are matched across both inventories, six conditions and four frozen policies. "
        f"Each cell has {buy_n} BUY and {sell_n} SELL initializations. The audit archives {TOTAL:,} new native episodes, "
        f"{analysis['native_decisions']:,} decisions and {analysis['priced_fill_legs']:,} priced legs. "
        f"Another {pre['total_smoke_episodes']:,} native episodes are isolated preflight runs. "
        f"The {market['probe_paths']:,} order-free probes stopped at pre-action t=135 and generated zero execution orders.",
        md_table(("Condition","Environment","Decision clock","Scheduled reversal","Expert lookback"),[
            (name,"Dynamic" if val[1] else "Stationary",f"{val[0]}s","[75]" if val[1] else "None",f"{val[2]}s")
            for name,val in CONDITIONS.items()]),
        f"The realized 150s horizon and 15s warmup are the same in every condition. StrategicAgent submits "
        f"{pressure['strategic_market_lots']} market lot and {pressure['strategic_limit_lots']} limit lots every {pressure['strategic_cadence_s']}s. "
        f"The original book starts at {pressure['initial_bid']}/{pressure['initial_ask']} with {pressure['initial_depth_levels_per_side']} levels per side. "
        f"The single NoiseAgent uses intensity scaling {pressure['noise_intensity_scaling']} and base market intensity "
        f"{n(pressure['noise_market_intensity'],6)}. Local RNG streams, warmed book, event history and true regime are exactly matched at reset. "
        "Action decoding, cancellation and replacement, physical price constraints and liquidation use the original native methods. "
        "At t=75 the decision observes the prior regime, since Observation and RL events precede the Strategic event. "
        "No-reversal factory parity passed in preflight and matched trading paths agree exactly until the actual Strategic event at 75s.",
        f"The seed audit checked {seeds['audited_files']:,} files and independently checked 146 nested historical seed manifests. "
        f"The main cohort is {seeds['seed_blocks']['evaluation']['seeds'][0]}–{seeds['seed_blocks']['evaluation']['seeds'][-1]}. "
        f"Global seed history remains unverified. The original 10K and S1 results come from separate seed populations.",
        md_table(("Policy","Stationary20 10K","Dynamic20 S1 (256)","Stationary60 10K","Dynamic60 S1 (256)"),
        [(p,*(n(old[l,ds,p]["mean"],6) for l,ds in ((20,stationary),(20,dynamic),(60,stationary),(60,dynamic)))) for p in POLICIES[:3]]),
        "## Q1. Clock, reversal and interaction",
        "Both algebraic paths from E1 to E4 reconcile for every seed at integer tick-lot precision. Native clock effects include "
        "all associated changes in order-review, observation timing, and market feedback. Interactions determine how the two paths differ.",
        md_table(("Policy","Mechanism","Controlled contrast","Strategic20 effect [CI]","Strategic60 effect [CI]","Evidence status 20 / 60"),[
          (p,label,tag,estimate(effect["20",p,tag]),estimate(effect["60",p,tag]),
           interval_status(effect["20",p,tag])+" / "+interval_status(effect["60",p,tag]))
          for p in POLICIES for label,tag in (
             ("Native Stationary clock","E2−E1"),("Reversal at 15s","E3−E1"),
             ("Native Dynamic clock","E4−E3"),("Reversal at 5s","E4−E2"),
             ("Total change","E4−E1"),("Clock × reversal","interaction"),
             ("Stationary expert restoration","E5−E2"),("Dynamic expert restoration","E6−E4"))]),
        f"The {registry['family_size']} primary intervals are simultaneous 95% intervals. "
        f"All use {BOOTSTRAPS:,} matched whole-seed draws and the prespecified maximum centered standardized statistic. "
        "Exploratory phase and subgroup estimates are labeled and use marginal intervals where reported.",
        "## Q2–Q5. Specialist effectiveness within its own regime",
        md_table(("Specialist","Regime","Inventory","15s mean ± SD","5s mean ± SD","Restored mean ± SD","Specialist − G by condition"),[
            (p,reg,lot,*(mu_sd(absolute[lot,sc,p,reg]) for sc in ("E1","E2","E5")),
             "<br>".join(f"{sc} {estimate(spec[lot,p+'−G',sc,reg])}" for sc in ("E1","E2","E5")))
            for p,reg in (("F","BUY"),("A","SELL")) for lot in lot_keys]),
        md_table(("Specialist","Inventory","Regime","Native clock change","Restored − native 5s","Restored − 15s"),[
            (p,lot,reg,*(estimate(spec_effect[lot,p,tag,reg]) for tag in ("E2−E1","E5−E2","E5−E1")))
            for p,reg in (("F","BUY"),("A","SELL")) for lot in lot_keys]),
        md_table(("Inventory","Clock and input","True regime","Seeds","G mean ± SD","F mean ± SD","A mean ± SD","Oracle mean ± SD"),[
          (lot,sc,reg,absolute[lot,sc,"G",reg]["seeds"],*(mu_sd(absolute[lot,sc,p,reg]) for p in POLICIES))
          for lot in lot_keys for sc in ("E1","E2","E5") for reg in ("BUY","SELL")]),
        "The following table aligns actual before- and after-event phases on each specialist’s intended regime. "
        "The pre-turn contribution includes fills at t=75 that precede the Strategic event. Early completions contribute zero further fills. "
        "Post-turn comparisons condition on the initial regime only and record the number of trajectories still active. "
        "Incoming inventory and the states visited after the turn are policy-dependent.",
        md_table(("Inventory","Condition","Specialist / current regime","Phase / initial regime","Exposed / starts",
                  "Decisions","Lots filled","Reward / start","Reward / executed lot","Specialist − G, marginal CI"),[
          (lot,sc,f"{p} / {own}",("Before" if h==0 else "After")+" / "+reg,
           row["seeds_active_in_phase"]+" / "+row["initial_regime_matched_seeds"],row["observed_execution_decisions"],
           row["executed_lots_total"],n(row["reward_contribution_per_start"]),n(row["reward_per_executed_lot"]),
           estimate(phasing[lot,sc,p,reg,PHASES[h]],"ci95"))
          for lot in lot_keys for sc in ("E3","E4","E6") for p,own in (("F","BUY"),("A","SELL")) for h in (0,1)
          for reg in (own if h==0 else ("SELL" if own=="BUY" else "BUY"),)
          for row in (phase[lot,sc,p,reg,PHASES[h]],)]),
        md_table(("Inventory","Fixed expert","Total E4−E1","BUY-start contribution","SELL-start contribution"),[
            (lot,p,n(effect[lot,p,"E4−E1"]["mean"],sign=True),
                 *(n(mixture[lot,p,"E4−E1",r]["weighted_contribution"],sign=True) for r in ("BUY","SELL")))
            for lot in lot_keys for p in ("F","A")]),
        "The initial-regime contributions are a weighted decomposition of the realized means. A regime may reverse during either starting subgroup. "
        "The full phase tables include aligned Stationary controls, opposite-regime diagnostics, G baselines, prices, fill modes, inventory, exposure "
        "and terminal contributions. They keep episode totals separate from partial-window contributions.",
        "## Q6–Q7. Expert observation shift and restoration",
        "Four directly clock-dependent coordinates use market-order flow, limit-order flow, cancellation flow and short midpoint drift. "
        "The native interval is inclusive over processed events. Midpoint drift uses the first logged book at or after the lower window endpoint "
        "and the current midpoint. On identical states, all other native features are unchanged by window selection. "
        "The frozen actor uses native float32 normalized inputs and has no separate normalizer or recurrent state.",
        "Restored reset observations and actions are bit-exact with their matched native 15s controls. "
        "For later timing, preflight used the detached original native getter as an independent reference. The restoration affects only the actor’s "
        "four authorized inputs. The native environment retains its normal 5s observation call and continues to produce its native observation.",
        md_table(("Inventory","Expert","Scope","Same-state observations","Changed actions","Mean L1 action shift","Maximum logit shift",
                  "Largest single-coordinate action shift"),[
            (x["inventory"],x["expert"],x["phase"],x["paired_observations"],x["changed_actor_actions"],
             n(x["mean_action_l1_delta"],6),n(x["logit_max_delta"],6),
             max((k for k in x if k.startswith("mean_action_l1_if_only_")),key=lambda k:float(x[k]))
                .removeprefix("mean_action_l1_if_only_").removesuffix("_restored").replace("_"," "))
            for x in rows(STATS/"expert_same_state_projection_action_summary.csv")]),
        "L1 sums absolute changes in the seven allocation fractions. Single-feature substitutions measure action sensitivity on identical "
        "states. The nonlinear actor can respond differently to joint substitutions. "
        "Residual clock differences can include changes in the evolving market in addition to a different frequency of execution actions.",
        md_table(("Inventory","Policy","Stationary recovery","Dynamic recovery","Restored Stationary − E1","Restored Dynamic − E3"),[
            (lot,p,*(estimate(effect[lot,p,t]) for t in ("E5−E2","E6−E4","E5−E1","E6−E3")))
            for lot in lot_keys for p in POLICIES]),
        "## Q8–Q9. Oracle, market opportunity and execution accounting",
        md_table(("Inventory","Condition","Oracle mean ± SD","Oracle − G [CI]","Oracle − G change from restoration",
                   "G / Oracle lots at 75s","G / Oracle completion (s)"),[
            (lot,sc,mu_sd(absolute[lot,sc,ORACLE,"ALL"]),estimate(oracle[lot,sc]),
             estimate(restore[lot,"E5−E2" if sc=="E5" else "E6−E4"]) if sc in ("E5","E6") else "—",
             " / ".join(n(inventory[lot,sc,p,"ALL"]["mean_lots_remaining_at_75s"],2) for p in ("G",ORACLE)),
             " / ".join(n(inventory[lot,sc,p,"ALL"]["mean_completion_s"],2) for p in ("G",ORACLE)))
            for lot in lot_keys for sc in CONDITIONS]),
        "Native executor reward is Σ[filled lots × (fill price − warmed reset bid)] divided by initial lots. "
        "Every priced leg reconciles to native step and episode reward. Remaining lots at t=150 are liquidated through the unchanged "
        "market order and use the same reward calculation. The quote-based split uses the market midpoint immediately before the incoming "
        "market order. Price paths, queue placement and fill timing remain endogenous. Quoted values use price ticks and carry no monetary P&L interpretation.",
        md_table(("Inventory","Policy","E4−E1 total","Midpoint component","Fill price vs midpoint","Missing quote component",
                  "Terminal contribution within total"),[
            (lot,p,*(n(sum(float(moves[lot,p,"ALL",half,"E4−E1"]["mean_change_"+part]) for half in PHASES),sign=True)
            for part in ("reward","midpoint_move_reward","fill_vs_midpoint_reward","missing_quote_reward","terminal_reward")))
            for lot in lot_keys for p in POLICIES]),
        f"NoiseAgent read an observation-modified stored depth row {market['noise_calls_on_an_observation_modified_depth_row']:,} times in "
        f"the market-only probe. A detached call using the actual RNG state and original logged depth changed "
        f"{market['calls_with_changed_noise_order']:,} sampled orders and {market['calls_with_changed_noise_wait']:,} waiting times. "
        "This demonstrates one path by which the clock changes realized market activity even with zero execution orders. "
        "Its independent contribution to trading reward remains unidentified.",
        "Oracle always uses the current pre-action direction and the archived, frozen F/A mapping. "
        "The design gives Oracle no information about the future path. Static and Temporal classifiers do not participate in these runs.",
        "## Q10. Smallest justified next experiment",
        (OWNER/"diagnostics"/"next_step.md").read_text(encoding="utf-8").strip(),
        "## Integrity and reproducibility",
        f"All {science['protected_scientific_files']:,} pre-existing science hashes matched. Scoped Git provenance passed on "
        f"{science['branch']} at {science['head'][:12]}. Frozen file identities and tensor hashes match the archived checkpoints. "
        f"All main episodes used eight simulator workers and deterministic CUDA inference on {model['device']}. "
        f"Smoke replay determinism is exact across one and eight workers.",
        "The checksummed decision partitions include raw and actor observations, both lookback vectors, physical quotes and depth, "
        "native fill legs, submitted orders, the actual 75s turn marker and episode records. The episode summary indexes all trajectories. "
        "The scope is two frozen inventory tasks and one prespecified reversal. Complete results and denominators for every comparison appear "
        "in the statistics directory.",
        "\n".join((
            "- [Frozen configuration comparison](manifests/configuration_difference_audit.json) and [reward accounting](manifests/native_reward_formula_audit.json)",
            "- [Matched seed manifest](manifests/seed_manifest.json), [native episode index](episodes/native_episode_summary.csv) and [archive schema](manifests/archive_schema.json)",
            "- [Primary inference table](statistics/primary_paired_comparisons.csv) and [matched specialist phase comparisons](statistics/specialist_phase_matched_reward_gaps.csv)",
            "- [Scoped integrity audit](manifests/integrity_audit.json) and [one-versus-eight-worker replay](manifests/stationary_dynamic_parity.json)",
        )),
        "## Figures",
        "\n".join(f"- [{Path(x).stem[3:].replace('_',' ').capitalize()}]({x})" for x in sorted(read(FIGURES)["figures"])),
    ]
    with atomic(OWNER/"REPORT.md",text=True) as f:
        f.write("\n\n".join(result)+"\n")


if __name__=="__main__":
    require(sys.dont_write_bytecode,"Use Python -B.")
    report()


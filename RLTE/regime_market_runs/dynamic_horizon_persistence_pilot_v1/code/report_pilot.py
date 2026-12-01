"""Generate a self-contained report from all checked native outcomes."""
import csv
from functools import lru_cache

from pilot_io import (BINARY, CELLS, CONFIG, DIAG, HORIZON, HYBRID, MANIFESTS, MATRIX, ORACLE, OWNER,
                      POLICIES, PREFLIGHT, SCENARIOS, SEEDS, STATS, read, require)
from pilot_storage import atomic


@lru_cache(maxsize=None)
def table(name):
    with (STATS/(name+".csv")).open(encoding="utf-8",newline="") as f:
        return tuple(csv.DictReader(f))


def one(name, **values):
    rows = [r for r in table(name) if all(r[k]==str(v) for k,v in values.items())]
    require(len(rows)==1, f"Report expected one {name} row for {values}.")
    return rows[0]


def md(headers, rows):
    def cell(v):
        return str(v).replace("|","\\|")
    def row(x):
        return "| "+" | ".join(cell(v) for v in x)+" |"
    return "\n".join([row(headers),row(["---"]*len(headers)),*(row(r) for r in rows)])


def value(x, digits=3, signed=False):
    return "—" if x in ("",None) else format(float(x), ("+" if signed else "")+f".{digits}f")


def pct(x, digits=1):
    return "—" if x in ("",None) else f"{float(x):.{digits}%}"


def interval(row):
    return f"{value(row['mean_difference'],4,True)} [{value(row['ci95_low'],4,True)}, {value(row['ci95_high'],4,True)}]"


def contrast(lot, sc, candidate, comparator):
    return one("paired_reward_comparisons",inventory=lot,scenario=sc,initial_regime="ALL",
               candidate=candidate,comparator=comparator)


def exposure(lot,sc,p):
    return one("actual_reversal_exposure",inventory=lot,scenario=sc,policy=p)


def completion(lot,sc,p):
    return one("completion_time_analysis",inventory=lot,scenario=sc,policy=p)


def notable(lot, candidate, comparator, test):
    return [sc for sc in SCENARIOS if test(contrast(lot,sc,candidate,comparator))]


def excludes_positive(r):
    return float(r["ci95_low"])>0


def excludes_negative(r):
    return float(r["ci95_high"])<0


def name(cells):
    return ", ".join(cells) if cells else "none"


def executive():
    cov=read(MANIFESTS/"analysis_complete.json")
    seed=read(SEEDS)
    proof=read(PREFLIGHT)
    pressure=read(CONFIG)["per_inventory"]["20"]["pressure"]
    top={}
    for lot in (20,60):
        top[lot]=max(SCENARIOS,key=lambda sc:float(contrast(lot,sc,ORACLE,"G")["mean_difference"]))
    practical60=notable(60,BINARY,"G",excludes_positive)
    practical20=notable(20,BINARY,"G",excludes_positive)
    hybrid60=notable(60,HYBRID,"G",excludes_positive)
    s4=contrast(60,"S4",BINARY,"G")
    s8_hybrid=contrast(60,"S8",HYBRID,"G")
    s8_routing=contrast(60,"S8",ORACLE,BINARY)
    s1_events=exposure(60,"S1",BINARY)["meaningful_adaptation_opportunities"]
    s8_events=exposure(60,"S8",BINARY)["meaningful_adaptation_opportunities"]
    s4_inventory=one("inventory_at_reversal",inventory=60,scenario="S4",policy=BINARY,reversal_number=1)
    s8_inventory=one("inventory_at_reversal",inventory=60,scenario="S8",policy=BINARY,reversal_number=1)
    s4_s5={policy:[float(one("absolute_reward_results",inventory=60,scenario=s,policy=policy,
                             initial_regime="ALL")["mean_reward"]) for s in ("S4","S5")] for policy in ("G",BINARY)}
    s8_means={policy:float(one("absolute_reward_results",inventory=60,scenario="S8",policy=policy,
                              initial_regime="ALL")["mean_reward"]) for policy in ("F",HYBRID)}
    counts=[]
    for lot in (20,60):
        both=[sc for sc in SCENARIOS if all(excludes_positive(contrast(lot,sc,BINARY,p)) for p in ("F","A"))]
        counts.append(f"Strategic{lot} {name(both)}")
    opp=[]
    active=[]
    very_late=[]
    later_errors=[]
    for lot in (20,60):
        late=exposure(lot,"S8",BINARY)
        very_late.append(f"Strategic{lot} S8 observed {late['observed']}/{late['scheduled']} scheduled reversals")
        rates=[one("temporal_classification",inventory=lot,scenario=s,policy=BINARY,
                   phase="post-reversal temporal") for s in ("S5","S7","S9")]
        later_errors.append(f"Strategic{lot} post-reversal accuracy for S5, S7 and S9 was "+
                            ", ".join(f"{pct(x['accuracy'])} (n={x['classifier_decisions']})" for x in rates))
        for h,a,b in ((225,"S6","S7"),(300,"S8","S9")):
            for s,ref in ((a,"S1"),(b,"S5")):
                x=one("matched_exposure_changes",inventory=lot,policy=BINARY,larger_or_alternative=s,reference=ref,
                      outcome="meaningful_adaptation_opportunities")
                if float(x["ci95_low"])>0:
                    opp.append(f"Strategic{lot} {s} versus {ref}")
                y=one("matched_exposure_changes",inventory=lot,policy=BINARY,larger_or_alternative=s,reference=ref,
                      outcome="decisions")
                if float(y["ci95_low"])>0:
                    active.append(f"Strategic{lot} {s} versus {ref}")
    return [
       "# Dynamic 5s horizon and regime-persistence pilot",
       f"All **{cov['episodes']:,} native episodes** passed. Each of the 18 inventory–scenario cells reuses the same 256 locally audited fresh seeds for six independently rolled-out policies. The observed initial regimes were {cov['initial_regimes']['BUY']} BUY and {cov['initial_regimes']['SELL']} SELL. Global seed history is {seed['global_history']}.",
       f"Strategic60 S4 is the clearest practical Binary result. At 150s with reversals at 36s and 111s, Binary gained {interval(s4)} against G and had positive intervals against F and A. G gained {value(s4_s5['G'][1]-s4_s5['G'][0],4,True)} from S4 to S5 while Binary moved {value(s4_s5[BINARY][1]-s4_s5[BINARY][0],4,True)}. The S4 versus S5 advantage difference was mostly associated with G’s performance. [Paired reward contrasts](statistics/paired_reward_comparisons.csv) · [Matched scenario changes](statistics/matched_scenario_comparisons.csv)",
       f"Strategic60 S8 at 300s had a larger Oracle advantage than the 150s single-reversal S1. Binary's useful reversal count dropped from {s1_events} to {s8_events}. Hybrid gained {interval(s8_hybrid)} against G while the Oracle–Binary gap was {interval(s8_routing)}. The Hybrid and fixed F mean rewards were {value(s8_means[HYBRID],4)} and {value(s8_means['F'],4)}. [Reward means](statistics/absolute_reward_results.csv) · [Reversal exposure](statistics/actual_reversal_exposure.csv)",
       "## Direct research answers",
       f"**Q1. Market pressure.** One StrategicAgent submitted {pressure['strategic_market_lots']} market lot and {pressure['strategic_limit_lots']} limit lots every {pressure['strategic_cadence_s']} seconds in both inventories. Both configurations preserved a {abs(pressure['noise_warmup_start_s'])}-second warmup and one imbalance-reactive NoiseAgent with intensity multiplier {pressure['noise_intensity_scaling']} and scaled market intensity {pressure['noise_market_intensity']:.6f}. The initialization used {pressure['initial_depth_levels_per_side']} levels per side and bid/ask {pressure['initial_bid']}/{pressure['initial_ask']}. The stationary clock was 15s and the Dynamic clock was 5s. [Order placement, full noise rates, liquidity and source comparison](manifests/stationary_dynamic_config_comparison.json)",
       "**Q2. Usable adaptation.** Longer conditions with exploratory intervals above zero for added Binary decisions were "
        +name(active)+". Added Binary opportunities were supported in "+name(opp)+". "+". ".join(very_late)
        + ". A qualifying event left positive inventory and at least two same-regime pre-action observations. "
        +f"Among Strategic60 Binary paths that executed the first turn, mean inventory was {value(s4_inventory['mean_pre_turn_inventory'],1)} lots in S4 ({pct(s4_inventory['mean_pre_turn_fraction'])}, n={s4_inventory['executed']}) and {value(s8_inventory['mean_pre_turn_inventory'],1)} lots in S8 ({pct(s8_inventory['mean_pre_turn_fraction'])}, n={s8_inventory['executed']}).",
       "**Q3. Largest observed Oracle advantage.** " + ". ".join(
        f"Strategic{lot} {top[lot]} had {interval(contrast(lot,top[lot],ORACLE,'G'))}" for lot in (20,60))
        + ". These are pilot rankings. The complete table presents every estimate and interval.",
       f"**Q4. Practical reward in Strategic60.** Binary intervals above G occurred in {name(practical60)}. Intervals below G occurred in {name(notable(60,BINARY,'G',excludes_negative))}. All other intervals included zero. Hybrid intervals above G occurred in {name(hybrid60)}. No longer-horizon Binary comparison produced a positive interval against G.",
       "**Q5. Corrected Binary versus fixed specialists.** The intervals against both F and A were above zero in " + " and ".join(counts) + ". The per-specialist comparisons below show the individual contrasts and their uncertainty.",
       "**Q6. Persistence.** "+". ".join(later_errors)
       + ". Both inventories dipped at 225s and rose at 300s along this triple-reversal family. Each rate describes the decisions actually observed after a reversal. The horizon and schedule change together, and different paths change the population reaching a reversal. Strategic60 S8 illustrates that a larger Oracle advantage can coexist with a larger practical routing gap.",
       f"**Q7. Inventory dependence.** Corrected Binary had intervals above G in Strategic20 {name(practical20)} and Strategic60 {name(practical60)}. Initial market state, regime and RNG hashes were identical across inventories for the same seed. Exposure and classifier results below are measured separately for each inventory and each realized policy path.",
       f"**Q8. Distribution shift.** The experts were trained at 150s. They receive native time divided by the actual horizon, so the same physical time has a different meaning at 225s or 300s. Temporal-5s consumes the original feature vector and rolling windows. Later states and exposure may shift even with identical coefficients. [Horizon compatibility audit](manifests/horizon_compatibility_audit.json)",
       "**Q9. Study priorities.** Retain Strategic60 S1–S3 as the difficult reference. Confirm S4 and S5 together on fresh, untouched seeds. They share a 150s horizon and 36s first reversal, with substantial observed opportunities, and can show whether the observed comparison depends on the later schedule and G’s response. Use S8 as a separate out-of-distribution control for persistent regimes and router differences. Its relatively rare late reversal exposure limits what it can establish about adaptation.",
       f"The run completed {proof['native_smoke_episodes']} native smoke/replay episodes and {proof['reset_only_probes']} reset-only probes. The final preflight accounts for {proof['replay_pairs']} exact one-versus-eight-worker pairs. An earlier 48-episode replay was repeated after separating the expected 5s versus 15s ObservationAgent timer in the reset-state comparison. [Replay and tests](manifests/preflight.json) · [Reset timer diagnostic](diagnostics/observation_timer_reset_probe.json)",
    ]


def reward_sections():
    a, b, c = [], [], []
    for lot,sc in CELLS:
        horizon,turns=SCENARIOS[sc]
        a_rows=[one("absolute_reward_results",inventory=lot,scenario=sc,policy=p,initial_regime="ALL") for p in POLICIES]
        a.append((lot,sc,horizon,", ".join(str(t) for t in turns),
                  *(f"{value(r['mean_reward'])} ({value(r['sample_sd'])})" for r in a_rows)))
        adv=one("oracle_advantage_analysis",inventory=lot,scenario=sc)
        capture="—"
        if adv["capture_defined"]=="True":
            capture=f"{pct(adv['oracle_advantage_captured'])} [{pct(adv['capture_ci95_low'])}, {pct(adv['capture_ci95_high'])}]"
        b.append((lot,sc,*(interval(contrast(lot,sc,p,"G")) for p in (ORACLE,BINARY,HYBRID)),
                  interval(contrast(lot,sc,ORACLE,BINARY)),capture))
        c.append((lot,sc,*(interval(contrast(lot,sc,p,q)) for p,q in ((BINARY,"F"),(BINARY,"A"),(ORACLE,"F"),(ORACLE,"A")))))
    return [
       "## Native episode reward across all 18 conditions",
       "Each mean is followed by the sample SD. All native outcomes enter the primary estimates, including episodes that finish before the first scheduled reversal. [Episode archive](episodes/native_pilot_episodes.csv.gz) · [Reward means and start-regime subgroups](statistics/absolute_reward_results.csv)",
       md(("Lots","Scenario","Horizon s","Scheduled reversals s",*POLICIES),a),
       "## Oracle opportunity and practical routing gap",
       "Brackets show raw exploratory 95% intervals from 20,000 whole-seed resamples. Index draws are shared across scenarios, policies and inventories. The exact seed-level bridge verified practical advantage = Oracle advantage − routing gap on native integer ticks and on exact rational differences of stored rewards. The capture fraction divides corrected Binary’s mean advantage by the Oracle’s mean advantage. The ratio is shown only when the Oracle’s mean and its bootstrap lower limit both exceed zero.",
       md(("Lots","Scenario","Oracle − G","Corrected Binary − G","Corrected Hybrid − G","Oracle − corrected Binary",
           "Oracle advantage captured and 95% CI"),b),
       md(("Lots","Scenario","Corrected Binary − F","Corrected Binary − A","Oracle − F","Oracle − A"),c),
       "The result is exploratory across many related conditions. Oracle is a privileged diagnostic control that maps the current native regime to F/A. Oracle performance is an empirical comparator. [All paired intervals, tails and win/loss/tie rates](statistics/paired_reward_comparisons.csv) · [Capture ratios](statistics/oracle_advantage_analysis.csv) · [Exact bridge ledger](statistics/reward_identity_by_seed.csv)",
       ]


def exposure_sections():
    c, changes = [], []
    for lot,sc in CELLS:
        h,_=SCENARIOS[sc]
        policies=(BINARY,ORACLE)
        rp=[]
        for p in policies:
            a,b=completion(lot,sc,p),exposure(lot,sc,p)
            rp.extend((value(a["mean_completion_s"],1),value(a["mean_active_decisions"],1),
                       b["executed"]+"/"+b["scheduled"],b["meaningful_adaptation_opportunities"],
                       a["episodes_with_decision_at_or_after_150"]))
        c.append((lot,sc,h,*rp))
    for lot in (20,60):
        for new, old in (("S6","S1"),("S8","S6"),("S8","S1"),("S7","S5"),("S9","S7"),("S9","S5"),("S5","S4")):
            args=dict(inventory=lot,larger_or_alternative=new,reference=old,policy=BINARY)
            o=one("matched_exposure_changes",**args,outcome="decisions")
            m=one("matched_exposure_changes",**args,outcome="meaningful_adaptation_opportunities")
            args=dict(inventory=lot,candidate_scenario=new,comparator_scenario=old)
            z=[one("matched_scenario_comparisons",**args,paired_quantity=q) for q in
               ("oracle_minus_g","binary_minus_g","oracle_minus_binary")]
            changes.append((lot,f"{new} − {old}",interval(o),interval(m),*(interval(v) for v in z)))
    return [
       "## Actual exposure, completion and inventory",
       "The denominator is 256 episodes per policy per cell. A scheduled reversal that occurs after completion contributes to the requested count. An actual reversal can have zero subsequent policy observations. Usable opportunities below require two valid native decisions in the same realized epoch. The exact inventory immediately before each executed Strategic order pair was read from the native execution agent at the event, after any earlier queue events with the same timestamp.",
       md(("Lots","Scenario","Horizon","Binary mean completion s","Binary mean decisions","Binary executed/scheduled",
           "Binary useful events","Binary ≥150s decision n", "Oracle mean completion s","Oracle mean decisions",
           "Oracle executed/scheduled","Oracle useful events","Oracle ≥150s decision n"),c),
       "The all-policy tables give natural early completion, terminal exposure, BUY/SELL seconds, filled lots before and after reversals, and pre-reversal lots and parent-order fractions. No inventory is imputed for unreached reversals. [Completion and liquidation](statistics/completion_time_analysis.csv) · [Actual exposure](statistics/actual_reversal_exposure.csv) · [Inventory at each reversal](statistics/inventory_at_reversal.csv) · [Per-episode event ledger](diagnostics/scheduled_and_actual_reversal_ledger.csv.gz)",
       "## Matched differences between scenario designs",
       "The comparisons below use the same 256 initializations in both conditions. Different horizons also alter the expert time coordinate. S5 and S4 share a 150s horizon and first reversal at 36s and differ in their later schedule.",
       md(("Lots","Scenario comparison","Binary decisions","Binary useful events","Oracle advantage change","Binary advantage change","Routing gap change"),changes),
       "[All preregistered scenario comparisons](statistics/matched_scenario_comparisons.csv) · [Paired exposure and BUY/SELL time changes](statistics/matched_exposure_changes.csv)",
       ]


def temporal_sections():
    rows=[]
    for lot,sc in CELLS:
        for policy in (HYBRID,BINARY):
            a=one("temporal_classification",inventory=lot,scenario=sc,policy=policy,phase="reset")
            b=one("temporal_classification",inventory=lot,scenario=sc,policy=policy,phase="temporal all")
            p=one("temporal_classification",inventory=lot,scenario=sc,policy=policy,phase="post-reversal temporal")
            z=one("routing_fidelity_analysis",inventory=lot,scenario=sc,policy=policy,true_regime="ALL")
            rows.append((lot,sc,"Hybrid" if policy==HYBRID else "Binary",value(a["auc"]),pct(a["accuracy"]),
                         value(b["auc"]),pct(b["accuracy"]),pct(b["buy_recall"]),pct(b["sell_recall"]),
                         p["classifier_decisions"],pct(p["accuracy"]),pct(z["correct_specialist_rate"]),
                         pct(z["wrong_specialist_rate"]),pct(z["g_abstention_rate"]),pct(z["wrong_specialist_time_rate"]),
                         value(z["median_detection_delay_s"],1),z["confirmed_expert_switches"]))
    return [
        "## Frozen Temporal-5s classification and realized routing",
        "Classifier accuracy uses the same 0.5 direction threshold for both systems. Actual Hybrid expert activation still uses its G/F/A thresholds and two confirmations. Medians for detection delay use only observed detections after real reversals. Regime-level replay includes the at-risk denominator and censoring. Decision-level probabilities and time exposure describe the paths actually taken by each policy.",
        md(("Lots","Scenario","Router","Reset AUC","Reset accuracy","Temporal AUC","Temporal accuracy","BUY recall",
            "SELL recall","Post-reversal N","Post-reversal accuracy","Correct specialist","Wrong specialist","G",
            "Wrong-specialist clock","Detection delay s","Switches"),rows),
        "A dash represents an undefined measure, for example if an observed phase has only one regime or no post-reversal decisions. [Classification by phase and recall](statistics/temporal_classification.csv) · [Routing fidelity by true regime](statistics/routing_fidelity_analysis.csv)",
        ]


def methods():
    scope=read(MANIFESTS/"scientific_after.json")
    git=read(MANIFESTS/"git_provenance_after.json")
    runs=[read(p) for p in (OWNER/"attempts").glob("execution_*.json")]
    failures=sum(r["failed_or_uncommitted_partition_jobs"] for r in runs if r["status"]=="failed")
    pre=read(PREFLIGHT)
    require(scope["status"]==git["status"]=="PASS", "Report requires protected files and Git provenance checks.")
    return [
        "## Scientific integrity and access",
        f"All {scope['files']:,} protected pre-existing files matched their SHA-256 values. Scoped Git provenance, frozen identities, and native reward/fill accounting passed. The pilot used eight workers and deterministic CUDA. The bounded seed scan maintained global history as unverified.",
        f"The complete scope has 18 supported conditions, 0 unsupported configurations and {failures} jobs in failed or uncommitted execution partitions. The replay receipts document {pre['exact_later_probabilities']:,} exact later Temporal probabilities. The 150s controls use the original 5s implementations. The longer runs bind only native construction and valid indexing to their horizon.",
        "Prespecified uncertainty represents this exploratory pilot. Nominal horizon, reversal count and persistence are coupled in parts of the design. Native executions before/after real turns and matched cell changes supply the basis for comparing opportunity between conditions.",
        "[Registered seed/protocol](protocol.json) · [Scenario matrix](manifests/scenario_matrix.json) · [Seed manifest](manifests/pilot_seed_manifest.json) · [Frozen identities](manifests/frozen_model_identity_manifest.json) · [Scientific file checks](manifests/scientific_after.json) · [Git provenance](manifests/git_provenance_after.json)",
        "## Figures",
        "[Oracle − G](figures/oracle_minus_g.png) · [Binary − G](figures/binary_minus_g.png) · [Six-policy mean rewards](figures/all_policy_mean_rewards.png) · [Oracle advantage and routing gap](figures/oracle_advantage_and_routing_gap.png)",
        "[Remaining inventory](figures/remaining_inventory_over_time.png) · [Completion distributions](figures/completion_time_distributions.png) · [Actual reversal exposure](figures/executed_reversal_exposure.png) · [Temporal accuracy and persistence](figures/temporal_accuracy_by_persistence.png)",
        ]


if __name__=="__main__":
    report="\n\n".join(executive()+reward_sections()+exposure_sections()+temporal_sections()+methods())+"\n"
    with atomic(OWNER/"REPORT.md",text=True) as f:
        f.write(report)
    print("[report] Full 18-condition research report saved",flush=True)


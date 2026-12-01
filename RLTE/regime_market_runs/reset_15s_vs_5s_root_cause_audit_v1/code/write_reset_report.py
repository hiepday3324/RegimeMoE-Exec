
"""Write the scientific narrative and evidence index without touching archived inputs."""
import csv

from audit_reset_io import DIAG, MANIFESTS, OWNER, TABLES, read, require, seal, sha


def load(name):
    with (TABLES/(name+".csv")).open(encoding="utf-8",newline="") as f:
        return tuple(csv.DictReader(f))


def f(x,d=4):
    return f"{float(x):.{d}f}"


def pct(x,d=1):
    return f"{float(x):.{d}%}"


def table(columns, rows):
    def line(values):
        return "| "+" | ".join(map(str,values))+" |"
    return "\n".join((line(columns),line(["---"]*len(columns)),*(line(row) for row in rows)))


def find(rows,**fields):
    equal=[row for row in rows if all(str(row[k])==str(v) for k,v in fields.items())]
    require(len(equal)==1,f"Non-unique report record for {fields}.")
    return equal[0]


def provenance_sections(provenance):
    historical=provenance["archival_metrics"]
    rows=[]
    for lot in (20,60):
        compare=[
          ("Original 15s development OOF","Stationary 15s original development_oof","Static-Old"),
          ("Original 15s secondary","Stationary 15s original "+("secondary_historical_diagnostic" if lot==20 else "secondary_independent_diagnostic"),"Static-Old"),
          ("Stationary reproduction","Stationary 15s sealed 10K reproduction","Static-Old"),
          ("Independent 5s classifier TEST","Independent 5s classifier TEST","Static-Old"),
          ("Independent 5s classifier TEST","Independent 5s classifier TEST","Static-5s")]
        for label,key,model in compare:
            r=find(historical,inventory=lot,cohort=key,model=model)
            if label.startswith("Original") or label.startswith("Stationary"):
                interval=f"{r['root_seed_min']}–{r['root_seed_max']}"
            else:
                interval=f"{r['root_seed_min']}–{r['root_seed_max']} (manifest selections)"
            rows.append((lot,label,model, r["n"],f"{r['buy']}/{r['sell']}",interval,f(r["auc"],6),f(r["brier"],6),pct(r["accuracy"],2)))
    pilot=provenance["matched_dynamic_pilot_metrics"]
    per_cell=[]
    for lot in (20,60):
        for scenario in ("one","two","three"):
            a,b=(find(pilot,inventory=lot,scenario=scenario,clock=n) for n in (15,5))
            per_cell.append((lot,scenario,a["n"],f"{a['buy']}/{a['sell']}",f(a["auc"],6),f(b["auc"],6),
                             f(b["auc"]-a["auc"],6),f(a["brier"],6),f(b["brier"],6)))
    bench=[]
    for lot in (20,60):
        for scenario in ("single","double","triple"):
            old,new=(find(historical,inventory=lot,cohort=f"Dynamic 5s 10K reward cohort {scenario}",model=m)
                     for m in ("Static-Old","Static-5s"))
            bench.append((lot,scenario,old["n"],f"{old['buy']}/{old['sell']}",
                          f(old["auc"],6),f(new["auc"],6),pct(new["accuracy"],2)))
    return [
      "## 1. Provenance and alignment of the reported metrics",
      "The ~0.98 estimates really are native **first pre-action** AUCs from stationary 15-second diagnostic cohorts. Both classifiers fitted their final 3-feature logistic model on 256 separate development seeds. The 256-row OOF results use the saved held-out predictions of five fold models. The 512-row secondary results evaluate the frozen final model. Strategic20 retains its Phase1 normalizer from 1,024 frozen-G calibration episodes and 7,167 valid calibration decisions. Strategic60 uses its separate 1,024 seeded frozen-G calibration episodes and 6,733 decisions. The fit and secondary roles are disjoint. [Strategic20 Phase4A data lineage](../strategic20_phase4a_causal_feasibility_v1/dataset_provenance.json) · [Strategic60 classifier report](../strategic60_causal_selector_classifier_v1/CLASSIFIER60_REPORT.md)",
      table(("Inventory","Cohort","Frozen model or model family","N","BUY/SELL","Seeds","ROC AUC","Brier","Accuracy @0.5"),rows),
      "The **0.763421 / 0.762059** pair comes from the independent 224-seed Strategic60 5-second classifier TEST cohort. It mixes stationary and scheduled-dynamic assignments, each with zero executed reversals at reset. Its scorer takes the G-sourced t=0 row once per seed. Across the 10K reward cells, the new model instead gives **0.817620–0.821898**. Binary-Immediate reused those reset observations and scores and got **21,429/30,000 correct at 0.5 (71.43%)**. Accuracy is the fraction correct at the fixed threshold. AUC is the fraction of BUY/SELL score pairs ranked correctly with half credit for ties.",
      table(("Inventory","Dynamic 5s reward cell","N","BUY/SELL","Static-Old AUC","Static-5s AUC","Static-5s accuracy @0.5"),bench),
      "The original 15-second development, secondary and stationary reproduction cohorts and the 5-second TEST and reward cohorts have different seeds and BUY/SELL counts. Each reported AUC was recomputed from one unit-weight reset per seed. The same label is BUY=1 throughout. The matched 15s/5s pilots are the archival comparison that keeps the exact seed, schedule, label, frozen checkpoint and normalizer fixed. Their Static and Hybrid pre-action probabilities agree within each clock. All 1,536 cross-clock reset hashes differ. The matched archive retained routed features and hashes, so the raw-state intervention below checked what those archived records alone could not.",
      table(("Inventory","Pilot scenario","N","BUY/SELL","Static-Old 15s AUC","Static-Old 5s AUC","5s minus 15s AUC","15s Brier","5s Brier"),per_cell),
      "The source ledger binds the new and historical model file hashes, full preprocessing parameters and the original seed role manifests. The 10K Binary probabilities matched the frozen reward archive on all 30,000 Strategic60 seeds. Checks found no label inversion, duplicated reset weighting, missing seeds, probability decode difference or evaluation role overlap among the inspected cohorts. Global seed history remains unverified. [AUC provenance and model identities](manifests/original_auc_provenance.json) · [Matched pilot probability rows](tables/archived_matched_pilot_resets.csv) · [Seed and label verifier](tables/label_alignment_audit.csv)",
      ]


def timing_sections(cause):
    captured=cause["matched_state_pairs"]
    rows=[]
    for lot in (20,60):
        for a,b in (("stationary15","dynamic15"),("stationary5","dynamic5"),
                    ("stationary15","stationary5"),("dynamic15","dynamic5")):
            result=captured[f"{lot}/{a}/{b}"]
            rows.append((lot,a,b,result["n"],result["market_states_equal"],result["observations_equal"],
                         f(result["max_abs_raw_diff"],6),result["future_observation_queue_equal"]))
    return [
      "## 2. Reset time and physical state",
      "The first physical event is native t=−15 in all four tested configurations. In a clock measured from book initialization this time is 0, and the first observation is at elapsed time 15. Episode-relative time and the simulator's native clock both label that observation **t=0**. There is no warmup time offset hidden in the returned value. RLAgent encodes it as 0/150 and initializes the reference bid, ask and midpoint at this observation.",
      table(("Configuration","Book/Noise/Strategic start native and episode-relative","First observation and first possible execution submit","Elapsed since book at reset","Nominal next observation/settlement","First planned reversal"),
            [("Stationary 15s","−15","0 / 0","15s","15s","—"),
             ("Stationary 5s with preserved warmup","−15","0 / 0","15s","5s","—"),
             ("Dynamic 15s","−15","0 / 0","15s","15s","30, 45 or 75s"),
             ("Dynamic 5s","−15","0 / 0","15s","5s","30, 45 or 75s")]),
      "Native reset runs until the observation agent yields. At a shared timestamp the queue sorts observation −1, execution 0, Noise 1 and Strategic 2. A later call to step would submit the first order at t=0 and could immediately match a market fill at t=0. It would settle up to the next observation or earlier completion. These probes ended before that step. The recorded Strategic warmup events are −15, −12, −9, −6 and −3. The potential t=0 background event is still queued behind observation and execution.",
      "The unadapted native constructor would start the initial book, Noise and Strategic at minus the decision interval. The archived 5-second pilot and training/evaluation factory deliberately restore those three instance-local starts to −15 before reset. The supported stationary 5-second comparison uses that same factory with an empty schedule. A plain 5-second native constructor would answer a different warmup question.",
      "Noise and Strategic each receive a distinct default_rng object initialized with the native seed. The Strategic reset selects direction once through its own generator. The fixed Dynamic adapter shares that instance, clears its transition ledger, and delegates to native order generation until a scheduled event becomes due. The probes record equal generator states before and after warmup, equal seed initialization, no execution orders or fills, zero native reference account proceeds and full remaining inventory at reset. The native execution account stores reference prices and cumulative reward rather than a separate cash balance.",
      table(("Inventory","Baseline","Candidate","Matched seeds","Exact physical states","Bit-exact observations","Max raw difference","Exact pending queue"),rows),
      "Physical equality covers best bid/ask, depth, resting orders and IDs, order and aggregate logs, native event times, true direction, execution account and both RNG states. At a fixed clock, stationary and dynamic were bit-identical before reversal. Across clocks the future observation queue differs as designed. The first difference in classifier-visible data occurs in the native window slots at the very same t=0. All 1,024 Dynamic probe hashes equal their corresponding archived clock-specific reset hashes.",
      "Native market, observation, LOB, configuration and initial shape paths were checked against Paper and the audited source commit, with line endings normalized for text. The native code was equal. The relocated classifier files differ as whole files, while the compared core scoring definitions match Paper. Archived reset probabilities also reproduce with each model's actual numeric conventions. [Native run clock](../../simulation/market_gym.py#L192) · [Dynamic adapter](../../regimemoe/environments/dynamic/dynamic_strategic.py#L139) · [Preserved 5s warmup](../regime_classifier_5s_v1/code/native5.py#L25) · [Physical state comparison](tables/reset_native_state_comparison.csv) · [Paper source comparison](manifests/paper_vs_migrated_source.json)",
      ]


def window_and_model_sections(provenance):
    raw=[r for r in load("raw_observation_comparison") if r["baseline"]=="dynamic15" and int(r["bit_mismatch"])>0]
    rr=load("feature_lookback_comparison")
    effects=load("feature_effect_on_frozen_probability")
    mc=load("classifier_cross_evaluation")
    raw_rows=[(r["inventory"],r["coordinate"],r["field"],r["bit_mismatch"], f(r["max_abs_difference"],8)) for r in raw]
    windows=[]
    metric_rows=[]
    mixed=[]
    contrib=[]
    for lot in (20,60):
        for rep in ("15s","5s"):
            sys=[r for r in rr if int(r["inventory"])==lot and r["representation"]==rep]
            start=[float(x["first_logged_timestamp"]) for x in sys]
            end=[float(x["last_logged_timestamp"]) for x in sys]
            require(len(sys)==256 and all(x["native_strategic_events_in_window"]==("5" if rep=="15s" else "1") for x in sys),
                    "Feature window Strategic event counts are inconsistent.")
            windows.append((lot,rep,len(sys),f(min(start),6),f(max(start),6),f(min(end),6),f(max(end),6),
                            sys[0]["native_strategic_events_in_window"]))
        for model in ("Static-Old","Static-5s"):
            for rep in ("15s","5s"):
                r=find(mc,inventory=lot,model=model,representation=rep)
                conf=f"{r['buy_as_buy']}/{r['buy_as_sell']} and {r['sell_as_buy']}/{r['sell_as_sell']}"
                routes=f"{r['correct_specialist']}/{r['wrong_specialist']}/{r['abstain']}"
                metric_rows.append((lot,model,rep,r["n"],f"{r['buy']}/{r['sell']}",f(r["auc"],6),f(r["brier"],6),
                                    pct(r["accuracy"],2),conf,f(r["ece"],4),routes))
            m=[find(mc,inventory=lot,model=model,representation=rep) for rep in ("15s","15s MOF plus 5s drift","5s MOF plus 15s drift","5s")]
            mixed.append((lot,model,*(f(x["auc"],6) for x in m)))
            for field in ("requested_market_flow_imbalance","short_midpoint_drift_price_units","cumulative_midpoint_drift"):
                r=find(effects,inventory=lot,model=model,feature=field,label="ALL")
                contrib.append((lot,model,field,r["changed_seed_count"],f(r["raw_max_abs_difference"],6),f(r["z_max_abs_difference"],6),
                                f(r["mean_abs_probability_component"],6),f(r["max_abs_probability_component"],6)))
    ident=[]
    for k,m in provenance["frozen_identities"].items():
        ident.append((k,m["classifier_sha256"],m["normalizer_sha256"],m["normalization"]))
    return [
      "## 3. Native feature windows and the first differing fields",
      "MOF is the requested market-buy minus market-sell volume divided by the sum of those volumes over processed native log rows with timestamps in [t−Δ,t]. It falls back to 0 when the sum is zero. Resting depth imbalance uses the current visible levels and is unchanged. Short midpoint drift is the latest logged midpoint minus the midpoint of the first logged row at or after t−Δ, found by bisect_left. It is stored divided by 10 and the Static extractor multiplies it back by 10 at float32 precision. It uses native timestamps, with no synthetic padding. At reset, cumulative midpoint drift compares with the newly set reset reference and is exactly zero.",
      table(("Feature","15s representation at reset","5s representation at reset","Equal on matched history?"),
            [("Requested MOF","Native log interval [−15,0]","Native log interval [−5,0]","No, 202/256 changes for lot20 and 221/256 for lot60"),
             ("Short midpoint drift","Anchor at first logged row ≥−15","Anchor at first logged row ≥−5","No, 146/256 and 152/256 changes"),
             ("Cumulative midpoint drift","Reset reference at t=0","Same reset reference","Yes, zero"),
             ("Depth imbalance and current book fields","Same captured native book and time","Same captured native book and time","Yes"),
             ("Limit/cancellation imbalance","Native timestamp zip and 15s filter","Same native zip and 5s filter","Often changes, outside the Static input")]),
      table(("Inventory","Lookback","N","Earliest first logged time","Latest first logged time","Earliest last processed time","Latest last processed time","Strategic events retained"), windows),
      table(("Inventory","Native coordinate","Field","Changed reset vectors","Max absolute native-coordinate change"),raw_rows),
      "The 15s window includes each of the five warmup Strategic order events and the 5s window includes only the event at −3. The final warmup book itself is unchanged. The last processed log timestamp is before t=0 because the observer preempts same-time market events. Both limit and cancellation arrays are shorter than the timestamp array on every probed history and the native observation uses zip. Their reported values were reproduced exactly using the native indexing. Requested market-flow arrays are aligned with the timestamps on all matched histories. The ancillary limit/cancellation log behavior cannot explain the Static scores because both models consume only MOF, short midpoint drift, and cumulative midpoint drift. [Native lookback implementation](../../simulation/agents.py#L1173) · [LOB timestamp logging](../../limit_order_book/limit_order_book.py#L206) · [Per-seed observed window endpoints](tables/feature_lookback_comparison.csv)",
      "## 4. Frozen models on identical histories and timestamps",
      "Both models use the same three input positions and base units. Static-Old applies the original float32 standardization and then a float64 logistic score. Static-5s uses its independently fitted fixed float64 preprocessing and weights. A cross-clock cell is a diagnostic intervention with the original parameters and preprocessing frozen. It uses quantities in the same units and is out-of-training-distribution for that model's original physical lookback. It establishes the consequence of changing inputs on these resets.",
      table(("Inventory/model","Classifier SHA-256","Normalizer SHA-256","Native preprocessing"),ident),
      table(("Inventory","Model","Window","N","BUY/SELL","ROC AUC","Brier","Accuracy","True BUY predictions BUY/SELL and true SELL predictions BUY/SELL",
             "10-bin ECE","Hybrid correct / wrong / G"),metric_rows),
      "Ternary routing uses the original A when P(BUY)≤0.20, F when P(BUY)≥0.60 and G otherwise. It is distinct from binary accuracy at 0.5. The model's AUC measures score ranking before either decision rule. The 5-second model has better Strategic60 5-second Brier in the matched probe and near-equal or slightly lower AUC. With the longer representation, both frozen Strategic60 models recover about 0.974 AUC on the same labels.",
      "These partial swaps recompute from the same underlying captured native history at the same t=0. The frozen model, normalizer, current depth and raw cumulative change stay fixed.",
      table(("Inventory","Model","MOF15/drift15","MOF15/drift5","MOF5/drift15","MOF5/drift5"),mixed),
      "For Strategic60 Static-Old, 15-second drift repairs most of the AUC loss even with short MOF. Both inputs move individual probabilities substantially. Each probability contribution below averages the two orders of applying the feature changes. The probability terms and native standardized logit terms add to their respective exact total up to floating-point roundoff. Attribution here concerns the math of the fixed scorer, with no outcomes or reward used.",
      table(("Inventory","Model","Feature","Changed seeds","Max absolute raw change","Max absolute normalized change","Mean absolute P(BUY) contribution","Max absolute P(BUY) contribution"),contrib),
      "[Model × window scores](tables/classifier_cross_evaluation.csv) · [Calibration bins](tables/classifier_calibration_by_window.csv) · [Exact raw, normalized, logit and probability rows](tables/classifier_input_comparison.csv) · [Probability bridges](tables/probability_divergence.csv) · [Controlled ROC](figures/frozen_static_old_lookback_roc.png) · [Feature contributions](figures/reset_probability_feature_contributions.png)",
      ]


def final_sections(science,git):
    return [
      "## 5. Root-cause matrix",
      table(("Candidate cause","Evidence","Effect quantified?","Conclusion"),[
        ("Different reset timestamp","All cells return native t=0, after the same elapsed 15 seconds, before execution.","Yes, timestamp difference 0.","Ruled out for the audited factories."),
        ("Different initial LOB state","Full matched book, quote/depth, event history and RNG snapshots agree.","Yes, all 512 four-way matched groups.","Ruled out before the first execution decision."),
        ("Warmup or early dynamic events","Same retained −15 start, five strategic order events, and zero executed reversals.","Yes, warmup delta 0 and equal raw observations at each fixed clock.","Ruled out. The unadapted 5s constructor has a different source-level warmup."),
        ("Shortened lookback","Window change independently reproduces the exact probability changes and large AUC drop on matched inputs.","Yes, fixed Static-Old ΔAUC −0.136540 (20), −0.161172 (60) on probes.","Verified controlled root cause. Short midpoint drift dominates the AUC swap for Static-Old, and MOF also adds information."),
        ("Normalizer mismatch","Original frozen SHA-256, normalization arithmetic and decoded archive scores agree.","Yes, both clocks score with the same frozen normalizer in the controlled old-model drop.","Accidental mismatch ruled out. Old and new checkpoints have intentional normalizer differences."),
        ("Classifier model difference","Both models show the window effect. Same-window differences in ranking and calibration were measured.","Yes, Strategic60 probe 5s AUC 0.812546 vs 0.807601.","Model versions change calibration and some ranking. Substitution is unnecessary to induce the large drop."),
        ("Label or metric mismatch","Recorded native labels are identical within every pilot pair and each probe. Held-out metrics were regenerated from paired labels and scores.","Yes, 25 archive metrics, 12 matched-pilot rows and all 30,000 Strategic60 Binary labels verified.","Encoding, metric bugs and weighting are unsupported. The 71.43% statistic is accuracy."),
        ("Different evaluation cohorts","15s original secondary N=512. The ~0.76 5s TEST N=224. Strategic60 5s full reward cells produce ~0.82.","Yes, same model and 5s representation score differently across archived populations.","Verified limitation of the headline comparison. The identical-seed lookback effect persists independently."),
        ]),
      "**Conclusion: FEATURE LOOKBACK MISMATCH.** The shorter observation representation loses pre-action evidence already present in the market history. The apparent ~0.98→~0.76 headline additionally compares different populations and, for the new-model entry, different fitted parameters. The exact fraction of that unpaired headline gap attributable to cohort composition cannot be recovered from those two datasets alone.",
      "## Smallest next step",
      "On an untouched, preregistered reset-only 5-second cohort, validate a separate fixed 15-second reset representation with the exact existing Static-Old weights, normalizer and thresholds. Measure AUC, Brier and specialist errors at the same pre-action timestamp. This audit already demonstrates the mechanism on inspected seeds. Independent confirmation would establish whether the longer representation merits a later routing study.",
      "## Coverage, integrity and limits",
      f"The probe roster used 256 predeclared pilot seeds per inventory, 86 from single reversal and 85 each from double and triple. The two pilot clocks provided a further archival cross-check on their full 1,536 identical seed identities. The diagnostic cohort reused inspected seeds. The audit performed 2,048 reset-only initializations, zero execution-agent steps and orders, zero complete native trading episodes, and zero training or policy fitting. All {science['files']:,} pre-existing non-Git files passed SHA-256 preservation. Scoped Git provenance also passed. [Reset probe manifest](manifests/matched_seed_manifest.json) · [Raw reset captures](diagnostics/native_reset_snapshots.jsonl.gz) · [Scientific integrity](manifests/scientific_after.json) · [Git integrity](manifests/git_provenance_after.json)",
      "The validation re-read the native history and matched every returned lookback by bytes. A preliminary audit reader incorrectly grouped clock-name suffixes and assumed equal-length flow columns. The published checks use numeric clock equality and the native zip semantics. Neither correction reran a native reset or altered any archived artifact.",
      ]


def main():
    a=read(MANIFESTS/"original_auc_provenance.json")
    cause=read(DIAG/"root_cause_evidence.json")
    science=read(MANIFESTS/"scientific_after.json")
    git=read(MANIFESTS/"git_provenance_after.json")
    require(all(record["status"]=="PASS" for record in (a,cause,science,git)),"Audit evidence is incomplete.")
    lead=[
      "# Root-cause audit of 15-second versus 5-second reset classification",
      "**The drop starts in the native observation, when the classifier's lookback shrinks from 15 seconds to 5 seconds.** Both protocols return the first observation at native t=0 after the same 15-second warmup. The matched book, market history, initial regime and RNG states are identical. The 5-second representation uses only the end of that history. With the same Strategic60 Static-Old model, normalizer, labels and 256 seeds, the lookback change reduced AUC from **0.973718 to 0.812546**. Restoring just the 15-second midpoint-drift input raised AUC to **0.959615**. The reported ~0.76 is a separate 224-seed holdout result, which is lower than the ~0.82 observed on the later Dynamic 5-second reward cohorts.",
    ]
    parts=lead+provenance_sections(a)+timing_sections(cause)+window_and_model_sections(a)+final_sections(science,git)
    with (OWNER/"REPORT.md").open("x",encoding="utf-8",newline="\n") as stream:
        stream.write("\n\n".join(parts)+"\n")
    print("[report] Wrote the complete root-cause diagnosis.",flush=True)


if __name__=="__main__":
    main()

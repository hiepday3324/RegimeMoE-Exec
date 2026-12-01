
"""Render the verified tables into the audit report and seal the new owner."""
import csv
import sys

from fidelity_io import BENCHMARK, DIAG, LOSS, MANIFESTS, OWNER, RLTE, TABLES, TRAIN, now, read, require, seal, sha
from fidelity_report_sections import activation_sections, adaptation_section, reward_section

CELLS = tuple(f"{lot}/{scenario}" for lot in (20,60) for scenario in ("single","double","triple"))
NEW, OLD = "Hybrid-5s", "Hybrid-Old"
ALL = dict(true_regime="ALL",phase="ALL")


def read_rows(path):
    with path.open(encoding="utf-8",newline="") as stream:
        return list(csv.DictReader(stream))


def table(head, rows):
    return "\n".join(("| "+" | ".join(head)+" |","|"+"|".join("---" for _ in head)+"|",
                       *("| "+" | ".join(map(str,r))+" |" for r in rows)))


def link(path, title=None, line=None):
    suffix=f":{line}" if line else ""
    return f"[{title or path.name}]({path.as_posix()}{suffix})"


class Tables:
    def __init__(self):
        self.all={p.stem: read_rows(p) for p in TABLES.glob("*.csv")}

    def rows(self,name,**filters):
        return [r for r in self.all[name] if all(r.get(k)==str(v) for k,v in filters.items())]

    def row(self,name,**filters):
        rows=self.rows(name,**filters)
        require(len(rows)==1,f"Nonunique report lookup {name}/{filters}.")
        return rows[0]


def result(row,key):
    value=row.get(key)
    return float(value) if value not in (None,"") else None


def count(row,key):
    return int(row[key])


def csum(rows,key):
    return sum(count(r,key) for r in rows)


def fsum(rows,key):
    return sum(result(r,key) or 0. for r in rows)


def pct(x):
    return f"{100*x:.2f}%" if x is not None else "—"


def percentage(row,key):
    return pct(result(row,key))


def number(x, places=5):
    return f"{x:.{places}f}" if x is not None else "—"


def n(x):
    return f"{x:,}"


def gap(row):
    return number(result(row,"mean"))


def ci(row,key="mean",places=5):
    lo,hi=("ci_low","ci_high") if key=="mean" else (key+"_ci_low",key+"_ci_high")
    a,b=result(row,lo),result(row,hi)
    return f"[{number(a,places)}, {number(b,places)}]" if a is not None and b is not None else "—"


def episode(d,cell,group,policy=NEW):
    return d.row("routing_fidelity_reward_association",condition=cell,policy=policy,group=group)


def own_write(path, value):
    require(path.resolve().is_relative_to(OWNER),"Report write escaped output owner.")
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(value.rstrip() + "\n")


def exec_summary(d, evidence, recommendation):
    rows=d.rows("routing_fidelity_by_condition",policy=NEW,**ALL)
    rev=d.rows("post_reversal_adaptation",policy=NEW,reversal_direction="ALL")
    causes=d.rows("wrong_specialist_cause_breakdown",policy=NEW,**ALL)
    flags=d.rows("routing_event_flags",policy=NEW)
    ok=csum(rows,"correct_specialist_decisions")
    wrong=csum(rows,"wrong_specialist_decisions")
    abstain=csum(rows,"g_decisions")
    total=csum(rows,"decisions")
    taken=csum(rev,"confirmed_needed_correct")
    eligible=csum(rev,"eligible_needed_opportunities")
    observed=csum(rev,"observed_reversals")
    executed=csum(rev,"executed_reversals")
    wrong_nom=csum([r for r in causes if r["proximal_cause"]=="wrong specialist nominated"],"decisions")
    pending=csum([r for r in causes if r["proximal_cause"]=="matching specialist nomination pending"],"decisions")
    repeated=csum([r for r in flags if r["event"]=="repeated switch in unchanged regime"],"events")
    exact=[episode(d,c,"perfect specialist active at every decision") for c in CELLS]
    strict=csum(exact,"n")
    strict_observed=csum(exact,"observed_reversals")
    strict_enough=csum(exact,"enough_observation_reversals")
    strict_eligible=csum(exact,"eligible_needed_opportunities")
    binary=[episode(d,c,"perfect binary with enough post-reversal observations") for c in CELLS]
    high=[episode(d,c,"90% or more correct time and an eligible reversal opportunity") for c in CELLS]
    high_rewards=", ".join(f"{r['condition']} {gap(r)} (n={n(count(r,'n'))})" for r in high if count(r,"n"))
    buy=d.rows("routing_fidelity_by_regime",policy=NEW,phase="ALL",true_regime="BUY")
    sell=d.rows("routing_fidelity_by_regime",policy=NEW,phase="ALL",true_regime="SELL")
    by_lot=[]
    for inv in ("20","60"):
        group=[r for r in rows if r["inventory"]==inv]
        by_lot.append(f"lot{inv} {pct(csum(group,'correct_specialist_decisions')/csum(group,'decisions'))} correct and "
                      f"{pct(csum(group,'wrong_specialist_decisions')/csum(group,'decisions'))} wrong")
    max_error=max(x["probabilities"]["maximum_absolute_error"] for x in evidence["conditions"].values())
    exact_p=sum(x["probabilities"]["exact_binary64_rows"] for x in evidence["conditions"].values())
    return f"""# Dynamic Strategic 5-second routing fidelity audit

## Executive summary

1. **Actual specialist activation.** Across {n(total)} Hybrid-5s decisions on {n(evidence['hybrid5s_episodes'])} episodes, the correct specialist was active for {pct(ok/total)}, the opposite specialist for {pct(wrong/total)}, and G for {pct(abstain/total)}. The six conditions are reported below with their own denominators.
2. **When a specialist was active.** Conditional precision by true regime spans {pct(min(result(r,'decision_specialist_precision') for r in buy))}–{pct(max(result(r,'decision_specialist_precision') for r in buy))} for BUY and {pct(min(result(r,'decision_specialist_precision') for r in sell))}–{pct(max(result(r,'decision_specialist_precision') for r in sell))} for SELL across the six conditions.
3. **Why wrong activation occurred.** {n(wrong_nom)} of {n(wrong)} wrong-active decisions had an opposite-specialist nomination and {n(pending)} already had the matching specialist pending. The accounting below distinguishes G retention and shows {n(repeated)} repeat switches within an unchanged regime.
4. **Adaptation.** Hybrid-5s executed {n(executed)} reversals and had at least one subsequent actionable observation in the same regime for {n(observed)}. It confirmed the matching specialist in {n(taken)} of {n(eligible)} opportunities that needed a change and had two or more observations ({pct(taken/eligible)}).
5. **Reward with correct routing.** All {n(strict)} perfectly routed episodes together supplied {n(strict_observed)} observed reversals, {n(strict_enough)} with at least two observations and {n(strict_eligible)} that met the needed-adaptation criterion. Perfect binary predictions with a two-observation reversal window supplied {n(csum(binary,'n'))} episodes. This group can still use G or the wrong specialist. Among episodes with at least 90% correct-specialist time and a genuine adaptation opportunity, the matched mean Hybrid−G gaps were {high_rewards}. The reward tables report intervals and selection limitations.
6. **Strategic60.** Pooled observed decision fidelity was {' versus '.join(by_lot)}. BUY/SELL strata, achieved adaptation and the much larger Strategic60 reward gaps are reported separately to expose differences in observed regime mix and episode duration.
7. **Next experiment.** **{recommendation['title']}.** {recommendation['summary']}

Frozen probabilities agreed exactly in {n(exact_p)} binary64 records, with a maximum absolute reconstruction difference of {max_error:.3g}. Every archived binary prediction, nomination, activation and confirmation replayed exactly.
"""


CAUSAL = """# Interpretation and limits

The unit of independent evaluation is the matched initialization seed. G, Hybrid-Old and Hybrid-5s each generated their own native trajectory. Matching the seed aligns initialization, including the starting direction. When actions change, subsequent prices, order-book states, remaining inventory, completion and whether a policy reaches a scheduled reversal can change.

The sealed all-seed policy contrasts, exact accounting of archived routing decisions and associations within explicitly named realized-path groups are supported. Group membership such as perfect routing, at least one observed reversal, correct adaptation or high switching is defined by Hybrid's realized path. A paired reward gap within one such group describes outcomes for those seeds and does not identify what would happen if a different expert were substituted at a recorded state. These comparisons cannot isolate a penalty for an individual switch, estimate a no-error counterfactual Hybrid or identify a causal share of the deficit for classifier, hysteresis or specialist quality.

G is an allowable abstention. Correct BUY/SELL classification, correct F/A selection and economic performance are separate measurements. The pure-policy evidence addresses frozen experts over complete Dynamic episodes. It does not identify expert utility partway through another policy's trajectory.

The interval-level reward ledger preserves archived native reward totals. An interval containing an executed reversal stays in its own straddling bucket, and each policy supplies its own regimes and completion time. The archive does not supply matched, same-state counterfactual fills or a cash and liquidation breakdown within each interval.

All new subgroup intervals are exploratory. They retain whole seeds and use original reward units. The source experiment's 24 primary reward comparisons and multiplicity conclusions remain in the original receipt.
"""


def methods():
    source=RLTE/"simulation/market_gym.py"
    agent=RLTE/"regimemoe/environments/dynamic/dynamic_strategic.py"
    classifier=TRAIN/"code/classifiers.py"
    native=BENCHMARK/"code/reward10k_native.py"
    frozen=MANIFESTS/"frozen_input_verification.json"
    return f"""
## Coverage and recovered routing contract

The six cells are Strategic20 and Strategic60 crossed with single [75], double [45, 90], and triple [30, 66, 102] reversal schedules in seconds. Each has 10,000 matched seeds and all seven independent policy paths. The audit reconciles the primary NPZ shards, episode CSV and routing-event CSV against completion, protocol and manifests. Frozen feature, normalization and checkpoint identities were verified. Archived trajectories were read without executing the simulator. [Benchmark receipt]({(BENCHMARK/'complete.json').as_posix()}) · {link(BENCHMARK/'protocol.json','Protocol')} · {link(BENCHMARK/'manifests/seed_manifest.json','Original seeds')} · {link(frozen,'Frozen identities')} · {link(LOSS/'REPORT.md','Prior reward audit')}

At reset the frozen Static-5s uses MOF, short midpoint drift and cumulative midpoint movement. The later Temporal-5s uses those values plus five-level order-book imbalance and rolling MOF mean, MOF population SD and drift population SD. The selected history covers the current and up to two earlier observations. Scaled float32 native signals are passed through the sealed normalization and logistic coefficients. Each episode creates its own router and history. Only the native observation is passed to classification. The expert is a deterministic feed-forward Logistic-Normal actor without a recurrent hidden state. The selected expert consumes the current native observation and produces the archived seven-component action. Hybrid-Old uses the archived old models and the same episode-local policy structure with the legacy three-observation feature extractor running on the five-second clock. {link(classifier,'signals and History',17)} · {link(classifier,'Logistic.probability and Hybrid5.decide',77)} · {link(native,'Frozen policy dispatch',92)} · {link(RLTE/'rl_files/actor_critic.py','Frozen expert architecture',167)} · {link(TRAIN/'code/native5.py','Legacy history and expert provider',256)}

The frozen router maps P(BUY) ≤ 0.20 to A, P(BUY) ≥ 0.60 to F and the interval in between to G. The reset nominee becomes the active expert immediately. Later a conflicting nominee must persist into the next observed decision to replace the active expert. Repeating the current expert clears pending state. A different challenger restarts the counter. The confirming expert acts on that decision. The router sees no regime event, so its causal history and pending state carry across a reversal. For diagnostic binary confusion matrices only, reuse the sealed reporting split at P(BUY) ≥ 0.50. This split leaves the live G nomination intact. {link(classifier,'Nomination',52)} · {link(classifier,'Episode-local hysteresis',84)} · {link(BENCHMARK/'code/reward10k_native.py','Action dispatch',224)}

Every decision is labeled from its initial direction and the actual executed reversal record. Only effective events **strictly before** the pre-action timestamp flip the visible label. A reversal at 75 s follows the same-clock observation and action. The next eligible observation is at 80 s if the episode remains active. The native queue processes time and priority, and the dynamic agent records a transition at the actual Strategic event. This treatment also handles 66 s and 102 s reversals between execution decisions. Seconds are measured across the active expert's decision interval up to true closure. Intervals that cross an executed event are split at the event, so even the time before the first new observation is attributed to the actual new regime. The held expert is unchanged until its next decision. Zero-second episodes have decision counts and are excluded from duration fractions. {link(source,'Native event queue',217)} · {link(agent,'DynamicStrategicAgent',139)} · {link(OWNER/'code/fidelity_core.py','Archived label and elapsed-time reconciliation')}

Routing rates and latency intervals use 20,000 whole-seed cluster resamples. Reward subgroup intervals resample conditional matched seeds, and printed win/loss/tie uses native lot-scaled ticks to handle arithmetic ties. AUC values are exact empirical tie-aware ranks. AUC intervals in the CSV use a first-order whole-seed bootstrap approximation, explicitly identified there. Decision and exposure weighting are descriptive denominators and do not give rows independent status. All subgroup comparisons are exploratory. {link(MANIFESTS/'analysis_protocol.json','Registered analysis definitions')} · {link(OWNER/'causal_limitations.md','Causal limitations')}
"""


def publish():
    require(sys.dont_write_bytecode and all(not p.exists() for p in (OWNER/"REPORT.md", OWNER/"causal_limitations.md",
            OWNER/"complete.json",MANIFESTS/"integrity_audit.json")), "Use -B and an unpublished owner.")
    evidence=read(DIAG/"analysis_receipt.json")
    independent=read(DIAG/"independent_verification.json")
    scientific=read(MANIFESTS/"scientific_after.json")
    git=read(MANIFESTS/"git_provenance_after.json")
    figures=sorted((OWNER/"figures").glob("*.png"))
    recommendation=read(DIAG/"research_recommendation.json")
    require(all(x["status"]=="PASS" for x in (independent,evidence,scientific,git))
            and evidence["source_episodes"]==420000 and evidence["source_decisions"]==5177698
            and evidence["hybrid5s_episodes"]==independent["hybrid5s_episodes"]==60000
            and evidence["hybrid5s_decisions"]==independent["hybrid5s_decisions"] and evidence["new_native_rollouts"]==0
            and len(figures)==5 and all(p.stat().st_size > 512 for p in figures), "Completion gate not satisfied.")
    d=Tables()
    scope=sys.modules[__name__]
    own_write(OWNER/"causal_limitations.md", CAUSAL)
    sc=scientific["files"]
    gf=git["files_compared"]
    refs=len(git["snapshot_ref_audit"])
    objects=len(git["new_objects"])
    append_bytes=git["scoped_origin_head_reflog"]["appended_since_audit_bytes"]
    lineage=read(MANIFESTS/"source_verification.json")
    rendered=[exec_summary(d,evidence,recommendation),methods(),activation_sections(scope,d),
              adaptation_section(scope,d),reward_section(scope,d), f"""
## Next decisive experiment

**{recommendation['title']}**

{recommendation['design']}

## Figures, audit trail and integrity

""" + "\n".join(f"- {link(p,p.stem[3:].replace('_',' ').capitalize())}" for p in figures)+f"""

All {n(sc)} pre-existing scientific file hashes matched. Git was verified separately against {n(gf)} metadata paths with strict object checks. The audit recorded {n(refs)} Codex ref or log changes and {n(objects)} newly reached loose objects. The origin/HEAD reflog grew by {n(append_bytes)} bytes under the scoped no-op remote set-head rule. The source benchmark's seed-history coverage remains **{lineage['original_global_seed_history']}**. The independent reader checked every derived Hybrid-5s decision, the 120,000 comparison episode rows, and the actual reversal ledger. {link(MANIFESTS/'integrity_audit.json','Integrity audit')} · {link(DIAG/'independent_verification.json','Independent read-back')} · {link(OWNER/'complete.json','Completion receipt')}

Reproduction uses the four scripts for computation, visualization, verification and reporting inside this owner. The input and statistical assumptions are captured in the sealed manifests. {link(OWNER/'code/run_fidelity.py','Computation')} · {link(OWNER/'code/fidelity_figures.py','Plots')} · {link(OWNER/'code/verify_fidelity.py','Independent checks')} · {link(OWNER/'code/fidelity_report.py','Report renderer')}
"""]
    own_write(OWNER/"REPORT.md","\n".join(rendered))
    manifest=MANIFESTS/"integrity_audit.json"
    seal(manifest,dict(status="PASS",scientific_file_count=sc,scientific_baseline_sha256=scientific["baseline_sha256"],
        scientific_result_sha256=sha(MANIFESTS/"scientific_after.json"),scientific_differences=scientific["changes"],
        git_result_sha256=sha(MANIFESTS/"git_provenance_after.json"),git_paths=gf,git_changes=git["differences"],
        git_head=git["state"]["head"],git_branch=git["state"]["branch"],git_fsck=git["strict_git_fsck"],
        verified_snapshot_paths=refs,verified_new_git_objects=objects,origin_head=git["scoped_origin_head_reflog"],
        sealed_reference_sha256=evidence["source_complete_sha256"],scientific_analysis_rollouts=0,
        historical_seed_history=lineage["original_global_seed_history"],verified_at=now()))
    contents={p.relative_to(OWNER).as_posix():sha(p) for p in sorted(OWNER.rglob("*")) if p.is_file()}
    seal(OWNER/"complete.json",dict(status="complete",study="Dynamic Strategic 5s routing fidelity",new_native_rollouts=0,model_fits=0,
        source_benchmark_receipt_sha256=evidence["source_complete_sha256"],source_episode_count=evidence["source_episodes"],
        source_decision_count=evidence["source_decisions"],audited_hybrid5s_episodes=evidence["hybrid5s_episodes"],
        audited_hybrid5s_decisions=evidence["hybrid5s_decisions"],recommended_followup=recommendation["code"],
        conditions=list(CELLS),preservation="PASS",independent_read_back="PASS",artifacts_sha256=contents,completed_at=now()))
    print(f"[sealed] report and {len(contents)} audit artifacts")


if __name__=="__main__":
    publish()

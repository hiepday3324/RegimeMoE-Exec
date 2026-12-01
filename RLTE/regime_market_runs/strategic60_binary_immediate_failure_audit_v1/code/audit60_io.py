
"""Immutable source receipts, same-cohort lineage, and scoped workspace preservation."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

OWNER=Path(__file__).resolve().parents[1]
RUNS=OWNER.parent
ROOT=RUNS.parent
MANIFESTS=OWNER/"manifests"
TABLES=OWNER/"tables"
DIAG=OWNER/"diagnostics"
BINARY=RUNS/"dynamic_5s_binary_router_ablation_10k_v1"
sys.path.insert(1,str(BINARY/"code"))
import binary_io as prior

BENCHMARK,ORACLES,FIDELITY,TRAINING=prior.BENCHMARK,prior.ORACLES,prior.FIDELITY,prior.TRAINING
LOSS=prior.parent.LOSS
SOURCE_BINARY_SHA="6900ed4b543cffabe647fee65a3d4fecee39e195deb1ed52e960d9fadd051d91"
SCHEDULES=prior.SCHEDULES
POLICIES=("G","Binary-Immediate","Oracle-Immediate")
CELLS=tuple((lot,name) for lot in (60,20) for name in SCHEDULES)
SEEDS=MANIFESTS/"source_seed_manifest.json"
PROTOCOL=MANIFESTS/"audit_protocol.json"
ANALYSIS=DIAG/"audit_analysis_complete.json"
read,sha,require,now,verified=(prior.read,prior.sha,prior.require,prior.now,prior.verified_path)
bind=prior.bind
seal=bind(prior.parent.earlier.old_integrity.write_sealed,
          dict(prior.parent.earlier.old_integrity.write_sealed.__globals__,OWNER=OWNER))
inventory=bind(prior.parent.earlier.old_integrity.inventory,
               dict(prior.parent.earlier.old_integrity.inventory.__globals__,OWNER=OWNER))
ns=dict(prior.namespace,OWNER=OWNER,MANIFESTS=MANIFESTS,inventory=inventory,seal=seal)
for name in ("git_state","git_evidence","audit_git","verify_benchmark"):
    ns[name]=bind(getattr(prior.parent.earlier,name),ns)
_evidence=ns["git_evidence"]
ns["git_evidence"]=lambda stage:_evidence("start" if stage=="start" else "after")
_provenance=bind(prior.parent.provenance,dict(prior.parent.__dict__,MANIFESTS=MANIFESTS,
                 inventory=inventory,seal=seal,audit_git=ns["audit_git"]))
_science=bind(prior.parent.scientific,dict(prior.parent.__dict__,MANIFESTS=MANIFESTS,
                inventory=inventory,seal=seal))


def confirm_sources():
    f=verified(BINARY,"complete.json",SOURCE_BINARY_SHA)
    r=read(f)
    require(r["status"]=="complete" and r["new_native_episodes"]==120000
            and r["new_primary_comparisons"]==36 and r["source_oracle_sha256"]==prior.ORACLE_SHA
            and r["source_original_sha256"]==prior.parent.SOURCE_PINS[BENCHMARK],
            "The sealed Binary experiment is incompatible.")
    with ThreadPoolExecutor(max_workers=8) as pool:
        for _ in pool.map(lambda it:verified(BINARY,*it),r["artifacts_sha256"].items()):
            pass
    seed_writer=bind(prior.parent.register_seeds,dict(prior.parent.__dict__,SEEDS=SEEDS,seal=seal))

    other=dict(prior.__dict__,OWNER=OWNER,MANIFESTS=MANIFESTS,SEEDS=SEEDS,namespace=ns,seal=seal,
               register_seeds=seed_writer)
    bind(prior.inputs,other)()
    source=read(SEEDS)
    other=read(BINARY/"manifests/seed_manifest.json")
    require(all(source[k]==other[k] for k in ("evaluation","smoke","source_seed_manifest_sha256","global_seed_history"))
            and source["new_seed_registrations"]==0,"Binary cohorts do not match the sealed original seeds.")
    benchmark_config=read(BENCHMARK/"protocol.json")["protocol"]
    b=read(BINARY/"protocol.json")["protocol"]
    o=read(ORACLES/"oracle_protocol.json")["protocol"]
    model_b=read(BINARY/"manifests/model_identity_manifest.json")
    model_o=read(ORACLES/"manifests/model_identity_manifest.json")
    m=read(BENCHMARK/"input_identity.json")
    require(model_b["identity"]==model_o["identity"]==m and model_b["architecture"]==model_o["architecture"],
            "Specialist tensors, classifier lineage, or deterministic inference runtime changed.")
    require(b["binary"]["cutoff"]==.5 and b["binary"]["buy_includes_equality"] is True
            and b["binary"]["classes"]=={"sell":0,"buy":1} and b["binary"]["mapping"]==o["mapping"]=={"buy":"F","sell":"A"}
            and b["binary"]["confirmation"]["Binary-Immediate"]==o["later"]["Oracle-Immediate"]==1
            and b["binary"]["abstention"] is o["oracle_abstention"] is False,
            "Binary and Oracle instantaneous routing differ beyond information timing/mapping.")
    for source_protocol in (b["native"],o["native"]):
        require(source_protocol["interval_seconds"]==benchmark_config["decision_seconds"]==5
                and source_protocol["horizon_seconds"]==benchmark_config["horizon_seconds"]==150
                and source_protocol["warmup_seconds"]==benchmark_config["warmup_seconds"]==15
                and source_protocol["schedules"]==benchmark_config["schedules"],
                "Native execution clocks differ in the sealed source protocol.")
    for root in (BINARY,ORACLES):
        evidence=read(root/"manifests"/("binary_preflight.json" if root==BINARY else "oracle_preflight.json"))
        require(evidence["status"]=="PASS" and evidence["one_vs_eight_matches"]==24,
                "Source replay or state evidence is missing.")
    seal(MANIFESTS/"audit_inputs.json",dict(status="PASS",binary_sha256=SOURCE_BINARY_SHA,
         binary_files_verified=len(r["artifacts_sha256"]),oracle_sha256=prior.ORACLE_SHA,
         original_benchmark_sha256=prior.parent.SOURCE_PINS[BENCHMARK],frozen_model_identity_equal=True,
         global_history=source["global_seed_history"],source_seed_manifest_sha256=source["source_seed_manifest_sha256"],
         inspected_input_sha256={x:sha(ROOT/x) for x in ("simulation/agents.py","simulation/market_gym.py",
         "limit_order_book/limit_order_book.py","rl_files/actor_critic.py","regimemoe/routing/static/strategic60_selector_common.py")},
         checked_at=now()))
    seal(PROTOCOL,dict(study="exploratory archived matched-seed diagnostic",native_rollouts=0,model_fits=0,
        seed_unit="one matched policy episode per existing cell and seed",primary_lot=60,secondary_lot=20,
        policies=list(POLICIES),fixed_cutoff=.5,positive_class="BUY",high_confidence_wrong="true BUY with p<=.20 or true SELL with p>=.80",
        bootstrap_replicates=20000,interval="exploratory raw paired whole-seed percentile; no independent confirmation",
        event_times="actual executed Strategic event strictly before pre-action to alter observed truth",
        elapsed_bins_seconds=["(0,5]","(5,10]","(10,15]","(15,30]","(30,inf)"],
        observed_stability="first of final uninterrupted correct suffix with at least two observations within epoch",
        persistent="false direction at every observed decision in epoch; report >=2-obs subgroup separately",
        opportunity="actual executed event and positive observed same-epoch count; meaningful>=2",
        settlement="pre-action clock, include only earlier decisions whose native settlement has completed; carry verified terminal balance afterward",
        fill_prices="Binary native fill legs only; exact settled interval VWAP relative to native reference for all three from reward and executed lots",
        event_censoring="a requested event can be unreached and an executed event can have no subsequent pre-action observation",
        no_tuning=True,original_uncertainty_families_unchanged=True))
    print("[inputs] all five scientific owners including the original 942 shards and the Oracle/Binary archives verified",flush=True)


if __name__=="__main__":
    require(sys.dont_write_bytecode and len(sys.argv)==2,"Run python -B audit60_io.py with a stage.")
    command=sys.argv[1]
    if command=="inputs":
        confirm_sources()
    elif command.startswith("scientific-"):
        _science(command.removeprefix("scientific-"))
    elif command.startswith("git-"):
        _provenance(command.removeprefix("git-"))
    else:
        raise RuntimeError(f"Unknown stage {command}")


"""Isolated paths, sealed input evidence and the established integrity policy."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
from types import FunctionType

OWNER = Path(__file__).resolve().parents[1]
RUNS = OWNER.parent
ROOT = RUNS.parent
REPO = ROOT.parent
MANIFESTS = OWNER / "manifests"
BENCHMARK = RUNS / "dynamic_strategic_classifier5s_10k_v1"
FIDELITY = RUNS / "dynamic_5s_routing_fidelity_audit_v1"
LOSS = RUNS / "dynamic_5s_reward_loss_attribution_v1"
TRAINING = RUNS / "regime_classifier_5s_v1"
for source in (LOSS, BENCHMARK, TRAINING):
    sys.path.insert(1, str(source / "code"))

import audit_integrity as earlier

sha, read, require, now, verified_path = earlier.sha, earlier.read, earlier.require, earlier.now, earlier.verified_path
fingerprint = earlier.fingerprint


def bind(function, namespace):
    return FunctionType(function.__code__, namespace, function.__name__, function.__defaults__, function.__closure__)


seal = bind(earlier.old_integrity.write_sealed, dict(earlier.old_integrity.write_sealed.__globals__, OWNER=OWNER))
inventory = bind(earlier.old_integrity.inventory, dict(earlier.old_integrity.inventory.__globals__, OWNER=OWNER))
scope = dict(earlier.__dict__, OWNER=OWNER, MANIFESTS=MANIFESTS, seal=seal, inventory=inventory)
for name in ("git_state", "git_evidence", "audit_git", "verify_benchmark"):
    scope[name] = bind(getattr(earlier,name),scope)
git_evidence = scope["git_evidence"]
scope["git_evidence"] = lambda stage: git_evidence("start" if stage == "start" else "after")
audit_git = scope["audit_git"]

SEEDS = MANIFESTS / "oracle_seed_manifest.json"
PROTOCOL = OWNER / "oracle_protocol.json"
MODELS = MANIFESTS / "model_identity_manifest.json"
PREFLIGHT = MANIFESTS / "oracle_preflight.json"
SEED_SOURCE = BENCHMARK / "manifests/seed_manifest.json"
SCHEDULES = {"single":(75,), "double":(45,90), "triple":(30,66,102)}
CELLS = tuple((lot, scenario) for lot in (20,60) for scenario in SCHEDULES)
NEW = ("Oracle-Hysteresis","Oracle-Immediate")
CONTROLS = ("G","Hybrid-5s")
POLICIES = CONTROLS + NEW
CONTRASTS = ((3,0),(2,0),(3,1),(2,1),(3,2))
TOTAL, PER_CELL, WORKERS, BATCH = 120000, 10000, 8, 128
BOOTSTRAPS, BOOT_SEED = 20000, 91530721
SOURCE_PINS = {
    BENCHMARK: "fd348b6c340820ee138237cb49ee4afba4776b66aac60c861a6df44378010dbe",
    LOSS: "bab8329a164db3ebd2296a8f402e1eff2ef65bd7f9a774e4c5fa76bca845c110",
    FIDELITY: "d2b956aaaa9a58cc5ecc79ebe5e1e83fec23c1d88eb26d670d19dd3e053e1f1d",
    TRAINING: "d7c5f00344252f7f62d4d4f6206ac41a9c47f6e3a792695a7bab6868fef68654",
}


def provenance(stage):
    if stage == "before":
        path=MANIFESTS/"git_before.json"
        if not path.exists():
            seal(path,inventory(git=True))
        audit_git("start")
    else:
        audit_git(stage)


def scientific(stage):
    path=MANIFESTS/"scientific_before.json"
    snapshot=inventory(False)
    if stage=="before":
        seal(path,dict(snapshot,kind="all pre-existing non-Git repository files",timestamp=now()))
        print(f"[preservation] Baseline secured for {len(snapshot['files']):,} scientific files",flush=True)
        return
    baseline=read(path)
    diff=earlier.old_integrity.differences(baseline,snapshot)
    require(len(baseline["files"])>44000,"The pre-existing repository baseline is unexpectedly incomplete.")
    clean=not any(value for kind in diff.values() for value in kind.values())
    result=dict(status="PASS" if clean else "FAIL",files=len(snapshot["files"]),
                baseline_sha256=sha(path),changes=diff,verified_at=now())
    seal(MANIFESTS/f"scientific_{stage}.json",result)
    require(clean,f"Protected workspace changed: {diff}")
    print(f"[preservation] {result['files']:,} protected file hashes match ({stage})",flush=True)


def source_inputs():
    def verify_or_seal(path, record):
        if path.exists():
            previous=read(path)
            require({k:v for k,v in previous.items() if k!="verified_at"}
                    == {k:v for k,v in record.items() if k!="verified_at"},"Benchmark verification changed on restart.")
        else:
            seal(path,record)

    ref,protocol=bind(earlier.verify_benchmark,dict(scope,seal=verify_or_seal))()
    assert_native_protocol(protocol)
    roots=[]
    for root in (LOSS,FIDELITY,TRAINING):
        path=verified_path(root,"complete.json",SOURCE_PINS[root])
        receipt=read(path)
        field="artifact_sha256" if root==TRAINING else "artifacts_sha256"
        require(receipt["status"]=="complete",f"Source owner incomplete: {root}")
        with ThreadPoolExecutor(max_workers=8) as pool:
            for _ in pool.map(lambda x: verified_path(root,*x),receipt[field].items()):
                pass
        roots.append(dict(owner=root.name,receipt_sha256=sha(path),artifacts=len(receipt[field])))
    require(read(FIDELITY/"complete.json")["source_benchmark_receipt_sha256"]==SOURCE_PINS[BENCHMARK]
            == read(LOSS/"complete.json")["source_receipt_sha256"],"Analysis lineage mismatch.")
    historical=read(TRAINING/"manifests/historical_receipts.json")["receipts"]
    b=read(BENCHMARK/"manifests/historical_receipts.json")["historical_receipts"]
    require(historical==b,"The evaluation and training disagree on historical receipt identities.")
    for name,record in b.items():
        receipt=verified_path(RUNS/name,"complete.json",record["complete_sha256"])
        require(read(receipt)["status"]==record["status"],f"Historical receipt status changed: {name}")
    identity=read(BENCHMARK/"input_identity.json")
    for lot,keys in ((20,("generalist","favorable","adverse")),(60,("G","F","A"))):
        for item in keys:
            record=identity["original"][f"strategic{lot}"]["experts"][item]
            verified_path(ROOT,record["path"],record["file_sha256"])
    seal(MANIFESTS/"oracle_input_verification.json",dict(status="PASS",ancestors=roots,benchmark=SOURCE_PINS[BENCHMARK],
         sealed_historical_receipts=len(b),training_historical_receipt_count=len(historical),native_shards=len(ref["native_shards_sha256"]),
         original_input_identity_sha256=sha(BENCHMARK/"input_identity.json"),source_protocol_sha256=sha(BENCHMARK/"protocol.json")))
    register_seeds(protocol)
    print(f"[inputs] verified all four owners, {len(b)} historical receipts and all six expert checkpoints",flush=True)


def assert_native_protocol(protocol):
    expected=dict(market="native Dynamic Strategic",execution_direction="SELL",
                  initial_strategic_direction="natural seeded BUY/SELL",horizon_seconds=150,decision_seconds=5,
                  warmup_seconds=15,strategic_cadence_seconds=3,workers=8,action_dimension=7,
                  lots_and_observation_width={"20":67,"60":147},schedules={k:list(v) for k,v in SCHEDULES.items()},
                  expert_action_path="sealed lot-specific deterministic CUDA batch-one inference")
    require(all(protocol.get(key)==value for key,value in expected.items()),"Native benchmark protocol changed.")


def register_seeds(protocol):
    old=read(SEED_SOURCE)
    ref_blocks=old["seed_blocks"]
    evaluation={f"{lot}/{scenario}":ref_blocks[f"{lot}/{scenario}/evaluation"]["seeds"] for lot,scenario in CELLS}
    smoke={f"{lot}/{scenario}":ref_blocks[f"{lot}/{scenario}/smoke"]["seeds"] for lot,scenario in CELLS}
    for name, population in (*evaluation.items(),*smoke.items()):
        role="evaluation" if len(population)==PER_CELL else "smoke"
        block=protocol["seed_blocks"][f"{name}/{role}"]
        require(population==list(range(block["start"],block["start"]+block["capacity"])),
                f"Source seed block differs from sealed protocol: {name}/{role}")
    eval_set={i for v in evaluation.values() for i in v}
    smoke_set={i for v in smoke.values() for i in v}
    require(len(eval_set)==60000 and len(smoke_set)==12 and not eval_set & smoke_set,
            "Invalid sealed seed population or smoke isolation.")
    seal(SEEDS,dict(source_seed_manifest=SEED_SOURCE.relative_to(RUNS).as_posix(),
         source_seed_manifest_sha256=sha(SEED_SOURCE),benchmark_receipt_sha256=SOURCE_PINS[BENCHMARK],
         evaluation=evaluation,smoke=smoke,archived_control_replay="first two evaluation seeds in each cell, preflight only",
         evaluated_seed_count=len(eval_set),smoke_seed_count=len(smoke_set),new_seed_registrations=0,
         global_seed_history=old["global_history"],reuse="controlled diagnostic follow-up on inspected same cohort",
         recorded_at=now()))


def code_pins():
    return {path.relative_to(OWNER).as_posix():sha(path)
            for directory in ("code","tests") for path in sorted((OWNER/directory).glob("*.py"))}


if __name__=="__main__":
    require(sys.dont_write_bytecode and len(sys.argv)==2,"Use python -B oracle_io.py with a stage.")
    stage=sys.argv[1]
    if stage=="inputs":
        source_inputs()
    elif stage.startswith("scientific-"):
        scientific(stage.removeprefix("scientific-"))
    elif stage.startswith("git-"):
        provenance(stage.removeprefix("git-"))
    else:
        raise RuntimeError(f"Unknown stage {stage}")

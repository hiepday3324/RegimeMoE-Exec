
"""Bind the established preservation policy to the new read-only analysis owner."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import sys
from types import FunctionType

OWNER = Path(__file__).resolve().parents[1]
RUNS = OWNER.parent
RLTE = RUNS.parent
LOSS = RUNS / "dynamic_5s_reward_loss_attribution_v1"
TRAIN = RUNS / "regime_classifier_5s_v1"
MANIFESTS = OWNER / "manifests"
TABLES = OWNER / "tables"
DIAG = OWNER / "diagnostics"
sys.path.insert(1, str(LOSS / "code"))
import audit_integrity as previous

BENCHMARK = previous.BENCHMARK
read,require,sha,now,verified_path = previous.read,previous.require,previous.sha,previous.now,previous.verified_path

def bind(function,scope):
    return FunctionType(function.__code__,scope,function.__name__,function.__defaults__,function.__closure__)

seal = bind(previous.old_integrity.write_sealed,dict(previous.old_integrity.write_sealed.__globals__,OWNER=OWNER))
inventory = bind(previous.old_integrity.inventory,dict(previous.old_integrity.inventory.__globals__,OWNER=OWNER))
scope=dict(previous.__dict__,OWNER=OWNER,MANIFESTS=MANIFESTS,seal=seal,inventory=inventory)
for name in ("git_state","git_evidence","audit_git","verify_benchmark","scientific_after"):
    scope[name]=bind(getattr(previous,name),scope)

PREVIOUS_SHA="bab8329a164db3ebd2296a8f402e1eff2ef65bd7f9a774e4c5fa76bca845c110"
TRAINING_SHA="d7c5f00344252f7f62d4d4f6206ac41a9c47f6e3a792695a7bab6868fef68654"


def inputs():
    source,protocol=scope["verify_benchmark"]()
    completed=[]
    for root,digest,field in ((LOSS,PREVIOUS_SHA,"artifacts_sha256"),(TRAIN,TRAINING_SHA,"artifact_sha256")):
        p=verified_path(root,"complete.json",digest)
        obj=read(p)
        require(obj["status"]=="complete","Source study is incomplete.")
        with ThreadPoolExecutor(max_workers=8) as pool:
            for _ in pool.map(lambda e: verified_path(root,*e),obj[field].items()):
                pass
        completed.append(dict(owner=root.name,receipt_sha256=digest,sealed_files=len(obj[field])))
    identity=read(BENCHMARK/"input_identity.json")
    frozen={}
    for lot,keys in ((20,("generalist","favorable","adverse")),(60,("G","F","A"))):
        expert=identity["original"][f"strategic{lot}"]["experts"]
        frozen[str(lot)]={}
        for alias,key in zip(("G","F","A"),keys,strict=True):
            item=expert[key]
            verified_path(RLTE,item["path"],item["file_sha256"])
            frozen[str(lot)][alias]=item
    verify_prior=read(LOSS/"diagnostics/analysis_summary.json")
    require(verify_prior["audited_episodes"]==source["native_episodes"]
            and verify_prior["source_primary_family_reproduced"]==24,
            "Prior audit lineage mismatch.")
    seal(MANIFESTS/"frozen_input_verification.json",dict(status="PASS",benchmark_receipt_sha256=sha(BENCHMARK/"complete.json"),
        dependency_receipts=completed,checkpoint_identities=frozen,frozen_classifier_identity=identity["new"],
        source_family_comparisons=24,global_seed_history=read(BENCHMARK/"manifests/seed_manifest.json")["global_history"],
        verified_at=now()))
    print("[source] classifier and attribution receipts, all their sealed artifacts, and all six expert checkpoints verified",flush=True)


def table(name,rows):
    require(rows,f"Empty audit table: {name}")
    path=TABLES/(name+".csv")
    fields=list(dict.fromkeys(key for item in rows for key in item))
    with path.open("x",encoding="utf-8",newline="") as stream:
        out=csv.DictWriter(stream,fieldnames=fields,lineterminator="\n")
        out.writeheader()
        out.writerows(rows)
    return descriptor(path,len(rows))


def descriptor(path,rows):
    return dict(path=path.relative_to(OWNER).as_posix(),rows=rows,sha256=sha(path))


def main():
    require(sys.dont_write_bytecode and not OWNER.is_symlink(),"Use Python -B and the new isolated owner.")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("before","after","scientific-after","inputs"))
    stage=parser.parse_args().stage
    if stage=="inputs":
        inputs()
    elif stage=="scientific-after":
        scope["scientific_after"]()
    else:
        scope["audit_git"]("start" if stage=="before" else "after")


if __name__=="__main__":
    main()

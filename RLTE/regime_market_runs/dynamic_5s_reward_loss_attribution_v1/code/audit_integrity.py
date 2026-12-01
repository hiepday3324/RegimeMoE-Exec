
"""Read-only source and workspace verification. All writes go to this audit owner."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import FunctionType

OWNER = Path(__file__).resolve().parents[1]
MANIFESTS = OWNER / "manifests"
RUNS = OWNER.parent
RLTE = RUNS.parent
REPO = RLTE.parent
BENCHMARK = RUNS / "dynamic_strategic_classifier5s_10k_v1"
TRAINING = RUNS / "regime_classifier_5s_v1"
EXPECTED_BENCHMARK_SHA = "fd348b6c340820ee138237cb49ee4afba4776b66aac60c861a6df44378010dbe"

sys.path.insert(1, str(TRAINING / "code"))
import integrity as old_integrity

sha, fingerprint, read, require, now = (old_integrity.digest, old_integrity.fingerprint, old_integrity.read_sealed,
                                         old_integrity.require, old_integrity.now)
seal = FunctionType(old_integrity.write_sealed.__code__, dict(old_integrity.write_sealed.__globals__, OWNER=OWNER))
inventory = FunctionType(old_integrity.inventory.__code__, dict(old_integrity.inventory.__globals__, OWNER=OWNER))


def verified_path(root, name, digest):
    file = root / name
    require(file.is_file() and not file.is_symlink() and file.resolve().is_relative_to(root)
            and sha(file) == digest, f"Checksum or location mismatch: {file}")
    return file


def verify_benchmark():
    path = BENCHMARK / "complete.json"
    require(sha(path) == EXPECTED_BENCHMARK_SHA, "Source completion receipt changed.")
    source = read(path)
    require(source["status"] == "complete" and source["native_episodes"] == 420000
            and source["unique_evaluation_seeds"] == 60000 and source["decision_rows"] == 5177698,
            "Unexpected benchmark identity.")
    expected = {**source["artifacts_sha256"], **source["native_shards_sha256"]}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for _ in pool.map(lambda item: verified_path(BENCHMARK, *item), expected.items()):
            pass
    analysis = BENCHMARK / source["analysis_directory"]
    protocol = read(BENCHMARK / "protocol.json")
    for name, digest in protocol["source_sha256"].items():
        verified_path(BENCHMARK, name, digest)
    verified_path(TRAINING, "complete.json", protocol["protocol"]["training_receipt_sha256"])
    model_receipt = read(TRAINING / "complete.json")
    for name, digest in model_receipt["artifact_sha256"].items():
        if name.startswith(("code/", "models/")):
            verified_path(TRAINING, name, digest)
    seed_file = BENCHMARK / "manifests/seed_manifest.json"
    require(sha(seed_file) == protocol["seed_manifest_sha256"], "Sealed seed manifest lineage mismatch.")
    upstream = read(analysis / "scientific_after.json")
    require(upstream["status"] == "PASS" and upstream["files"] == source["protected_scientific_files"],
            "Source preservation receipt missing or incompatible.")
    seal(MANIFESTS / "source_verification.json", dict(status="PASS", verified_at=now(), benchmark_receipt_sha256=sha(path),
         source_path=BENCHMARK.name, hashed_benchmark_artifacts=len(source["artifacts_sha256"]),
         hashed_native_archives=len(source["native_shards_sha256"]), analysis_directory=source["analysis_directory"],
         frozen_input_identity_sha256=sha(BENCHMARK / "input_identity.json"), seed_manifest_sha256=sha(seed_file),
         source_git_evidence=[name for name in expected if name.startswith("manifests/git_provenance_publish")],
         upstream_scientific_files=upstream["files"], original_global_seed_history=read(seed_file)["global_history"]))
    print(f"[source] {len(expected):,} sealed benchmark files and the frozen inference source verified", flush=True)
    return source, protocol["protocol"]


def scientific_after():
    baseline = MANIFESTS / "scientific_before.json"
    before = read(baseline)
    after = inventory(False)
    differences = old_integrity.differences(before, after)
    problems = [(kind, operation, entry) for kind, details in differences.items()
                for operation, entries in details.items() for entry in entries]
    seal(MANIFESTS / "scientific_after.json", dict(status="FAIL" if problems else "PASS", files=len(after["files"]),
         baseline_sha256=sha(baseline), changes=differences, verified_at=now()))
    require(not problems, f"Protected workspace changed: {problems[:20]}")
    print(f"[integrity] {len(after['files']):,} protected file hashes match", flush=True)


def git_state():
    def query(*args):
        command = ["git", "--no-optional-locks", "-C", str(REPO), "-c", "core.fsmonitor=false",
                   "-c", "core.untrackedCache=false", *args]
        result = subprocess.run(command, capture_output=True, check=True,
                                env=dict(os.environ, GIT_OPTIONAL_LOCKS="0", GIT_NO_LAZY_FETCH="1"))
        return result.stdout.decode("utf-8", "surrogateescape").splitlines()
    ignored_owner = f"?? {OWNER.relative_to(REPO).as_posix()}/"
    return dict(head=query("rev-parse", "HEAD")[0], branch=query("symbolic-ref", "--short", "HEAD")[0],
                index_sha256=sha(REPO / ".git/index"),
                status=[line for line in query("status", "--porcelain=v1", "--untracked-files=normal") if line != ignored_owner],
                ordinary_refs=[line for line in query("for-each-ref", "--format=%(refname) %(objectname) %(symref)")
                               if not line.startswith("refs/codex/turn-diffs/")])


def git_evidence(stage):
    import git_tier as tier
    path = MANIFESTS / "git_before.json"
    baseline = read(path)
    current = inventory(git=True)
    changes = old_integrity.differences(baseline, current)
    snapshots, new_objects = tier.classify_changes(changes)
    state = git_state()
    if stage == "after":
        require(state == read(MANIFESTS / "git_provenance_start.json")["state"],
                "Git branch, HEAD, index, non-Codex refs or tracked status changed.")
    require(baseline["files"][".git/index"] == state["index_sha256"], "Git index changed.")
    reflog = tier.read_checked(tier.REFLOG, current["files"])
    reflog_audit = read(TRAINING / "manifests/git_interim_audit.json")
    reflog_proof = old_integrity.verify_reflog(reflog, reflog_audit)
    prefixes = [0]
    for entry in reflog.splitlines(keepends=True):
        prefixes.append(prefixes[-1] + len(entry))
    old_prefix = [count for count in prefixes if hashlib.sha256(reflog[:count]).hexdigest() == baseline["files"][tier.REFLOG]]
    require(len(old_prefix) == 1, "The initial origin/HEAD reflog prefix no longer matches.")
    reflog_proof.update(benchmark_audit_prefix_bytes=old_prefix[0], appended_since_audit_bytes=len(reflog)-old_prefix[0])

    known = tier.object_index()
    earlier_refs = {name: digest for name, digest in baseline["files"].items() if tier.under(name, tier.REFS)}
    historical = tier.ref_targets(dict(missing=sorted(earlier_refs), changed=[], added=[]), earlier_refs, {}, known)
    anchors = sorted({item["old_target"] for item in historical})
    changed = tier.ref_targets(snapshots, baseline["files"], current["files"], known)
    roots = {oid for row in changed for oid in row["recorded_targets"] if oid not in anchors}
    if stage == "after":
        roots.update(row["root"] for row in read(MANIFESTS / "git_provenance_start.json")["verified_snapshots"])
    objects = {oid: tier.object_data(oid, path, current["files"]) for oid, path in new_objects.items()}
    verify = FunctionType(tier.inspect_roots.__code__,
                          dict(tier.inspect_roots.__globals__, OWNER_PATH=OWNER.relative_to(REPO).as_posix()))
    roots_checked, membership, anchor = [], {}, None
    if roots or objects:
        errors = []
        for candidate in anchors:
            try:
                tree = tier.git("rev-parse", candidate + "^{tree}").decode().strip()
                roots_checked, membership = verify(tree, roots, known, objects)
            except (ValueError, RuntimeError) as error:
                errors.append(str(error)[:350])
            else:
                anchor = candidate
                break
        require(anchor is not None, f"Unexplained Git snapshot changes outside this owner: {errors}")
    tier.git("fsck", "--full", "--strict", "--no-dangling", "--no-reflogs", "--no-progress")
    return dict(status="PASS", state=state, verified_at=now(), baseline_sha256=sha(path),
                files_compared=len(current["files"]), differences=changes, strict_git_fsck="PASS",
                baseline_snapshots=historical, anchor=anchor, snapshot_ref_audit=changed, verified_snapshots=roots_checked,
                new_objects=[dict(item, membership=membership[oid]) for oid, item in objects.items()],
                scoped_origin_head_reflog=reflog_proof)


def audit_git(stage):
    attempts = []
    for i in range(3):
        try:
            evidence = git_evidence(stage)
        except RuntimeError as error:
            message = str(error)
            relative = old_integrity.REFLOG
            # A concurrent append is re-read and must still pass the complete provenance policy.
            if i == 2 or relative not in message.replace("\\", "/") or not (
                    "Git file changed while collecting provenance" in message or "File changed while hashing" in message):
                raise
            attempts.append(dict(observed_at=now(), error=message))
            time.sleep(2)
        else:
            break
    evidence["concurrent_reflog_retries"] = attempts
    seal(MANIFESTS / f"git_provenance_{stage}.json", evidence)
    print(f"[git] {evidence['files_compared']} paths verified, {len(evidence['snapshot_ref_audit'])} scoped ref/log changes",
          flush=True)


def main():
    require(sys.dont_write_bytecode and not OWNER.is_symlink(), "Use Python -B and the isolated audit owner.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("before", "after", "scientific-after", "source"))
    action = parser.parse_args().stage
    if action in ("before", "after"):
        target = "start" if action == "before" else "after"
        audit_git(target)
    elif action == "scientific-after":
        scientific_after()
    else:
        verify_benchmark()


if __name__ == "__main__":
    main()

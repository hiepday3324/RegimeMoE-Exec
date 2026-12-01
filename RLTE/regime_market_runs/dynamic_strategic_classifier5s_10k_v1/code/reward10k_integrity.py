
"""Fail-closed scientific inventory and separate Codex Git provenance."""
from __future__ import annotations

import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import FunctionType

from reward10k_protocol import (MANIFESTS, OWNER, REPO, SOURCE, blocks, hash_value, read, require,
                                seal, sha, source_receipt, use_frozen_modules)
use_frozen_modules()
import git_tier as git_tools
import integrity as frozen_audit
from preflight import historical_receipts
from experiments.dynamic.evaluate_dynamic_strategic import allocation_locks
from experiments.stationary.evaluate_regime_moe_specialists_v2 import audit_seed_history, require_clean_audit


def utc():
    return datetime.now(timezone.utc).isoformat()


def git_state():
    def query(*args):
        result = subprocess.run(["git", "--no-optional-locks", "-C", str(REPO),
            "-c", "core.fsmonitor=false", "-c", "core.untrackedCache=false", *args],
            capture_output=True, check=True, env=dict(os.environ, GIT_OPTIONAL_LOCKS="0", GIT_NO_LAZY_FETCH="1"))
        return result.stdout.decode("utf-8", "surrogateescape").splitlines()
    owner = OWNER.relative_to(REPO).as_posix() + "/"
    return dict(head=query("rev-parse", "HEAD")[0], branch=query("symbolic-ref", "--short", "HEAD")[0],
                index_sha256=sha(REPO / ".git/index"),
                status=[line for line in query("status", "--porcelain=v1", "--untracked-files=normal")
                        if line != f"?? {owner}"],
                non_codex_refs=[line for line in query("for-each-ref", "--format=%(refname) %(objectname) %(symref)")
                               if not line.startswith("refs/codex/turn-diffs/")])


def baseline_snapshots(git_inventory, known):
    refs = {name: digest for name, digest in git_inventory["files"].items() if git_tools.under(name, git_tools.REFS)}
    # Recover original leaf contents from their exact SHA-256 even if Codex rotated the names before this check.
    names = dict(missing=sorted(refs), added=[], changed=[])
    roots = {row["old_target"] for row in git_tools.ref_targets(names, refs, {}, known)}
    return sorted(roots)


def git_verify(path):
    baseline_path = MANIFESTS / "git_before.json"
    before = read(baseline_path)
    after = frozen_audit.inventory(git=True)
    changes = frozen_audit.differences(before, after)
    snapshot_changes, added = git_tools.classify_changes(changes)
    state = git_state()
    if (MANIFESTS / "git_state.json").is_file():
        require(state == read(MANIFESTS / "git_state.json"), "Git HEAD, branch, index, ordinary refs or working-tree status changed.")
    else:
        require(state["index_sha256"] == before["files"][".git/index"], "Git index changed before identity registration.")
        seal(MANIFESTS / "git_state.json", state)

    previous = read(SOURCE / "manifests/git_interim_audit.json")
    reflog_raw = git_tools.read_checked(git_tools.REFLOG, after["files"])
    if changes["files"]["changed"] and git_tools.REFLOG in changes["files"]["changed"]:
        # Preserve the entire fresh baseline prefix as well as the originally approved bytes.
        prefix = 0
        preserved = False
        for line in reflog_raw.splitlines(keepends=True):
            prefix += len(line)
            preserved |= hash_value_bytes(reflog_raw[:prefix]) == before["files"][git_tools.REFLOG]
        require(preserved, "Original origin/HEAD reflog baseline is no longer a byte-for-byte prefix.")
    reflog = frozen_audit.verify_reflog(reflog_raw, previous)
    known = git_tools.object_index()
    baseroots = baseline_snapshots(before, known)
    require(baseroots, "No original Codex snapshot is available for provenance.")
    records = git_tools.ref_targets(snapshot_changes, before["files"], after["files"], known)
    roots = {oid for row in records for oid in row["recorded_targets"] if oid not in baseroots}
    earlier = sorted(MANIFESTS.glob("git_provenance_*.json"))
    for receipt in earlier:
        if receipt == path:
            continue
        original = read(receipt)
        require(original["baseline_sha256"] == sha(baseline_path), f"Git provenance baseline diverged: {receipt.name}")
        roots.update(row["root"] for row in original["snapshots"])
    objects = {oid: git_tools.object_data(oid, name, after["files"]) for oid, name in added.items()}

    def root_tree(oid):
        return git_tools.git("rev-parse", oid + "^{tree}").decode().strip()

    # Check scope against a real original snapshot, including every new object's tree membership.
    inspect = FunctionType(git_tools.inspect_roots.__code__,
                           dict(git_tools.inspect_roots.__globals__, OWNER_PATH=OWNER.relative_to(REPO).as_posix()))
    failures = []
    snapshots, locations = [], {}
    if roots or objects:
        for candidate in baseroots:
            try:
                snapshots, locations = inspect(root_tree(candidate), roots, known, objects)
            except RuntimeError as error:
                failures.append(str(error)[:1000])
            else:
                anchor = candidate
                break
        else:
            raise RuntimeError(f"Unexplained Codex snapshot provenance: {failures}")
    else:
        anchor = baseroots[0]
    git_tools.git("fsck", "--full", "--strict", "--no-dangling", "--no-reflogs", "--no-progress")
    result = dict(status="PASS", verified_at=utc(), baseline_sha256=sha(baseline_path), files_compared=len(after["files"]),
                  changes=changes, state=state, accessible_original_roots=baseroots, anchor=anchor, snapshots=snapshots,
                  snapshot_changes=records, new_objects=[dict(record, membership=locations[oid]) for oid, record in objects.items()],
                  origin_head_reflog=reflog, strict_git_fsck="PASS")
    seal(path, result)
    print(f"[Git] {len(after['files']):,} files, {len(records)} scoped ref changes, {len(objects)} verified new objects", flush=True)
    return result


def hash_value_bytes(value):
    import hashlib
    return hashlib.sha256(value).hexdigest()


def scientific_verify(path):
    baseline_path = MANIFESTS / "scientific_before.json"
    before = read(baseline_path)
    scanner = FunctionType(frozen_audit.inventory.__code__, dict(frozen_audit.inventory.__globals__, OWNER=OWNER))
    after = scanner(False)
    changes = frozen_audit.differences(before, after)
    errors = [(kind, status, name) for kind, detail in changes.items() for status, items in detail.items() for name in items]
    seal(path, dict(status="FAIL" if errors else "PASS", verified_at=utc(), files=len(after["files"]),
                    baseline_sha256=sha(baseline_path), changes=changes))
    require(not errors, f"Scientific workspace changed: {errors[:20]}")
    print(f"[scientific integrity] {len(after['files']):,} protected SHA-256 hashes match", flush=True)
    return len(after["files"])


def seed_registration():
    candidate_path = MANIFESTS / "seed_manifest.json"
    for path in (candidate_path, MANIFESTS / "seed_audit.json", MANIFESTS / "historical_receipts.json"):
        require(not path.exists(), f"Already registered or partially registered: {path}")
    complete = source_receipt(full=True)
    history = historical_receipts()
    seal(MANIFESTS / "historical_receipts.json", dict(historical_receipts=history,
         completed_classifier_artifacts=len(complete["artifact_sha256"])))
    before_path = MANIFESTS / "scientific_before.json"
    before = read(before_path)
    git_verify(MANIFESTS / "git_provenance_registration.json")
    with allocation_locks():
        print("[seeds] scanning all locally discoverable historical seed reservations, exposures and results", flush=True)
        audit = audit_seed_history([REPO], blocks(), exclude=[OWNER])
        seal(MANIFESTS / "seed_audit.json", audit)
        require_clean_audit(audit)
        excluded_parts = {".git", "__pycache__", ".venv", "node_modules"}
        expected = {name: value for name, value in before["files"].items()
                    if not excluded_parts.intersection(Path(name).parts)}
        found = {Path(item["path"]).relative_to(REPO).as_posix(): item["sha256"] for item in audit["inventory"]}
        difference = sorted(name for name in set(found) | set(expected) if found.get(name) != expected.get(name))
        require(not difference and len(found) == len(audit["inventory"]), f"Protected audit scope diverged: {difference[:20]}")
        require(not audit["source_references"] and audit["global_history"] == "unverified", "Unaudited history or conflicting seed literals.")
        seed_blocks = {}
        seen = set()
        for name, block in blocks().items():
            start, size = block["start"], block["capacity"]
            seeds = list(range(start, start + size))
            require(0 <= start < start + size <= 2**32 and not seen.intersection(seeds), f"Seed overlap: {name}")
            seen.update(seeds)
            check = audit["candidates"][name]
            require(check == dict(seed_start=start, seed_end=start + size - 1, capacity=size, overlaps=[],
                                  local_status="no_local_collision_found"), f"Seed registration mismatch: {name}")
            seed_blocks[name] = dict(block, count=size, seeds=seeds)
        seal(candidate_path, dict(seed_blocks=seed_blocks, registered_at=utc(), seed_audit_sha256=sha(MANIFESTS / "seed_audit.json"),
             before_sha256=sha(before_path), global_history="unverified", coverage_gaps=len(audit["coverage_gaps"])))
    print(f"[seeds] {len(seen):,} disjoint seeds registered including smoke; {len(audit['coverage_gaps'])} local coverage gaps", flush=True)


def verified_seeds():
    path = MANIFESTS / "seed_manifest.json"
    manifest = read(path)
    require(manifest["seed_audit_sha256"] == sha(MANIFESTS / "seed_audit.json")
            and manifest["before_sha256"] == sha(MANIFESTS / "scientific_before.json"), "Seed authorization changed.")
    audit = read(MANIFESTS / "seed_audit.json")
    require_clean_audit(audit)
    require(audit["excluded"] == [str(OWNER)] and audit["roots"] == [str(REPO)]
            and set(manifest["seed_blocks"]) == set(blocks()) and set(audit["candidates"]) == set(blocks()),
            "Unexpected seed scope.")
    for role, block in blocks().items():
        start, size = block["start"], block["capacity"]
        require(manifest["seed_blocks"][role] == dict(block, count=size, seeds=list(range(start, start + size))),
                f"Frozen seeds changed: {role}")
    return manifest


if __name__ == "__main__":
    seed_registration()

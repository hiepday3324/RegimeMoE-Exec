"""Read-only provenance for Codex snapshot rotation and the approved no-op reflog."""
from __future__ import annotations

from collections import defaultdict
import hashlib
import os
from pathlib import PurePosixPath
import re
import subprocess
import zlib

from integrity import REFLOG, differences, digest, inventory, now, read_sealed, require, verify_reflog, write_sealed
from protocol import OWNER, REPO


MANIFESTS = OWNER / "manifests"
REFS = ".git/refs/codex/turn-diffs"
LOGS = ".git/logs/refs/codex/turn-diffs"
OWNER_PATH = OWNER.relative_to(REPO).as_posix()
OID = re.compile(r"[0-9a-f]{40}")
LOOSE_OBJECT = re.compile(r"\.git/objects/([0-9a-f]{2})/([0-9a-f]{38})")
ZERO = "0" * 40
EVIDENCE = ("git_metadata_tiered_resume.json", "git_before_native.json", "git_before_test.json", "git_metadata_after.json")


def git(*args):
    cmd = ["git", "--no-optional-locks", "--git-dir=" + str(REPO / ".git"), *args]
    result = subprocess.run(cmd, capture_output=True, env=dict(os.environ, GIT_OPTIONAL_LOCKS="0",
                            GIT_NO_LAZY_FETCH="1", GIT_TERMINAL_PROMPT="0"))
    require(result.returncode == 0, f"Read-only Git check failed ({args[0]}): {result.stderr.decode(errors='replace').strip()}")
    return result.stdout


def under(path, root):
    return path == root or path.startswith(root + "/")


def in_snapshot(path):
    return under(path, REFS) or under(path, LOGS)


def classify_changes(change):
    exceptions = {status: [] for status in change["files"]}
    objects = {}
    unexpected = []
    for status, names in change["files"].items():
        for name in names:
            loose = LOOSE_OBJECT.fullmatch(name)
            if status == "added" and loose:
                objects["".join(loose.groups())] = name
            elif in_snapshot(name):
                exceptions[status].append(name)
            elif status != "changed" or name != REFLOG:
                unexpected.append((status, name))
    object_dirs = {str(PurePosixPath(path).parent) for path in objects.values()}
    namespace_dirs = {".git/refs/codex", ".git/logs/refs/codex"}
    for status, names in change["directories"].items():
        for name in names:
            if (not in_snapshot(name) and name not in namespace_dirs
                    and (status != "added" or name not in object_dirs)):
                unexpected.append((status, name))
    unexpected.extend((status, name) for status, names in change["links"].items() for name in names)
    require(not unexpected, f"Unexplained Git differences outside approved provenance: {unexpected}")
    return exceptions, objects


def read_checked(path, files):
    raw = (REPO / path).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == files[path], f"Git file changed while collecting provenance: {path}")
    return raw


def read_ref(path, after):
    raw = read_checked(path, after)
    value = raw.rstrip(b"\r\n").decode("ascii")
    require(OID.fullmatch(value) is not None and raw in (value.encode(), (value + "\n").encode(),
            (value + "\r\n").encode()), f"Invalid direct Codex snapshot ref: {path}")
    return value


def reflog_targets(path, after):
    raw = read_checked(path, after)
    targets = set()
    for line in raw.splitlines():
        IDs = line.split(b" ", 2)[:2]
        require(len(IDs) == 2, f"Truncated Codex snapshot reflog: {path}")
        for value in IDs:
            oid = value.decode("ascii")
            require(OID.fullmatch(oid) is not None, f"Invalid Codex snapshot reflog object ID: {path}")
            if oid != ZERO:
                targets.add(oid)
    return targets


def object_index():
    output = git("cat-file", "--batch-all-objects", "--batch-check=%(objectname) %(objecttype)")
    return dict(tuple(row.split()) for row in output.decode("ascii").splitlines())


def ref_targets(snapshot_changes, before, after, known):
    wanted = {before[name] for kind in ("missing", "changed") for name in snapshot_changes[kind]
              if under(name, REFS)}
    available = {}
    for oid, kind in known.items():
        if kind in ("tree", "commit"):
            for suffix in ("\n", "\r\n", ""):
                sha = hashlib.sha256((oid + suffix).encode("ascii")).hexdigest()
                if sha in wanted:
                    available[sha] = oid
    records = []
    for status, names in snapshot_changes.items():
        for name in names:
            if under(name, REFS):
                previous = before.get(name)
                old_oid = available.get(previous)
                require(previous is None or old_oid is not None, f"Original snapshot target is unavailable: {name} ({previous})")
                new_oid = read_ref(name, after) if status != "missing" else None
                targets = {oid for oid in (old_oid, new_oid) if oid is not None}
            else:
                old_oid, new_oid = None, None
                targets = reflog_targets(name, after) if name in after else set()
            require(all(known.get(oid) in ("tree", "commit") for oid in targets),
                    f"Snapshot ref or reflog points to an unavailable or non-snapshot object: {name}, {sorted(targets)}")
            records.append(dict(status=status, path=name, old_sha256=before.get(name), new_sha256=after.get(name),
                                old_target=old_oid, new_target=new_oid, recorded_targets=sorted(targets)))
    return records


def archived_targets(baseline_sha256):
    """Retain provenance for short-lived refs once their independently recorded targets rotate out."""
    diagnosis = MANIFESTS / "git_resume_diagnosis.json"
    targets = read_sealed(MANIFESTS / "git_snapshot_targets.json")
    require(targets["parent_diagnosis_sha256"] == digest(diagnosis)
            and read_sealed(diagnosis)["original_baseline_sha256"] == baseline_sha256, "Prior HOLD evidence changed.")
    anchors = {row["resolved_target"] for row in targets["removed_refs"]}
    require(len(anchors) == 1 and None not in anchors, "Original Codex snapshot tree is unavailable.")
    evidence = {str(diagnosis.name): digest(diagnosis), "git_snapshot_targets.json": digest(MANIFESTS / "git_snapshot_targets.json")}
    roots = {*anchors, *(row["target"] for row in targets["added_refs"])}
    for filename in EVIDENCE:
        file = MANIFESTS / filename
        if file.is_file():
            saved = read_sealed(file)
            if saved["status"] == "PASS" and saved.get("git_provenance"):
                proof = saved["git_provenance"]
                require(proof["baseline_sha256"] == baseline_sha256, f"Snapshot authority changed in {filename}")
                roots.update(row["root"] for row in proof["snapshots"])
                evidence[filename] = digest(file)
    return next(iter(anchors)), roots, evidence


def object_data(oid, name, after):
    raw = read_checked(name, after)
    stream = zlib.decompressobj()
    decoded = stream.decompress(raw) + stream.flush()
    header, sep, body = decoded.partition(b"\0")
    kind, space, size = header.partition(b" ")
    require(stream.eof and not stream.unused_data and sep and space and size == str(len(body)).encode()
            and hashlib.sha1(decoded).hexdigest() == oid and kind in (b"blob", b"tree", b"commit"),
            f"Invalid new Git object: {name}")
    return dict(path=name, oid=oid, type=kind.decode(), compressed_sha256=after[name],
                raw_sha256=hashlib.sha256(body).hexdigest(), bytes=len(body))


def tree_entries(tree):
    raw = git("ls-tree", "-r", "-t", "-z", tree)
    result = {}
    for entry in raw.split(b"\0"):
        if not entry:
            continue
        attributes, path = entry.split(b"\t", 1)
        mode, kind, oid = attributes.decode("ascii").split()
        name = path.decode("utf-8", "surrogateescape")
        require(name not in result and OID.fullmatch(oid) is not None, f"Invalid snapshot tree entry: {name}")
        result[name] = (mode, kind, oid)
    return result


def inspect_roots(anchor, roots, known, objects):
    old = tree_entries(anchor)
    baseline = {path: data for path, data in old.items() if data[1] != "tree" and not under(path, OWNER_PATH)}
    locations = defaultdict(list)
    snapshots = []
    queue = set(roots)
    while queue:
        root = min(queue)
        queue.remove(root)
        require(known.get(root) in ("tree", "commit"), f"Archived Codex snapshot object is unavailable: {root}")
        if known[root] == "commit":
            body = git("cat-file", "commit", root).decode("utf-8", "surrogateescape").split("\n\n", 1)[0].splitlines()
            require(body and body[0].startswith("tree "), f"Invalid Codex snapshot commit: {root}")
            tree = body[0][5:]
            queue.update(line[7:] for line in body[1:] if line.startswith("parent ") and line[7:] in objects
                         and line[7:] not in locations)
        else:
            tree = root
        require(known.get(tree) == "tree", f"Snapshot root tree is unavailable: {tree}")
        entries = tree_entries(tree)
        outside = {path: data for path, data in entries.items() if data[1] != "tree" and not under(path, OWNER_PATH)}
        changed = sorted(path for path in set(outside) | set(baseline) if outside.get(path) != baseline.get(path))
        require(not changed, f"Codex snapshot {root} changes paths outside the isolated owner: {changed}")
        if root in objects:
            locations[root].append(dict(snapshot=root, path="", kind=known[root]))
        if tree in objects and tree != root:
            locations[tree].append(dict(snapshot=root, path="", kind="tree"))
        for path, (_, kind, oid) in entries.items():
            if oid not in objects:
                continue
            require(kind == objects[oid]["type"] and (under(path, OWNER_PATH)
                    or (kind == "tree" and OWNER_PATH.startswith(path + "/"))),
                    f"New Git object enters a path outside the isolated owner: {oid} {path}")
            locations[oid].append(dict(snapshot=root, path=path, kind=kind))
        snapshots.append(dict(root=root, tree=tree, outside_owner_leaf_count=len(outside),
                              isolated_leaf_count=sum(kind != "tree" and under(path, OWNER_PATH)
                                                      for path, (_, kind, _) in entries.items())))
    unexplained = sorted(set(objects) - set(locations))
    require(not unexplained, f"New Git objects outside independently validated Codex snapshots: {unexplained}")
    return snapshots, locations


def verify_git(before, after, baseline_path):
    baseline_sha256 = digest(baseline_path)
    change = differences(before, after)
    snapshot_changes, new_paths = classify_changes(change)
    audit_path = MANIFESTS / "git_interim_audit.json"
    audit = read_sealed(audit_path)
    require(audit["git_baseline_sha256"] == baseline_sha256 and audit["previous_sha256"] == before["files"][REFLOG],
            "Original Git audit baseline changed.")
    reflog = verify_reflog(read_checked(REFLOG, after["files"]), audit)
    require((REPO / ".git/refs/remotes/origin/HEAD").read_text().strip() == audit["symbolic_origin_head"],
            "Symbolic origin/HEAD changed.")
    known = object_index()
    refs = ref_targets(snapshot_changes, before["files"], after["files"], known)
    anchor, roots, inherited = archived_targets(baseline_sha256)
    roots.update(oid for row in refs for oid in row["recorded_targets"])
    objects = {oid: object_data(oid, path, after["files"]) for oid, path in new_paths.items()}
    snapshots, locations = inspect_roots(anchor, roots, known, objects)
    git("fsck", "--full", "--strict", "--no-dangling", "--no-reflogs", "--no-progress")
    current_files = after["files"]
    identical = sum(current_files.get(path) == sha for path, sha in before["files"].items())
    return dict(baseline_sha256=baseline_sha256, changes=change, snapshot_changes=refs, snapshots=snapshots,
                new_objects=[dict(obj, membership=locations[oid]) for oid, obj in objects.items()],
                historical_evidence_sha256=inherited, ordinary_git_files_unchanged=True, anchor_tree=anchor,
                git_fsck_strict="PASS", unchanged_baseline_git_files=identical,
                scoped_reflog_exception=dict(reflog, independently_verified_audit_sha256=digest(audit_path)))


def current_git():
    baseline = MANIFESTS / "git_metadata_before.json"
    state = inventory(git=True)
    return verify_git(read_sealed(baseline), state, baseline), len(state["files"])


def record(filename):
    proof, count = current_git()
    write_sealed(MANIFESTS / filename, dict(status="PASS", files_compared=count, git_provenance=proof, verified_at_utc=now()))
    print(f"[Git provenance] {count} files inspected, {len(proof['snapshot_changes'])} scoped ref/log changes, "
          f"{len(proof['new_objects'])} verified new objects, strict fsck passed", flush=True)
    return proof


if __name__ == "__main__":
    record("git_metadata_tiered_resume.json")

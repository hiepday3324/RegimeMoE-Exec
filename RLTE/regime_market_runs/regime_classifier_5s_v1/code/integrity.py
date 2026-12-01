"""Inventory the repository without importing market or learning code."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import stat

from protocol import OWNER, REPO

REFLOG = ".git/logs/refs/remotes/origin/HEAD"
REFLOG_ENTRY = re.compile(rb"([0-9a-f]{40}) ([0-9a-f]{40}) (.+) ([0-9]+) ([+-][0-9]{4})\tremote set-head\n")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest(path):
    with path.open("rb") as stream:
        before = os.fstat(stream.fileno())
        value = hashlib.file_digest(stream, "sha256").hexdigest()
        after = os.fstat(stream.fileno())
    require((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns),
            f"File changed while hashing: {path}")
    return value


def fingerprint(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def write_sealed(path, value):
    require(path.resolve().is_relative_to(OWNER), f"Write outside isolated owner: {path}")
    payload = dict(value, payload_sha256=fingerprint(value))
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write("\n")


def read_sealed(path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    claimed = payload.pop("payload_sha256", None)
    require(claimed == fingerprint(payload), f"Receipt checksum mismatch: {path}")
    return payload


def scan(root, excluded):
    files, directories, links = {}, [], {}

    def visit(folder):
        with os.scandir(folder) as entries:
            for entry in entries:
                path = Path(entry.path)
                if path in excluded:
                    continue
                name = path.relative_to(REPO).as_posix()
                mode = entry.stat(follow_symlinks=False).st_mode
                junction = getattr(path, "is_junction", None)
                if stat.S_ISLNK(mode) or (junction is not None and junction()):
                    target = os.readlink(path)
                    links[name] = {"target": target, "sha256": hashlib.sha256(os.fsencode(target)).hexdigest()}
                elif stat.S_ISDIR(mode):
                    directories.append(name)
                    visit(path)
                else:
                    require(stat.S_ISREG(mode), f"Unsupported repository entry: {path}")
                    files[name] = path

    visit(root)
    return files, sorted(directories), links


def inventory(git=False):
    git_dir = REPO / ".git"
    require(git_dir.is_dir() and not git_dir.is_symlink(), "Expected a real local .git directory.")
    root = git_dir if git else REPO
    excluded = set() if git else {git_dir, OWNER}
    files, directories, links = scan(root, excluded)
    keys = sorted(files)
    with ThreadPoolExecutor(max_workers=10) as pool:
        hashes = dict(zip(keys, pool.map(digest, (files[k] for k in keys)), strict=True))
    return dict(files=hashes, directories=directories, links=links)


def differences(before, after):
    result = {}
    for kind in ("files", "links", "directories"):
        old, new = before[kind], after[kind]
        common = set(old) & set(new)
        result[kind] = dict(missing=sorted(set(old) - set(new)), added=sorted(set(new) - set(old)),
                            changed=sorted(key for key in common if old[key] != new[key])
                            if kind != "directories" else [])
    return result


def verify_reflog(raw, audit):
    """Bind the approved bytes and independently verify later repetitions of the same no-op."""
    prefix = audit["original_bytes"]
    approved_end = prefix + 147
    require(audit["path"] == REFLOG and audit["appended_bytes"] == 147 and len(audit["entries"]) == 1
            and hashlib.sha256(raw[:prefix]).hexdigest() == audit["previous_sha256"]
            and hashlib.sha256(raw[:approved_end]).hexdigest() == audit["current_sha256"],
            "The original reflog prefix or the exact approved 147-byte entry changed.")
    template = REFLOG_ENTRY.fullmatch(raw[prefix:approved_end])
    require(template is not None and template[1] == template[2], "The approved remote set-head entry was not a no-op.")
    old_commit = template[1].decode()
    approved_utc = datetime.fromtimestamp(int(template[4]), timezone.utc).isoformat()
    require(audit["entries"][0] == dict(old_commit=old_commit, new_commit=old_commit,
            message="remote set-head", event_utc=approved_utc), "The approved reflog entry differs from the saved audit.")
    entries = []
    previous = -1
    for line in raw[prefix:].splitlines(keepends=True):
        fields = REFLOG_ENTRY.fullmatch(line)
        require(fields is not None and len(line) == 147
                and all(fields[i] == template[i] for i in (1, 2, 3, 5)) and int(fields[4]) > previous,
                "Unexplained bytes in the scoped origin/HEAD reflog append.")
        previous = int(fields[4])
        entries.append(dict(event_utc=datetime.fromtimestamp(previous, timezone.utc).isoformat(),
                            old_commit=old_commit, new_commit=old_commit, message="remote set-head",
                            sha256=hashlib.sha256(line).hexdigest(), exact_original_approval=not entries))
    return dict(path=REFLOG, original_prefix_sha256=audit["previous_sha256"],
                approved_prefix_sha256=audit["current_sha256"],
                current_sha256=hashlib.sha256(raw).hexdigest(), original_bytes=prefix,
                appended_bytes=len(raw)-prefix, entries=entries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("before", "after"))
    args = parser.parse_args()
    manifests = OWNER / "manifests"
    require(OWNER.is_dir() and not OWNER.is_symlink(), "Missing isolated owner.")
    bad = False
    for label in ("workspace", "git_metadata"):
        before_path = manifests / f"{label}_before.json"
        current = inventory(git=label == "git_metadata")
        if args.stage == "before":
            write_sealed(before_path, dict(current, algorithm="SHA-256", recorded_at_utc=now()))
            print(f"[inventory] {label}: {len(current['files']):,} files, {len(current['links'])} links", flush=True)
            continue
        before = read_sealed(before_path)
        change = differences(before, current)
        clean = not any(values for kinds in change.values() for values in kinds.values())
        provenance, git_error = None, None
        if label == "git_metadata":
            from git_tier import verify_git

            try:
                provenance = verify_git(before, current, before_path)
                clean = True
            except RuntimeError as error:
                git_error = str(error)
                clean = False
        write_sealed(manifests / f"{label}_{args.stage}.json", dict(status="PASS" if clean else "FAIL", changes=change,
                     before_sha256=digest(before_path), files_compared=len(current["files"]),
                     links_compared=len(current["links"]), git_provenance=provenance,
                     git_error=git_error, verified_at_utc=now()))
        print(f"[integrity] {label}: {len(current['files']):,} files, {'PASS' if clean else git_error or change}", flush=True)
        bad |= not clean
    require(not bad, "Pre-existing repository or Git metadata changed; inspect both integrity receipts.")


if __name__ == "__main__":
    main()

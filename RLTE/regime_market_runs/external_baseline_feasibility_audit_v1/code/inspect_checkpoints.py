"""Inventory local learned artifacts using safe CPU reads and nonexecuting metadata."""
from collections import Counter
from collections.abc import Mapping
import hashlib
import io
import os
from pathlib import Path
import pickletools
import re
import sqlite3
import sys
from zipfile import BadZipFile, ZipFile

from external_audit_io import EVIDENCE, OWNER, REPO, now, require, seal, sha

WEIGHT_SUFFIXES = {".pt", ".pth", ".ckpt", ".safetensors", ".pkl", ".pickle", ".joblib", ".bin", ".onnx", ".h5", ".hdf5",
                   ".tflite", ".msgpack", ".model", ".params", ".weights", ".np", ".dat"}
CANDIDATE_NAME = re.compile(r"(?:^|[_.\-/])(dirichlet|drl?|dr[_-]?rl)(?:[_.\-/]|$)", re.IGNORECASE)
MODEL_MEMBER = re.compile(r"(^|[/.])(actor|actor_mean|critic|policy|concentration|logits)[.\/_]", re.IGNORECASE)
TEXT_DR = re.compile(r"\bdirichlet(?:agent)?\b|\bdirichlet[_-]?rl\b", re.IGNORECASE)
TEXT_POV = re.compile(r"\bPOV\b|POVExecution|percentage[\s_-]*of[\s_-]*volume|percent[\s_-]*of[\s_-]*volume|"
                      r"participation[\s_-]*rate|volume[\s_-]*participation|volume[\s_-]*based[\s_-]*execution", re.IGNORECASE)
TEXT_SUFFIXES = {".py", ".sh", ".yaml", ".yml", ".md", ".ipynb", ".log", ".txt", ".toml", ".rs"}


def paths():
    for base, dirs, files in os.walk(REPO, followlinks=False):
        parent = Path(base)
        dirs[:] = sorted(d for d in dirs if d != ".git" and parent / d != OWNER and not (parent / d).is_symlink())
        yield from (parent / f for f in sorted(files) if not (parent / f).is_symlink())


def tensor_maps(item, torch, namespace="", depth=0):
    if not isinstance(item, Mapping) or depth > 4:
        return
    tensors = {k: list(v.shape) for k, v in item.items() if isinstance(k, str) and isinstance(v, torch.Tensor)}
    if tensors:
        yield namespace, tensors
    for k, v in item.items():
        if isinstance(k, str) and isinstance(v, Mapping) and "optim" not in k.lower():
            yield from tensor_maps(v, torch, f"{namespace}.{k}" if namespace else k, depth + 1)


def architecture(tensors):
    weights = {}
    for name, dims in tensors.items():
        match = re.search(r"(?:^|\.)(actor_mean|actor|critic)\.(\d+)\.weight$", name)
        if match and len(dims) == 2:
            head, index = match[1], int(match[2])
            weights.setdefault(head, {})[index] = dims
    actors = weights.get("actor_mean", weights.get("actor", {}))
    critics = weights.get("critic", {})
    if not actors:
        return None
    order = sorted(actors)
    first, last = actors[order[0]], actors[order[-1]]
    std_keys = sorted(k for k in tensors if re.search(r"(?:logstd|log_std|actor_var_scale)", k, re.IGNORECASE))
    out = last[0]
    if out == 6 and len(order) >= 2:
        kind = "six-coordinate actor head, incompatible with native seven-output Dirichlet"
    elif out == 7 and std_keys:
        kind = "seven-coordinate actor with standard deviation parameters, incompatible with native Dirichlet"
    elif out == 7:
        kind = "seven-coordinate head without standard deviation keys; investigate Dirichlet provenance"
    else:
        kind = "other actor head"
    return dict(observation_dim=first[1], actor_hidden_layers=[actors[i][0] for i in order[:-1]],
                actor_output_coordinates=out, actor_layers=actors, critic_layers=critics,
                standard_deviation_keys=std_keys, classification=kind)


def metadata_symbols(z):
    hit = [name for name in z.namelist() if name == "data.pkl" or name.endswith("/data.pkl")]
    if len(hit) != 1 or z.getinfo(hit[0]).file_size > 16 * 1024 * 1024:
        return []
    result = []
    for _, value, _ in pickletools.genops(z.read(hit[0])):
        if isinstance(value, str) and (MODEL_MEMBER.search(value) or re.search(
                r"dirichlet|logistic|actor_logstd|head_type|architecture|normalizer|distribution|policy_state", value, re.I)):
            result.append(value[:180])
    return sorted(set(result))


def inspect_torch(source, torch):
    try:
        with ZipFile(source) as z:
            if any(n.endswith("constants.pkl") or "/code/" in n for n in z.namelist()):
                return dict(status="code-bearing archive not deserialized", architectures=[], key_evidence=[])
            syms = metadata_symbols(z)
    except (BadZipFile, ValueError, OSError) as exc:
        return dict(status="uninspected non-tensor or legacy container", architectures=[], key_evidence=[], error=type(exc).__name__)
    try:
        if hasattr(source, "seek"):
            source.seek(0)
        doc = torch.load(source, map_location="cpu", weights_only=True)
    except Exception as exc:
        # The AST-like pickle opcode walk above reads only inert primitives.
        # Refuse fallback to arbitrary-object deserialization.
        return dict(status="weights-only load declined", architectures=[], key_evidence=syms, error=type(exc).__name__)
    nets = []
    for key, tensors in tensor_maps(doc, torch):
        net = architecture(tensors)
        if net:
            nets.append(dict(net, field=key))
    keys = [str(k) for k in doc] if isinstance(doc, Mapping) else []
    return dict(status="CPU weights-only read", architectures=nets, key_evidence=syms, container_keys=keys)


def report_entry(name, size, digest, source, cache, torch):
    if digest not in cache:
        cache[digest] = inspect_torch(source, torch)
    packet = cache[digest]
    possible = bool(CANDIDATE_NAME.search(name) or any("investigate Dirichlet" in a["classification"]
                    for a in packet["architectures"]))
    return dict(path=name, size_bytes=size, sha256=digest, candidate=possible, **packet)


def inspect_container(p, name, cache, torch):
    with ZipFile(p) as z:
        members = z.namelist()
        if p.suffix.lower() == ".npz":
            recognizable = [n for n in members if MODEL_MEMBER.search(n) or CANDIDATE_NAME.search(n)]
            return (None if not recognizable else dict(path=name, model_like_members=recognizable)), []
        nested, weights = [], []
        for n in members:
            item = Path(n)
            if item.suffix.lower() in WEIGHT_SUFFIXES or CANDIDATE_NAME.search(n):
                info = z.getinfo(n)
                require(info.file_size <= 64 * 1024 * 1024, f"Larger archive candidate requires an independent safe reader: {name}!/{n}")
                body = z.read(n)
                weights.append(report_entry(f"{name}!/{n}", len(body), hashlib.sha256(body).hexdigest(), io.BytesIO(body), cache, torch))
            if item.suffix.lower() in (".zip", ".tar", ".gz", ".tgz", ".7z", ".rar"):
                nested.append(n)
        return dict(path=name, member_count=len(members), checkpoint_members=[a["path"] for a in weights],
                    nested_archives=nested), weights


def text_hits(p):
    with p.open(encoding="utf-8", errors="replace") as stream:
        dr, pov = [], []
        for i, line in enumerate(stream, 1):
            if TEXT_DR.search(line):
                dr.append(i)
            if TEXT_POV.search(line):
                pov.append(i)
        return dr, pov


def scan():
    import torch

    files = list(paths())
    cache = {}
    inventory, archives, databases = [], [], []
    data_archives, compressed_text = [], []
    source_hits = {"Dirichlet": {}, "POV": {}}
    for p in files:
        rel = p.relative_to(REPO).as_posix()
        suffix = p.suffix.lower()
        if suffix in WEIGHT_SUFFIXES or (CANDIDATE_NAME.search(rel) and suffix not in TEXT_SUFFIXES | {".zip", ".npz", ".gz"}):
            inventory.append(report_entry(rel, p.stat().st_size, sha(p), p, cache, torch))
        elif suffix in (".zip", ".npz"):
            evidence, found = inspect_container(p, rel, cache, torch)
            inventory.extend(found)
            if suffix == ".zip":
                archives.append(evidence)
            elif evidence:
                data_archives.append(evidence)
        elif suffix in (".gz", ".tgz", ".rar", ".7z", ".tar"):
            compressed_text.append(rel)
        elif suffix in (".sqlite3", ".sqlite", ".db"):
            with sqlite3.connect(p.as_uri() + "?mode=ro&immutable=1", uri=True) as db:
                tables = [name for (name,) in db.execute("SELECT name FROM sqlite_schema WHERE type = 'table' ORDER BY name")]
            databases.append(dict(path=rel, tables=tables))
        if suffix in TEXT_SUFFIXES:
            dr, pov = text_hits(p)
            if dr:
                source_hits["Dirichlet"][rel] = dr
            if pov:
                source_hits["POV"][rel] = pov
    candidates = [a["path"] for a in inventory if a["candidate"]]
    schemas = Counter(a["status"] for a in inventory)
    seal(EVIDENCE / "checkpoint_inventory.json", dict(status="COMPLETE_LOCAL_SCAN", scope="local Git worktree, including untracked files, model owners, archives and neighboring simulator copies; no unpickling fallback",
         inspected_checkpoint_paths=len(inventory), unique_checkpoint_sha256=len(cache), safe_load_status=dict(schemas),
         representative_registry="each policy candidate is enumerated by exact path and SHA-256; unknown binary schema is visible",
         possible_dirichlet_candidates=candidates, weights=inventory, external_zip_archives=archives,
         num_npz_catalogs=sum(p.suffix.lower()==".npz" for p in files), model_like_npz_keys=data_archives,
         other_compressed_artifacts=compressed_text, sqlite_table_catalogs=databases, textual_source_hits=source_hits,
         torch_version=str(torch.__version__), checked_at=now()))
    print(f"[checkpoint audit] {len(inventory)} checkpoint paths, {len(cache)} unique hashes, "
          f"{len(candidates)} possible Dirichlet candidates; {dict(schemas)}", flush=True)


if __name__ == "__main__":
    require(sys.dont_write_bytecode, "Use Python -B for the read-only checkpoint audit.")
    scan()

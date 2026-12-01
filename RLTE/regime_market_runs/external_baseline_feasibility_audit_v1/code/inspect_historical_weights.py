"""Read ordinary local Git weight blobs without checkout or object mutation."""
from collections import Counter
import hashlib
import io
import re
import subprocess
import sys

import torch

from external_audit_io import EVIDENCE, REPO, now, read, require, seal, sha
from inspect_checkpoints import architecture, inspect_torch
from resolve_checkpoint_metadata import inert_tensor_shapes

SOURCE = EVIDENCE / "checkpoint_metadata_resolution.json"


def command(*args):
    return subprocess.run(["git","-C",str(REPO),*args],check=True,capture_output=True).stdout


def main():
    a=read(EVIDENCE/"checkpoint_inventory.json")
    resolution=read(SOURCE)
    known={r["sha256"]:r for r in a["weights"]}
    known.update({r["sha256"]:r for r in resolution["resolved_entries"]})
    items=resolution["non_snapshot_git_history"]["weight_paths"]
    result=[]
    for item in items:
        obj=item["git_object"]
        require(re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}",obj),"Invalid candidate Git object name.")
        kind=command("cat-file","-t",obj).decode("ascii").strip()
        require(kind=="blob","Weight candidate name did not resolve to a Git blob.")
        size=int(command("cat-file","-s",obj))
        require(size<=64*1024*1024,"Large Git object must be inspected separately.")
        body=command("cat-file","blob",obj)
        digest=hashlib.sha256(body).hexdigest()
        h=dict(item,sha256=digest,size_bytes=size)
        if digest in known:
            match=known[digest]
            result.append(dict(h,resolution="identical local disk artifact",equivalent_disk_path=match["path"],
                               architectures=match["architectures"]))
            continue
        if body.startswith(b"version https://git-lfs.github.com/spec/v1\n"):
            found=re.search(rb"^oid sha256:([0-9a-f]{64})$",body,re.MULTILINE)
            require(found is not None,"Unrecognized LFS pointer.")
            checksum=found[1].decode("ascii")
            cache=REPO/".git/lfs/objects"/checksum[:2]/checksum[2:4]/checksum
            if checksum in known:
                match=known[checksum]
                result.append(dict(h,resolution="LFS pointer to verified local artifact",lfs_sha256=checksum,
                                   equivalent_disk_path=match["path"],architectures=match["architectures"]))
            elif cache.is_file() and sha(cache)==checksum:
                inspection=inspect_torch(cache,torch)
                result.append(dict(h,resolution="verified local LFS cache",lfs_sha256=checksum,**inspection))
            else:
                result.append(dict(h,resolution="unavailable LFS object",lfs_sha256=checksum,architectures=[]))
            continue
        inspection=inspect_torch(io.BytesIO(body),torch)
        if inspection["status"]=="weights-only load declined":
            s=architecture(inert_tensor_shapes(io.BytesIO(body)))
            inspection["architectures"]=[s] if s else []
        result.append(dict(h,resolution="inspected original local object",**inspection))
    candidates=[p["path"] for p in result if any("investigate Dirichlet" in a["classification"] for a in p["architectures"])]
    summary=Counter(p["resolution"] for p in result)
    seal(EVIDENCE/"historical_weight_objects.json",dict(status="COMPLETE",ordinary_git_weight_blobs=len(result),
         checkpoint_resolution_sha256=sha(SOURCE),by_status=dict(summary),possible_dirichlet_candidates=candidates,
         objects=result,checked_at=now()))
    print(f"[Git weights] {len(result)} ordinary historical weight blobs; {len(candidates)} Dirichlet-shaped candidates; {dict(summary)}",flush=True)


if __name__=="__main__":
    require(sys.dont_write_bytecode,"Use Python -B.")
    main()

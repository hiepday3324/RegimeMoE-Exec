"""Resolve encoded strategic checkpoints and legacy resume shapes without unpickling."""
from collections import Counter
from pathlib import Path
import pickletools
import re
import subprocess
import sys
from zipfile import ZipFile

import numpy as np
import torch

from external_audit_io import EVIDENCE, REPO, now, read, require, seal, sha
from inspect_checkpoints import CANDIDATE_NAME, WEIGHT_SUFFIXES, architecture, tensor_maps

INVENTORY = EVIDENCE / "checkpoint_inventory.json"
RESOLUTION = EVIDENCE / "checkpoint_metadata_resolution.json"
TEXT = {"UNICODE","BINUNICODE","SHORT_BINUNICODE","BINUNICODE8"}
GET = {"GET","BINGET","LONG_BINGET"}
PUT = {"PUT","BINPUT","LONG_BINPUT"}
INTEGER = {"INT","BININT","BININT1","BININT2","LONG","LONG1","LONG4"}
PARAMETER = re.compile(r"^(?:[A-Za-z_]\w*\.)*(?:actor_mean|actor|critic)\.\d+\.weight$")


def inert_tensor_shapes(path):
    """Recognize standard PyTorch ZIP tensor reducer metadata only; execute no opcodes."""
    with ZipFile(path) as store:
        sources = [n for n in store.namelist() if n.endswith("/data.pkl") or n=="data.pkl"]
        require(len(sources)==1, f"Missing distinct tensor metadata: {path}")
        ops = [(op.name,value) for op,value,_ in pickletools.genops(store.read(sources[0]))]
    memo, symbols = {}, []
    current = None
    for op, value in ops:
        if op in TEXT or op in INTEGER or op=="GLOBAL":
            current = (op, value)
        elif op in GET:
            current = memo.get(value)
        elif op in PUT:
            memo[value] = current
        else:
            current = None
        symbols.append(current)

    found = {}
    for i, symbol in enumerate(symbols):
        if symbol is None or ops[i][0] in PUT or symbol[0] not in TEXT or not PARAMETER.fullmatch(symbol[1]):
            continue
        j = i+1
        while j < len(ops) and ops[j][0] in PUT:
            j += 1
        rebuild = symbols[j] if j<len(ops) else None
        if rebuild is None or rebuild[0]!="GLOBAL" or not re.fullmatch(r"torch\._utils _rebuild_tensor(?:_v2|_v3)?",rebuild[1]):
            # For example, matching names in a diagnostics dictionary.
            continue
        offsets = [k for k in range(j+1,min(j+31,len(ops))) if ops[k][0] in ("BINPERSID","REDUCE","STOP")]
        require(offsets and ops[offsets[0]][0]=="BINPERSID", f"Unknown tensor storage representation: {path}")
        cursor = offsets[0]+1
        while ops[cursor][0] in PUT:
            cursor += 1
        args = symbols[cursor:cursor+3]
        require(len(args)==3 and all(v and v[0] in INTEGER and isinstance(v[1],int) for v in args)
                and ops[cursor+3][0]=="TUPLE2" and args[0][1]>=0 and min(args[1][1],args[2][1])>0,
                f"Unknown rank-two tensor header: {path}")
        dims = [args[1][1],args[2][1]]
        key = symbol[1]
        require(key not in found or found[key]==dims, f"Conflicting tensor shapes for {key} in {path}")
        found[key]=dims
    return found


def encoded_maps(data, path="", depth=0):
    if not isinstance(data,dict) or depth>6:
        return
    shapes = {}
    for k,v in data.items():
        if not isinstance(k,str):
            continue
        if isinstance(v,torch.Tensor):
            shapes[k]=list(v.shape)
        elif isinstance(v,dict) and v.get("_strategic_ndarray") is True:
            require(all(isinstance(n,int) and n>=0 for n in v["shape"]), "Unexpected safe array shape.")
            shapes[k]=v["shape"]
    a = architecture(shapes)
    if a:
        yield dict(a, field=path)
    for k,v in data.items():
        if isinstance(v,dict) and v.get("_strategic_ndarray") is not True and "optim" not in str(k).lower():
            yield from encoded_maps(v,f"{path}.{k}" if path else str(k),depth+1)


def git_history():
    args = ["git","-C",str(REPO),"rev-list","--objects","--branches","--tags","--remotes"]
    data = subprocess.run(args,check=True,capture_output=True,text=True).stdout
    candidates, weights = [], []
    for line in data.splitlines():
        object_id,sep,path = line.partition(" ")
        if sep and (Path(path).suffix.lower() in WEIGHT_SUFFIXES or CANDIDATE_NAME.search(path)):
            if CANDIDATE_NAME.search(path):
                candidates.append(dict(git_object=object_id,path=path))
            if Path(path).suffix.lower() in WEIGHT_SUFFIXES:
                weights.append(dict(git_object=object_id,path=path))
    return dict(refs="local branches, tags and remote-tracking refs", dirichlet_named_objects=candidates, weight_paths=weights)


def main():
    a=read(INVENTORY)
    unresolved=[r for r in a["weights"] if not r["architectures"]]
    output=[]
    for r in unresolved:
        path=REPO/r["path"]
        require(sha(path)==r["sha256"],"An inventory artifact changed.")
        detail={}
        if r["status"]=="weights-only load declined":
            shapes=inert_tensor_shapes(path)
            described=architecture(shapes)
            require(described is not None,f"No proven actor shape for old resume: {path}")
            detail=dict(method="inert PyTorch serialization opcode inspection",architectures=[described],
                        disposition="identified legacy training resume")
        elif r["container_keys"]==["codec","payload","payload_sha256"]:
            record=torch.load(path,map_location="cpu",weights_only=True)
            require(record["codec"]=="strategic_safe_v1","Unexpected checkpoint codec.")
            nets=list(encoded_maps(record["payload"],"payload"))
            detail=dict(method="CPU weights-only read of safe primitive tensor/array metadata",
                        payload_keys=list(record["payload"]) if isinstance(record["payload"],dict) else [],
                        architectures=nets,disposition="encoded actor/critic state" if nets else "normalizer or codec test fixture")
        else:
            detail=dict(method="CPU weights-only top-level state and container metadata",
                        architectures=[],disposition="routing, selector or normalizer artifact",
                        container_keys=r["container_keys"])
        output.append(dict(path=r["path"],sha256=r["sha256"],**detail))
    npz=[]
    for entry in a["model_like_npz_keys"]:
        with ZipFile(REPO/entry["path"]) as f:
            arrays=[]
            for member in entry["model_like_members"]:
                with f.open(member) as stream:
                    shape,_,dtype=np.lib.format._read_array_header(stream,np.lib.format.read_magic(stream))
                    arrays.append(dict(member=member,shape=list(shape),dtype=str(dtype)))
            npz.append(dict(path=entry["path"],arrays=arrays))
    combined=[*a["weights"], *output]
    candidates=sorted(set([*a["possible_dirichlet_candidates"],
        *(r["path"] for r in output if any("investigate Dirichlet" in n["classification"] for n in r["architectures"]))]))
    actors=[r for r in combined if r["architectures"]]
    hist=git_history()
    seal(RESOLUTION,dict(status="COMPLETE",starting_inventory_sha256=sha(INVENTORY),resolved_entries=output,
         npz_policy_columns=npz,typed_execution_actor_paths=len(set(r["path"] for r in actors)),
         actor_output_census=dict(Counter(str(z["actor_output_coordinates"]) for r in actors for z in r["architectures"])),
         possible_dirichlet_candidates=candidates,non_snapshot_git_history=hist,checked_at=now()))
    for method,n in Counter(r["disposition"] for r in output).items():
        print(f"[metadata] {n} {method}",flush=True)
    print(f"[metadata] inspected {len(unresolved)} additional records; {len(candidates)} remaining Dirichlet candidates; "
          f"{len(hist['weight_paths'])} versioned weight objects",flush=True)


if __name__=="__main__":
    require(sys.dont_write_bytecode,"Use Python -B.")
    main()

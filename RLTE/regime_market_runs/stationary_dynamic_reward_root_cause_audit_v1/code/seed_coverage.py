"""Independently inspect nested historical seed manifests missed by literal-key readers."""
import json
import re
import sys

from audit_io import BLOCKS, MANIFESTS, ROOT, OWNER, RUNS, now, read, require, seal, sha

OUT=MANIFESTS/"nested_seed_manifest_check.json"


def inspect():
    baseline=read(MANIFESTS/"scientific_before.json")["files"]
    candidates={name:(data["start"],data["start"]+data["capacity"]-1) for name,data in BLOCKS.items()}
    selected=[k for k in baseline if k.lower().endswith(".json")
              and re.search(r"seed.*(manifest|reservation|registry|plan)|(?:manifest|reservation|registry|plan).*seed",
                            k.rsplit("/",1)[-1].lower())]
    require(len(selected)>30,"No adequate archived seed manifest coverage.")
    parsed=0
    range_count=0
    archive_seed_records=0
    evidence=[]
    for relative in selected:
        path=ROOT.parent/relative
        require(sha(path)==baseline[relative],"Historical seed manifest differs from original inventory.")
        obj=json.loads(path.read_text(encoding="utf-8-sig"))
        hits=[]
        # All integer values, including nested lists, are checked against the three new ranges.
        # Also check explicitly declared contiguous ranges even when endpoints lie outside them.
        def visit(node,trail):
            nonlocal range_count, archive_seed_records
            if type(node) is int:
                if 2**31<=node<2**32:
                    archive_seed_records+=1
                if any(a<=node<=b for a,b in candidates.values()):
                    hits.append((trail,node))
            elif isinstance(node,dict):
                def check(a,b):
                    nonlocal range_count
                    if type(a) is int and type(b) is int and 0<=a<=b<2**32:
                        range_count+=1
                        if any(a<=d and c<=b for c,d in candidates.values()):
                            hits.append((trail,[a,b]))
                for start,end in (("seed_start","seed_end"),("first_seed","last_seed"),("seed_first","seed_last")):
                    if start in node and end in node:
                        check(node[start],node[end])
                for start,count in (("seed_start","count"),("seed_start","capacity"),("start","capacity"),
                                    ("start","count"),("seed_start","episodes")):
                    a,b=node.get(start),node.get(count)
                    if type(a) is int and type(b) is int and b>0:
                        check(a,a+b-1)
                for key,v in node.items():
                    if key not in ("payload_sha256","artifact_sha256","artifacts_sha256"):
                        visit(v,trail+"/"+key)
            elif isinstance(node,list):
                for i,value in enumerate(node):
                    visit(value,trail+"/"+str(i))
        visit(obj,"")
        require(not hits,f"Enrolled diagnostic seed overlaps historical reservation in {relative}: {hits[:4]}")
        evidence.append(dict(file=relative,sha256=baseline[relative]))
        parsed+=1
    result=dict(status="PASS",files_checked=parsed,nested_uint32_records_checked=archive_seed_records,
                declared_ranges_checked=range_count,overlaps=0,global_history="unverified",files=evidence)
    if OUT.exists():
        except_time={k:v for k,v in read(OUT).items() if k!="verified_at"}
        require(except_time==result,"The supplemental seed manifest check changed.")
    else:
        seal(OUT,dict(result,verified_at=now()))
    print(f"[seeds] {parsed} historical manifests independently checked, including arbitrary nested seed lists",flush=True)


if __name__=="__main__":
    require(sys.dont_write_bytecode,"Use Python -B.")
    inspect()


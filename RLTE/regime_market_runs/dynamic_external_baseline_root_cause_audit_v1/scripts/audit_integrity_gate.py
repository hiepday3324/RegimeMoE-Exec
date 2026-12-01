
"""Bind the established scientific and scoped Git audits to this experiment."""
from pathlib import Path
import sys

OWNER = Path(__file__).resolve().parents[1]
RUNS = OWNER.parent
ROOT = RUNS.parent
REPO = ROOT.parent
MAN = OWNER/"manifests"
DIAG = OWNER/"diagnostics"
STATS = OWNER/"statistics"
EP = OWNER/"episodes"
FIG = OWNER/"figures"
SL = RUNS/"external_baseline_sl_twap_adapter_v1"
POV = RUNS/"external_baseline_pov_v1"
sys.path.insert(1,str(SL/"scripts"))
import preservation as previous

read, sha, bind, require, now = previous.read, previous.sha, previous.bind, previous.require, previous.now
seal = bind(previous.seal,dict(previous.seal.__globals__,OWNER=OWNER))
inventory = bind(previous.inventory,dict(previous.inventory.__globals__,OWNER=OWNER))
scope = dict(previous.scoped,OWNER=OWNER,MANIFESTS=MAN,inventory=inventory,seal=seal)
for name in ("git_state","git_evidence","audit_git"):
    scope[name] = bind(previous.scoped[name],scope)
scientific = bind(previous.scientific,dict(previous.scientific.__globals__,MANIFESTS=MAN,inventory=inventory,seal=seal))
provenance = bind(previous.provenance,dict(previous.provenance.__globals__,MANIFESTS=MAN,seal=seal,inventory=inventory,
                                          audit_git=scope["audit_git"]))

if __name__=="__main__":
    require(sys.dont_write_bytecode and len(sys.argv)==2,"Use Python -B and one preservation stage.")
    kind, stage = sys.argv[1].split("-",1)
    {"scientific":scientific,"git":provenance}[kind](stage)

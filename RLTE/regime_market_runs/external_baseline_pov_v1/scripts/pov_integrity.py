
"""Bind the sealed SL/TWAP preservation routines to the new POV owner."""
from pathlib import Path
import sys

OWNER = Path(__file__).resolve().parents[1]
RUNS = OWNER.parent
ROOT = RUNS.parent
REPO = ROOT.parent
SEALED = RUNS / "external_baseline_sl_twap_adapter_v1"
MAN = OWNER / "manifests"
DIAG = OWNER / "diagnostics"
CAL = OWNER / "calibration"
FROZEN = OWNER / "frozen_config"

sys.path.insert(1, str(SEALED / "scripts"))
import preservation as old

read, sha, bind, require, now = old.read, old.sha, old.bind, old.require, old.now
seal = bind(old.seal, dict(old.seal.__globals__, OWNER=OWNER))
inventory = bind(old.inventory, dict(old.inventory.__globals__, OWNER=OWNER))
scope = dict(old.scoped, OWNER=OWNER, MANIFESTS=MAN, seal=seal, inventory=inventory)
for name in ("git_state", "git_evidence", "audit_git"):
    scope[name] = bind(old.scoped[name], scope)
scientific = bind(old.scientific, dict(old.scientific.__globals__, MANIFESTS=MAN, inventory=inventory, seal=seal))
provenance = bind(old.provenance, dict(old.provenance.__globals__, MANIFESTS=MAN, inventory=inventory,
                                      seal=seal, audit_git=scope["audit_git"]))


if __name__ == "__main__":
    require(sys.dont_write_bytecode and len(sys.argv) == 2, "Use Python -B and one integrity stage.")
    family, stage = sys.argv[1].split("-",1)
    {"scientific":scientific, "git":provenance}[family](stage)

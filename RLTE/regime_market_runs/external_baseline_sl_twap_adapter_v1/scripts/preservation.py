
"""Apply the prior audit's scientific and scoped Git preservation rules."""
from pathlib import Path
import sys

OWNER = Path(__file__).resolve().parents[1]
RUNS = OWNER.parent
ROOT = RUNS.parent
REPO = ROOT.parent
MAN = OWNER / "manifests"
DIAG = OWNER / "diagnostics"

sys.path.insert(0, str(RUNS / "stationary_dual_clock_final_10k_v1" / "code"))
import st_io as prior

read, sha, bind, require, now, verified = (
    prior.read, prior.sha, prior.bind, prior.require, prior.now, prior.verified
)
seal = bind(prior.seal, dict(prior.seal.__globals__, OWNER=OWNER))
inventory = bind(prior.inventory, dict(prior.inventory.__globals__, OWNER=OWNER))
scoped = dict(prior.scoped, OWNER=OWNER, MANIFESTS=MAN, seal=seal, inventory=inventory)
for name in ("git_state", "git_evidence", "audit_git"):
    scoped[name] = bind(prior.scoped[name], scoped)
scientific = bind(prior.scientific, dict(prior.scientific.__globals__, MANIFESTS=MAN,
                                          inventory=inventory, seal=seal))
provenance = bind(prior.provenance, dict(prior.provenance.__globals__, MANIFESTS=MAN,
                                          inventory=inventory, seal=seal, audit_git=scoped["audit_git"]))


if __name__ == "__main__":
    require(sys.dont_write_bytecode and len(sys.argv) == 2, "Use Python -B and select an integrity stage.")
    family, stage = sys.argv[1].split("-", 1)
    {"scientific": scientific, "git": provenance}[family](stage)

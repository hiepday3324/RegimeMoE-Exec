"""Inspect archive headers without importing execution code."""
import json
from pathlib import Path
import sqlite3
from zipfile import ZipFile
import zlib

import numpy as np
RUNS = Path(__file__).resolve().parents[2]

for owner, name in [
    ("dynamic_dual_clock_final_10k_v1", "20_S1_00000.npz"),
    ("stationary_dynamic_reward_root_cause_audit_v1", "audit_20_E1_000.npz"),
    ("stationary_dynamic_reward_root_cause_audit_v1", "audit_20_E3_000.npz"),
]:
    path = RUNS / owner / "decisions" / name
    print(path)
    with ZipFile(path) as z:
        print(list(json.loads(z.read("identity.json")).keys()))
    with np.load(path, allow_pickle=False) as z:
        for key in z.files:
            if key.endswith(".json"):
                continue
            a = z[key]
            print(key, a.shape, a.dtype)
            if key in {"fills", "priced_fills", "order_requests", "events", "episodes", "decisions"}:
                print(a[:2])

ext = RUNS / "external_baseline_final_10k_v1" / "episodes" / "execution_archives" / "worker_00.sqlite3"
db = sqlite3.connect(ext.as_uri() + "?mode=ro&immutable=1", uri=True)
for policy in ("SL", "TWAP", "Heuristic POV"):
    row = db.execute("select summary_json,trace from episodes where scenario='S1' and policy=? limit 1", (policy,)).fetchone()
    print(json.loads(row[0]))
    examples = json.loads(zlib.decompress(row[1]))
    for name, values in examples.items():
        print(name, values[:4] if isinstance(values, list) else values)
db.close()
for q in (20, 60):
    path = RUNS / f"strategic{q}_10k_reproduction_postmigration_v1" / "rollouts.sqlite3"
    db = sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)
    print(path, db.execute("select name,sql from sqlite_master where type='table'").fetchall())
    db.close()

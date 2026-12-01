
"""Construct the inventory-specific frozen POV baseline."""
from fractions import Fraction
from hashlib import sha256
import json

from pov_environment import ADAPTER, OWNER, make_pov_market


def load_frozen_rate(inventory):
    if type(inventory) is not int or inventory not in (20,60):
        raise ValueError("Only the two qualified Strategic inventories have frozen configurations.")
    path = OWNER/"frozen_config"/f"pov_strategic{inventory}.json"
    content = json.loads(path.read_text(encoding="utf-8"))
    digest = content.pop("payload_sha256",None)
    payload = json.dumps(content,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    if sha256(payload).hexdigest()!=digest or content["status"]!="FROZEN" or content["inventory"]!=inventory:
        raise RuntimeError("The frozen POV configuration failed its identity check.")
    if sha256((ADAPTER/"complete.json").read_bytes()).hexdigest()!=content["sealed_adapter_receipt_sha256"]:
        raise RuntimeError("The verified market adapter receipt differs from the frozen configuration.")
    for name,expected in content["policy_sources_sha256"].items():
        source = (OWNER/name).resolve()
        if not source.is_relative_to(OWNER) or sha256(source.read_bytes()).hexdigest()!=expected:
            raise RuntimeError(f"Frozen POV source changed: {name}")
    rate = content["total_volume_participation_percent"]
    if Fraction(content["external_volume_coefficient"])!=Fraction(rate,100-rate):
        raise RuntimeError("The frozen participation conventions disagree.")
    return rate


def make_frozen_market(inventory,scenario,seed):
    return make_pov_market(inventory,scenario,seed,load_frozen_rate(inventory))

"""Publication parameters for the original Strategic learning kernels."""

from pathlib import Path

from regimemoe.common.frozen_models import MODELS_ROOT, load_expert
from regimemoe.common.publication import PROTOCOL_DIR, PROTOCOL_HASHES, load_protocol


EXPERT_PROTOCOL = PROTOCOL_DIR / "expert_training.json"


def expert_seed_plan(inventory, smoke=False, seed_offset=0):
    protocol = load_protocol("expert_training")
    key = str(inventory)
    offset = seed_offset + (protocol["smoke_seed_offsets"][key] if smoke else 0)
    return {role: dict(start=block["start"] + offset, capacity=block["capacity"])
            for role, block in protocol["seed_plans"][key].items()}


def configuration_reference():
    return {str(EXPERT_PROTOCOL): PROTOCOL_HASHES["expert_training"]}


def verify_kernel(actual, protocol):
    if actual != protocol["training_gradient_kernel_ast_sha256"]:
        raise ValueError("Strategic learning kernel differs from the publication protocol.")


def published_generalist_path(inventory):
    return MODELS_ROOT / f"strategic{inventory}" / "experts" / "G.pt"


def load_published_parent(inventory, checkpoint, device, backend):
    """Recognize only the hash-verified selected G in the publication bundle."""
    path = Path(checkpoint).resolve()
    if path != published_generalist_path(inventory).resolve():
        return None

    record = load_protocol("expert_training")["selected_parents"][str(inventory)]
    model = load_expert(inventory, "G", device="cpu").to(device)
    return backend, model, dict(
        checkpoint=str(path), checkpoint_sha256=record["file"]["sha256"],
        expert_sha256=record["state_sha256"], config_sha256=record["training_config_sha256"],
        checked_artifacts={str(path): record["file"]["sha256"]}, owner=None,
        training_config=dict(seed_plan=expert_seed_plan(inventory), mode="research"),
        published_parent=True,
    )

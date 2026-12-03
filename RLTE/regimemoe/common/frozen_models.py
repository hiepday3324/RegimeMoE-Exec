"""Verified loading of the publication bundle, independent of research archives.

Regime classifiers accept engineered features in feature_names order. Expert
actions use the unchanged native LogisticNormalExpert and its observations.
"""

from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path

import numpy as np


MODELS_ROOT = Path(__file__).resolve().parents[2] / "models"
_MANIFEST_SHA256 = "8a0ce37cec855742c97e966b839ce8f3d24215c07d3058fa128e536fc3b63b22"
_CLASSES = {"sell": 0, "buy": 1}


class FrozenModelError(ValueError):
    """An artifact is missing, altered, or incompatible with the frozen bundle."""


def _require(condition, message):
    if not condition:
        raise FrozenModelError(message)


def _verified_bytes(path, expected):
    try:
        data = path.read_bytes()
    except OSError as error:
        raise FrozenModelError(f"Cannot read frozen artifact: {path}") from error
    _require(sha256(data).hexdigest() == expected, f"SHA-256 mismatch: {path}")
    return data


def _inventory(inventory, models_root):
    _require(type(inventory) is int and inventory in (20, 60), "Expected inventory 20 or 60.")
    root = Path(models_root)
    manifest = json.loads(_verified_bytes(root / "manifest.json", _MANIFEST_SHA256))
    _require(manifest["format_version"] == 1 and manifest["class_encoding"] == _CLASSES,
             "Unsupported bundle format or class encoding.")
    return root, manifest, manifest["inventories"][str(inventory)]


def _artifact(root, record):
    return _verified_bytes(root / record["path"], record["sha256"])


def _tensor_sha256(state):
    """Match the sealed producer's tensor fingerprint, including buffers."""
    digest = sha256()
    for name, value in sorted(state.items()):
        array = np.ascontiguousarray(value.detach().cpu().numpy())
        digest.update(name.encode())
        digest.update(str(array.shape).encode())
        digest.update(str(array.dtype).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def load_expert(inventory, expert, *, device="cpu", models_root=MODELS_ROOT):
    """Load one selected G, F, or A actor in the original inference precision."""
    import torch

    root, _, record = _inventory(inventory, models_root)
    _require(isinstance(expert, str) and expert in record["experts"], "Expected expert G, F, or A.")
    _require(device in ("cpu", "cuda"), "Expected device 'cpu' or 'cuda'.")
    entry = record["experts"][expert]
    payload = torch.load(BytesIO(_artifact(root, entry["file"])), map_location="cpu", weights_only=True)
    architecture = record["architecture"]
    training = payload["training_config"]
    expected_lots = [inventory] if expert == "G" else inventory
    _require(payload["format_version"] == 1 and payload["training_complete"] is True
             and payload["checkpoint_kind"] == entry["checkpoint_kind"]
             and payload["architecture"] == architecture
             and payload.get("num_lots", inventory) == inventory
             and payload["selected_update"] == entry["selected_update"]
             and payload["selection"] == entry["selection"]
             and training["lots"] == expected_lots,
             f"Incompatible frozen checkpoint for {inventory}/{expert}.")
    if expert == "G":
        _require(payload["config_sha256"] == entry["training_config_sha256"]
                 and training["target_market"] == "strategic"
                 and training["initialization_parent_checkpoint"] is None,
                 f"Incompatible Generalist lineage for {inventory}.")
        recorded_state = payload["expert_sha256"]
    else:
        parent = entry["parent_generalist_state_sha256"]
        _require(payload["stage"] == entry["stage"] and training["market"] == "strategic"
                 and parent == record["experts"]["G"]["state_sha256"] == training["generalist_state_sha256"]
                 and payload["provenance"] == dict(schema=1, config_sha256=entry["training_config_sha256"],
                                                   stage=entry["stage"], parent_generalist_sha256=parent),
                 f"Incompatible specialist lineage for {inventory}/{expert}.")
        recorded_state = payload["model_state_sha256"]
    state = payload["model_state_dict"]
    _require(recorded_state == entry["state_sha256"] == _tensor_sha256(state)
             and all(t.dtype == torch.float32 and torch.isfinite(t).all().item() for t in state.values()),
             f"Incompatible expert tensor state for {inventory}/{expert}.")

    from rl_files.MOE import LogisticNormalExpert

    if device == "cuda":
        _require(torch.cuda.is_available(), "CUDA is unavailable for the requested frozen expert.")
        _require(os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8",
                 "Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before starting CUDA inference.")
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        model = LogisticNormalExpert(**architecture)
        model.load_state_dict(state, strict=True)
    model.to(device).eval().requires_grad_(False)
    _require(_tensor_sha256(model.state_dict()) == recorded_state,
             f"Expert tensor state changed during loading for {inventory}/{expert}.")
    return model


def deterministic_expert_action(model, observation):
    """Use the sealed batch-one float32 inference path on the actor's device."""
    import torch

    raw = np.array(observation, copy=True)
    _require(raw.shape == (model.observation_dim,) and np.isfinite(raw).all(),
             "Expected one finite native observation of the expert's dimension.")
    x = torch.as_tensor(raw, dtype=torch.float32, device=model.action_std.device)[None, :]
    with torch.inference_mode():
        action = model.sample(x, deterministic=True)[0][0]
    return action.cpu().numpy().copy()


@dataclass(frozen=True)
class FrozenRegimeClassifier:
    model_id: str
    feature_names: tuple[str, ...]
    window: int
    mean: tuple[float, ...]
    scale: tuple[float, ...]
    coefficient: tuple[float, ...]
    intercept: float

    def normalize(self, features):
        static = self.model_id == "static_15s"
        x = np.asarray(features, dtype=np.float32 if static else np.float64)
        _require(x.ndim in (1, 2) and x.shape[-1] == len(self.feature_names) and np.isfinite(x).all(),
                 f"Expected finite features in {self.model_id} schema {self.feature_names}.")
        if static:
            _require((x[..., 2] == 0).all(), "Static-15s expects zero cumulative drift at reset.")
        return (x - np.asarray(self.mean, dtype=x.dtype)) / np.asarray(self.scale, dtype=x.dtype)

    def probability(self, features):
        """Return P(BUY). Preserve the original accumulation order by model."""
        normalized = self.normalize(features)
        if self.model_id == "temporal_5s":
            score = (normalized * self.coefficient).sum(axis=-1) + self.intercept
        else:
            score = normalized.astype(float, copy=False) @ self.coefficient + self.intercept
        return np.exp(-np.logaddexp(0., -score))


def _static_parameters(root, inventory, entry, model):
    normalizer = entry["normalizer"]
    if inventory == 20:
        import torch

        spec = model["models"]["logistic_3"]
        _require(model["frozen_normalizer_sha256"] == normalizer["sha256"],
                 "Static20 normalizer binding changed.")
        moments = json.loads(_artifact(root, entry["moments_source"]))["normalizer"]["frozen_moments"]
        payload = torch.load(BytesIO(_artifact(root, normalizer)), map_location="cpu", weights_only=True)
        state = payload["state_dict"]
        _require(_tensor_sha256(state) == entry["normalizer_state_sha256"]
                 and moments["signs"] == [1., 1., 1.] and moments["count"] == state["count"].item()
                 and all(state[key].dtype == torch.float32 and np.array_equal(
                         state[key].numpy(), np.asarray(moments[key], dtype=np.float32))
                         for key in ("mean", "std", "signs")),
                 "Static20 moments do not match the frozen normalizer tensors.")
        mean, scale = moments["mean"], moments["std"]
    else:
        spec = model["model"]
        normalizer_data = json.loads(_artifact(root, normalizer))
        stats = normalizer_data["statistics"]
        _require(model["normalizer_sha256"] == normalizer["sha256"]
                 and model["config_sha256"] == normalizer_data["config_sha256"]
                 and stats["count"] >= 2 and stats["signs"] == [1., 1., 1.]
                 and stats["ddof"] == 0 and stats["std_floor"] == 1e-6
                 and np.array_equal(np.maximum(stats["population_std"], stats["std_floor"]),
                                    stats["effective_std"]),
                 "Static60 normalizer binding or statistics changed.")
        mean, scale = stats["mean"], stats["effective_std"]
    _require(spec["model"] == "logistic_3" and spec["orientation"] == entry["orientation"],
             "Static-15s feature orientation changed.")
    return spec, mean, scale


def load_classifier(inventory, model_id, *, models_root=MODELS_ROOT):
    """Load Static-15s, Temporal-15s, or Temporal-5s and its paired normalizer."""
    root, manifest, record = _inventory(inventory, models_root)
    _require(isinstance(model_id, str) and model_id in record["classifiers"],
             "Expected classifier static_15s, temporal_15s, or temporal_5s.")
    entry = record["classifiers"][model_id]
    features = manifest["feature_names"][model_id]
    model = json.loads(_artifact(root, entry["model"]))
    if model_id == "static_15s":
        spec, mean, scale = _static_parameters(root, inventory, entry, model)
        _require(spec["feature_order"] == spec["selected_features"] == features,
                 "Static-15s feature schema changed.")
    else:
        spec = model
        n = json.loads(_artifact(root, entry["normalizer"]))
        _require(model["normalizer_sha256"] == entry["normalizer"]["sha256"]
                 and model["feature_names"] == n["feature_names"] == features,
                 "Temporal normalizer binding or feature schema changed.")
        if model_id == "temporal_5s":
            _require(model["classes"] == _CLASSES
                     and all(part["inventory"] == inventory and part["kind"] == "temporal"
                             and part["window"] == entry["window"] and part["fit_partition"] == "TRAIN"
                             for part in (model, n))
                     and model["identities"]["TRAIN"] == n["train_artifact_sha256"],
                     "Temporal-5s model, class encoding, or fitted normalizer changed.")
        else:
            _require(model["fit_split"] == n["fit_split"] == "train"
                     and model["data_sha256"] == n["data_sha256"] and n["std_floor"] == 1e-6,
                     "Temporal-15s trained normalizer changed.")
        mean, scale = n["mean"], n["scale"]
    coefficients, intercept = spec["coefficient"], spec["intercept"]
    values = np.asarray([mean, scale, coefficients], dtype=float)
    _require(values.shape == (3, len(features)) and np.isfinite(values).all()
             and np.isfinite(intercept) and (values[1] >= 1e-6).all(),
             f"Invalid dimensions or normalization parameters for {inventory}/{model_id}.")
    return FrozenRegimeClassifier(model_id, tuple(features), entry.get("window", 0),
                                  tuple(mean), tuple(scale), tuple(coefficients), intercept)


def load_routing_configuration(inventory, routing_id, *, models_root=MODELS_ROOT):
    """Return the pinned routing parameters without constructing a router."""
    root, manifest, record = _inventory(inventory, models_root)
    _require(isinstance(routing_id, str) and routing_id in manifest["routing"],
             "Expected stationary_hybrid_temporal or dynamic_dual_clock.")
    config = manifest["routing"][routing_id]
    entry = record["classifiers"][config["temporal_model"]]
    if "hysteresis" in entry:
        frozen = json.loads(_artifact(root, entry["hysteresis"]))
        _require(frozen["confirmations"] == config["confirmations"] and frozen["split"] == "development",
                 "The frozen Stationary hysteresis setting changed.")
    return config


def load_pov_configuration(inventory, *, models_root=MODELS_ROOT):
    """Load the sealed participation parameters without constructing a market."""
    root, _, record = _inventory(inventory, models_root)
    entry = record["pov"]
    config = json.loads(_artifact(root, entry["file"]))
    rate = entry["total_volume_participation_percent"]
    _require(config["status"] == "FROZEN" and config["inventory"] == inventory
             and config["total_volume_participation_percent"] == rate
             and config["external_volume_coefficient"] == entry["external_volume_coefficient"]
             and Fraction(config["external_volume_coefficient"]) == Fraction(rate, 100 - rate),
             "Incompatible frozen POV configuration.")
    return config

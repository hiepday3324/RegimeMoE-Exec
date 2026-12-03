"""Inspect, collect or fit the published classifier protocols in fresh owners."""

import argparse
from pathlib import Path

import numpy as np

from regimemoe.common.frozen_models import MODELS_ROOT
from regimemoe.common.paths import new_run_owner
from regimemoe.common.publication import PROTOCOL_HASHES, cohort_seeds, load_protocol
from regimemoe.routing.static import strategic60_selector_common as records
from regimemoe.training import collect_15s, collect_temporal5, static15, temporal15, temporal5


FAMILIES = ("static_15s", "temporal_15s", "temporal_5s")


def data_roles(family, inventory):
    if family == "static_15s":
        return ("development_oof", "secondary_historical_diagnostic") if inventory == 20 else (
            "calibration", "development", "secondary")
    return ("train", "development") if family == "temporal_15s" else temporal5.PARTITIONS


def data_filename(family, role):
    return f"{role}_observations.npz" if family == "temporal_15s" else f"{role.lower()}.npz"


def identity(family, inventory):
    return dict(mode="published_reproduction", family=family, inventory=inventory,
                classifier_protocol_sha256=PROTOCOL_HASHES["classifier_training"], global_history="unverified")


def collect_data(output, family, inventory, spec, device, models_root):
    files = {}
    for role in data_roles(family, inventory):
        if family == "temporal_5s":
            raw, episodes = collect_temporal5.collect(inventory, role, device, models_root=models_root)
            records.write_json(output / f"{role.lower()}_episodes.json", dict(episodes=episodes))
        else:
            raw = collect_15s.collect(inventory, family, role, spec, device, models_root=models_root)
            if family == "temporal_15s":
                temporal15.prepare_dataset(inventory, raw, cohort_seeds(spec["partitions"][role]))
        path = output / data_filename(family, role)
        with path.open("xb") as stream:
            np.savez_compressed(stream, **raw)
        files[role] = records.sha(path)
    records.write_json(output / "collection.json", dict(
        **identity(family, inventory), data_sha256=files, device=device,
        episode_metadata_sha256={p.name: records.sha(p) for p in sorted(output.glob("*_episodes.json"))},
        model_manifest_sha256=records.sha(models_root / "manifest.json")))


def read_data(source, family, inventory, spec, models_root):
    """Accept a sealed collection or byte-exact copies of named published datasets."""
    if source.is_file() and (family, inventory) == ("static_15s", 20):
        records.require(records.sha(source) == spec["observations"]["reset_rows"]["sha256"],
                        "Expected the published Static20 reset table.")
        return {}, {"reset_rows": records.sha(source)}, source
    roles = data_roles(family, inventory)
    receipt_path = source / "collection.json"
    if receipt_path.is_file():
        receipt = records.read_json(receipt_path, sealed=True)
        records.require(all(receipt.get(k) == v for k, v in identity(family, inventory).items())
                        and set(receipt["data_sha256"]) == set(roles)
                        and receipt["model_manifest_sha256"] == records.sha(models_root / "manifest.json"),
                        "Collection belongs to a different protocol or frozen model bundle.")
        expected = receipt["data_sha256"]
    else:
        records.require(family != "static_15s", "Static15 requires a sealed collection or the published Static20 CSV.")
        expected = {role: spec["observations"][role]["sha256"] for role in roles}

    datasets = {}
    for role in roles:
        path = source / data_filename(family, role)
        records.require(records.sha(path) == expected[role], f"Data checksum differs: {role}")
        with np.load(path, allow_pickle=False) as data:
            datasets[role] = dict(data.items())
        if family == "temporal_5s" and receipt_path.is_file():
            episode_path = source / f"{role.lower()}_episodes.json"
            records.require(records.sha(episode_path) == receipt["episode_metadata_sha256"][episode_path.name],
                            f"Episode metadata checksum differs: {role}")
            episodes = records.read_json(episode_path, sealed=True)["episodes"]
            collect_temporal5.validate(datasets[role], episodes, inventory, role)
    return datasets, expected, None


def fit_temporal15(inventory, data, spec, device, models_root, *, evaluate_confirmations=False):
    train, development = (temporal15.prepare_dataset(inventory, data[role], cohort_seeds(spec["partitions"][role]))
                          for role in ("train", "development"))
    records.require(not set(train.seed) & set(development.seed), "Train/development seed overlap.")
    sources = tuple(spec["sources"])
    fit = temporal15.fit_classifier(train, np.ones(len(train.y), dtype=bool), sources)
    oof, folds = temporal15.cross_validate(train, spec["folds"], sources)
    model = dict(coefficient=fit.coefficient, intercept=fit.intercept, settings=spec["settings"],
                 feature_names=temporal15.FEATURE_NAMES, classes={"sell": 0, "buy": 1})
    normalizer = dict(mean=fit.mean, scale=fit.scale, fit_split="train", std_floor=records.FLOOR)
    confirmation = spec["confirmations"]
    if evaluate_confirmations:
        seeds = cohort_seeds(spec["partitions"]["development"])
        rewards = collect_15s.collect_confirmation_rewards(fit, seeds, confirmation["candidates"], device,
                                                           models_root=models_root)
        confirmation = dict(selected=collect_15s.select_confirmations(rewards), candidate_rewards=rewards, seeds=seeds,
                            split="development", objective=confirmation["objective"])
    return dict(model=model, normalizer=normalizer, folds=folds,
                thresholds=spec["thresholds"], confirmations=confirmation,
                diagnostics={"training_oof": temporal15.classifier_metrics(train, oof),
                             "development": temporal15.classifier_metrics(development, fit.probability(development.x))})


def fit_temporal5(inventory, data):
    from sklearn.metrics import roc_auc_score

    model, selection = temporal5.select(inventory, data["TRAIN"], data["DEVELOPMENT"], "temporal")
    test = data["TEST"]
    records.require(set(test["split"]) == {"TEST"} and set(test["seed"]) == set(temporal5.split_seeds(inventory, "TEST"))
                    and not set(test["seed"]) & (set(data["TRAIN"]["seed"]) | set(data["DEVELOPMENT"]["seed"])),
                    "Held-out five-second population changed.")
    probability = model.probability(test[f"temporal_features_{model.window}"])
    label = test["current_true_regime_label"] == "buy"
    weights = temporal5.seed_weights(test["seed"], test["policy_source"])
    return dict(model=dict(coefficient=model.coefficient, intercept=model.intercept, window=model.window,
                           feature_names=temporal5.TEMPORAL_FEATURES, settings=temporal5.settings(selection["selected"]["C"]),
                           classes={"sell": 0, "buy": 1}),
                normalizer=dict(mean=model.mean, scale=model.scale, fit_split="TRAIN", std_floor=temporal5.FLOOR),
                selection=selection, thresholds=temporal5.THRESHOLDS, confirmations=temporal5.CONFIRMATIONS,
                held_out=dict(roc_auc=roc_auc_score(label, probability, sample_weight=weights),
                              brier=float(np.average((probability - label) ** 2, weights=weights))))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--family", required=True, choices=FAMILIES)
    parser.add_argument("--inventory", required=True, choices=(20, 60), type=int)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--describe", action="store_true", help="Read-only protocol and split summary")
    mode.add_argument("--collect", action="store_true", help="Collect native trajectories for the published splits")
    mode.add_argument("--fit-from", type=Path, help="Sealed collection directory or pinned dataset copies")
    parser.add_argument("--reproduce-published", action="store_true", help="Explicitly authorize reuse of the exact published splits")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--models-root", type=Path, default=MODELS_ROOT)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--select-hysteresis", action="store_true",
                        help="Run the original Temporal60 development candidate comparison after fitting")
    args = parser.parse_args(argv)
    family, inventory = args.family, args.inventory
    spec = load_protocol("classifier_training")[family][str(inventory)]
    if args.select_hysteresis and not (args.fit_from and (family, inventory) == ("temporal_15s", 60)):
        parser.error("--select-hysteresis requires fitting Temporal-15s for Strategic60.")
    if args.describe:
        if args.output_dir or args.reproduce_published:
            parser.error("--describe is read-only and needs no output or seed reuse authorization.")
        import json
        print(json.dumps(dict(**identity(family, inventory), protocol=spec), indent=2))
        return
    if not args.reproduce_published or not args.output_dir:
        parser.error("Collection/fitting requires --reproduce-published and a fresh --output-dir.")
    output = new_run_owner(args.output_dir, prefix="publication_classifier_")
    if args.collect:
        output.mkdir(parents=True, exist_ok=False)
        collect_data(output, family, inventory, spec, args.device, args.models_root)
    else:
        datasets, inputs, archive_csv = read_data(args.fit_from, family, inventory, spec, args.models_root)
        output.mkdir(parents=True, exist_ok=False)
        if family == "static_15s":
            result = static15.reproduce(inventory, datasets, spec, args.models_root, archive_csv=archive_csv)
        elif family == "temporal_15s":
            result = fit_temporal15(inventory, datasets, spec, args.device, args.models_root,
                                    evaluate_confirmations=args.select_hysteresis)
        else:
            result = fit_temporal5(inventory, datasets)
        records.write_json(output / "fit.json", dict(**identity(family, inventory), data_sha256=inputs, **result))


if __name__ == "__main__":
    main()

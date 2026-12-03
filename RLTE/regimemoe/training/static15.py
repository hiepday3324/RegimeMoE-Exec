"""Prepare Static-15s training rows and reuse the original fit and selection."""

import csv

import numpy as np

from experiments.classification import analyze_strategic_router_phase4a as fit20
from experiments.classification import train_strategic60_causal_selector as fit60
from regimemoe.common.frozen_models import load_classifier
from regimemoe.common.publication import cohort_seeds
from regimemoe.routing.r1.strategic_router_r1_signals import extract_r1_total
from regimemoe.routing.static import strategic60_selector_common as c


def observations(inventory, arrays, seeds):
    """Group only authenticated pre-action frames, in the original seed order."""
    data = {}
    for i, seed in enumerate(arrays["seed"]):
        data.setdefault(int(seed), []).append(i)
    c.require(list(data) == seeds and set(arrays["policy_source"]) == {"G"},
              "Wrong Static split or source.")
    for seed, idx in data.items():
        x = arrays["observation"][idx]
        labels = arrays["direction"][idx]
        c.require(x.dtype == np.float32 and x.shape == (len(idx), 27 + 2 * inventory)
                  and len(idx) <= 10 and labels[0] in ("buy", "sell") and np.all(labels == labels[0])
                  and np.array_equal(arrays["timestep"][idx], np.arange(len(idx)))
                  and np.array_equal(arrays["native_time"][idx], np.arange(len(idx)) * 15)
                  and np.array_equal(x[:, 0], (np.arange(len(idx)) / 10).astype(np.float32))
                  and x[0, 1] == 1 and x[0, 3] == 0 and (x[:, 1] > 0).all()
                  and [c.array_hash(row) for row in x] == arrays["observation_sha256"][idx].tolist(),
                  "Invalid Static pre-action observation or trajectory hash.")
        yield seed, str(labels[0]), x


def static20_rows(data, spec, models_root, *, archive_csv=None):
    frozen = load_classifier(20, "static_15s", models_root=models_root)
    moments = fit20.FrozenMoments(frozen.mean, frozen.scale)
    if archive_csv is not None:
        with archive_csv.open(encoding="utf-8", newline="") as stream:
            archived = list(csv.DictReader(stream))
    datasets = {}
    for role in (fit20.DEV, fit20.DIAGNOSTIC):
        seeds = cohort_seeds(spec["partitions"][role])
        if archive_csv is None:
            raw_rows = [(seed, direction, extract_r1_total(x[0]), None)
                        for seed, direction, x in observations(20, data[role], seeds)]
        else:
            raw_rows = [(int(row["seed"]), row["native_direction"],
                         [float(row[key]) for key in ("raw_MOF", "raw_short_drift", "raw_cumulative_change")],
                         [float(row[key]) for key in ("z_MOF", "z_short_drift", "z_cumulative_change")])
                        for row in archived if row["population"] == role]
        c.require([seed for seed, *_ in raw_rows] == seeds, "Wrong Static20 population or seed order.")
        rows = []
        for seed, direction, raw, reference in raw_rows:
            normalized = moments.normalize(raw)
            c.require(direction in ("buy", "sell") and raw[2] == 0
                      and (reference is None or np.array_equal(normalized, reference)),
                      "Static20 reset row differs from the frozen feature contract.")
            rows.append(dict(seed=seed, native_direction=direction, y=int(direction == "buy"), population=role,
                             initial_time=0., normalized_signals=normalized.tolist()))
        datasets[role] = rows
    return moments, datasets


def static60_rows(data, spec):
    calibration = c.StreamingMoments()
    batches = []
    for _, _, x in observations(60, data["calibration"], cohort_seeds(spec["partitions"]["calibration"])):
        raw = c.extract_features(x)
        calibration.update(raw)
        batches.append(raw.astype(np.float64))
    pooled = np.concatenate(batches)
    np.testing.assert_allclose(calibration.mean, pooled.mean(0), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.sqrt(calibration.m2 / calibration.count), pooled.std(0, ddof=0), rtol=1e-12, atol=1e-12)
    stats = calibration.statistics()
    normalizer = c.normalizer_from_statistics(stats, c.fingerprint(stats))
    sets = {}
    for role, population in (("development", fit20.DEV), ("secondary", "secondary_independent_diagnostic")):
        rows = []
        for seed, direction, x in observations(60, data[role], cohort_seeds(spec["partitions"][role])):
            raw = c.extract_features(x[0], initial=True)
            rows.append(dict(seed=seed, population=population, source_policy="frozen_G60", initial_time=0.,
                             native_direction=direction, y=int(direction == "buy"), raw=raw.tolist(),
                             initial_observation=x[0].tolist(), normalizer_sha256=normalizer.identity,
                             normalized=normalizer.normalize(raw).tolist()))
        sets[role] = rows
    return stats, normalizer, sets


def reproduce(inventory, data, spec, models_root, *, archive_csv=None):
    if inventory == 20:
        moments, datasets = static20_rows(data, spec, models_root, archive_csv=archive_csv)
        settings = spec["settings"]
        dev, secondary = datasets[fit20.DEV], datasets[fit20.DIAGNOSTIC]
        fit = fit20.fit_development(dev, settings["classifier_seed"])
        _, labels, seeds = fit20.dataset_arrays(dev)
        setting, grid = fit20.select_thresholds(labels, fit["oof"]["logistic_3"],
            max_a_upper=settings["max_A_false_BUY_upper"], max_f_upper=settings["max_F_false_SELL_upper"],
            max_a_wrong_upper=settings["max_A_conditional_wrong_upper"],
            min_a=settings["min_A_selected"], min_f=settings["min_F_selected"])
        predictions = fit20.predict_secondary(fit, secondary)
        _, diagnostic_labels, _ = fit20.dataset_arrays(secondary)
        return dict(models=fit["models"], normalizer=dict(mean=moments.mean, std=moments.std, signs=moments.signs),
                    folds=fit["fold_models"], fold_metrics=fit["fold_metrics"], fold_seeds=seeds.tolist(),
                    thresholds=setting, threshold_grid=grid,
                    secondary={name: fit20.binary_metrics(diagnostic_labels, score) for name, score in predictions.items()})

    stats, normalizer, datasets = static60_rows(data, spec)
    fit = fit60.fit_development(datasets["development"], normalizer)
    x, labels, _ = fit60.validate_dataset(datasets["secondary"], normalizer, "secondary_independent_diagnostic")
    score = fit20.predict_probability(fit["final"], x)
    return dict(model=fit["final"], normalizer=stats, thresholds=spec["thresholds"],
                folds=fit["fold_models"], fold_metrics=fit["fold_metrics"],
                secondary=fit20.binary_metrics(labels, score))

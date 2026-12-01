
"""Read and apply the four historical frozen static models with their exact numeric conventions."""
from dataclasses import dataclass
import csv
import io
import json

import numpy as np

from audit_reset_io import CLASS60, PHASE4A, RUNS, TRAINING, read, require, sha, verified

FEATURES = ("requested_market_flow_imbalance", "short_midpoint_drift_price_units", "cumulative_midpoint_drift")
OLD20_NORMALIZER = RUNS / "strategic20_R1_total_phase1" / "r1_normalizer.pt"
THRESHOLDS = (.20, .60)
LEGACY_PHASE4A_RECEIPT = "dc0be6d0d3217f7f1f1564a280c6a9c584558311a14942ac3fb6f92c73060ebc"


def artifact(path):
    payload=json.loads(path.read_text(encoding="utf-8"))
    return read(path) if "payload_sha256" in payload else payload


def check_receipt(owner, files):
    path=owner/"complete.json"
    if owner==PHASE4A:
        require(sha(path)==LEGACY_PHASE4A_RECEIPT,"Unhashed Phase4A receipt differs from the production pin.")
    receipt = artifact(path)
    hashes = receipt.get("artifact_sha256", receipt.get("artifacts_sha256"))
    require(isinstance(hashes, dict), f"No seal in {owner.name}.")
    for name in files:
        require(name in hashes, f"Required file outside artifact seal: {owner.name}/{name}.")
        verified(owner, name, hashes[name])
    return receipt


@dataclass(frozen=True)
class Static:
    lots: int
    name: str
    classifier: str
    normalizer: str
    coefficient: tuple
    intercept: float
    mean: tuple
    scale: tuple

    @property
    def identity(self):
        return dict(model=self.name, classifier_sha256=self.classifier, normalizer_sha256=self.normalizer,
                    features=list(FEATURES), offset=[4, 1, None], positive_class="BUY",
                    normalization="float32 subtraction and division" if self.name == "Static-Old" else "float64 subtraction and division",
                    center=list(self.mean), scale=list(self.scale), coefficient=list(self.coefficient), intercept=self.intercept,
                    p_buy_A_lte=.20, p_buy_F_gte=.60)

    def predict(self, features):
        raw = np.asarray(features, dtype=np.float32)
        require(raw.shape[-1:] == (3,) and np.isfinite(raw).all() and (raw[...,2] == 0).all(),
                "Static scoring requires finite reset features and zero cumulative reference drift.")
        if self.name == "Static-Old":
            z = ((raw - np.asarray(self.mean, np.float32)) / np.asarray(self.scale, np.float32)).astype(float)
            score = z @ self.coefficient + self.intercept
        else:
            z = (raw.astype(float) - self.mean) / self.scale
            score = (z * self.coefficient).sum(axis=-1) + self.intercept
        p = np.exp(-np.logaddexp(0., -score))
        return z, score, p


def features(raw):
    x = np.asarray(raw)
    require(x.dtype == np.float32 and x.shape[-1] in (67,147) and np.isfinite(x).all()
            and (x[..., 0] == 0).all() and (x[..., 1] == 1).all() and (x[..., 3] == 0).all(),
            "Native static input is the first pre-action float32 observation.")
    return np.stack((x[..., -4], x[..., -1] * np.float32(10), x[..., 3] * np.float32(10)), axis=-1)


def load_models():
    model20 = "classifier_development_only.json"
    check_receipt(PHASE4A, [model20, "dataset_provenance.json", "classification_predictions.csv",
                            "classifier_metrics.json", "selective_routing_diagnostics.json", "analysis_config.json"])
    check_receipt(CLASS60, ["classifier.json", "normalizer.json", "classifier_metrics.json",
                            "classification_predictions.csv", "run_config.json", "dataset_provenance.json"])
    check_receipt(TRAINING, [f"models/static{lots}/{name}.json" for lots in (20,60) for name in ("classifier", "normalizer")])
    old20 = artifact(PHASE4A / model20)
    moments = artifact(PHASE4A / "dataset_provenance.json")["normalizer"]["frozen_moments"]
    c20, n20 = old20["models"]["logistic_3"], old20["frozen_normalizer_sha256"]
    eligible = artifact(PHASE4A / "selective_routing_diagnostics.json")["thresholds"]
    require(n20 == sha(OLD20_NORMALIZER) and moments["signs"] == [1.,1.,1.] and
            (eligible["t_A"], eligible["t_F"]) == THRESHOLDS,"Strategic20 frozen moments or thresholds changed.")
    old60, n60 = artifact(CLASS60/"classifier.json"), artifact(CLASS60/"normalizer.json")
    require(old60["normalizer_sha256"] == sha(CLASS60/"normalizer.json") and n60["statistics"]["signs"] == [1.,1.,1.],
            "Strategic60 frozen moments hash or orientation changed.")
    bases = {20: (PHASE4A/model20, c20, n20, moments["mean"], moments["std"]),
             60: (CLASS60/"classifier.json", old60["model"], old60["normalizer_sha256"],
                   n60["statistics"]["mean"], n60["statistics"]["effective_std"])}
    result = {}
    for lots, (path, spec, normalizer, center, scale) in bases.items():
        require(spec["feature_order"] == ["total_mof","short_term_price_drift","cumulative_price_change"]
                and spec["orientation"][:2] == ["positive_buy","positive_buy"],"Historical feature order/class changed.")
        result[lots, "Static-Old"] = Static(lots, "Static-Old", sha(path), normalizer, tuple(spec["coefficient"]),
                                           spec["intercept"], tuple(center), tuple(scale))
        folder = TRAINING / "models" / f"static{lots}"
        a, b = read(folder/"classifier.json"), read(folder/"normalizer.json")
        s = sha(folder/"normalizer.json")
        require(a["normalizer_sha256"] == s and a["classes"] == {"sell":0,"buy":1}
                and a["feature_names"] == b["feature_names"] == ["total_mof_5s","short_mid_drift_5s","cumulative_mid_change"]
                and a["inventory"] == b["inventory"] == lots and a["fit_partition"] == b["fit_partition"] == "TRAIN"
                and a["identities"]["TRAIN"] == b["train_artifact_sha256"]
                and a["thresholds"] == {"A_probability_buy_lte":.20,"F_probability_buy_gte":.60,"otherwise":"G"},
                "New frozen static model definition or provenance changed.")
        result[lots, "Static-5s"] = Static(lots, "Static-5s", sha(folder/"classifier.json"), s, tuple(a["coefficient"]),
                                          a["intercept"], tuple(b["mean"]), tuple(b["scale"]))
    return result


def classify(p):
    p = np.asarray(p)
    return np.where(p <= .2, "A", np.where(p >= .6, "F", "G"))


def metrics(y,p):
    y, p = np.asarray(y,dtype=bool), np.asarray(p,dtype=float)
    require(y.shape == p.shape and y.ndim == 1 and len(y) > 0 and np.isfinite(p).all() and ((p>=0)&(p<=1)).all(),
            "Malformed BUY scores for metrics.")
    buy = p >= .5
    tot_buy = int(y.sum())
    tot_sell = len(y) - tot_buy
    tp = int((buy&y).sum())
    tn = int((~buy&~y).sum())
    neg = np.sort(p[~y])
    wins = np.searchsorted(neg,p[y],"left")+np.searchsorted(neg,p[y],"right")
    auc = float(wins.sum()/(2*tot_buy*tot_sell)) if tot_buy*tot_sell else None
    routed = classify(p)
    correct = ((routed=="F")&y)|((routed=="A")&~y)
    wrong = ((routed=="F")&~y)|((routed=="A")&y)
    bins = np.minimum(np.floor(10*p).astype(int),9)
    calibration = []
    for i in range(10):
        mask = bins == i
        size = int(mask.sum())
        calibration.append(dict(probability_bin=i, bin_lower=i/10, bin_upper=(i+1)/10, seeds=size,
                                mean_probability=float(p[mask].mean()) if size else None,
                                observed_buy_rate=float(y[mask].mean()) if size else None))
    ece = sum(x["seeds"]*abs(x["mean_probability"]-x["observed_buy_rate"]) for x in calibration if x["seeds"])/len(y)
    require(int(correct.sum()+wrong.sum()+(routed=="G").sum())==len(y),"A/G/F decisions do not partition the sample.")
    return dict(n=len(y),buy=tot_buy,sell=tot_sell,auc=auc,brier=float(np.mean((p-y)**2)),accuracy=(tp+tn)/len(y),
                buy_as_buy=tp,buy_as_sell=tot_buy-tp,sell_as_buy=tot_sell-tn,sell_as_sell=tn,
                buy_recall=tp/tot_buy if tot_buy else None,sell_recall=tn/tot_sell if tot_sell else None,
                ece=ece,correct_specialist=int(correct.sum()),wrong_specialist=int(wrong.sum()),abstain=int((routed=="G").sum())), calibration


def csv_rows(path):
    with path.open(encoding="utf-8",newline="") as f:
        yield from csv.DictReader(f)


def csv_write(path,rows):
    require(bool(rows),f"Empty table {path.name}.")
    fields=list(dict.fromkeys(key for row in rows for key in row))
    if path.exists():
        expected=io.StringIO(newline="")
        writer=csv.DictWriter(expected,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
        with path.open(encoding="utf-8",newline="") as previous:
            require(previous.read()==expected.getvalue(), f"Existing audit table differs: {path.name}.")
        return
    with path.open("x",encoding="utf-8",newline="") as f:
        output=csv.DictWriter(f,fieldnames=fields)
        output.writeheader()
        output.writerows(rows)

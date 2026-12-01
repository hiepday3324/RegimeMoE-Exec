"""Load pinned original experts and classifier parameters. Run only frozen inference."""
from dataclasses import asdict, dataclass

import numpy as np

from dc_io import FIXED, LOTS, ROOT_CAUSE, TRAINING, read, require, sha
from audit_native import original
from binary_native import native_models
from reset_static_models import features as native_static_features, load_models
from regimemoe.routing.temporal import temporal_router20, temporal_router60
from reward10k_protocol import hash_value


@dataclass(frozen=True)
class Classifiers:
    static: dict
    temporal15: dict
    temporal5: dict
    fitted: dict

    def identity(self):
        return hash_value(dict(static={str(l):asdict(self.static[l]) for l in LOTS},
            temporal15={str(l):asdict(self.temporal15[l]) for l in LOTS},
            temporal5={str(l):asdict(self.temporal5[l]) for l in LOTS},
            original_5s_fitted={str(l):[asdict(m) for m in self.fitted[l]] for l in LOTS}))


def history15(lot):
    return {20:temporal_router20.CausalHistory,60:temporal_router60.CausalHistory}[lot]()


def classifiers(experts, fitted, statics):
    return Classifiers(static={l:statics[l,"Static-Old"] for l in LOTS},
                       temporal15={20:experts.temporal20,60:experts.temporal60},
                       temporal5={l:fitted[l][1] for l in LOTS},fitted=fitted)


def load_frozen():
    experts,fitted,lineage=native_models()
    fixed=read(FIXED/"manifests/model_identity_manifest.json")
    require(hash_value(lineage)==hash_value(fixed["identity"]),"Frozen input identity differs from Binary5-FixedReset.")
    statics=load_models()
    models=classifiers(experts,fitted,statics)
    slots=read(TRAINING/"manifests/models_locked.json")["artifact_sha256"]
    features5={}
    for l in LOTS:
        m=models.temporal5[l]
        folder=TRAINING/"models"/f"temporal{l}"
        d=read(folder/"classifier.json")
        n=read(folder/"normalizer.json")
        require(all(sha(folder/p)==h for p,h in slots[f"temporal{l}"].items())
                and d["classes"]=={"sell":0,"buy":1} and tuple(d["feature_names"])==original.frozen5.p.TEMPORAL_FEATURES
                and m.window==d["window"]==n["window"] and d["normalizer_sha256"]==sha(folder/"normalizer.json"),
                "Frozen Temporal5 feature, class or scaler identity changed.")
        require(statics[l,"Static-Old"].identity==fixed["old_and_new_static"][f"{l}/Static-Old"],
                "Frozen Static-Old differs from the sealed FixedReset experiment.")
        features5[str(l)]=dict(model_and_normalizer_sha256=slots[f"temporal{l}"],class_encoding=d["classes"],
            causal_features=d["feature_names"],observations=m.window,physical_history_span_seconds=(m.window-1)*5,
            moments=dict(mean=n["mean"],scale=n["scale"]))
    old=lineage["original"]
    reference=read(ROOT_CAUSE/"manifests/frozen_model_identity_manifest.json")
    require(old["strategic20"]["experts"]==reference["file_identities"]["20"]
            and old["strategic60"]["experts"]==reference["file_identities"]["60"],"Native expert identities changed.")
    metadata=dict(status="PASS",frozen_source_identity=lineage,static_old={str(l):models.static[l].identity for l in LOTS},
        temporal15={str(l):asdict(models.temporal15[l]) for l in LOTS},temporal5=features5,
        old15_schema={"20":temporal_router20.feature_schema(),"60":temporal_router60.feature_schema()},
        positive_class="BUY=1, binary F at P(BUY) >= 0.5, A below",model_parameters_sha256=models.identity(),
        expert_model="Frozen deterministic CUDA batch-one actor; stateless feed-forward LogisticNormalExpert per inventory",
        expert_tensor_sha256=reference["tensor_hashes"],device=old["gpu"])
    guard(experts,models,metadata)
    return experts,models,metadata


def guard(experts,model,receipt):
    actual=original.guard_models(experts,model.fitted)
    require(actual==receipt["frozen_source_identity"]["in_memory"] and model.identity()==receipt["model_parameters_sha256"],
            "Frozen expert, normalizer or classifier in-memory identity changed.")
    return dict(experts_and_legacy=actual["original"],new_probability_models_sha256=actual["new_sha256"],
                classifier_parameters_sha256=model.identity())


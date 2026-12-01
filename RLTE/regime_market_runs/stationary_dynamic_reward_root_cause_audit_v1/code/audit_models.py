"""Load only the frozen G/F/A providers retained by the sealed evaluations."""
import numpy as np

from audit_io import PILOT, read, require, sha


class ExpertBank:
    def __init__(self):
        import torch
        from regimemoe.routing.temporal.temporal_router20 import FrozenExperts20, c
        from regimemoe.routing.static import strategic60_selector_common as selector

        self.torch = torch
        self.raw20_keys = c.EXPERT_KEYS
        self.provider = {20: FrozenExperts20("cuda"), 60: selector.FrozenExperts("cuda")}
        self.rng60 = selector.decision_rng_identity
        self.reference = PILOT/"manifests/frozen_model_identity_manifest.json"
        expected=read(self.reference)["frozen_inputs"]
        archived=expected["original"]
        require(self.provider[20].identity == archived["strategic20"]["experts"]
                and self.provider[60].identity == archived["strategic60"]["experts"]
                and torch.cuda.is_available() and torch.cuda.get_device_name()==archived["gpu"]
                and str(torch.__version__)==archived["torch"] and np.__version__==archived["numpy"],
                "Expert file identity, selected update or deterministic inference runtime differs.")
        for lot in (20,60):
            for id in "GFA":
                model=self.network(lot,id)
                require(not model.training and not any(any(key in type(m).__name__ for key in
                        ("RNN","LSTM","GRU","Dropout","BatchNorm","Norm")) for m in model.modules()
                        if m is not model), "An unexpected stateful or input normalizing layer is present.")
        self.expected={k:expected["in_memory"]["original"][k] for k in ("strategic20","strategic60")}
        require(self.guard()==self.expected,"Frozen expert tensors differ from the sealed runs.")

    def expert_action(self, lot, key, observation):
        return self.provider[lot].action(key,observation)

    def rng_identity(self, lot):
        if lot==20:
            return self.provider[20].rng_identity()
        return self.rng60(self.provider[60])

    def network(self, lot, key):
        if lot==20:
            return self.provider[20].inputs.experts[self.raw20_keys[key]]
        return self.provider[60].models[key]

    def logits(self, lot, key, observation):
        with self.torch.inference_mode():
            t=self.torch.as_tensor(np.array(observation,copy=True)[None,:],device="cuda",dtype=self.torch.float32)
            return self.network(lot,key).actor_mean(t)[0].cpu().numpy().copy()

    def guard(self):
        state=dict(strategic20=self.provider[20].guard(),strategic60=self.provider[60].guard(files=True))
        return state

    def identity(self):
        return dict(status="PASS",reference_manifest_sha256=sha(self.reference),
                file_identities={str(lot): self.provider[lot].identity for lot in (20,60)},
                tensor_hashes=self.guard(),device=self.torch.cuda.get_device_name(),torch=str(self.torch.__version__),
                precision="frozen deterministic CUDA batch-one float32; TF32 disabled",
                inputs="native RLTE floats already normalized by the simulator, no extra normalizer",
                actor="feed-forward native LogisticNormalExpert; deterministic actor_mean logits and original simplex decode",
                evaluated_policies=["G","F","A","Oracle-Immediate"],classifier_inference_calls=0)


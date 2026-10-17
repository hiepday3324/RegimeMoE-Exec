"""RegimeMoE cho RLTE, theo cac cong thuc trong RegimeMoE (3)(2).pdf.

Ba expert F/G/A la ba policy cua CUNG MOT execution agent.
Router la cong thuc symbolic; tham so router duoc toi uu bang BO,
khong phai mot mang MLP duoc hoc end-to-end.
"""

from __future__ import annotations

import bisect
import copy
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple
from types import SimpleNamespace

import numpy as np
import torch
from torch import Tensor, nn
from rl_files.actor_critic import AgentLogisticNormal

EXPERT_NAMES = ("favorable", "generalist", "adverse")
SIGNAL_NAMES = ("OBI", "MOF", "short_term_price_drift")
CONFIG_NAMES = (
    "noise_agent_config", "strategic_agent_config", "sl_agent_config",
    "linear_sl_agent_config", "market_agent_config", "initial_agent_config",
    "observation_agent_config", "rl_agent_config",
)


class LogisticNormalExpert(AgentLogisticNormal):
    """Adapter mong: tai su dung Actor/Critic va sampling cua RLTE goc.

    Khong tao lai cac nn.Linear, khong normalize observations lan nua.
    Cac method sample/set_std chi ket noi API runner va luu std vao checkpoint.
    """

    def __init__(self, observation_dim: int, action_dim: int = 7,
                 hidden_dim: int = 128, action_std: float = 0.32):
        if observation_dim < 1 or action_dim < 2 or action_std <= 0:
            raise ValueError("Invalid expert dimensions or action_std.")
        spaces = SimpleNamespace(
            single_observation_space=SimpleNamespace(shape=(observation_dim,)),
            single_action_space=SimpleNamespace(shape=(action_dim,)),
        )
        # Chinh class trong RLTE xay mang; MoE khong khai bao lai kien truc.
        super().__init__(spaces, variance_scaling=True)
        self.observation_dim = observation_dim
        self.action_dim = action_dim
        self.hidden_dim = self.critic[0].out_features
        if hidden_dim != self.hidden_dim:
            raise ValueError("hidden_dim must match AgentLogisticNormal in your RLTE source.")
        self.register_buffer("action_std", torch.full((action_dim - 1,), float(action_std)))
        self.variance = float(action_std)

    def _check_observations(self, observations: Tensor) -> None:
        if observations.shape[-1] != self.observation_dim or not torch.isfinite(observations).all():
            raise ValueError("Expert expects finite observations already prepared by RLTE.")

    def sample(self, observations: Tensor, deterministic: bool = False
               ) -> Tuple[Tensor, Tensor, Tensor]:
        self._check_observations(observations)
        if deterministic:
            action = self.deterministic_action(observations)
            _, log_prob, _, values = self.get_action_and_value(observations, action)
        else:
            action, log_prob, _, values = self.get_action_and_value(observations)
        if not torch.isfinite(action).all():
            raise FloatingPointError("RLTE policy returned a non-finite action.")
        return action, log_prob, values.squeeze(-1)

    def log_prob(self, observations: Tensor, actions: Tensor) -> Tensor:
        self._check_observations(observations)
        if actions.shape[-1] != self.action_dim or not torch.isfinite(actions).all() or (actions <= 0).any():
            raise ValueError("Expected strictly positive LogisticNormal actions.")
        # Giu dung log-prob convention cua RLTE (Gaussian latent score).
        return self.get_action_and_value(observations, actions)[1]

    def set_std(self, value: float) -> None:
        if not np.isfinite(value) or value <= 0:
            raise ValueError("action_std must be finite and positive.")
        self.action_std.fill_(value)
        self.variance = float(value)

    def _load_from_state_dict(self, *args, **kwargs):
        super()._load_from_state_dict(*args, **kwargs)
        # Recursive MoE.load_state_dict phai dong bo buffer voi variance cua RLTE.
        if not torch.equal(self.action_std, self.action_std[0].expand_as(self.action_std)):
            raise ValueError("RLTE variance_scaling uses one scalar std, not per-dimension std.")
        self.variance = float(self.action_std[0].detach().cpu())

    def load_rlte_checkpoint(self, path: Path) -> None:
        """Nap .pt state_dict cua AgentLogisticNormal (khong phai Dirichlet).

        RLTE cu khong luu std trong state_dict; giu std do constructor dat.
        Khong dung strict=False de bo qua cac layer sai kich thuoc.
        """
        state = torch.load(str(path), map_location="cpu", weights_only=True)
        if not isinstance(state, dict) or "actor_mean.0.weight" not in state:
            raise ValueError("Expected a bare RLTE LogisticNormal state_dict checkpoint.")
        allowed = set(self.state_dict()) - {"action_std"}
        if set(state) not in (allowed, allowed | {"action_std"}):
            raise ValueError("Checkpoint keys do not match the RLTE LogisticNormal architecture.")
        complete = dict(state)
        complete.setdefault("action_std", self.action_std.detach().cpu().clone())
        try:
            self.load_state_dict(complete, strict=True)
        except RuntimeError as exc:
            raise ValueError("Checkpoint incompatible with num_lots/drop_feature/hidden_dim.") from exc


class SignalNormalizer(nn.Module):
    """Fit chi tren TRAINING signals. Khong fit lai tren validation/test.

    RLTE hien chi ban: OBI duong, MOF mua duong, gia tang => favorable.
    Khong dung nhan noise/flow/strategic lam dau vao router.
    """

    def __init__(self, signs: Sequence[float] = (1.0, 1.0, 1.0)):
        super().__init__()
        if len(signs) != 3 or any(s not in (-1.0, 1.0) for s in signs):
            raise ValueError("Supply three signal signs, each +1 or -1.")
        self.register_buffer("signs", torch.tensor(signs, dtype=torch.float32))
        self.register_buffer("mean", torch.zeros(3))
        self.register_buffer("std", torch.ones(3))
        self.register_buffer("count", torch.tensor(0, dtype=torch.long))

    def fit(self, training_signals: np.ndarray) -> None:
        data = torch.as_tensor(training_signals, dtype=torch.float32, device=self.mean.device)
        if data.ndim != 2 or data.shape[1] != 3 or data.shape[0] < 2:
            raise ValueError("Need at least two training observations of three signals.")
        if not torch.isfinite(data).all():
            raise ValueError("Training signals contain NaN/Inf.")
        data = data * self.signs
        self.mean.copy_(data.mean(0))
        self.std.copy_(data.std(0, unbiased=False).clamp_min(1e-6))
        self.count.fill_(data.shape[0])

    def forward(self, raw_signals: Tensor) -> Tensor:
        if self.count.item() < 2:
            raise RuntimeError("Fit signal statistics on training data first.")
        if raw_signals.shape[-1] != 3 or not torch.isfinite(raw_signals).all():
            raise ValueError("Router expects finite [OBI, MOF, price_drift] signals.")
        return (raw_signals * self.signs - self.mean) / self.std


class SoftSymbolicRouter(nn.Module):
    """Dung cong thuc (39)-(69); thu tu weight: F, G, A.

    beta/theta/tau la buffers: BO cap nhat, optimizer cua expert khong cap nhat.
    """

    def __init__(self):
        super().__init__()
        self.register_buffer("beta", torch.zeros(3))
        self.register_buffer("theta", torch.full((3,), 0.5))
        self.register_buffer("tau", torch.full((3,), 0.5))

    def set_parameters(self, parameters: Sequence[float]) -> None:
        values = torch.as_tensor(parameters, dtype=self.beta.dtype, device=self.beta.device)
        if values.shape != (9,) or not torch.isfinite(values).all():
            raise ValueError("Router parameter vector must contain nine finite numbers.")
        if (values[3:] <= 0).any():
            raise ValueError("theta and tau must be strictly positive.")
        self.beta.copy_(values[:3])
        self.theta.copy_(values[3:6])
        self.tau.copy_(values[6:9])

    def parameter_vector(self) -> np.ndarray:
        return torch.cat((self.beta, self.theta, self.tau)).detach().cpu().numpy().copy()

    def forward(self, normalized_signals: Tensor) -> Tuple[Tensor, Dict[str, Tensor]]:
        if normalized_signals.shape[-1] != 3 or not torch.isfinite(normalized_signals).all():
            raise ValueError("Expected three finite standardized signals.")
        alpha = torch.softmax(self.beta, dim=-1)
        favorable_membership = torch.sigmoid((normalized_signals - self.theta) / self.tau)
        adverse_membership = torch.sigmoid((-normalized_signals - self.theta) / self.tau)
        ef = (favorable_membership * alpha).sum(-1)
        ea = (adverse_membership * alpha).sum(-1)
        eg = (1.0 - (ef - ea).abs()).clamp(0.0, 1.0)
        evidence = torch.stack((ef, eg, ea), dim=-1)
        weights = evidence / evidence.sum(-1, keepdim=True)
        return weights, {"alpha": alpha, "evidence": evidence,
                         "favorable_membership": favorable_membership,
                         "adverse_membership": adverse_membership}


class RegimeMoE(nn.Module):
    """Freeze ba expert, tron ACTIONS tren simplex theo (70).

    Khong tron latent means, khong chon ngau nhien mot expert, va khong
    coi sum(w * log_prob_expert) la log-prob cua action da tron.
    """

    def __init__(self, experts: Dict[str, LogisticNormalExpert],
                 normalizer: SignalNormalizer, router: Optional[SoftSymbolicRouter] = None):
        super().__init__()
        if set(experts) != set(EXPERT_NAMES):
            raise ValueError("Need favorable, generalist, and adverse experts.")
        shapes = {(e.observation_dim, e.action_dim, e.hidden_dim) for e in experts.values()}
        if len(shapes) != 1:
            raise ValueError("All experts must have the same architecture.")
        self.experts = nn.ModuleDict({name: experts[name] for name in EXPERT_NAMES})
        self.normalizer = normalizer
        self.router = router if router is not None else SoftSymbolicRouter()
        self.freeze_experts()

    def freeze_experts(self) -> None:
        for expert in self.experts.values():
            expert.eval()
            expert.requires_grad_(False)

    @torch.no_grad()
    def forward(self, observations: Tensor, raw_signals: Tensor,
                deterministic: bool = False) -> Tuple[Tensor, Dict[str, Tensor]]:
        if observations.ndim != 2 or raw_signals.ndim != 2:
            raise ValueError("Pass batched observations [B,D] and signals [B,3].")
        if observations.shape[0] != raw_signals.shape[0] or not torch.isfinite(observations).all():
            raise ValueError("Invalid observations or batch size.")
        weights, details = self.router(self.normalizer(raw_signals))
        expert_actions = torch.stack([
            self.experts[name].sample(observations, deterministic)[0]
            for name in EXPERT_NAMES
        ], dim=1)
        action = (weights.unsqueeze(-1) * expert_actions).sum(dim=1)
        details.update({"weights": weights, "expert_actions": expert_actions})
        if not torch.isfinite(action).all():
            raise FloatingPointError("Non-finite mixture action.")
        return action, details

    def save(self, path: Path, training_config: Dict) -> None:
        example = self.experts["generalist"]
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format_version": 2,
            "expert_backend": "rl_files.actor_critic.AgentLogisticNormal",
            "architecture": {"observation_dim": example.observation_dim,
                             "action_dim": example.action_dim, "hidden_dim": example.hidden_dim},
            "expert_order": list(EXPERT_NAMES), "signal_names": list(SIGNAL_NAMES),
            "training_config": training_config,
            "model_state_dict": {k: v.detach().cpu() for k, v in self.state_dict().items()},
        }
        torch.save(payload, str(path))

    @classmethod
    def load(cls, path: Path, device: str = "cpu") -> Tuple["RegimeMoE", Dict]:
        payload = torch.load(str(path), map_location="cpu", weights_only=True)
        if payload.get("format_version") not in (1, 2) or payload.get("expert_order") != list(EXPERT_NAMES):
            raise ValueError("Unknown MoE checkpoint format or expert order.")
        architecture = payload["architecture"]
        experts = {name: LogisticNormalExpert(**architecture) for name in EXPERT_NAMES}
        model = cls(experts, SignalNormalizer())
        model.load_state_dict(payload["model_state_dict"], strict=True)
        model.to(device).eval()
        model.freeze_experts()
        return model, payload["training_config"]


def make_market(market_type: str = "noise", num_lots: int = 20,
                terminal_time: int = 150, time_delta: int = 15,
                drop_feature: Optional[str] = None, seed: int = 0,
                forced_direction: Optional[str] = None):
    """Tao Market voi dict rieng, khong sua config.py goc.

    RLTE giu ObservationAgent o 135/15. Wrapper dong bo thanh T-delta/delta,
    de cac tham so horizon moi khong dung lich quan sat cu.
    Goi tu luong single-process; khong goi factory nay dong thoi trong threads.
    """
    if market_type not in ("noise", "flow", "strategic"):
        raise ValueError("Unknown market type.")
    if forced_direction is not None:
        if not isinstance(forced_direction, str) or forced_direction.lower() not in ("buy", "sell"):
            raise ValueError("forced_direction must be None, buy, or sell.")
        forced_direction = forced_direction.lower()
        if market_type != "strategic":
            raise ValueError("Only strategic markets support forced_direction.")
    if num_lots < 1 or time_delta < 1 or terminal_time < time_delta or terminal_time % time_delta:
        raise ValueError("Positive num_lots and T divisible by delta are required.")
    if drop_feature not in (None, "drift", "volume", "order_info"):
        raise ValueError("Unknown drop_feature.")
    from simulation import market_gym
    originals = {name: getattr(market_gym, name) for name in CONFIG_NAMES}
    try:
        for name, original in originals.items():
            setattr(market_gym, name, copy.deepcopy(original))
        market_gym.observation_agent_config.update({
            "start_time": 0, "terminal_time": terminal_time - time_delta,
            "time_delta": time_delta,
        })
        return market_gym.Market({
            "market_env": market_type, "execution_agent": "rl_agent",
            "volume": num_lots, "seed": int(seed), "terminal_time": terminal_time,
            "time_delta": time_delta, "drop_feature": drop_feature,
            "forced_direction": forced_direction,
        })
    finally:
        for name, original in originals.items():
            setattr(market_gym, name, original)


def extract_router_signals(env, time: float, observation: Optional[np.ndarray] = None) -> np.ndarray:
    """Doc OBI, MOF va delta gia tu LOB hien tai, khong nhin tuong lai.

    Router doc rieng signals, nen checkpoint expert 61 inputs (drop drift)
    van dung duoc. Khong lay OBI tu data.bid_volumes vi get_observation cua
    RLTE co the normalize truc tiep cac mang log do.
    """
    agent = env.agents[env.execution_agent_id]
    # Neu RLTE da tra du signals, tai su dung truc tiep observation cua no.
    # Drift trong observation da chia 10; chuyen ve don vi gia cua router.
    if observation is not None and agent.drop_feature in (None, "order_info"):
        observation = np.asarray(observation)
        signals = np.asarray([observation[5], observation[-4], observation[-1] * 10], dtype=np.float32)
        if np.isfinite(signals).all():
            return signals
    # drop_feature=drift bo MOF va price drift, nen doc nhung signals thieu tu LOB.
    lob = env.lob
    levels = agent.observation_book_levels
    bid_volumes = lob.level2("bid")[1][:levels].astype(float)
    ask_volumes = lob.level2("ask")[1][:levels].astype(float)
    total = bid_volumes.sum() + ask_volumes.sum()
    obi = (bid_volumes.sum() - ask_volumes.sum()) / total if total > 0 else 0.0
    if observation is not None and agent.drop_feature == "drift":
        obi = float(observation[3])
    times = np.asarray(lob.data.time_stamps, dtype=float)
    mask = (times >= time - agent.time_delta) & (times <= time)
    buys = np.asarray(lob.data.market_buy, dtype=float)[mask].sum()
    sells = np.asarray(lob.data.market_sell, dtype=float)[mask].sum()
    mof = (buys - sells) / (buys + sells) if buys + sells > 0 else 0.0
    idx = max(0, bisect.bisect_right(lob.data.time_stamps, time - agent.time_delta) - 1)
    current_mid = (lob.get_best_price("bid") + lob.get_best_price("ask")) / 2.0
    old_mid = (lob.data.best_bid_prices[idx] + lob.data.best_ask_prices[idx]) / 2.0
    drift = current_mid - old_mid if np.isfinite(old_mid) else 0.0
    signals = np.asarray([obi, mof, drift], dtype=np.float32)
    if not np.isfinite(signals).all():
        raise FloatingPointError("Invalid market signals; check RLTE order-book state.")
    return signals

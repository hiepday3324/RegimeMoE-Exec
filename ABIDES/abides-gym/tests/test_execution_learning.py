from pathlib import Path
import sys
import numpy as np
import pytest

root = Path(__file__).resolve().parents[2]
for name in ('abides-core', 'abides-markets', 'abides-gym'):
    sys.path.insert(0, str(root / name))
torch = pytest.importorskip('torch')
from abides_gym.execution.actor_critic import LogisticNormalActorCritic
from abides_gym.execution.learning import LearnedExpert, load_bundle, save_bundle, finite_observation
from abides_gym.execution.moe import SymbolicRouter, RegimeMoEPolicy


def test_checkpoint_roundtrip_frozen_and_repeatable(tmp_path):
    torch.manual_seed(17)
    models = [LogisticNormalActorCritic(11, 4, 8) for _ in range(3)]
    mean, scale = np.arange(11), np.ones(11)*2
    expected = [LearnedExpert(m, mean, scale, .5) for m in models]
    save_bundle(tmp_path, models, mean, scale, .5, {'trained': True}, SymbolicRouter([.1,.2,3], .4))
    experts, router, metadata = load_bundle(tmp_path)
    assert metadata['trained']
    assert router.temperature == .4
    for expert, original in zip(experts, expected):
        assert not any(p.requires_grad for p in expert.model.parameters())
        np.testing.assert_array_equal(expert.act(np.zeros((11, 1)), np.random.default_rng(3)),
                                      original.act(np.zeros((11, 1)), np.random.default_rng(3)))
    before = [[p.clone() for p in e.model.parameters()] for e in experts]
    moe = RegimeMoEPolicy(experts, router, 3)
    action, _ = moe.act(np.zeros((11, 1)), [1,1,2])
    assert np.isclose(action.sum(), 1)
    for e, saved in zip(experts, before):
        assert all(torch.equal(p, old) for p, old in zip(e.model.parameters(), saved))


def test_actor_gradient_reaches_gaussian_mean():
    torch.manual_seed(11)
    model = LogisticNormalActorCritic(11, 4, 8)
    obs = torch.ones((4, 11))
    latent = torch.ones((4, 3))
    initial = model.actor[-1].weight.detach().clone()
    logp, values = model.evaluate_latent(obs, latent, .5)
    loss = -(logp * torch.tensor([1.,2.,3.,4.])).mean() + values.square().mean()
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())
    optimizer.step()
    assert not torch.equal(model.actor[-1].weight, initial)


def test_bad_observation_rejected():
    with pytest.raises(ValueError):
        finite_observation(np.full(11, np.nan))

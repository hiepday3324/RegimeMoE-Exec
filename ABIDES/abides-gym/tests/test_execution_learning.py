from pathlib import Path
import sys
import numpy as np
import pytest

root = Path(__file__).resolve().parents[2]
for name in ('abides-core', 'abides-markets', 'abides-gym'):
    sys.path.insert(0, str(root / name))
torch = pytest.importorskip('torch')
from abides_gym.execution.actor_critic import LogisticNormalActorCritic
from abides_gym.execution.learning import LearnedExpert, load_bundle, save_bundle, finite_observation, make_env
from abides_gym.execution.moe import SymbolicRouter, RegimeMoEPolicy, SignalNormalizer


def test_checkpoint_roundtrip_frozen_and_repeatable(tmp_path):
    torch.manual_seed(17)
    models = [LogisticNormalActorCritic(11, 4, 8) for _ in range(3)]
    mean, scale = np.arange(11), np.ones(11)*2
    expected = [LearnedExpert(m, mean, scale, .5) for m in models]
    save_bundle(tmp_path, models, mean, scale, .5, {'trained': True}, SymbolicRouter([.1,.2,3], [.4,.5,.6], [1.,2.,3.], SignalNormalizer.from_training([[0,0,0],[2,4,6]])))
    experts, router, metadata = load_bundle(tmp_path)
    assert metadata['trained']
    np.testing.assert_allclose(router.temperatures, [.4,.5,.6])
    assert router.normalizer.source == 'training_only'
    assert metadata['format_version'] == 2
    assert metadata['router_formula'] == SymbolicRouter.FORMULA
    assert metadata['inference']['parameters_frozen']
    assert metadata['inference']['module_mode'] == 'eval'
    assert not metadata['research_readiness']['convergence_verified']
    from abides_gym.execution import provenance
    assert metadata['checkpoint_weights_sha256'] == {
        name + '.pt': provenance.digest(tmp_path / (name + '.pt')) for name in ('F', 'G', 'A')}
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
    hashes = {path.name: provenance.digest(path) for path in tmp_path.iterdir()}
    with pytest.raises(FileExistsError, match='checkpoint output already exists'):
        save_bundle(tmp_path, models, mean, scale, .5, {'trained': True}, router)
    assert hashes == {path.name: provenance.digest(path) for path in tmp_path.iterdir()}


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


def test_xu_profile_exposes_78_five_minute_decisions():
    env = make_env(profile='xu2025')
    try:
        assert env.parent_order_size == 1000
        assert env.timestep_duration == 300_000_000_000
        assert env.first_interval + env.execution_window == 23_400_000_000_000
        assert env.custom_metrics_tracker.num_max_steps_per_episode == 78
    finally:
        env.close()


def test_legacy_checkpoint_router_is_not_silently_reused(tmp_path):
    import json
    (tmp_path/'manifest.json').write_text(json.dumps({'format_version':1}))
    with pytest.raises(ValueError, match='legacy/different router'):
        load_bundle(tmp_path)

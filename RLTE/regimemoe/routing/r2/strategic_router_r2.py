"""Isolated Strategic20 R2 routers, frozen policies and experiment integrity.

Importing this module starts no work. R1 sources/artifacts are only read. All
evaluation/GP operations require explicit calls from the user-invoked runner.
"""
from __future__ import annotations

from regimemoe.common.paths import recorded_location, source_path

import contextlib
import copy
import csv
import io
import json
import math
import os
import re
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

sys.dont_write_bytecode = True
import numpy as np
import torch
from torch import nn
from regimemoe.routing.r1 import strategic_router_r1_bo as legacy

r = legacy.r
require = r.require
ROOT = r.ROOT
EXPERT_ORDER = r.EXPERT_ORDER
CONTROLS = ('G', 'R1_optimized', 'R2_neutral')
SOURCES = ('strategic_router_r2.py', 'optimize_strategic_router_r2.py', 'tests/test_strategic_router_r2.py')
HISTORICAL_HANDOFF = 'PHASE3_R2_IMPLEMENTATION_HANDOFF.md'
DEFAULT_PHASE1 = ROOT / 'regime_market_runs/strategic20_R1_total_phase1'
DEFAULT_PHASE2 = ROOT / 'regime_market_runs/strategic20_R1_total_BO96'
R1_REFERENCE_PIN = dict(selected_trial=64,
    selected_checkpoint_sha256='2aa960f6f9c59cbea45a2a3be2820c0959b9412ccd6537d5250ffa8cdc88c8d6',
    config_sha256='f854c9b8ff88f312c6c01ac7ff568c59cd69e224f47f2b68a161f4013d95a6e5',
    report_sha256='5f1a7495387298e59e9479641089c00e7cbbfd24e83a316c73d553ecd7d1f701')
SELECTION_METHOD = ('Top-k fixed BO-validation mean, then highest independent confirmation mean; '
                    'earlier BO trial breaks all reward ties. Controls never select candidates.')
FUSION = 'Continuous deterministic expert actions fused F,G,A before unchanged native RLAgent rounding.'
RESEARCH_BUDGETS = {
    'gfa': dict(n_trials=96, n_initial=16, episodes_per_trial=256, confirmation_episodes=512, top_k=5, bo_candidates=512),
    'ga': dict(n_trials=32, n_initial=8, episodes_per_trial=256, confirmation_episodes=512, top_k=3, bo_candidates=512),
}
SMOKE_BUDGET = dict(n_trials=4, n_initial=2, episodes_per_trial=8, confirmation_episodes=8, top_k=2, bo_candidates=16)
EPISODE_FIELDS = legacy.CSV_FIELDS
DECISION_FIELDS = ('seed', 'time', 'native_direction', 'inventory_before', 'inventory_after', 'step_reward',
    'raw_signals', 'normalized_signals', 'weights', 'scores', 'logits', 'action', 'generalist_action', 'target_lots', 'G_target_lots')
VECTOR_FIELDS = set(DECISION_FIELDS[6:])
RESULT_FILES = dict(episode_csv='episodes.csv', decisions_csv='decisions.csv',
    routing_trace='routing_trace.json', routing_diagnostics='routing_diagnostics.json', attempt_proposal='proposal.json')
MANIFESTS = {'validation_seed_manifest.json': 'bo_validation',
             'confirmation_seed_manifest.json': 'bo_confirmation', 'final_test_reservation.json': 'final_test_reserved'}


def parameter_spec(variant):
    require(variant in ('gfa', 'ga'), 'Unknown R2 variant.')
    if variant == 'gfa':
        return dict(schema='strategic_r2_independent_scoring_total_v1', variant=variant,
            names=['b_F', 'b_A', 'u_F1', 'u_F2', 'u_F3', 'u_A1', 'u_A2', 'u_A3', 'T'],
            lower=[-4., -4.] + [-3.]*6 + [.25], upper=[4., 4.] + [3.]*6 + [3.],
            neutral=[0.]*8 + [1.], score_order=list(EXPERT_ORDER), reference_expert='generalist',
            reference_logit=0., formula='softmax([b_F+u_F.z,0,b_A+u_A.z]/T)',
            scale_redundancy=True, identifiable_degrees_of_freedom_at_most=8)
    return dict(schema='strategic_r2_ga_total_v1', variant=variant,
        names=['b_A', 'u_A1', 'u_A2', 'u_A3'], lower=[-4.] + [-3.]*3, upper=[4.] + [3.]*3,
        neutral=[0.]*4, score_order=['generalist', 'adverse'], reference_expert='generalist',
        reference_logit=0., fixed_temperature=1., formula='w_A=sigmoid(b_A+u_A.z);w_G=1-w_A;w_F=0',
        scale_redundancy=False, identifiable_degrees_of_freedom_at_most=4)


def validate_parameters(values, variant='gfa'):
    spec = parameter_spec(variant); p = np.asarray(values, dtype=np.float64)
    require(p.shape == (len(spec['names']),) and np.isfinite(p).all(), 'Wrong finite R2 parameter vector shape.')
    require((p >= spec['lower']).all() and (p <= spec['upper']).all(), 'R2 parameters outside predeclared bounds.')
    return p


def applied_parameters(values, variant='gfa'):
    return validate_parameters(validate_parameters(values, variant).astype(np.float32), variant).tolist()


def numpy_routing(z, values, variant='gfa'):
    """Offline mathematical replica, also used to verify persisted decisions."""
    z = np.asarray(z, dtype=np.float64); p = validate_parameters(values, variant)
    require(z.ndim == 2 and z.shape[1] == 3 and np.isfinite(z).all(), 'Need finite normalized [B,3].')
    if variant == 'gfa':
        scores = np.stack((p[0]+z@p[2:5], np.zeros(len(z)), p[1]+z@p[5:8]), axis=-1)
        logits = scores/p[8]; exp = np.exp(logits-logits.max(-1, keepdims=True)); weights = exp/exp.sum(-1, keepdims=True)
    else:
        adverse = p[0]+z@p[1:4]; scores = np.stack((np.zeros(len(z)), adverse), axis=-1); logits = scores.copy()
        wa = np.exp(-np.logaddexp(0., -adverse)); weights = np.stack((np.zeros(len(z)), 1-wa, wa), axis=-1)
    require(np.isfinite(scores).all() and np.isfinite(logits).all() and np.isfinite(weights).all(), 'Nonfinite R2 calculation.')
    return weights, scores, logits


class IndependentExpertScoringRouter(nn.Module):
    """Only a nontrainable parameter buffer; never calls R1 symbolic evidence."""
    def __init__(self, variant='gfa'):
        super().__init__(); self.variant = variant
        self.register_buffer('psi', torch.tensor(parameter_spec(variant)['neutral'], dtype=torch.float32))

    def set_parameters(self, values):
        expected = applied_parameters(values, self.variant)
        self.psi.copy_(torch.tensor(expected, device=self.psi.device, dtype=self.psi.dtype))

    def parameter_vector(self):
        return self.psi.detach().cpu().numpy().copy()

    def forward(self, z):
        require(z.ndim == 2 and z.shape[1] == 3 and torch.isfinite(z).all(), 'Need finite normalized [B,3].')
        # Float64 scores avoid overflow for large finite float32 features. Native
        # expert actions and final continuous fusion remain float32, as in R1.
        x = z.to(torch.float64); p = self.psi.to(torch.float64)
        if self.variant == 'gfa':
            sf = p[0]+x@p[2:5]; sa = p[1]+x@p[5:8]
            scores = torch.stack((sf, torch.zeros_like(sf), sa), dim=-1)
            logits = scores/p[8]; weights = torch.softmax(logits, dim=-1)
        else:
            sa = p[0]+x@p[1:4]; scores = torch.stack((torch.zeros_like(sa), sa), dim=-1)
            logits = scores; wa = torch.sigmoid(sa)
            weights = torch.stack((torch.zeros_like(wa), 1-wa, wa), dim=-1)
        require(torch.isfinite(scores).all() and torch.isfinite(logits).all() and torch.isfinite(weights).all(), 'R2 overflow.')
        return weights.to(z.dtype), dict(scores=scores, logits=logits)


def fuse_actions(weights, expert_actions):
    require(weights.ndim == 2 and weights.shape[1] == 3 and expert_actions.shape == (len(weights), 3, 7), 'Wrong F,G,A action shapes.')
    require(torch.isfinite(expert_actions).all() and (expert_actions >= 0).all(), 'Invalid expert actions.')
    require(torch.allclose(expert_actions.sum(-1), torch.ones_like(expert_actions[..., 0]), atol=1e-6, rtol=0), 'Expert action not simplex.')
    require(torch.isfinite(weights).all() and (weights >= 0).all()
        and torch.allclose(weights.sum(-1), torch.ones_like(weights[:, 0]), atol=1e-6, rtol=0), 'Invalid R2 routing weights.')
    action = (weights.unsqueeze(-1)*expert_actions).sum(dim=1)
    r.validate_actions(action)
    return action


def snapshot_tree(directory):
    return {str(p.resolve()): r.hash_file(p) for p in sorted(Path(directory).rglob('*')) if p.is_file() and p.name != '.run.lock'}


def source_identity():
    return dict(r.source_identity(), **{n: r.hash_file(source_path(n)) for n in legacy.PHASE2_SOURCES + SOURCES})


def load_frozen_inputs(phase1_dir=DEFAULT_PHASE1, phase2_dir=DEFAULT_PHASE2, device='cpu'):
    phase1_dir = Path(phase1_dir).resolve(); phase2_dir = Path(phase2_dir).resolve()
    config2 = legacy.read_sealed(phase2_dir/'run_config.json')
    require(config2['config_sha256'] == R1_REFERENCE_PIN['config_sha256'], 'Wrong sealed Phase2 scientific configuration.')
    require(r.hash_file(phase2_dir/'selected_router.pt') == R1_REFERENCE_PIN['selected_checkpoint_sha256'], 'Wrong optimized R1 checkpoint.')
    require(r.hash_file(phase2_dir/'PHASE2_RESULTS.json') == R1_REFERENCE_PIN['report_sha256'], 'Wrong sealed R1 report.')
    baseline, metadata = legacy.load_selected(phase2_dir, phase1_dir, device)  # strict reader, no inference/GP/simulation
    require(metadata['selected_bo_trial'] == R1_REFERENCE_PIN['selected_trial'] and metadata['mode'] == 'research', 'Wrong R1 selection.')
    files = dict(baseline.bundle.input_file_sha256, **snapshot_tree(phase2_dir))
    reference = dict(R1_REFERENCE_PIN, phase2_dir=str(phase2_dir), metadata_sha256=r.fingerprint(metadata))
    return SimpleNamespace(bundle=baseline.bundle, baseline=baseline, reference=reference, r1_metadata=metadata,
        phase1_dir=phase1_dir, phase2_dir=phase2_dir, files=files)


def guard_frozen(frozen, files=False):
    frozen.baseline.guard(files=files)
    if files:
        for name, sha in frozen.files.items():require(r.hash_file(name) == sha, 'Immutable input changed: '+name)


class R2Policy(nn.Module):
    """Causal observation-only policy; no reward/info/direction input API."""
    def __init__(self, frozen, variant='gfa'):
        super().__init__(); self.frozen = frozen; self.variant = variant
        self.experts = nn.ModuleDict({n: frozen.bundle.inputs.experts[n] for n in EXPERT_ORDER})
        self.normalizer = frozen.bundle.normalizer
        self.router = IndependentExpertScoringRouter(variant).to(frozen.bundle.inputs.device)
        self.eval().requires_grad_(False)
        self.set_parameters(parameter_spec(variant)['neutral'])

    def set_parameters(self, values):
        self.router.set_parameters(values); self.expected_parameters = applied_parameters(values, self.variant)
        self.router_hash = r.state_hash(self.router)

    @torch.inference_mode()
    def forward(self, observations):
        require(self.router.variant == self.variant, 'R2 Router variant changed outside construction.')
        require(r.state_hash(self.normalizer) == self.frozen.bundle.identity['normalizer_state_sha256'], 'Frozen normalizer changed.')
        require(r.state_hash(self.router) == self.router_hash, 'Unauthorized R2 Router buffer change.')
        x = torch.as_tensor(observations, dtype=torch.float32, device=self.frozen.bundle.inputs.device)
        require(x.ndim == 2, 'Pass batched native observations only.')
        raw = r.extract_r1_total(x); z = self.normalizer(raw); weights, details = self.router(z)
        actions = torch.stack([self.experts[n].sample(x, True)[0] for n in EXPERT_ORDER], dim=1)
        action = fuse_actions(weights, actions)
        details.update(weights=weights, expert_actions=actions, raw_signals=raw, normalized_signals=z)
        return action, details

    def guard(self, files=False):
        guard_frozen(self.frozen, files)
        require(self.router.variant == self.variant, 'R2 Router variant changed.')
        require(not self.training and not self.normalizer.training and not any(p.requires_grad for p in self.parameters()), 'Trainable R2 policy.')
        require(r.state_hash(self.normalizer) == self.frozen.bundle.identity['normalizer_state_sha256'], 'Normalizer changed.')
        require(r.state_hash(self.router) == self.router_hash
            and self.router.parameter_vector().tolist() == self.expected_parameters, 'R2 buffers changed outside candidate application.')


class GeneralistControl:
    def __init__(self, frozen):self.frozen = frozen

    @torch.inference_mode()
    def __call__(self, observations):
        x = torch.as_tensor(observations, dtype=torch.float32, device=self.frozen.bundle.inputs.device)
        require(x.ndim == 2, 'Pass batched native observations only.')
        raw = r.extract_r1_total(x); z = self.frozen.bundle.normalizer(raw)
        action = self.frozen.bundle.inputs.experts['generalist'].sample(x, True)[0]
        r.validate_actions(action); w = torch.zeros((len(x), 3), device=x.device, dtype=x.dtype); w[:, 1] = 1.
        return action, dict(weights=w, raw_signals=raw, normalized_signals=z, generalist_action=action)

    def guard(self, files=False):guard_frozen(self.frozen, files)


class FrozenR1Control:
    """Original R1 inference, plus Phase3's entire frozen-input file guard."""
    def __init__(self, frozen):self.frozen = frozen
    def __call__(self, observations):return self.frozen.baseline(observations)
    def guard(self, files=False):guard_frozen(self.frozen, files)


def make_blocks(validation_start, confirmation_start, final_start):
    blocks = legacy.make_blocks(validation_start, confirmation_start, final_start)
    # Explicitly forbid all Phase2 roles even if history parsing has gaps.
    for block in blocks.values():
        for first in (400000000, 410000000, 420000000):
            require(block['start']+10000 <= first or first+10000 <= block['start'], 'Phase3 cannot reuse Phase2 capacities.')
    return blocks


def role_seeds(config, role):
    require(role in ('bo_validation', 'bo_confirmation'), 'Final-test reservation is non-executable in Phase3.')
    n = config['episodes_per_trial'] if role == 'bo_validation' else config['confirmation_episodes']
    start = config['seed_blocks'][role]['start']
    return list(range(start, start+n))


def seed_preflight(config, owner=None):
    """Audit entire capacities. Narrow same-run evidence exceptions on resume."""
    report = r.training.audit_tools.audit_seed_history([ROOT], config['seed_blocks']); accepted = []
    for role, candidate in report['candidates'].items():
        block = config['seed_blocks'][role]; remaining = []
        for hit in candidate['overlaps']:
            own = False
            if owner is not None:
                file = Path(hit['source']).resolve(); base = Path(owner).resolve()
                if file.is_relative_to(base):
                    rel = file.relative_to(base).as_posix(); kind = hit['evidence_type']; context = hit['context']
                    whole = hit['seed_start'] == block['start'] and hit['seed_end'] == block['start']+block['capacity']-1
                    core = rel in ('run_config.json', 'seed_reservations.json', 'selected_router.pt')
                    if kind == 'reserved_configured' and whole:
                        own = core and context.endswith('/seed_blocks/'+role)
                        own = own or (MANIFESTS.get(rel) == role and context.endswith('/candidate_block'))
                    if role in ('bo_validation', 'bo_confirmation'):
                        n = config['episodes_per_trial'] if role == 'bo_validation' else config['confirmation_episodes']
                        small = block['start'] <= hit['seed_start'] <= hit['seed_end'] < block['start']+n
                        if small and kind == 'selected_manifest' and MANIFESTS.get(rel) == role:own = True
                        trial = re.fullmatch(r'trials/trial_(\d{4})/attempt_\d{4}/(episodes\.csv|decisions\.csv|routing_trace\.json)', rel)
                        rank = re.fullmatch(r'confirmation/rank_(\d{2})/attempt_\d{4}/(episodes\.csv|decisions\.csv|routing_trace\.json)', rel)
                        control = re.fullmatch(r'controls/(G|R1_optimized|R2_neutral)/attempt_\d{4}/(episodes\.csv|decisions\.csv|routing_trace\.json)', rel)
                        recognized = (role == 'bo_validation' and trial is not None and int(trial[1]) < config['n_trials'])
                        recognized = recognized or (role == 'bo_confirmation' and ((rank is not None and int(rank[1]) < config['top_k']) or control is not None))
                        if small and recognized and kind in ('executed_episode_reward', 'configured_seed_without_reward', 'candidate_reset_exposure'):own = True
            if own:accepted.append(dict(hit, reason='Strict unchanged-config Phase3 resume; recognized same-run role evidence.'))
            else:remaining.append(hit)
        candidate['overlaps'] = remaining; candidate['local_status'] = 'collision' if remaining else 'no_unapproved_local_collision_found'
    report['accepted_same_run_evidence'] = accepted
    r.training.audit_tools.require_clean_audit(report)
    return report


@contextlib.contextmanager
def allocation_lock(parent):
    """Cooperating R2 seed claims only; never used by read-only preflight."""
    file = Path(parent)/'.phase3_r2_allocation.lock'
    stream = file.open('a+b')
    try:
        if os.name == 'nt':
            import msvcrt
            if stream.tell() == 0:stream.write(b'0'); stream.flush()
            stream.seek(0)
            try:msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
            except OSError as error:raise RuntimeError('Another R2 process is auditing/claiming seed ownership; retry later.') from error
        else:
            import fcntl
            try:fcntl.flock(stream.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError as error:raise RuntimeError('Another R2 process is auditing/claiming seed ownership; retry later.') from error
        yield
    finally:stream.close()


def source_and_config_check(config, *, frozen=False):
    require(isinstance(config,dict) and config.get('kind') == 'strategic_r2_phase3_bo'
        and config.get('router_variant') in ('gfa','ga'), 'R1/unknown run configuration is not an R2 checkpoint owner.')
    variant = config['router_variant']; spec = parameter_spec(variant)
    require(config['kind'] == 'strategic_r2_phase3_bo' and config['schema'] == spec['schema']
        and config['parameter_spec'] == spec, 'Wrong R2 schema/variant/parameter contract.')
    require(config['market'] == r.MARKET and config['architecture'] == r.ARCHITECTURE and config['signal_schema'] == r.signal_schema(), 'Wrong native market/features.')
    require(config['expert_order'] == list(EXPERT_ORDER) and config['fusion'] == FUSION
        and config['selection_method'] == SELECTION_METHOD and config['controls'] == list(CONTROLS), 'Wrong R2 fusion/selection contract.')
    require(config['final_test_run'] is False and config['normalizer_refitted'] is False
        and config['privileged_router_inputs'] == [] and config['confirmation_is_selection_data'] is True, 'Invalid scientific status.')
    require(config['seed_blocks'] == make_blocks(*(config['seed_blocks'][role]['start'] for role in ('bo_validation','bo_confirmation','final_test_reserved'))), 'Wrong seed roles.')
    if frozen:
        sources = config['source_sha256']
        expected = set(r.source_identity()) | set(legacy.PHASE2_SOURCES) | set(SOURCES)
        r.verify_frozen_sources({name: digest for name, digest in sources.items() if name != HISTORICAL_HANDOFF},
                                expected - {'regimemoe/common/paths.py'})
    else:
        require(config['source_sha256'] == source_identity(), 'Active R2 source identity mismatch.')
    require(config['mode'] in ('research','pipeline_check') and 2 <= config['n_initial'] <= config['n_trials'] <= 9999
        and 1 <= config['top_k'] <= config['n_trials'] and 1 <= config['episodes_per_trial'] <= 10000
        and 1 <= config['confirmation_episodes'] <= 10000 and config['bo_candidates'] > 0, 'Invalid BO budget.')
    require(config['bootstrap_replicates'] >= 10000 and config['reward_std_ddof'] == 1
        and config['trace_episodes_per_evaluation'] == 2 and config['batch_episodes'] == 64, 'Invalid statistical/collection contract.')
    require(config['ei_xi'] == .01 and config['gp_alpha'] == 1e-6 and config['n_initial_includes_neutral'] is True
        and config['trial0'] == 'neutral_reference' and config['deterministic'] is True and config['worker_change_on_resume'] == 'rejected',
        'Wrong BO/inference/resume specification.')
    require(config['collector_backend'] == 'CpuMarketPool/strategic_router_r1_common/natural_strategic'
        and config['score_dtype'] == 'float64' and config['fusion_dtype'] == 'float32', 'Wrong native collector/numerical protocol.')


def initial_rng(config):return legacy.plain(np.random.default_rng(config['bo_seed']+700000).bit_generator.state)


def propose(records, state, config):
    require(all(v.get('kind') == 'r2_bo_validation_result' and v.get('role') == 'bo_validation' and v.get('trial') == i
        and v['evaluation']['policy'] == 'R2_candidate' for i,v in enumerate(records)), 'Only new R2 validation prefix can enter GP.')
    variant = config['router_variant']; spec = parameter_spec(variant)
    lower = np.array(spec['lower']); upper = np.array(spec['upper']); dimension = len(lower)
    rng = np.random.default_rng(0); rng.bit_generator.state = copy.deepcopy(state)
    gp_state = None; messages = []; index = len(records)
    if index == 0:requested = np.array(spec['neutral']); origin = 'neutral_reference'
    elif index < config['n_initial']:requested = rng.uniform(lower, upper); origin = 'uniform_initial'
    else:
        from scipy.stats import norm
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
        xs = (np.array([v['evaluation']['requested_parameters'] for v in records])-lower)/(upper-lower)
        ys = np.array([v['summary']['mean_reward'] for v in records])
        require(np.isfinite(xs).all() and np.isfinite(ys).all(), 'Invalid committed GP population.')
        kernel = ConstantKernel(1., (.01,100))*Matern(np.ones(dimension), (.05,10), nu=2.5)+WhiteKernel(.01, (1e-6,1))
        gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True, random_state=config['bo_seed'], alpha=config['gp_alpha'])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always'); gp.fit(xs, ys)
        messages = [str(w.message) for w in caught]
        candidates = rng.uniform(0., 1., size=(config['bo_candidates'], dimension)); mean, sd = gp.predict(candidates, return_std=True)
        improvement = mean-max(ys)-config['ei_xi']; z = improvement/np.maximum(sd, 1e-12)
        ei = improvement*norm.cdf(z)+sd*norm.pdf(z); ei[sd < 1e-12] = 0.
        require(np.isfinite(ei).all(), 'Nonfinite expected improvement.')
        chosen = int(np.argmax(ei)); requested = lower+candidates[chosen]*(upper-lower); origin = 'GP_expected_improvement'
        gp_state = dict(x_normalized=xs.tolist(), rewards=ys.tolist(), kernel=str(gp.kernel_), kernel_log_theta=gp.kernel_.theta.tolist(),
            selected_candidate_index=chosen, selected_ei=float(ei[chosen]), candidate_set_sha256=r.fingerprint(candidates.tolist()))
    return dict(evaluation=evaluation('R2_candidate', config, requested), origin=origin,
        bo_rng_before=legacy.plain(state), bo_rng_after=legacy.plain(rng.bit_generator.state), fitted_gp=gp_state, gp_warnings=messages)


def replay_proposals(records, config):
    state = initial_rng(config); prefix = []
    for record in records:
        expected = propose(prefix, state, config)
        require(record['proposal'] == expected and record['evaluation'] == expected['evaluation'], 'R2 deterministic proposal replay mismatch.')
        prefix.append(record); state = expected['bo_rng_after']
    return state


def evaluation(policy, config, requested=None):
    require(policy in ('R2_candidate',) + CONTROLS, 'Unknown evaluation policy.')
    if policy in ('R2_candidate', 'R2_neutral'):
        values = parameter_spec(config['router_variant'])['neutral'] if policy == 'R2_neutral' else requested
        return dict(policy=policy, schema=config['schema'], requested_parameters=list(map(float, validate_parameters(values, config['router_variant']))),
            applied_parameters=applied_parameters(values, config['router_variant']))
    if policy == 'G':return dict(policy=policy, schema='frozen_selected_generalist', requested_parameters=None, applied_parameters=None)
    return dict(policy=policy, schema=r.SCHEMA_ID, requested_parameters=config['r1_reference_parameters']['requested_parameters'],
        applied_parameters=config['r1_reference_parameters']['applied_parameters'])


def write_csv_new(path, rows, fields):
    stream = io.StringIO(newline=''); writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
    for row in rows:writer.writerow({k: json.dumps(row[k], allow_nan=False) if k in VECTOR_FIELDS else row[k] for k in fields})
    r.write_bytes_new(path, stream.getvalue().encode('utf-8'))


def read_decisions(path):
    with Path(path).open(newline='', encoding='utf-8') as stream:
        reader = csv.DictReader(stream); require(reader.fieldnames == list(DECISION_FIELDS), 'Wrong decision CSV schema.'); rows = []
        for row in reader:
            require(None not in row and all(v is not None for v in row.values()), 'Truncated decision row.')
            rows.append({k: json.loads(row[k]) if k in VECTOR_FIELDS else row[k] if k == 'native_direction'
                else int(row[k]) if k == 'seed' else float(row[k]) for k in DECISION_FIELDS})
    return rows


def reference_weights(z, config, ev):
    if ev['policy'] in ('R2_candidate', 'R2_neutral'):return numpy_routing(z, ev['applied_parameters'], config['router_variant'])
    if ev['policy'] == 'G':return np.tile([0.,1.,0.], (len(z),1)), None, None
    p = np.array(ev['applied_parameters']); alpha = np.exp(p[:3]-max(p[:3])); alpha /= alpha.sum()
    mf = np.exp(-np.logaddexp(0., -(z-p[3:6])/p[6:])); ma = np.exp(-np.logaddexp(0., -(-z-p[3:6])/p[6:]))
    ef = (mf*alpha).sum(-1); ea = (ma*alpha).sum(-1); eg = 1-np.abs(ef-ea)
    evidence = np.stack((ef,eg,ea), axis=-1)
    return evidence/evidence.sum(-1,keepdims=True), None, None


def validate_decisions(decisions, episodes, config, ev):
    require(bool(decisions), 'No decision evidence.'); by_seed = {v['seed']:v for v in episodes}; grouped = {seed:[] for seed in by_seed}; seen = set()
    moments = config['frozen_normalizer']; mean = np.array(moments['mean']); std = np.array(moments['std'])
    for row in decisions:
        seed = row['seed']; time = row['time']; key = (seed,time)
        require(seed in grouped and key not in seen and row['native_direction'] == by_seed[seed]['native_direction'], 'Decision seed/direction/duplicate mismatch.')
        require(all(math.isfinite(row[k]) for k in ('time','inventory_before','inventory_after','step_reward')), 'Nonfinite decision scalar.')
        raw = np.array(row['raw_signals']); z = np.array(row['normalized_signals']); w = np.array(row['weights'])
        require(raw.shape == z.shape == w.shape == (3,) and np.isfinite([raw,z,w]).all() and -1-1e-6 <= raw[0] <= 1+1e-6, 'Invalid decision signals.')
        require((w >= 0).all() and abs(w.sum()-1) < 1e-6, 'Invalid routing simplex.')
        np.testing.assert_allclose(z, (raw-mean)/std, atol=5e-6, rtol=1e-5)
        expected, scores, logits = reference_weights(z[None,:], config, ev)
        np.testing.assert_allclose(w, expected[0], atol=5e-6, rtol=1e-5)
        if scores is None:require(row['scores'] is None and row['logits'] is None, 'Invented R2 logits for a non-R2 control.')
        else:
            np.testing.assert_allclose(row['scores'], scores[0], atol=1e-6, rtol=1e-8)
            np.testing.assert_allclose(row['logits'], logits[0], atol=1e-6, rtol=1e-8)
        inventory = row['inventory_before']; after = row['inventory_after']
        require(0 < inventory <= 20 and int(inventory) == inventory and 0 <= after <= inventory and int(after) == after, 'Invalid native inventory path.')
        for action_field, target_field in (('action','target_lots'), ('generalist_action','G_target_lots')):
            action = np.asarray(row[action_field], dtype=np.float32)
            require(action.shape == (7,) and row[target_field] == r.rounded_lots(action, inventory), 'Invalid native target allocation replica.')
        if time == 0:require(raw[2] == 0., 'Cumulative reset change must be zero.')
        seen.add(key); grouped[seed].append(row)
    for seed, group in grouped.items():
        group.sort(key=lambda v:v['time']); episode = by_seed[seed]
        require([v['time'] for v in group] == [15.*i for i in range(episode['steps'])], 'Missing/extra native decisions.')
        require(group[0]['inventory_before'] == 20 and group[-1]['inventory_after'] == 0, 'Incomplete decision inventory evidence.')
        require(all(b['inventory_before'] == a['inventory_after'] for a,b in zip(group,group[1:])), 'Broken inventory path.')
        require(math.isclose(sum(v['step_reward'] for v in group), episode['reward'], abs_tol=1e-8, rel_tol=0), 'Decision rewards differ from terminal native reward.')
        w = np.array([v['weights'] for v in group]); actions = np.array([v['action'] for v in group], dtype=np.float32)
        np.testing.assert_allclose(w.mean(0), [episode[k] for k in ('wF_mean','wG_mean','wA_mean')], atol=5e-6, rtol=0)
        np.testing.assert_allclose([actions[:,0].mean(),actions[:,1:6].sum(1).mean(),actions[:,6].mean()],
            [episode[k] for k in ('action_market_mean','action_limit_mean','action_inactive_mean')], atol=5e-6, rtol=0)
    return grouped


def distribution(x):
    x = np.asarray(x, dtype=float)
    return dict(mean=x.mean(0).tolist(), std_population=x.std(0).tolist(),
        quantiles=np.quantile(x,[0,.05,.25,.5,.75,.95,1],axis=0).tolist(), quantile_levels=[0,.05,.25,.5,.75,.95,1])


def routing_diagnostics(decisions, config):
    def describe(group):
        if not group:return dict(episodes=0, decisions=0, status='unavailable_empty_subset')
        w = np.array([v['weights'] for v in group]); raw = np.array([v['raw_signals'] for v in group]); z = np.array([v['normalized_signals'] for v in group])
        entropy = -(w*np.log(np.maximum(w,1e-300))).sum(1); maximum = w.max(1); maximum_mask = w == maximum[:,None]
        unique = maximum_mask.sum(1) == 1; index = w.argmax(1); ids = sorted({v['seed'] for v in group})
        episode_weights = np.array([np.mean([v['weights'] for v in group if v['seed'] == seed],axis=0) for seed in ids])
        action = np.array([v['action'] for v in group]); g_action = np.array([v['generalist_action'] for v in group])
        target = np.array([v['target_lots'] for v in group]); g_target = np.array([v['G_target_lots'] for v in group])
        scores = None if group[0]['scores'] is None else distribution([v['scores'] for v in group])
        logits = None if group[0]['logits'] is None else distribution([v['logits'] for v in group])
        return dict(episodes=len(ids), decisions=len(group), weights=distribution(w), episode_mean_weights=distribution(episode_weights),
            entropy=distribution(entropy), normalized_entropy_mean=float(entropy.mean()/math.log(3)),
            argmax_fraction_first_tie={n:float((index==i).mean()) for i,n in enumerate(EXPERT_ORDER)},
            unique_max_fraction={n:float(((index==i)&unique).mean()) for i,n in enumerate(EXPERT_ORDER)},
            argmax_tie_fraction=float((~unique).mean()), collapse_fraction=float((maximum>=config['collapse_threshold']).mean()),
            collapse_by_expert={n:float(((maximum>=config['collapse_threshold'])&(index==i)).mean()) for i,n in enumerate(EXPERT_ORDER)},
            raw_signals=distribution(raw), normalized_signals=distribution(z), scores=scores, logits=logits,
            action=distribution(action), target_lots=distribution(target),
            target_histograms=[np.bincount(target[:,i],minlength=21).tolist() for i in range(7)],
            L1_action_difference_G=distribution(np.abs(action-g_action).sum(1)),
            target_lot_agreement_G=float((target==g_target).all(1).mean()),
            target_lot_L1_difference_G=distribution(np.abs(target-g_target).sum(1)))
    return dict(schema=config['schema'], expert_order=list(EXPERT_ORDER), feature_names=list(r.FEATURE_NAMES),
        score_order=config['parameter_spec']['score_order'], all_decisions=describe(decisions),
        by_native_direction={d:describe([v for v in decisions if v['native_direction']==d]) for d in ('buy','sell')},
        by_decision_time={str(t):describe([v for v in decisions if v['time']==t]) for t in sorted({v['time'] for v in decisions})},
        argmax_tie_rule='First F,G,A for argmax_fraction_first_tie; unique_max_fraction excludes ties. Neutral equal weights are ties, not F preference.',
        entropy_normalization='Nats; normalized_entropy_mean divides by log(3) for fixed F,G,A output. GA maximum is log(2)/log(3).',
        interpretation='Full saved decision population; correlated decisions/survivor denominators; target lots are native replicas, not fills/counterfactual rewards.')


def validate_result(owner, record, expected, config):
    for key,value in expected.items():require(record.get(key) == value, 'R2 result provenance mismatch: '+key)
    require(record['config_sha256'] == r.fingerprint(config) and record['frozen_identity'] == config['frozen_identity']
        and record['r1_reference'] == config['r1_reference'], 'R2 result frozen/config identity mismatch.')
    for key in RESULT_FILES:
        file = legacy.inside(owner,record[key]); require(r.hash_file(file) == record[key+'_sha256'], 'Changed committed R2 artifact: '+key)
    spec = legacy.read_sealed(legacy.inside(owner,record['attempt_proposal']))
    require(spec == record['attempt_spec'] and spec['evaluation'] == record['evaluation'], 'Changed attempt/candidate identity.')
    require(spec['config_sha256'] == record['config_sha256'] and spec['frozen_identity'] == record['frozen_identity']
        and spec['r1_reference'] == record['r1_reference'], 'Wrong attempt frozen/config provenance.')
    for key,value in spec['descriptor'].items():require(record.get(key) == value, 'Wrong attempt descriptor: '+key)
    ev = record['evaluation']; require(ev == evaluation(ev['policy'],config,ev['requested_parameters']), 'Wrong applied parameters/schema.')
    role = record['role']; seeds = role_seeds(config,role)
    episodes = legacy.read_episode_csv(legacy.inside(owner,record['episode_csv']),seeds)
    require(record['summary'] == legacy.summary(episodes) and record['native_execution_errors'] == [], 'Changed rewards/summary or failed execution.')
    decisions = read_decisions(legacy.inside(owner,record['decisions_csv'])); validate_decisions(decisions,episodes,config,ev)
    diagnostic = r.read_json(legacy.inside(owner,record['routing_diagnostics']))
    require(diagnostic == routing_diagnostics(decisions,config), 'Changed full-population routing sufficient statistics.')
    trace = r.read_json(legacy.inside(owner,record['routing_trace'])); prefix = seeds[:config['trace_episodes_per_evaluation']]
    require(trace['predeclared_seeds'] == prefix, 'Wrong detailed trace subset.')
    full = {(v['seed'],v['time']):v for v in decisions if v['seed'] in prefix}
    require(len(trace['decisions']) == len(full) and {(v['seed'],v['time']) for v in trace['decisions']} == set(full), 'Incomplete/duplicate trace subset.')
    for entry in trace['decisions']:
        require({k:entry[k] for k in DECISION_FIELDS} == full[(entry['seed'],entry['time'])], 'Detailed trace differs from full decision evidence.')
        experts = entry['trace_expert_actions']
        if experts is None:require(ev['policy'] == 'G', 'Missing saved expert actions for fused policy.')
        else:
            experts = np.asarray(experts,dtype=np.float32); weights = np.asarray(entry['weights'],dtype=np.float32)
            require(experts.shape == (3,7) and np.isfinite(experts).all() and (experts >= 0).all(), 'Invalid traced F,G,A actions.')
            np.testing.assert_allclose(experts.sum(1),np.ones(3),atol=1e-6,rtol=0)
            np.testing.assert_allclose(entry['action'],(weights[:,None]*experts).sum(0),atol=5e-6,rtol=1e-5)
            np.testing.assert_allclose(entry['generalist_action'],experts[1],atol=1e-7,rtol=0)
    return episodes


def read_trials(owner, config):
    owner = Path(owner); records = []; previous = r.fingerprint(config); missing = False
    for index in range(config['n_trials']):
        file = owner/'trials'/f'trial_{index:04d}'/'result.json'
        if not file.exists():missing = True; continue
        require(not missing, 'Gap in committed R2 trial ledger.'); record = legacy.read_sealed(file)
        validate_result(owner,record,dict(kind='r2_bo_validation_result',role='bo_validation',trial=index,
            previous_result_sha256=previous,manifest_sha256=r.hash_file(owner/'validation_seed_manifest.json')),config)
        require(record['evaluation']['policy'] == 'R2_candidate', 'A control cannot be a BO objective.')
        require(record['proposal']['evaluation'] == record['evaluation'] and record['attempt_spec']['proposal'] == record['proposal'], 'Proposal/result changed.')
        require(record['proposal']['bo_rng_before'] == (records[-1]['proposal']['bo_rng_after'] if records else initial_rng(config)), 'Broken R2 proposal RNG chain.')
        records.append(record); previous = r.fingerprint(record)
    for file in (owner/'trials').glob('trial_*/result.json'):
        require(file.parent.name in {f'trial_{i:04d}' for i in range(config['n_trials'])}, 'R2 ledger exceeds budget.')
    return records


def snapshot_value(config, records):
    return dict(kind='r2_optimizer_state', config_sha256=r.fingerprint(config), completed_trials=len(records),
        result_sha256=[r.fingerprint(v) for v in records], bo_rng_state=records[-1]['proposal']['bo_rng_after'] if records else initial_rng(config))


def optimizer_snapshot(owner,config,records):
    value = snapshot_value(config,records); file = Path(owner)/'optimizer_state'/f'state_{len(records):04d}.json'
    if file.exists():require(legacy.read_sealed(file) == value, 'R2 snapshot changed.')
    else:legacy.write_sealed(file,value)


def validate_snapshots(owner, config, records):
    for file in sorted((Path(owner)/'optimizer_state').glob('state_*.json')):
        value = legacy.read_sealed(file); n = value['completed_trials']
        require(type(n) is int and 0 <= n <= len(records) and file.name == f'state_{n:04d}.json'
            and value == snapshot_value(config,records[:n]), 'Invalid R2 optimizer snapshot prefix.')


def aligned_rows(candidates, seeds):
    result = {name:legacy.validate_rows(rows,seeds) for name,rows in candidates.items()}
    require('G' in result, 'Missing G comparison control.')
    for i,seed in enumerate(seeds):
        direction = result['G'][i]['native_direction']
        for name,rows in result.items():require(rows[i]['native_direction'] == direction, f'Native direction mismatch for {name}, seed{seed}.')
    return result


def paired_statistics(candidate, control, config, label):
    seeds = role_seeds(config,'bo_confirmation'); joined = aligned_rows({'G':control,'candidate':candidate},seeds)
    result = {}; seed_base = config['bootstrap_seed']
    for scope in ('ALL','BUY','SELL'):
        pairs = [(x,y) for x,y in zip(joined['candidate'],joined['G']) if scope == 'ALL' or x['native_direction'] == scope.lower()]
        if not pairs:result[scope] = dict(n=0,status='unavailable_empty_subset'); continue
        delta = np.array([x['reward']-y['reward'] for x,y in pairs]); n = len(delta)
        seed = int(r.fingerprint(dict(seed=seed_base,label=label,scope=scope))[:16],16); rng = np.random.default_rng(seed); means = []
        for first in range(0,config['bootstrap_replicates'],128):
            count = min(128,config['bootstrap_replicates']-first); means.extend(delta[rng.integers(n,size=(count,n))].mean(1).tolist())
        tol = config['reward_tie_tolerance']; tail = max(1,math.ceil(.05*n))
        result[scope] = dict(n=n, mean_difference=float(delta.mean()), median_difference=float(np.median(delta)),
            std_difference=float(delta.std(ddof=1)) if n>1 else None, standard_error=float(delta.std(ddof=1)/math.sqrt(n)) if n>1 else None,
            ci95=np.quantile(means,[.025,.975]).tolist(), win_rate=float((delta>tol).mean()), loss_rate=float((delta<-tol).mean()),
            tie_rate=float((np.abs(delta)<=tol).mean()), difference_quantiles=distribution(delta),
            worst_five_percent_mean=float(np.sort(delta)[:tail].mean()), worst_observed_difference=float(delta.min()),
            bootstrap_seed=seed, bootstrap_replicates=config['bootstrap_replicates'],
            caveat='Descriptive paired episode bootstrap on top-k confirmation selection data; not a final-test significance claim.')
    return result


def manifest(config,role):
    value = dict(schema=config['schema'],role=role,config_sha256=r.fingerprint(config),candidate_block=config['seed_blocks'][role],
        population=config['population'],mode=config['mode'],global_history='unverified')
    if role == 'final_test_reserved':value.update(executable=False,purpose='Reservation only; Phase3 optimization has no final-test API.')
    else:value.update(seeds=role_seeds(config,role),evidence_type='selected_manifest')
    return value


def verify_manifests(owner,config):
    for name,role in MANIFESTS.items():require(r.read_json(Path(owner)/name) == manifest(config,role), 'Changed R2 seed manifest: '+name)
    audit = r.read_json(Path(owner)/'seed_provenance.json'); r.training.audit_tools.require_clean_audit(audit)
    require(set(audit['candidates']) == set(config['seed_blocks']), 'Incomplete seed preflight roles.')
    for role,block in config['seed_blocks'].items():
        item = audit['candidates'][role]
        require(item['seed_start'] == block['start'] and item['seed_end'] == block['start']+block['capacity']-1, 'Seed preflight extent changed.')
    expected = dict(owner=str(Path(owner).resolve()),seed_blocks=config['seed_blocks'],schema=config['schema'],
        router_variant=config['router_variant'],global_history='unverified',final_test_run=False)
    require(r.read_json(Path(owner)/'seed_reservations.json') == expected, 'Changed R2 ownership reservation.')


def confirmation_plan(owner, config, records):
    top = legacy.top_candidates(records,config['top_k'])
    return dict(config_sha256=r.fingerprint(config),trials=[v['trial'] for v in top],
        validation_result_sha256=[r.fingerprint(v) for v in top],confirmation_manifest_sha256=r.hash_file(Path(owner)/'confirmation_seed_manifest.json'))


def selected_metadata(config, records, selected, plan):
    return dict(kind='strategic_r2_selected_router',schema=config['schema'],format_version=1,
        router_variant=config['router_variant'],parameter_spec=config['parameter_spec'],signal_schema=r.signal_schema(),
        market=r.MARKET,architecture=r.ARCHITECTURE,expert_order=list(EXPERT_ORDER),fusion=FUSION,
        frozen_identity=config['frozen_identity'],r1_reference=config['r1_reference'],frozen_normalizer=config['frozen_normalizer'],
        config_sha256=r.fingerprint(config),source_sha256=config['source_sha256'],selected_bo_trial=selected['trial'],
        evaluation=selected['evaluation'],selection_method=SELECTION_METHOD,confirmation_plan_sha256=r.fingerprint(plan),
        validation_result_sha256=r.fingerprint(records[selected['trial']]),confirmation_result_sha256=r.fingerprint(selected),
        validation_summary=records[selected['trial']]['summary'],confirmation_summary=selected['summary'],
        mode=config['mode'],bo_optimized=config['mode']=='research',final_test_run=False,final_evaluated=False,normalizer_refitted=False)


def read_selection_evidence(owner,config):
    records = read_trials(owner,config); require(len(records) == config['n_trials'], 'R2 BO incomplete.')
    validate_snapshots(owner,config,records); verify_manifests(owner,config)
    plan = legacy.read_sealed(Path(owner)/'confirmation_plan.json')
    require(plan == confirmation_plan(owner,config,records), 'Changed R2 top-k confirmation ranking.')
    confirmations = []; all_rows = {}
    for rank,trial in enumerate(plan['trials']):
        record = legacy.read_sealed(Path(owner)/'confirmation'/f'rank_{rank:02d}'/'result.json')
        rows = validate_result(owner,record,dict(kind='r2_confirmation_result',role='bo_confirmation',rank=rank,trial=trial,
            manifest_sha256=r.hash_file(Path(owner)/'confirmation_seed_manifest.json')),config)
        require(record['evaluation'] == records[trial]['evaluation'], 'Confirmation candidate parameters changed.')
        confirmations.append(record); all_rows[f'trial_{trial}'] = rows
    controls = {}
    for label in CONTROLS:
        record = legacy.read_sealed(Path(owner)/'controls'/label/'result.json')
        rows = validate_result(owner,record,dict(kind='r2_confirmation_control',role='bo_confirmation',control=label,
            manifest_sha256=r.hash_file(Path(owner)/'confirmation_seed_manifest.json')),config)
        require(record['evaluation'] == evaluation(label,config), 'Wrong comparison control.')
        controls[label] = record; all_rows[label] = rows
    aligned_rows(all_rows,role_seeds(config,'bo_confirmation'))
    return records,confirmations,controls,plan,all_rows


def load_selected(owner, phase1_dir=None, phase2_dir=None, device='cpu'):
    """Strict R2 loader. Never proposes/fits GP or launches native episodes."""
    owner = Path(owner).resolve(); run = legacy.read_sealed(owner/'run_config.json'); config = run['config']
    require(run['config_sha256'] == r.fingerprint(config), 'Changed R2 run config checksum.'); source_and_config_check(config, frozen=True)
    recorded_p1, recorded_p2 = map(recorded_location, (config['phase1_dir'], config['phase2_dir']))
    p1 = recorded_p1 if phase1_dir is None else Path(phase1_dir).resolve()
    p2 = recorded_p2 if phase2_dir is None else Path(phase2_dir).resolve()
    require(p1 == recorded_p1 and p2 == recorded_p2, 'Wrong frozen input owner paths.')
    frozen = load_frozen_inputs(p1,p2,device)
    recorded_reference = dict(config['r1_reference'], phase2_dir=str(p2))
    require(recorded_location(config['r1_reference']['phase2_dir']) == p2
        and frozen.bundle.identity == config['frozen_identity'] and frozen.reference == recorded_reference,
        'Wrong R2 expert/calibration/R1 identities.')
    require(config['r1_reference_parameters'] == {k:frozen.r1_metadata[k] for k in ('requested_parameters','applied_parameters')}, 'R1 reference parameters changed.')
    normal = frozen.bundle.normalizer
    actual = dict(mean=normal.mean.cpu().tolist(),std=normal.std.cpu().tolist(),signs=normal.signs.cpu().tolist(),count=int(normal.count))
    require(actual == config['frozen_normalizer'], 'R2 frozen normalization provenance mismatch.')
    records,confirmations,controls,plan,_ = read_selection_evidence(owner,config); chosen = legacy.choose_confirmation(confirmations)
    done = legacy.read_sealed(owner/'complete.json')
    expected_done = dict(kind='strategic_r2_phase3_complete',config_sha256=r.fingerprint(config),selected_trial=chosen['trial'],
        selected_checkpoint_sha256=r.hash_file(owner/'selected_router.pt'),validation_results=[r.fingerprint(v) for v in records],
        confirmation_results=[r.fingerprint(v) for v in confirmations],control_results={k:r.fingerprint(v) for k,v in controls.items()},
        report_sha256=r.hash_file(owner/'PHASE3_R2_RESULTS.json'),report_markdown_sha256=r.hash_file(owner/'PHASE3_R2_RESULTS.md'),
        frozen_identity=frozen.bundle.identity,r1_reference=config['r1_reference'],final_test_run=False)
    require(done == expected_done, 'R2 completion evidence changed.')
    report = legacy.read_sealed(owner/'PHASE3_R2_RESULTS.json')
    require(report['selected_trial'] == chosen['trial'] and report['selection_method'] == SELECTION_METHOD
        and report['selected_evaluation'] == chosen['evaluation'] and report['confirmation_summary'] == chosen['summary']
        and report['validation_summary'] == records[chosen['trial']]['summary']
        and report['confirmation_controls'] == {k:v['summary'] for k,v in controls.items()}
        and report['config_sha256'] == r.fingerprint(config) and report['source_sha256'] == config['source_sha256']
        and report['frozen_identity'] == frozen.bundle.identity and report['r1_reference'] == config['r1_reference']
        and report['normalizer_refitted'] is False and report['final_test_run'] is False, 'Wrong selected R2 report.')
    expected_diagnostics = dict(controls, selected=chosen)
    require(report['routing_diagnostics'] == {name:r.read_json(legacy.inside(owner,v['routing_diagnostics'])) for name,v in expected_diagnostics.items()},
        'Report routing statistics differ from authoritative decision evidence.')
    payload = torch.load(owner/'selected_router.pt',map_location='cpu',weights_only=True)
    require(set(payload) == {'metadata','metadata_sha256','router_state_dict'}, 'R1/malformed optimized R2 checkpoint.')
    metadata = selected_metadata(config,records,chosen,plan)
    require(payload['metadata'] == metadata and payload['metadata_sha256'] == r.fingerprint(metadata), 'R2 checkpoint metadata/provenance mismatch.')
    policy = R2Policy(frozen,config['router_variant']); policy.set_parameters(chosen['evaluation']['requested_parameters'])
    expected_state = policy.router.state_dict(); state = payload['router_state_dict']
    require(set(state) == set(expected_state) and all(isinstance(state[k],torch.Tensor) and state[k].dtype == expected_state[k].dtype
        and state[k].shape == expected_state[k].shape and torch.equal(state[k].cpu(),expected_state[k].cpu()) for k in state), 'Wrong R2 Router buffers.')
    policy.router.load_state_dict(state,strict=True); policy.guard(files=True)
    return policy,metadata

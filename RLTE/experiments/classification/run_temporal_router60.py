"""Staged Strategic60 Phase 1 pipeline. Research stages are explicit opt-ins."""
from __future__ import annotations

from regimemoe.common.paths import new_run_owner, recorded_location, source_path, verify_recorded_files

import argparse
from importlib.metadata import version
import io
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from experiments.ablations import evaluate_strategic60_selector_ablation as old
from regimemoe.routing.static import strategic60_selector_common as c
from regimemoe.routing.temporal import temporal_router60 as t


SCHEMA = 'strategic60_temporal_router_phase1_v1'
RUNS = c.ROOT / 'regime_market_runs'
PREFIX = 'strategic60_temporal_router_phase1_'
SPLITS = ('train', 'development', 'evaluation')
CAPACITY = 10_000
RESEARCH_STARTS = (3_180_000_000, 3_190_000_000, 3_200_000_000)
SMOKE_STARTS = (3_210_000_000, 3_220_000_000, 3_230_000_000)
RESEARCH_COUNTS = (512, 128, 512)
SMOKE_COUNTS = (12, 4, 3)
EVALUATION_PREFIX = 'strategic60_temporal_router_evaluation_'
EVALUATION_SMOKE_COUNT = 8


def seed_plan(smoke=False, overrides=(None, None, None)):
    defaults = SMOKE_STARTS if smoke else RESEARCH_STARTS
    counts = SMOKE_COUNTS if smoke else RESEARCH_COUNTS
    plan = {split: dict(start=default if override is None else override, capacity=CAPACITY, count=count)
            for split, default, override, count in zip(SPLITS, defaults, overrides, counts)}
    validate_plan(plan, smoke)
    return plan


def validate_plan(plan, smoke):
    counts = SMOKE_COUNTS if smoke else RESEARCH_COUNTS
    c.require(set(plan) == set(SPLITS), 'Missing or unknown seed split.')
    # Protect the entire previous reservations, including their unused tails.
    other_defaults = RESEARCH_STARTS if smoke else SMOKE_STARTS
    protected = [(s, s + CAPACITY) for s in (3_040_000_000, 3_050_000_000, 3_160_000_000,
                                            3_170_000_000, *other_defaults)]
    for split, count in zip(SPLITS, counts):
        block = plan[split]
        start = block['start']
        end = start + CAPACITY
        c.require(block == dict(start=start, capacity=CAPACITY, count=count) and type(start) is int
                  and 0 <= start < end <= 2**32, 'Invalid seed capacity or fixed sample count.')
        c.require(all(end <= a or b <= start for a, b in protected), f'Overlapping seed reservation for {split}.')
        protected.append((start, end))


def seeds_for(plan, split):
    block = plan[split]
    return list(range(block['start'], block['start'] + block['count']))


def source_hashes():
    return dict(c.source_identity(), **{name: c.sha(source_path(name)) for name in (
        'evaluate_strategic60_selector_ablation.py', 'temporal_router60.py', 'run_temporal_router60.py')})


def classifier_runtime():
    return dict(numpy=np.__version__, scikit_learn=version('scikit-learn'))


def input_guard(config, provider=None, *, frozen=False):
    c.require(classifier_runtime() == config['classifier_runtime'], 'Classifier runtime changed.')
    if frozen:
        sources = set(source_hashes())
        expected = sources - {'regimemoe/common/paths.py'}
        c.require(expected <= set(config['source_sha256']) <= sources,
                  'Temporal classifier source provenance incomplete.')
        verify_recorded_files(config['source_sha256'], c.sha)
    else:
        c.require(source_hashes() == config['source_sha256'],
                  'Active source changed. Preserve this run and use a fresh owner.')
    for expert, digest in c.EXPERT_SHA.items():
        c.require(c.sha(c.ROOT / c.EXPERT_PATHS[expert]) == digest == config['experts'][expert]['file_sha256'],
                  'Frozen expert identity changed.')
    for name, key in (('classifier.json', 'classifier_sha256'), ('normalizer.json', 'normalizer_sha256'),
                      ('complete.json', 'complete_sha256'), ('seed_manifest.json', 'seed_manifest_sha256')):
        c.require(c.sha(c.CLASSIFIER_OWNER / name) == config['old_classifier'][key], 'Frozen old selector input changed.')
    if provider is not None:
        c.require(provider.identity == config['experts'], 'Frozen expert state differs from registration.')
        provider.guard(files=True)


def load_old_classifier(provider):
    parent = c.load_classifier(c.CLASSIFIER_OWNER, provider)
    c.require(parent['config']['mode'] == 'research' and
              all(parent['identity'][key] == value for key, value in old.CLASSIFIER_PINS.items()),
              'Expected the pinned production Static-Old/Stepwise-Old classifier.')
    return parent


def manifest(config):
    plan = config['seed_plan']
    return dict(schema=SCHEMA, config_sha256=c.fingerprint(config), seed_blocks=plan,
                seeds={split: seeds_for(plan, split) for split in SPLITS}, global_history='unverified')


def reserve(owner, plan, smoke, provider, parent):
    from experiments.stationary import evaluate_regime_moe_specialists_v2 as auditor

    config = dict(schema=SCHEMA, mode='smoke' if smoke else 'research', market=c.MARKET,
        seed_plan=plan, source_sha256=source_hashes(), classifier_runtime=classifier_runtime(),
        experts=provider.identity, old_classifier=parent['identity'], feature_schema=t.feature_schema(),
        classifier=t.MODEL_SETTINGS, n_folds=2 if smoke else 5, std_floor=c.FLOOR,
        training_weights='Equal regime/source mass, equal episode mass within cells, equal valid step mass within each episode. Sum is number of unique fitting seeds.',
        thresholds=dict(A_at_or_below=.20, F_at_or_above=.60),
        hysteresis_candidates=list(t.HYSTERESIS_CANDIDATES),
        hysteresis_objective='Maximum mean native reward on development seeds. Break ties by fewer confirmations.',
        data_sources=list(t.SOURCES), evaluation_policies=list(t.POLICIES), bootstrap_replicates=old.BOOTSTRAP_REPLICATES)
    with c.OwnerLock(RUNS, '.strategic60_selector_allocation.lock'):
        c.require(not owner.exists(), 'A temporal seed owner already exists.')
        candidates = dict(plan)
        if smoke:
            candidates.update({f'research_{split}': block for split, block in seed_plan().items()})
        print('[preflight] auditing entire seed capacities against local history', flush=True)
        audit = auditor.audit_seed_history([c.ROOT], candidates)
        auditor.require_clean_audit(dict(audit, candidates={key: audit['candidates'][key] for key in plan}))
        input_guard(config, provider)
        owner.mkdir(exist_ok=False)
        c.write_json(owner / 'split_manifest.json', manifest(config))
        c.write_json(owner / 'seed_provenance.json', audit, sealed=False)
        c.write_json(owner / 'feature_schema.json', t.feature_schema())
        c.write_json(owner / 'config.json', dict(config=config, config_sha256=c.fingerprint(config),
            registration_artifacts={name: c.sha(owner / name) for name in (
                'split_manifest.json', 'seed_provenance.json', 'feature_schema.json')}))
        print(f'[preflight] {len(audit["inventory"])} files, {len(audit["coverage_gaps"])} coverage gaps, '
              'global_history=unverified', flush=True)
        if smoke:
            print('[preflight] research preview ' + ', '.join(
                f'{split}={audit["candidates"]["research_" + split]["local_status"]}' for split in SPLITS), flush=True)


def load_registration(owner, smoke, *, frozen=False):
    record = c.read_json(owner / 'config.json', sealed=True)
    config = record['config']
    c.require(config['schema'] == SCHEMA and config['mode'] == ('smoke' if smoke else 'research')
              and record['config_sha256'] == c.fingerprint(config) and config['feature_schema'] == t.feature_schema(),
              'Invalid temporal run registration.')
    validate_plan(config['seed_plan'], smoke)
    files = ('split_manifest.json', 'seed_provenance.json', 'feature_schema.json')
    c.require(record['registration_artifacts'] == {name: c.sha(owner / name) for name in files}
              and c.read_json(owner / 'split_manifest.json', sealed=True) == manifest(config), 'Seed registration changed.')
    audit = c.read_json(owner / 'seed_provenance.json')
    for split, block in config['seed_plan'].items():
        entry = audit['candidates'][split]
        c.require(entry['seed_start'] == block['start'] and entry['capacity'] == block['capacity']
                  and entry['seed_end'] == block['start'] + block['capacity'] - 1 and not entry['overlaps'],
                  'Registered capacity lacks a clean audit.')
    input_guard(config, frozen=frozen)
    return config


def completed_stage(owner, config, stage, required, inputs):
    directory = owner / stage
    receipt = c.read_json(directory / 'complete.json', sealed=True)
    files = receipt['artifact_sha256']
    c.require(receipt['schema'] == SCHEMA and receipt['stage'] == stage and receipt['inputs'] == inputs
              and receipt['config_sha256'] == c.fingerprint(config) and set(required) <= files.keys(),
              'Stage receipt/config mismatch.')
    for name, digest in files.items():
        c.require(Path(name).name == name and c.sha(c.inside(directory, name)) == digest, 'Committed stage artifact changed.')
    return c.sha(directory / 'complete.json')


def publish_stage(owner, config, stage, inputs, produce):
    """Publish a full stage once, while the owner lock is held."""
    destination = owner / stage
    c.require(not destination.exists(), f'Stage already published: {destination}')
    with TemporaryDirectory(dir=owner, prefix=f'.{stage}-') as temporary:
        directory = Path(temporary)
        produce(directory)
        receipt = dict(schema=SCHEMA, stage=stage, config_sha256=c.fingerprint(config), inputs=inputs,
                       artifact_sha256={p.name: c.sha(p) for p in sorted(directory.iterdir())})
        c.write_json(directory / 'complete.json', receipt)
        os.rename(directory, destination)


def native_run(provider, seeds, policies, workers, label, *, parent=None, model=None,
               confirmations=None, capture=False, smoke=False):
    pool = c.NativePool(workers)
    episodes = []
    options = dict(frozen_old=None if parent is None else parent['classifier'], temporal=model,
                   confirmations=confirmations, capture_observations=capture, probe_native=smoke)
    try:
        for start in range(0, len(seeds), 8):
            batch = seeds[start:start + 8]
            for policy in policies:
                episodes.extend(t.rollout_batch(pool, provider, batch, policy, **options))
            done = start + len(batch)
            if done == len(seeds) or done % 64 == 0:
                print(f'[{label}] {done}/{len(seeds)} matched seeds', flush=True)
        groups = t.matched_episodes(episodes, seeds, policies)
        if smoke and policies == t.POLICIES:
            # Repeat the first pair in fresh slots and compare within each device.
            for policy in ('Static-Temporal', 'Dynamic-Temporal'):
                repeat, = t.rollout_batch(pool, provider, seeds[:1], policy, **options)
                mismatch = c.first_difference(groups[0][policy], repeat)
                c.require(mismatch is None, f'Repeated native episode changed: {provider.device}/{policy}: {mismatch}')
    finally:
        pool.close()
    return episodes, groups


def episode_rows(episodes):
    return [{key: value for key, value in episode.items() if key != 'steps'} for episode in episodes]


def pack_observations(episodes):
    rows = [row for episode in episodes for row in episode['steps']]
    keys = dict(seed='seed', episode_id='episode_id', policy_source='policy', timestep='timestep',
                direction='native_direction', native_time='time_before', observation='observation',
                observation_sha256='observation_before_sha256')
    return {key: np.asarray([row[field] for row in rows]) for key, field in keys.items()}


def collect_stage(owner, config, provider, parent, workers):
    c.require(parent['identity'] == config['old_classifier'], 'Old classifier differs from registration.')

    def produce(directory):
        for split in ('train', 'development'):
            seeds = seeds_for(config['seed_plan'], split)
            episodes, _ = native_run(provider, seeds, t.SOURCES, workers, f'collect/{split}', parent=parent, capture=True)
            raw = pack_observations(episodes)
            c.require(len(raw['seed']) == sum(e['decisions'] for e in episodes), 'Missing pre-action observations.')
            buffer = io.BytesIO()
            np.savez_compressed(buffer, **raw)
            c.write_new(directory / f'{split}_observations.npz', buffer.getvalue())
            c.write_csv(directory / f'{split}_episodes.csv', episode_rows(episodes))
        input_guard(config, provider)
        c.write_json(directory / 'runtime.json', dict(device=provider.device, workers=workers,
                     versions=provider.base.runtime_metadata()['versions']))

    publish_stage(owner, config, 'collection', {}, produce)


def load_rows(owner, config, split):
    c.require(split in ('train', 'development'), 'Only train/development data are available to classifier training.')
    with np.load(owner / 'collection' / f'{split}_observations.npz', allow_pickle=False) as raw:
        return t.prepare_dataset(dict(raw.items()), seeds_for(config['seed_plan'], split))


def train_stage(owner, config):
    collection = completed_stage(owner, config, 'collection', ('train_observations.npz', 'development_observations.npz'), {})

    def produce(directory):
        training = load_rows(owner, config, 'train')
        mask = np.ones(len(training.y), dtype=bool)
        model = t.fit_classifier(training, mask)
        oof, folds = t.cross_validate(training, config['n_folds'])
        development = load_rows(owner, config, 'development')
        c.require(not set(training.seed) & set(development.seed), 'Train/development seed leakage.')
        train_sha = c.sha(owner / 'collection/train_observations.npz')
        weights = t.training_weights(training, mask)
        c.write_json(directory / 'normalizer.json', dict(mean=model.mean, scale=model.scale, std_floor=c.FLOOR,
            feature_names=t.FEATURE_NAMES, fit_split='train', data_sha256=train_sha, weighting=config['training_weights']))
        c.write_json(directory / 'model.json', dict(coefficient=model.coefficient, intercept=model.intercept,
            feature_names=t.FEATURE_NAMES, classifier=t.MODEL_SETTINGS, fit_split='train', data_sha256=train_sha,
            normalizer_sha256=c.sha(directory / 'normalizer.json')))
        c.write_json(directory / 'fold_manifest.json', dict(folds=folds, cv_seed=c.CV_SEED))
        c.write_json(directory / 'classifier_metrics.json', dict(
            training_oof=t.classifier_metrics(training, oof),
            development=t.classifier_metrics(development, model.probability(development.x)),
            fitting_seed_count=len(set(training.seed)),
            cell_weight_mass={f'{direction}/{source}': float(weights[(training.y == y) & (training.source == source)].sum())
                              for y, direction in ((0, 'sell'), (1, 'buy')) for source in t.SOURCES}))
        input_guard(config)

    publish_stage(owner, config, 'training', dict(collection_sha256=collection), produce)
    print('[train] fitted and frozen on train seeds; wrote grouped OOF and development metrics', flush=True)


def load_temporal(owner, config):
    collection = completed_stage(owner, config, 'collection', ('train_observations.npz', 'development_observations.npz'), {})
    receipt = completed_stage(owner, config, 'training', ('model.json', 'normalizer.json', 'classifier_metrics.json', 'fold_manifest.json'),
                              dict(collection_sha256=collection))
    directory = owner / 'training'
    model = c.read_json(directory / 'model.json', sealed=True)
    normalizer = c.read_json(directory / 'normalizer.json', sealed=True)
    c.require(model['normalizer_sha256'] == c.sha(directory / 'normalizer.json')
              and model['feature_names'] == normalizer['feature_names'] == list(t.FEATURE_NAMES)
              and model['fit_split'] == normalizer['fit_split'] == 'train'
              and model['data_sha256'] == normalizer['data_sha256'] == c.sha(owner / 'collection/train_observations.npz')
              and model['classifier'] == t.MODEL_SETTINGS and normalizer['std_floor'] == c.FLOOR,
              'Model and training normalizer provenance mismatch.')
    frozen = t.TemporalClassifier(tuple(normalizer['mean']), tuple(normalizer['scale']),
                                  tuple(model['coefficient']), model['intercept'])
    return frozen, receipt


def select_hysteresis(owner, config, provider, workers):
    model, training = load_temporal(owner, config)
    seeds = seeds_for(config['seed_plan'], 'development')

    def produce(directory):
        candidates, rows, initial = {}, [], {}
        for k in t.HYSTERESIS_CANDIDATES:
            episodes, _ = native_run(provider, seeds, (t.POLICIES[-1],), workers, f'development/k={k}',
                                     model=model, confirmations=k)
            for episode in episodes:
                first = episode['steps'][0]
                reset = [first[key] for key in ('observation_before_sha256', 'native_direction', 'probability_buy', 'selected_expert', 'action')]
                c.require(initial.setdefault(episode['seed'], reset) == reset, 'Hysteresis development candidates have unmatched resets.')
            candidates[k] = float(np.mean([e['reward'] for e in episodes]))
            rows.extend(dict(confirmations=k, **e) for e in episode_rows(episodes))
        selected = max(candidates, key=lambda k: (candidates[k], -k))
        c.write_csv(directory / 'development_candidate_episodes.csv', rows)
        c.write_json(directory / 'hysteresis.json', dict(confirmations=selected, split='development', seeds=seeds,
            candidate_mean_native_reward=candidates, training_sha256=training,
            rule='Switch after k consecutive nominations of the same different expert. Initialize immediately at t=0.',
            objective=config['hysteresis_objective']))
        input_guard(config, provider)
        print(f'[development] frozen hysteresis confirmations={selected}', flush=True)

    publish_stage(owner, config, 'hysteresis', dict(training_sha256=training), produce)


def markdown_report(summary, classification, config, device, confirmations):
    populations = summary['populations']
    lines = ['# Strategic60 Temporal Router Phase 1', '',
             f'Run mode {config["mode"]}. Inference device {device}. Hysteresis confirmation count {confirmations}.',
             'Each policy ran its own native trajectory on matched evaluation seeds. Bootstrap resampled entire seed groups.',
             'The seed audit covers local history. Global history remains unverified.', '',
             '| Population | Seeds | Dynamic minus Static mean | Paired CI95 | Win / loss / tie |',
             '|---|---:|---:|---|---|']
    for label, population in populations.items():
        p = population['paired'].get(summary['primary'])
        if p:
            lines.append(f'| {label} | {population["matched_seeds"]} | {p["mean"]:+.6f} | {p["CI95"]} | '
                         f'{p["win_rate"]:.3f} / {p["loss_rate"]:.3f} / {p["tie_rate"]:.3f} |')
    lines += ['', '| Policy | Mean reward | Worst 5% mean | Mean / median switches | Wrong-specialist episodes |',
              '|---|---:|---:|---|---:|']
    for name, metric in populations['ALL']['policies'].items():
        lines.append(f'| {name} | {metric["reward"]["mean"]:.6f} | {metric["reward"]["worst5pct_mean"]:.6f} | '
                     f'{metric["expert_switches"]["mean"]:.3f} / {metric["expert_switches"]["median"]:.3f} | '
                     f'{metric["episodes_with_specialist_error"]} |')
    lines += ['', '| Classifier population | Slice | Accuracy | ROC-AUC | Brier | BUY recall | SELL recall |',
              '|---|---|---:|---:|---:|---:|---:|']
    for split in ('training_oof', 'development'):
        for name in ('t0', 'later'):
            m = classification[split][name]
            lines.append('| ' + ' | '.join([split, name] + [str(m.get(k)) for k in (
                'accuracy', 'roc_auc', 'brier_score', 'buy_recall', 'sell_recall')]) + ' |')
    lines += ['', 'The classifier and normalizer were frozen using training seeds. Hysteresis was frozen on development.',
              'MOF, OBI and price drift can reflect previous execution actions. See the feature schema for source semantics.',
              'Switching subgroups are descriptive. Exposure to switching depends on the realized trajectory.',
              'Detailed timestep metrics and calibration are in the classifier metrics artifact and the evaluation summary.',
              'The evaluation summary includes all subgroup contrasts, completion and passive fills. The paired CSV records first divergence.',
              '']
    return '\n'.join(lines).encode()


def frozen_evaluation_inputs(owner, config, parent):
    model, training = load_temporal(owner, config)
    hysteresis = completed_stage(owner, config, 'hysteresis', ('hysteresis.json', 'development_candidate_episodes.csv'),
                                 dict(training_sha256=training))
    frozen = c.read_json(owner / 'hysteresis/hysteresis.json', sealed=True)
    old_identity = dict(config['old_classifier'], owner=str(recorded_location(config['old_classifier']['owner'])))
    c.require(frozen['training_sha256'] == training and frozen['split'] == 'development'
              and frozen['seeds'] == seeds_for(config['seed_plan'], 'development')
              and frozen['confirmations'] in t.HYSTERESIS_CANDIDATES and parent['identity'] == old_identity,
              'Hysteresis/model provenance mismatch.')
    return model, frozen['confirmations'], dict(training_sha256=training, hysteresis_sha256=hysteresis)


def write_evaluation(directory, config, provider, parent, workers, stage, seeds, model, confirmations, classification, *, smoke):
    episodes, groups = native_run(provider, seeds, t.POLICIES, workers, stage, parent=parent, model=model,
                                  confirmations=confirmations, smoke=smoke)
    summary, paired = t.summarize_evaluation(groups)
    steps = [row for episode in episodes for row in episode['steps']]
    summary.update(mode=config['mode'], device=provider.device, workers=workers, native_episodes=len(episodes),
        exact_t0_matches=len(seeds), native_rng_probes=sum('native_rng_probe_sha256' in row for row in steps),
        repeat_native_episodes=2 if smoke else 0, hysteresis_confirmations=confirmations,
        global_history='unverified', runtime_versions=provider.base.runtime_metadata()['versions'])
    c.write_csv(directory / 'steps.csv', steps)
    c.write_csv(directory / 'episodes.csv', episode_rows(episodes))
    c.write_csv(directory / 'paired_rewards.csv', paired)
    c.write_json(directory / 'summary_metrics.json', summary)
    c.write_new(directory / 'REPORT.md', markdown_report(summary, classification, config, provider.device, confirmations))
    primary = summary['populations']['ALL']['paired'][summary['primary']]
    print(f'[{stage}] primary mean={primary["mean"]:+.6f} paired CI95={primary["CI95"]}', flush=True)


def evaluate_stage(owner, config, provider, parent, workers, *, smoke=False):
    model, confirmations, inputs = frozen_evaluation_inputs(owner, config, parent)
    seeds = seeds_for(config['seed_plan'], 'evaluation')
    stage = f'evaluation_{provider.device}' if smoke else 'evaluation'

    def produce(directory):
        classification = c.read_json(owner / 'training/classifier_metrics.json', sealed=True)
        write_evaluation(directory, config, provider, parent, workers, stage, seeds, model, confirmations, classification, smoke=smoke)
        input_guard(config, provider)

    publish_stage(owner, config, stage, inputs, produce)


def frozen_evaluation_block(config, start, smoke):
    c.require(type(start) is int and 0 <= start <= 2**32 - CAPACITY, 'Invalid frozen evaluation seed start.')
    protected = list(config['seed_plan'].values()) + [dict(start=s, capacity=CAPACITY) for s in (
        3_040_000_000, 3_050_000_000, 3_150_000_000, 3_160_000_000, 3_170_000_000,
        *RESEARCH_STARTS, *SMOKE_STARTS)]
    c.require(all(start + CAPACITY <= b['start'] or b['start'] + b['capacity'] <= start for b in protected),
              'New Temporal60 evaluation allocation overlaps a reserved seed block.')
    return dict(start=start, capacity=CAPACITY, count=EVALUATION_SMOKE_COUNT if smoke else RESEARCH_COUNTS[-1])


def evaluate_frozen(model_owner, owner, device, workers, start, *, smoke=False):
    from experiments.stationary import evaluate_regime_moe_specialists_v2 as auditor

    config = load_registration(model_owner, False, frozen=True)
    c.require(config['market'] == c.MARKET and config['classifier'] == t.MODEL_SETTINGS
              and config['std_floor'] == c.FLOOR and config['n_folds'] == 5
              and config['thresholds'] == dict(A_at_or_below=.20, F_at_or_above=.60)
              and config['evaluation_policies'] == list(t.POLICIES)
              and config['hysteresis_candidates'] == list(t.HYSTERESIS_CANDIDATES),
              'Incompatible frozen Temporal60 scientific configuration.')
    block = frozen_evaluation_block(config, start, smoke)
    provider = c.FrozenExperts(device)
    parent = load_old_classifier(provider)
    model, confirmations, inputs = frozen_evaluation_inputs(model_owner, config, parent)
    lineage = dict(owner=str(model_owner), config_sha256=c.sha(model_owner / 'config.json'),
                   split_manifest_sha256=c.sha(model_owner / 'split_manifest.json'), **inputs)
    initial_states = provider.guard(files=True)
    sources = source_hashes()
    seeds = list(range(start, start + block['count']))
    with c.OwnerLock(RUNS, '.strategic60_selector_allocation.lock'):
        c.require(not owner.exists(), f'Evaluation owner already exists: {owner}')
        print('[preflight] auditing the new Temporal60 evaluation capacity', flush=True)
        audit = auditor.audit_seed_history([c.ROOT], {'evaluation': block})
        auditor.require_clean_audit(audit)
        c.require(source_hashes() == sources, 'Temporal60 evaluation code changed during seed audit.')
        owner.mkdir(exist_ok=False)
        c.write_json(owner / 'seed_provenance.json', audit, sealed=False)
        run_config = dict(schema=SCHEMA, mode='frozen_evaluation_smoke' if smoke else 'frozen_evaluation',
            training_lineage=lineage, market=c.MARKET, expert_identity=provider.identity, old_classifier=parent['identity'],
            feature_schema=t.feature_schema(), thresholds=config['thresholds'], confirmations=confirmations,
            evaluation_policies=t.POLICIES, device=device, workers=workers, source_sha256=sources,
            seed_blocks={'evaluation': block}, seed_audit_sha256=c.sha(owner / 'seed_provenance.json'),
            global_history='unverified')
        c.write_json(owner / 'config.json', run_config)
        c.write_json(owner / 'seed_manifest.json', dict(config_sha256=c.fingerprint(run_config),
            seed_blocks=run_config['seed_blocks'], seeds=seeds, global_history='unverified'))
    classification = c.read_json(model_owner / 'training/classifier_metrics.json', sealed=True)

    def produce(directory):
        write_evaluation(directory, run_config, provider, parent, workers, 'evaluation', seeds, model, confirmations,
                         classification, smoke=smoke)
        c.require(source_hashes() == sources and provider.guard(files=True) == initial_states
                  and run_config['seed_audit_sha256'] == c.sha(owner / 'seed_provenance.json'),
                  'Evaluation sources, experts or seed evidence changed.')
        c.require(load_registration(model_owner, False, frozen=True) == config
                  and frozen_evaluation_inputs(model_owner, config, parent) == (model, confirmations, inputs)
                  and c.sha(model_owner / 'config.json') == lineage['config_sha256']
                  and c.sha(model_owner / 'split_manifest.json') == lineage['split_manifest_sha256'],
                  'Frozen Temporal60 lineage changed.')
        c.guard_classifier_parent(parent)

    publish_stage(owner, run_config, 'evaluation', inputs, produce)
    print(f'[complete/{run_config["mode"]}] {owner}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--collect', action='store_true')
    mode.add_argument('--train', action='store_true')
    mode.add_argument('--select-hysteresis', action='store_true')
    mode.add_argument('--evaluate', action='store_true')
    mode.add_argument('--smoke', action='store_true', help='Private small pipeline, followed by native CPU and CUDA evaluation.')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--model-dir', type=Path, help='Read-only frozen Temporal60 producer for a separate --evaluate owner.')
    parser.add_argument('--smoke-only', action='store_true', help='Use eight newly audited seeds with --evaluate and --model-dir.')
    for split in SPLITS:
        parser.add_argument(f'--{split}-seed-start', type=int)
    args = parser.parse_args()
    overrides = tuple(getattr(args, split + '_seed_start') for split in SPLITS)
    c.require(args.workers > 0 and (args.model_dir is not None or not args.smoke_only),
              'Use positive workers and --model-dir for a frozen evaluation smoke.')
    if args.model_dir is not None:
        c.require(args.evaluate and args.output_dir is not None and overrides[:2] == (None, None),
                  'Use --evaluate with a separate --output-dir and only an evaluation seed override.')
        model_owner = new_run_owner(args.model_dir, prefix=PREFIX)
        owner = new_run_owner(args.output_dir, prefix=EVALUATION_PREFIX)
        c.require(not owner.exists(), f'Evaluation owner already exists: {owner}')
        evaluate_frozen(model_owner, owner, args.device, args.workers, overrides[-1], smoke=args.smoke_only)
        return
    owner = new_run_owner(args.output_dir or RUNS / (PREFIX + ('smoke_v1' if args.smoke else 'v1')), prefix=PREFIX)
    c.require(not any(value is not None for value in overrides) or ((args.collect or args.smoke) and not owner.exists()),
              'Seed starts may only be set before initial registration.')
    provider = parent = None
    if args.collect or args.smoke:
        provider = c.FrozenExperts('cpu' if args.smoke else args.device)
        if args.smoke:
            c.require(provider.torch.cuda.is_available(), 'Smoke requires a working CUDA device for the second evaluation.')
        parent = load_old_classifier(provider)
        if not owner.exists():
            reserve(owner, seed_plan(args.smoke, overrides), args.smoke, provider, parent)
    c.require(owner.is_dir(), 'Start with --collect to register fresh splits and collect observations.')
    with c.OwnerLock(owner, '.temporal60.lock'):
        config = load_registration(owner, args.smoke)
        workers = min(args.workers, 2) if args.smoke else args.workers
        if args.collect or args.smoke:
            collect_stage(owner, config, provider, parent, workers)
        if args.train or args.smoke:
            train_stage(owner, config)
        if args.select_hysteresis or args.smoke:
            provider = provider or c.FrozenExperts(args.device)
            select_hysteresis(owner, config, provider, workers)
        if args.evaluate or args.smoke:
            provider = provider or c.FrozenExperts(args.device)
            parent = parent or load_old_classifier(provider)
            evaluate_stage(owner, config, provider, parent, workers, smoke=args.smoke)
        if args.smoke:
            cuda = c.FrozenExperts('cuda')
            evaluate_stage(owner, config, cuda, load_old_classifier(cuda), workers, smoke=True)
    print(f'[complete] {owner}', flush=True)


if __name__ == '__main__':
    main()

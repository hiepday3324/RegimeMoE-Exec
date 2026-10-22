"""Evaluate frozen generalist G on exactly the seeds in an existing MoE CSV.

Python 3.8+. No training, Bayesian optimization, or simulator changes.
This is an internal MoE/G comparison, not a reproduction of Xu's MoE-DPO.
"""
import argparse
from collections import Counter
import csv
import hashlib
import importlib.metadata
import importlib.util
import inspect
import json
import math
import os
from pathlib import Path
import platform
import statistics
import sys
import threading
from time import monotonic


ROOT = Path(__file__).resolve().parent
for package in ('abides-core', 'abides-markets', 'abides-gym'):
    sys.path.insert(0, str(ROOT / package))

_spec = importlib.util.spec_from_file_location(
    'execution_provenance', ROOT / 'abides-gym/abides_gym/execution/provenance.py')
provenance = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(provenance)

NUMERIC = ('reward', 'slippage_reward', 'terminal_penalty', 'executed',
           'remaining', 'fill_count', 'fill_quantity', 'realized_fill_pnl', 'steps')
FIELDS = ('seed', 'mode', 'market_profile') + NUMERIC
COST_FIELDS = ('execution_cost', 'execution_cost_definition')
EXPORT_FIELDS = FIELDS + COST_FIELDS
METRICS = NUMERIC + ('fill_rate', 'completion_rate', 'execution_cost')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def validate_row(row, mode):
    missing = set(FIELDS) - set(row)
    if missing:
        raise ValueError('CSV/result missing columns: ' + ', '.join(sorted(missing)))
    result = dict(seed=int(row['seed']), mode=row['mode'], market_profile=row['market_profile'])
    if result['seed'] < 0 or float(row['seed']) != result['seed']:
        raise ValueError('seed must be a nonnegative integer')
    if result['mode'] != mode or result['market_profile'] != 'xu2025':
        raise ValueError('expected mode={} and market_profile=xu2025'.format(mode))
    for key in NUMERIC:
        value = float(row[key])
        if not math.isfinite(value):
            raise ValueError('nonfinite result: ' + key)
        result[key] = value
    for key in ('executed', 'remaining', 'fill_count', 'fill_quantity', 'steps'):
        value = result[key]
        if value < 0 or not value.is_integer():
            raise ValueError('invalid integer result: ' + key)
        result[key] = int(value)
    if result['executed'] + result['remaining'] != 1000:
        raise ValueError('this comparison requires a 1000-share parent order')
    if result['fill_quantity'] != result['executed']:
        raise ValueError('fill_quantity does not equal executed')
    if not 1 <= result['steps'] <= 78:
        raise ValueError('expected 1 through 78 decision steps for xu2025')
    if not math.isclose(result['reward'], result['slippage_reward'] + result['terminal_penalty'],
                        rel_tol=1e-9, abs_tol=1e-6):
        raise ValueError('reward components do not sum to reward')
    cost = provenance._cost['validated_cost'](row)
    result.update(execution_cost=cost,
                  execution_cost_definition=provenance._cost['DEFINITION'] if cost is not None else '')
    return result


def read_rows(path, mode, allow_empty=False):
    with Path(path).open(newline='', encoding='utf-8-sig') as stream:
        rows = [validate_row(row, mode) for row in csv.DictReader(stream)]
    seeds = [row['seed'] for row in rows]
    if len(seeds) != len(set(seeds)):
        raise ValueError('duplicate seeds in ' + str(path))
    if not rows and not allow_empty:
        raise ValueError('no completed trajectories in ' + str(path))
    return rows


def runtime_fingerprint():
    return provenance.runtime_fingerprint()


def preflight(checkpoint, moe_csv, expected_trajectories):
    checkpoint, moe_csv = Path(checkpoint).resolve(), Path(moe_csv).resolve()
    metadata = provenance.validate_checkpoint(checkpoint)
    moe_rows = read_rows(moe_csv, 'moe')
    if len(moe_rows) != expected_trajectories:
        raise ValueError('expected {} MoE rows; found {}'.format(expected_trajectories, len(moe_rows)))
    source_summary = moe_csv.with_suffix('.summary.json')
    summary = read_json(source_summary)
    if summary.get('status', 'complete') != 'complete':
        raise ValueError('source MoE benchmark is not complete')
    if Path(summary['checkpoint']).resolve() != checkpoint:
        raise ValueError('checkpoint path differs from the MoE summary; use its original checkpoint')
    seeds = [row['seed'] for row in moe_rows]
    if summary.get('market_profile') != 'xu2025' or summary.get('trajectory_count') != len(seeds):
        raise ValueError('MoE summary profile/count does not match its CSV')
    if summary.get('seeds') != seeds:
        raise ValueError('MoE summary seeds do not match its CSV')
    partitions = provenance.seed_partitions(metadata, seeds)
    runtime = runtime_fingerprint()
    checkpoint_hashes = {name: digest(checkpoint / name) for name in provenance.CHECKPOINT_FILES}
    source_provenance = summary.get('provenance')
    source_ledgers = {}
    if source_provenance is not None:
        if summary.get('status') != 'complete':
            raise ValueError('source MoE benchmark has no explicit complete status')
        if source_provenance.get('schema_version') != provenance.SCHEMA_VERSION:
            raise ValueError('unsupported MoE generation provenance schema')
        if source_provenance.get('checkpoint_sha256') != checkpoint_hashes:
            raise ValueError('MoE generation checkpoint hashes differ from current checkpoint')
        if source_provenance.get('seed_partitions') != partitions:
            raise ValueError('MoE generation seed partitions differ from current checkpoint/results')
        if source_provenance.get('environment') != provenance.effective_environment('xu2025'):
            raise ValueError('MoE generation environment/config differs from current environment')
        source_runtime = source_provenance.get('runtime', {})
        for key in ('source_tree_sha256', 'versions'):
            if source_runtime.get(key) != runtime.get(key):
                raise ValueError('MoE generation {} differs from current runtime'.format(key))
        if source_provenance.get('inference') != provenance.inference_metadata(metadata):
            raise ValueError('MoE generation inference configuration differs')
        if summary.get('outputs', {}).get('csv') != provenance.output_identity(moe_csv):
            raise ValueError('MoE generation CSV hash/path differs from supplied CSV')
        source_ledgers = summary.get('fill_ledgers', {})
        if set(source_ledgers) != {str(seed) for seed in seeds}:
            raise ValueError('MoE generation lacks complete per-seed fill ledgers')
        for row in moe_rows:
            identity = source_ledgers[str(row['seed'])]
            path = Path(identity['path'])
            if identity != provenance.output_identity(path):
                raise ValueError('MoE fill ledger changed for seed {}'.format(row['seed']))
            validate_fill_ledger(path, row)
    signature = dict(
        checkpoint=str(checkpoint), moe_csv=str(moe_csv),
        moe_csv_sha256=digest(moe_csv), moe_summary_sha256=digest(source_summary),
        checkpoint_sha256=checkpoint_hashes,
        # New result files can themselves change Git status. Source hashes and
        # HEAD protect resume; full dirty/status information stays in provenance.
        runtime=dict(runtime, git=dict(revision=runtime['git']['revision'])),
        seeds=seeds, seed_partitions=partitions,
        source_generation_provenance=('verified' if source_provenance is not None else 'legacy_unverified'),
        source_fill_ledgers=source_ledgers,
        source_policy_device=summary.get('compute', {}).get('policy_device', 'cpu'),
    )
    audit = dict(updates_by_stage=dict(Counter(row.get('stage', '?') for row in metadata.get('updates', []))),
                 router_trial_count=len(metadata.get('router_trials', [])),
                 test_result_count=len(metadata.get('test_results', [])))
    return checkpoint, moe_rows, signature, audit


def validate_fill_ledger(path, row):
    """Independently reconcile exported fills without importing the simulator."""
    with Path(path).open(newline='', encoding='utf-8') as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != provenance.FILL_COLUMNS:
            raise ValueError('fill ledger columns differ from required schema')
        provenance.validate_fill_records(list(reader), row)


class Reporter:
    def __init__(self, path, interval=30, resume=False):
        self.path, self.interval, self.resume = Path(path), interval, resume
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.started = self.last_progress = monotonic()
        self.state = dict(phase='initializing', seed=None, step=0)
        self.thread = None

    def __enter__(self):
        self.stream = self.path.open('a' if self.resume else 'x', encoding='utf-8')
        if self.interval:
            self.thread = threading.Thread(target=self._heartbeat, daemon=True)
            self.thread.start()
        return self

    def _write(self, record):
        line = json.dumps(dict(self.state, **record,
                               elapsed_seconds=round(monotonic() - self.started, 2)))
        self.stream.write(line + '\n')
        self.stream.flush()
        print(line, flush=True)

    def __call__(self, record):
        with self.lock:
            for key in ('seed', 'step', 'simulation_time', 'trajectory_index', 'trajectory_count'):
                if key in record:
                    self.state[key] = record[key]
            self.state['phase'] = record['event']
            self.last_progress = monotonic()
            self._write(record)

    def _heartbeat(self):
        while not self.stop.wait(self.interval):
            with self.lock:
                self._write(dict(event='heartbeat', seconds_since_progress=round(monotonic()-self.last_progress, 2)))

    def finish(self):
        self.stop.set()
        if self.thread is not None:
            self.thread.join()

    def __exit__(self, *args):
        self.finish()
        self.stream.close()


def stats(values):
    missing = sum(value is None for value in values)
    values = [value for value in values if value is not None]
    std = statistics.stdev(values) if len(values) > 1 else None
    return dict(mean=statistics.mean(values) if values else None, std=std,
                standard_error=std/math.sqrt(len(values)) if std is not None else None,
                count=len(values), missing_count=missing)


def metric_value(row, metric):
    if metric == 'fill_rate':
        return row['executed'] / 1000.0
    if metric == 'completion_rate':
        return float(row['remaining'] == 0)
    if metric == 'execution_cost':
        return provenance._cost['validated_cost'](row)
    return float(row[metric])


def compare(moe_rows, g_rows):
    if [r['seed'] for r in moe_rows] != [r['seed'] for r in g_rows]:
        raise ValueError('MoE/G seeds must match exactly and in order')
    comparisons = []
    for metric in METRICS:
        moe = [metric_value(row, metric) for row in moe_rows]
        generalist = [metric_value(row, metric) for row in g_rows]
        record = dict(metric=metric)
        for label, values in (('moe', moe), ('g', generalist),
                              ('paired_delta_moe_minus_g', [a-b if a is not None and b is not None else None
                                                           for a, b in zip(moe, generalist)])):
            record.update({label + '_' + name: value for name, value in stats(values).items()})
        comparisons.append(record)
    pairs = [dict(seed=a['seed'], moe_reward=a['reward'], g_reward=b['reward'],
                  reward_delta_moe_minus_g=a['reward']-b['reward'],
                  moe_remaining=a['remaining'], g_remaining=b['remaining'],
                  moe_execution_cost=metric_value(a, 'execution_cost'),
                  g_execution_cost=metric_value(b, 'execution_cost'),
                  execution_cost_delta_moe_minus_g=(metric_value(a, 'execution_cost') - metric_value(b, 'execution_cost')
                      if metric_value(a, 'execution_cost') is not None and metric_value(b, 'execution_cost') is not None else None))
             for a, b in zip(moe_rows, g_rows)]
    return comparisons, pairs


def write_csv(path, rows):
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _load_execution():
    from abides_gym.execution.learning import evaluate, load_bundle
    return evaluate, load_bundle


def run_comparison(checkpoint, moe_csv, output_dir, expected_trajectories=100,
                   resume=False, heartbeat_seconds=30, progress_every=10, device='cpu'):
    checkpoint, moe_rows, signature, audit = preflight(checkpoint, moe_csv, expected_trajectories)
    signature['requested_device'] = str(device)
    output_dir = Path(output_dir)
    summary_path, g_path = output_dir / 'summary.json', output_dir / 'generalist.csv'
    fill_dir = output_dir / 'generalist.fills'
    seeds = signature['seeds']
    previous = {}
    if resume:
        previous = read_json(summary_path)
        if previous.get('inputs') != signature:
            raise ValueError('resume inputs changed: checkpoint, MoE results, source code or dependency versions differ')
        g_rows = read_rows(g_path, 'single', allow_empty=True) if g_path.exists() else []
        if [r['seed'] for r in g_rows] != seeds[:len(g_rows)]:
            raise ValueError('saved G seeds are not a prefix of requested seeds; cannot resume')
        for row in g_rows:
            identity = previous.get('fill_ledgers', {}).get(str(row['seed']))
            if identity is not None:
                if identity != provenance.output_identity(identity['path']):
                    raise ValueError('saved G fill ledger changed; cannot resume')
                validate_fill_ledger(identity['path'], row)
    else:
        output_dir.mkdir(parents=True, exist_ok=False)
        fill_dir.mkdir(exist_ok=False)
        g_rows = []
    generation = previous.get('provenance') or provenance.generation_provenance(
        provenance.validate_checkpoint(checkpoint),
        dict(checkpoint=str(checkpoint), moe_csv=str(Path(moe_csv).resolve()),
             output_dir=str(output_dir.resolve()), expected_trajectories=expected_trajectories,
             progress_every=progress_every, heartbeat_seconds=heartbeat_seconds, device=str(device)),
        checkpoint=checkpoint)
    generation['seed_partitions'] = signature['seed_partitions']
    state = dict(inputs=signature, checkpoint_audit=audit,
                 provenance=generation,
                 fill_ledgers=previous.get('fill_ledgers', {}),
                 fill_ledger_status=previous.get('fill_ledger_status', 'pending'),
                 compute=previous.get('compute'),
                 requested_trajectory_count=len(seeds),
                 provenance_note=(
                     'MoE generation hashes, configuration and per-seed fill ledgers verified against current inputs.'
                     if signature['source_generation_provenance'] == 'verified' else
                     'LEGACY UNVERIFIED: original MoE export has no generation-time checkpoint/source hashes '
                     'or fill ledger guarantee. Current hashes protect this G run/resume only; '
                     'historical provenance is not reconstructed.'),
                 comparison_note=('Frozen MoE versus its frozen generalist G, using local ABIDES metrics. '
                                  'Execution Cost uses sum(abs(step PnL))/parent size in cents/share, '
                                  'excluding terminal penalties. Lower cost alone need not imply better execution. '
                                  'Xu Table 1 numerical equivalence remains unverified. '
                                  'This is not a separately tuned generalist baseline. '
                                  'Same seeds couple scenarios, but different policies can change the market path.'))

    def save(status, **extra):
        state.update(status=status, trajectory_count=len(g_rows), **extra)
        state['outputs'] = {path.name: provenance.output_identity(path)
                            for path in (g_path, output_dir / 'progress.jsonl',
                                         output_dir / 'comparison.csv', output_dir / 'paired.csv')
                            if path.is_file()}
        write_json(summary_path, state)

    with Reporter(output_dir / 'progress.jsonl', heartbeat_seconds, resume) as report:
        report(dict(event='comparison_start', trajectory_count=len(seeds),
                    completed_trajectories=len(g_rows), checkpoint_audit=audit))
        save('running')
        try:
            if len(g_rows) < len(seeds):
                report(dict(event='checkpoint_loading'))
                evaluate, load_bundle = _load_execution()
                experts, router, _ = load_bundle(checkpoint, device=device, report=report)
                compute = dict(experts[0].compute)
                if compute['policy_device'] != signature['source_policy_device']:
                    raise ValueError('MoE used {} but G selected {}. Run MoE with the same --device '
                                     'into a new CSV before this comparison; legacy MoE exports are treated as CPU.'
                                     .format(signature['source_policy_device'], compute['policy_device']))
                if previous.get('compute') and previous['compute'] != compute:
                    raise ValueError('resolved compute device or GPU properties changed since the saved G run')
                state['compute'] = compute
                parameters = inspect.signature(evaluate).parameters
                extra = {}
                if 'progress' in parameters:
                    extra['progress'] = report
                if 'progress_every' in parameters:
                    extra['progress_every'] = progress_every
                ledger_supported = 'fill_callback' in parameters
                state['fill_ledger_status'] = 'recorded' if ledger_supported else 'legacy_evaluator_unavailable'
                if ledger_supported:
                    from abides_gym.execution.fills import write_fill_ledger
                    if not fill_dir.exists():
                        fill_dir.mkdir(exist_ok=False)
                report(dict(event='checkpoint_loaded', per_step_progress='progress' in parameters))
                with g_path.open('a' if resume else 'x', newline='', encoding='utf-8') as stream:
                    if stream.tell() and len(g_rows) < len(seeds):
                        with g_path.open(newline='', encoding='utf-8') as existing:
                            if tuple(next(csv.reader(existing))) != EXPORT_FIELDS:
                                raise ValueError('legacy CSV header lacks execution cost; use a fresh output directory')
                    writer = csv.DictWriter(stream, fieldnames=EXPORT_FIELDS)
                    if stream.tell() == 0:
                        writer.writeheader()
                        stream.flush()
                    for index in range(len(g_rows), len(seeds)):
                        seed = seeds[index]
                        report(dict(event='trajectory_start', seed=seed, step=0,
                                    simulation_time=None, trajectory_index=index+1))
                        captured = []
                        if ledger_supported:
                            def export_fills(episode_seed, records, result):
                                if episode_seed != seed or captured:
                                    raise RuntimeError('unexpected/duplicate fill ledger callback')
                                path = fill_dir / ('seed_{}.csv'.format(seed))
                                write_fill_ledger(path, records)
                                state['fill_ledgers'][str(seed)] = provenance.output_identity(path)
                                captured.append(dict(result))
                            extra['fill_callback'] = export_fills
                        result = evaluate(experts, [seed], router, mode='single', profile='xu2025', **extra)
                        if len(result) != 1:
                            raise ValueError('evaluation did not return exactly one trajectory')
                        if ledger_supported and captured != result:
                            raise ValueError('evaluation did not export its reconciled fill ledger')
                        row = validate_row(result[0], 'single')
                        if row['seed'] != seed:
                            raise ValueError('evaluation returned the wrong seed')
                        if ledger_supported:
                            validate_fill_ledger(state['fill_ledgers'][str(seed)]['path'], row)
                        writer.writerow(row)
                        stream.flush()
                        os.fsync(stream.fileno())
                        g_rows.append(row)
                        save('running')
                        report(dict(event='trajectory_complete', seed=seed, step=row['steps'],
                                    completed_trajectories=len(g_rows), reward=row['reward'],
                                    remaining=row['remaining']))
            comparisons, pairs = compare(moe_rows, g_rows)
            write_csv(output_dir / 'comparison.csv', comparisons)
            write_csv(output_dir / 'paired.csv', pairs)
            deltas = [row['reward_delta_moe_minus_g'] for row in pairs]
            save('complete', metrics=comparisons,
                 reward_wins=dict(moe=sum(v > 1e-9 for v in deltas),
                                  g=sum(v < -1e-9 for v in deltas),
                                  ties=sum(abs(v) <= 1e-9 for v in deltas)))
            report(dict(event='comparison_complete', completed_trajectories=len(g_rows),
                        output_dir=str(output_dir.resolve())))
            report.finish()
            save('complete')
            print('\nMetric | MoE mean +/- SE | G mean +/- SE | paired MoE-G mean +/- SE', flush=True)
            for row in comparisons:
                def display(value):
                    return 'N/A' if value is None else '{:.6g}'.format(value)
                print(row['metric'] + ' | ' + ' | '.join(
                    display(row[label + '_mean']) + ' +/- ' + display(row[label + '_standard_error'])
                    for label in ('moe', 'g', 'paired_delta_moe_minus_g')), flush=True)
            return state
        except BaseException as error:
            status = 'interrupted' if isinstance(error, KeyboardInterrupt) else 'error'
            report(dict(event='comparison_' + status, completed_trajectories=len(g_rows), message=str(error)))
            report.finish()
            save(status, error=dict(type=type(error).__name__, message=str(error)))
            raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--device', default='cpu', help='policy device: cpu, cuda, cuda:N, or auto; must match MoE')
    parser.add_argument('--moe-csv', required=True,
                        help='completed MoE CSV; adjacent .summary.json is required')
    parser.add_argument('--output-dir', required=True, help='new directory, or existing directory with --resume')
    parser.add_argument('--expected-trajectories', type=int, default=100)
    parser.add_argument('--heartbeat-seconds', type=float, default=30)
    parser.add_argument('--progress-every', type=int, default=10)
    parser.add_argument('--resume', action='store_true', help='continue only the unfinished G seeds')
    args = parser.parse_args(argv)
    if (args.expected_trajectories < 1 or args.progress_every < 1
            or not math.isfinite(args.heartbeat_seconds) or args.heartbeat_seconds < 0):
        parser.error('positive trajectory/progress counts and finite nonnegative heartbeat seconds required')
    try:
        run_comparison(**vars(args))
    except (ValueError, FileNotFoundError, FileExistsError) as error:
        parser.exit(2, 'Comparison stopped: {}\n'.format(error))


if __name__ == '__main__':
    main()

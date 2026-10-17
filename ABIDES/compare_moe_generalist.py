"""Evaluate frozen generalist G on exactly the seeds in an existing MoE CSV.

Python 3.8+. No training, Bayesian optimization, or simulator changes.
This is an internal MoE/G comparison, not a reproduction of Xu's MoE-DPO.
"""
import argparse
from collections import Counter
import csv
import hashlib
import importlib.metadata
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

NUMERIC = ('reward', 'slippage_reward', 'terminal_penalty', 'executed',
           'remaining', 'fill_count', 'fill_quantity', 'realized_fill_pnl', 'steps')
FIELDS = ('seed', 'mode', 'market_profile') + NUMERIC
METRICS = NUMERIC + ('fill_rate', 'completion_rate')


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
    code = hashlib.sha256()
    for package in ('abides-core', 'abides-markets', 'abides-gym'):
        for path in sorted((ROOT / package).rglob('*.py')):
            code.update(path.relative_to(ROOT).as_posix().encode('utf-8'))
            code.update(b'\0')
            code.update(path.read_bytes())
    versions = {'python': platform.python_version()}
    for name in ('numpy', 'scipy', 'pandas', 'torch', 'gym', 'pomegranate'):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return dict(abides_python_source_sha256=code.hexdigest(),
                comparison_script_sha256=digest(__file__), versions=versions)


def preflight(checkpoint, moe_csv, expected_trajectories):
    checkpoint, moe_csv = Path(checkpoint).resolve(), Path(moe_csv).resolve()
    metadata = read_json(checkpoint / 'manifest.json')
    if metadata.get('market_profile') != 'xu2025' or metadata.get('trained') is not True:
        raise ValueError('checkpoint must be a trained xu2025 bundle')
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
    used = set()
    for key in ('training_seeds', 'validation_seeds', 'test_seeds'):
        part = metadata.get(key)
        if not isinstance(part, list) or not part:
            raise ValueError('checkpoint missing seed partition: ' + key)
        part_set = set(part)
        if len(part) != len(part_set) or used & part_set:
            raise ValueError('checkpoint train/validation/test partitions overlap or contain duplicates')
        used.update(part_set)
    if used & set(seeds):
        raise ValueError('benchmark seeds overlap checkpoint train/validation/test seeds')
    signature = dict(
        checkpoint=str(checkpoint), moe_csv=str(moe_csv),
        moe_csv_sha256=digest(moe_csv), moe_summary_sha256=digest(source_summary),
        checkpoint_sha256={name: digest(checkpoint / name)
                           for name in ('manifest.json', 'F.pt', 'G.pt', 'A.pt')},
        runtime=runtime_fingerprint(), seeds=seeds,
    )
    audit = dict(updates_by_stage=dict(Counter(row.get('stage', '?') for row in metadata.get('updates', []))),
                 router_trial_count=len(metadata.get('router_trials', [])),
                 test_result_count=len(metadata.get('test_results', [])))
    return checkpoint, moe_rows, signature, audit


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

    def __exit__(self, *args):
        self.stop.set()
        if self.thread is not None:
            self.thread.join()
        self.stream.close()


def stats(values):
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return dict(mean=statistics.mean(values), std=std, standard_error=std/math.sqrt(len(values)))


def metric_value(row, metric):
    if metric == 'fill_rate':
        return row['executed'] / 1000.0
    if metric == 'completion_rate':
        return float(row['remaining'] == 0)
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
                              ('paired_delta_moe_minus_g', [a-b for a, b in zip(moe, generalist)])):
            record.update({label + '_' + name: value for name, value in stats(values).items()})
        comparisons.append(record)
    pairs = [dict(seed=a['seed'], moe_reward=a['reward'], g_reward=b['reward'],
                  reward_delta_moe_minus_g=a['reward']-b['reward'],
                  moe_remaining=a['remaining'], g_remaining=b['remaining'])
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
                   resume=False, heartbeat_seconds=30, progress_every=10):
    checkpoint, moe_rows, signature, audit = preflight(checkpoint, moe_csv, expected_trajectories)
    output_dir = Path(output_dir)
    summary_path, g_path = output_dir / 'summary.json', output_dir / 'generalist.csv'
    seeds = signature['seeds']
    if resume:
        previous = read_json(summary_path)
        if previous.get('inputs') != signature:
            raise ValueError('resume inputs changed: checkpoint, MoE results, source code or dependency versions differ')
        g_rows = read_rows(g_path, 'single', allow_empty=True) if g_path.exists() else []
        if [r['seed'] for r in g_rows] != seeds[:len(g_rows)]:
            raise ValueError('saved G seeds are not a prefix of requested seeds; cannot resume')
    else:
        output_dir.mkdir(parents=True, exist_ok=False)
        g_rows = []
    state = dict(inputs=signature, checkpoint_audit=audit,
                 requested_trajectory_count=len(seeds),
                 provenance_note=('The original MoE export has no checkpoint/source hashes. '
                                  'Its path and seed metadata are checked, but unchanged weights and environment '
                                  'since that run are an assumption. Current hashes protect resume.'),
                 comparison_note=('Frozen MoE versus its frozen generalist G, using local ABIDES rewards. '
                                  'Not Xu Profit/Execution Cost; not a separately tuned generalist baseline. '
                                  'Same seeds couple scenarios, but different policies can change the market path.'))

    def save(status, **extra):
        state.update(status=status, trajectory_count=len(g_rows), **extra)
        write_json(summary_path, state)

    with Reporter(output_dir / 'progress.jsonl', heartbeat_seconds, resume) as report:
        report(dict(event='comparison_start', trajectory_count=len(seeds),
                    completed_trajectories=len(g_rows), checkpoint_audit=audit))
        save('running')
        try:
            if len(g_rows) < len(seeds):
                report(dict(event='checkpoint_loading'))
                evaluate, load_bundle = _load_execution()
                experts, router, _ = load_bundle(checkpoint)
                parameters = inspect.signature(evaluate).parameters
                extra = {}
                if 'progress' in parameters:
                    extra['progress'] = report
                if 'progress_every' in parameters:
                    extra['progress_every'] = progress_every
                report(dict(event='checkpoint_loaded', per_step_progress='progress' in parameters))
                with g_path.open('a' if resume else 'x', newline='', encoding='utf-8') as stream:
                    writer = csv.DictWriter(stream, fieldnames=FIELDS)
                    if stream.tell() == 0:
                        writer.writeheader()
                        stream.flush()
                    for index in range(len(g_rows), len(seeds)):
                        seed = seeds[index]
                        report(dict(event='trajectory_start', seed=seed, step=0,
                                    simulation_time=None, trajectory_index=index+1))
                        result = evaluate(experts, [seed], router, mode='single', profile='xu2025', **extra)
                        if len(result) != 1:
                            raise ValueError('evaluation did not return exactly one trajectory')
                        row = validate_row(result[0], 'single')
                        if row['seed'] != seed:
                            raise ValueError('evaluation returned the wrong seed')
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
            print('\nMetric | MoE mean +/- SE | G mean +/- SE | paired MoE-G mean +/- SE', flush=True)
            for row in comparisons:
                print('{metric} | {moe_mean:.6g} +/- {moe_standard_error:.6g} | '
                      '{g_mean:.6g} +/- {g_standard_error:.6g} | '
                      '{paired_delta_moe_minus_g_mean:.6g} +/- '
                      '{paired_delta_moe_minus_g_standard_error:.6g}'.format(**row), flush=True)
            return state
        except BaseException as error:
            status = 'interrupted' if isinstance(error, KeyboardInterrupt) else 'error'
            save(status, error=dict(type=type(error).__name__, message=str(error)))
            report(dict(event='comparison_' + status, completed_trajectories=len(g_rows), message=str(error)))
            raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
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

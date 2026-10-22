"""Evaluate a Xu-profile ABIDES checkpoint on fresh trajectories.

Local SELL normalized Profit is reconciled and reported with explicit units;
no unverified Xu Table 1 scale or Execution Cost formula is invented.
"""
import argparse
import csv
import faulthandler
import importlib.util
import inspect
import json
import os
from pathlib import Path
import sys
import threading
from time import monotonic
import warnings

import numpy as np


ROOT = Path(__file__).resolve().parent
for package in ('abides-core', 'abides-markets', 'abides-gym'):
    sys.path.insert(0, str(ROOT / package))

# Import by file path: package import would initialize Gym/Ray before preflight.
_spec = importlib.util.spec_from_file_location(
    'execution_provenance', ROOT / 'abides-gym/abides_gym/execution/provenance.py')
provenance = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(provenance)

_metric_spec = importlib.util.spec_from_file_location(
    'xu_metric_report', ROOT / 'xu_metric_report.py')
metric_report = importlib.util.module_from_spec(_metric_spec)
_metric_spec.loader.exec_module(metric_report)


def summarize(rows):
    keys = (
        'reward', 'slippage_reward', 'terminal_penalty', 'executed', 'remaining',
        'fill_count', 'fill_quantity', 'realized_fill_pnl', 'steps',
    )
    result = {}
    for key in keys:
        values = np.asarray([float(row[key]) for row in rows], dtype=float)
        result[key] = {
            'mean': float(values.mean()),
            'std': float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            'standard_error': float(values.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else 0.0,
        }
    costs = [metric_report.COST['validated_cost'](row) for row in rows]
    result['execution_cost'] = metric_report._stats(
        costs, metric_report.COST['UNIT'], metric_report.COST['DEFINITION'])
    return result


class ProgressLog:
    """Wall-clock heartbeat reports the last completed evaluation step.

    A heartbeat proves only that this reporter is alive, not that the simulator
    has advanced. The step and simulation_time fields change on actual progress.
    """
    def __init__(self, path, interval=30):
        self.path = Path(path)
        self.interval = interval
        self.started = monotonic()
        self.last_progress = self.started
        self.state = {'phase': 'initializing', 'seed': None, 'step': 0}
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.thread = None

    def __enter__(self):
        self.stream = self.path.open('x', encoding='utf-8')
        if self.interval > 0:
            self.thread = threading.Thread(target=self._heartbeat, daemon=True)
            self.thread.start()
        return self

    def _write(self, record):
        line = json.dumps(dict(self.state, **record,
                               elapsed_seconds=round(monotonic() - self.started, 3)))
        self.stream.write(line + '\n')
        self.stream.flush()
        print(line, flush=True)

    def __call__(self, record):
        with self.lock:
            for key in ('seed', 'step', 'simulation_time', 'trajectory_index', 'trajectory_count'):
                if key in record:
                    self.state[key] = record[key]
            if record['event'] == 'evaluation_start':
                self.state['simulation_time'] = None
            self.state['phase'] = record['event']
            self.last_progress = monotonic()
            self._write(record)

    def warning(self, message, category, filename, lineno, file=None, line=None):
        with self.lock:
            self._write(dict(event='warning', category=category.__name__,
                             message=str(message), filename=str(filename), line=int(lineno),
                             order_context=getattr(message, 'order_context', None)))

    def heartbeat(self):
        with self.lock:
            self._write(dict(event='heartbeat',
                             seconds_since_progress=round(monotonic() - self.last_progress, 3)))

    def _heartbeat(self):
        while not self.stop.wait(self.interval):
            self.heartbeat()

    def finish(self):
        self.stop.set()
        if self.thread is not None:
            self.thread.join()

    def __exit__(self, exc_type, exc, traceback):
        self.finish()
        self.stream.close()


def _load_execution():
    # Import after logging starts: heavy dependency imports can also take time.
    from abides_gym.execution.learning import evaluate, load_bundle
    return evaluate, load_bundle


class BenchmarkSetupError(ValueError):
    pass


def run_benchmark(checkpoint, output, trajectories=100, seed_start=None,
                  progress_every=10, heartbeat_seconds=30, stack_after=0, device='cpu', mode='moe'):
    checkpoint, output = Path(checkpoint), Path(output)
    if mode not in ('moe', 'g', 'f', 'a'):
        raise BenchmarkSetupError('mode must be moe, g, f, or a')
    try:
        metadata = provenance.validate_checkpoint(checkpoint)
        if isinstance(trajectories, bool) or not isinstance(trajectories, int) or trajectories < 1:
            raise ValueError('trajectories must be a positive integer')
        used_seeds = [seed for part in provenance.seed_partitions(metadata).values() for seed in part]
        first = seed_start if seed_start is not None else max(used_seeds) + 1
        if isinstance(first, bool) or not isinstance(first, int):
            raise ValueError('seed_start must be an integer')
        seeds = list(range(first, first + trajectories))
        partitions = provenance.seed_partitions(metadata, seeds)
        generation = provenance.generation_provenance(
            metadata, dict(checkpoint=str(checkpoint.resolve()), output=str(output.resolve()),
                           trajectories=trajectories, seed_start=first,
                           progress_every=progress_every, heartbeat_seconds=heartbeat_seconds,
                           stack_after=stack_after, device=str(device), mode=mode), checkpoint=checkpoint)
        generation['seed_partitions'] = partitions
    except (ValueError, TypeError) as error:
        raise BenchmarkSetupError(str(error)) from error
    summary_path = output.with_suffix('.summary.json')
    progress_path = output.with_suffix('.progress.jsonl')
    fill_dir = output.with_suffix('.fills')
    metric_outputs = metric_report.report_paths(output)
    for path in (output, summary_path, progress_path, fill_dir, *metric_outputs.values()):
        if path.exists():
            raise FileExistsError('output already exists: {}. Select a fresh --output path; '
                                  'completed rows are preserved, but automatic resume is not implemented.'
                                  .format(path))
    output.parent.mkdir(parents=True, exist_ok=True)
    # Claim the summary exclusively before any long work. Later updates replace
    # only this run's own summary; no existing summary/output may be overwritten.
    with summary_path.open('x', encoding='utf-8') as stream:
        json.dump(dict(status='initializing', provenance=generation), stream, indent=2)
    fill_dir.mkdir(exist_ok=False)
    rows = []
    warning_counts = {}
    invalid_price_counts = {}
    compute = {'requested_device': str(device), 'policy_device': None}
    fill_ledgers = {}
    started = monotonic()

    def save_summary(status, error=None):
        summary = {
            'status': status, 'market_profile': 'xu2025', 'policy_mode': mode,
            'checkpoint': str(checkpoint.resolve()),
            'provenance': generation,
            'fill_ledgers': dict(fill_ledgers),
            'outputs': {name: provenance.output_identity(path)
                        for name, path in (('csv', output), ('progress', progress_path),
                                           *metric_outputs.items()) if path.is_file()},
            'compute': compute,
            'requested_trajectory_count': trajectories,
            'trajectory_count': len(rows),
            'requested_seeds': seeds, 'seeds': [int(row['seed']) for row in rows],
            'metrics': summarize(rows) if rows else {},
            'elapsed_seconds': round(monotonic() - started, 3),
            'warning_records_by_seed': dict(warning_counts),
            'invalid_limit_price_warning_records_by_seed': dict(invalid_price_counts),
            'warning_count_note': 'Counts are emitted warnings under Python warning filters, not all rejected orders.',
            'comparison_note': (
                'SELL normalized fill PnL reconciles with slippage_reward (cents per '
                'original parent-order share); published Xu Table 1 Profit scaling is '
                'not verified. Execution Cost implements the author public-code '
                'sum(abs(step PnL))/parent size in local cents/share; Table 1 equivalence is N/A. '
                'See .metrics.md and .published_comparison.csv for units and limitations.'
            ),
        }
        if error is not None:
            summary['error'] = error
        temporary = summary_path.with_suffix(summary_path.suffix + '.tmp')
        temporary.write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
        temporary.replace(summary_path)
        return summary

    with ProgressLog(progress_path, heartbeat_seconds) as progress:
        progress(dict(event='benchmark_start', trajectory_count=trajectories,
                      first_seed=first, last_seed=seeds[-1], mode=mode, checkpoint=str(checkpoint),
                      csv=str(output), summary=str(summary_path), progress_log=str(progress_path)))
        with output.open('x', newline='', encoding='utf-8') as stream:
            writer = None
            if stack_after > 0:
                faulthandler.dump_traceback_later(stack_after, repeat=True)
            try:
                save_summary('running')
                with warnings.catch_warnings():
                    def show_warning(message, category, filename, lineno, file=None, line=None):
                        seed_key = str(progress.state.get('seed'))
                        warning_counts[seed_key] = warning_counts.get(seed_key, 0) + 1
                        if 'order discarded. Limit price (' in str(message):
                            invalid_price_counts[seed_key] = invalid_price_counts.get(seed_key, 0) + 1
                        progress.warning(message, category, filename, lineno, file, line)

                    warnings.showwarning = show_warning
                    progress(dict(event='checkpoint_loading'))
                    evaluate, load_bundle = _load_execution()
                    if 'fill_callback' not in inspect.signature(evaluate).parameters:
                        raise RuntimeError('evaluation lacks required per-fill ledger callback')
                    from abides_gym.execution.fills import write_fill_ledger
                    experts, router, _ = load_bundle(checkpoint, device=device, report=progress)
                    compute = dict(experts[0].compute)
                    save_summary('running')
                    for index, seed in enumerate(seeds, 1):
                        progress(dict(event='trajectory_start', seed=seed, step=0,
                                      simulation_time=None, trajectory_index=index))
                        captured = []

                        def export_fills(episode_seed, records, result):
                            if episode_seed != seed or captured:
                                raise RuntimeError('unexpected/duplicate fill ledger callback')
                            path = fill_dir / ('seed_{}.csv'.format(seed))
                            provenance.validate_fill_records(records, result)
                            write_fill_ledger(path, records)
                            fill_ledgers[str(seed)] = provenance.output_identity(path)
                            captured.append(dict(result))

                        episode_rows = evaluate(experts, [seed], router, mode=mode, profile='xu2025',
                                                progress=progress, progress_every=progress_every,
                                                fill_callback=export_fills)
                        if (len(episode_rows) != 1 or int(episode_rows[0]['seed']) != seed
                                or episode_rows[0].get('mode') != mode):
                            raise RuntimeError('evaluation returned an unexpected trajectory')
                        row = episode_rows[0]
                        if captured != [row]:
                            raise RuntimeError('evaluation did not export its reconciled fill ledger')
                        if writer is None:
                            writer = csv.DictWriter(stream, fieldnames=list(row))
                            writer.writeheader()
                        writer.writerow(row)
                        stream.flush()
                        os.fsync(stream.fileno())
                        rows.append(row)
                        save_summary('running')
                        elapsed = monotonic() - started
                        progress(dict(event='trajectory_complete', seed=seed,
                                      completed_trajectories=len(rows), reward=float(row['reward']),
                                      executed=int(row['executed']), remaining=int(row['remaining']),
                                      execution_cost=row.get('execution_cost'),
                                      eta_seconds=round(elapsed / len(rows) * (trajectories-len(rows)), 1)))
                metric_report.export_metric_report(
                    rows, output,
                    source_summary=dict(status='complete', market_profile='xu2025',
                                        seeds=seeds, provenance=generation))
                progress(dict(event='benchmark_complete', completed_trajectories=len(rows),
                              csv=str(output), summary=str(summary_path), metrics=summarize(rows),
                              metric_report=str(metric_outputs['markdown'])))
                progress.finish()
                summary = save_summary('complete')
                return summary
            except BaseException as error:
                status = 'interrupted' if isinstance(error, KeyboardInterrupt) else 'error'
                details = dict(type=type(error).__name__, message=str(error),
                               seed=progress.state.get('seed'), step=progress.state.get('step'),
                               phase=progress.state.get('phase'))
                progress(dict(event='benchmark_' + status, completed_trajectories=len(rows), error=details))
                progress.finish()
                save_summary(status, details)
                raise
            finally:
                if stack_after > 0:
                    faulthandler.cancel_dump_traceback_later()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, help='trained format-v2 checkpoint directory')
    parser.add_argument('--device', default='cpu', help='policy device: cpu, cuda, cuda:N, or auto')
    parser.add_argument('--mode', choices=('moe', 'g', 'f', 'a'), default='moe',
                        help='frozen policy to evaluate; use identical seeds for a four-policy comparison')
    parser.add_argument('--output', default=str(ROOT / 'results' / 'xu2025-baseline.csv'))
    parser.add_argument('--trajectories', type=int, default=100)
    parser.add_argument('--seed-start', type=int, default=None,
                        help='first held-out seed; default is one past every seed in the checkpoint manifest')
    parser.add_argument('--progress-every', type=int, default=10,
                        help='report first, final and every N completed decision steps')
    parser.add_argument('--heartbeat-seconds', type=float, default=30,
                        help='report wall-clock liveness and last progress; 0 disables')
    parser.add_argument('--stack-after', type=float, default=0,
                        help='optional repeated stack dump interval in seconds; 0 disables (no abort)')
    args = parser.parse_args(argv)
    if args.trajectories < 1 or (args.seed_start is not None and args.seed_start < 0):
        parser.error('--trajectories must be positive and --seed-start nonnegative')

    if (args.progress_every < 1 or not np.isfinite(args.heartbeat_seconds)
            or args.heartbeat_seconds < 0 or not np.isfinite(args.stack_after) or args.stack_after < 0):
        parser.error('progress-every must be positive; heartbeat-seconds and stack-after finite and nonnegative')
    try:
        run_benchmark(args.checkpoint, args.output, args.trajectories, args.seed_start,
                      args.progress_every, args.heartbeat_seconds, args.stack_after,
                      device=args.device, mode=args.mode)
    except (BenchmarkSetupError, FileExistsError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()

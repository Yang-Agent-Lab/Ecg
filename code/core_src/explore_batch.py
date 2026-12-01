"""Single-task and reporting entry point for the 48 approved configurations."""
import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

SOURCES = ('PTB-XL', 'Chapman-Ningbo', 'CPSC')
METHODS = tuple(f'M{i:02}' for i in range(1, 17))


def task_name(method, source, seed=42):
    if method not in METHODS or source not in SOURCES or seed != 42:
        raise ValueError('task is outside approved configuration')
    return f'{method}__{source}__seed{seed}'


def run_task(method, source, pilot, root, device='cpu', smoke=False):
    key = task_name(method, source)
    output = Path(root) / key
    if method in ('M01', 'M02', 'M05'):
        from explore_baselines import run_baseline_task
        return run_baseline_task(method, pilot, source, output, smoke=smoke)
    from explore_train import train_neural_task
    return train_neural_task(method, pilot, source, output, device,
                             epochs=1 if smoke else 40, batch_size=8 if smoke else 128,
                             smoke=smoke)


def summarize(root, destination):
    root = Path(root); rows = []
    for method in METHODS:
        for source in SOURCES:
            key = task_name(method, source); folder = root / key
            result = folder / 'result.json'; failure = folder / 'failure.json'
            row = {'method_id': method, 'fold_source': source, 'seed': 42,
                   'status': 'pending', 'macro_auroc': '', 'macro_ap': '',
                   'macro_f1': '', 'macro_precision': '', 'macro_recall': '',
                   'n_classes': ''}
            if failure.exists():
                row['status'] = 'failed'
            elif result.exists():
                data = json.loads(result.read_text())
                if (data.get('method_id'), data.get('fold_source'), data.get('seed')) != (method, source, 42):
                    raise ValueError(f'result identity mismatch: {result}')
                # A smoke cannot stand in for a development task.
                if data.get('smoke', False):
                    row['status'] = 'smoke_only'
                elif data.get('exit', data.get('status')) == 'completed':
                    metrics = data['metrics']; row['status'] = 'completed'
                    for name in ('auroc', 'ap', 'f1', 'precision', 'recall'):
                        row['macro_' + name] = metrics['macro'][name]
                    row['n_classes'] = metrics['n_classes']
            elif folder.exists():
                row['status'] = 'incomplete'
            rows.append(row)
    destination = Path(destination); destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open('x', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    summaries = []
    for method in METHODS:
        selected = [r for r in rows if r['method_id'] == method and r['status'] == 'completed']
        values = [float(r['macro_auroc']) for r in selected]
        summaries.append({'method_id': method, 'completed_folds': len(values),
                          'macro_auroc_mean': float(np.mean(values)) if len(values) == 3 else None,
                          'macro_auroc_sd': float(np.std(values, ddof=1)) if len(values) == 3 else None})
    return {'rows': len(rows), 'methods': summaries}


def queue(allocation, server, pilot, root, expected_sha256, smoke=False, limit=None):
    """Run one validated server partition; separate CPU and four GPU lanes."""
    allocation = Path(allocation); raw = allocation.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != expected_sha256:
        raise ValueError('allocation SHA mismatch')
    tasks = json.loads(raw)['tasks']
    expected = {(m, s, 42) for m in METHODS for s in SOURCES}
    actual = [(t['method'], t['validation_source'], t['seed']) for t in tasks]
    if len(actual) != 48 or set(actual) != expected or len(set(actual)) != 48:
        raise ValueError('allocation is not the unique approved 48 tasks')
    if server not in ('yxz', 'lj') or any(t['server'] not in ('yxz', 'lj') for t in tasks):
        raise ValueError('invalid allocation server')
    for t in tasks:
        required = 'cpu' if t['method'] in ('M01', 'M02', 'M05') else 'gpu'
        if t['resource'] != required:
            raise ValueError('resource assignment mismatch')
    partition = [t for t in tasks if t['server'] == server]
    if len(partition) != 24:
        raise ValueError('server partition must contain 24 tasks')
    if limit is not None:
        if not smoke or not 1 <= limit <= 24:
            raise ValueError('task limit allowed only for smoke')
        partition = partition[:limit]
    root = Path(root); root.mkdir(parents=True, exist_ok=True)
    lock = root / ('queue_' + server)
    lock.mkdir(exist_ok=False)
    if any((root / task_name(t['method'], t['validation_source'])).exists() for t in partition):
        raise ValueError('task output already exists; preserve existing work')
    (lock/'identity.json').write_text(json.dumps({'server': server, 'allocation_sha256': digest,
        'pilot': str(Path(pilot).resolve()), 'smoke': smoke, 'task_count': len(partition)}, indent=2))
    cpu = [t for t in partition if t['resource'] == 'cpu']
    gpu = [t for t in partition if t['resource'] == 'gpu']
    lanes = [(cpu, 'cpu')] + [(gpu[i::4], f'cuda:{i}') for i in range(4)]
    def worker(lane):
        selected, device = lane; results = []
        for t in selected:
            key = task_name(t['method'], t['validation_source'])
            command = [sys.executable, str(Path(__file__).resolve()), 'task', '--method', t['method'],
                       '--source', t['validation_source'], '--pilot', str(pilot), '--root', str(root), '--device', device]
            if smoke: command.append('--smoke')
            env = os.environ.copy(); env.update({'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'NUMBA_NUM_THREADS': '1'})
            with (lock/(key+'.log')).open('x') as log:
                completed = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env)
            row = {'task': key, 'exit_code': completed.returncode, 'device': device}
            (lock/(key+'.exit.json')).write_text(json.dumps(row))
            results.append(row)
        return results
    with ThreadPoolExecutor(max_workers=5) as pool:
        results = [item for lane in pool.map(worker, lanes) for item in lane]
    receipt = {'server': server, 'allocation_sha256': digest, 'smoke': smoke, 'results': results}
    (lock/'queue_result.json').write_text(json.dumps(receipt, indent=2))
    return receipt


def main():
    p = argparse.ArgumentParser(); sub = p.add_subparsers(dest='command', required=True)
    t = sub.add_parser('task'); t.add_argument('--method', required=True); t.add_argument('--source', required=True)
    t.add_argument('--pilot', required=True); t.add_argument('--root', required=True)
    t.add_argument('--device', default='cpu'); t.add_argument('--smoke', action='store_true')
    s = sub.add_parser('summary'); s.add_argument('--root', required=True); s.add_argument('--output', required=True)
    q = sub.add_parser('queue'); q.add_argument('--allocation', required=True); q.add_argument('--allocation-sha256', required=True)
    q.add_argument('--server', choices=('yxz', 'lj'), required=True); q.add_argument('--pilot', required=True); q.add_argument('--root', required=True)
    q.add_argument('--smoke', action='store_true'); q.add_argument('--limit', type=int)
    args = p.parse_args()
    if args.command == 'task':
        run_task(args.method, args.source, args.pilot, args.root, args.device, args.smoke)
    elif args.command == 'summary':
        print(json.dumps(summarize(args.root, args.output), allow_nan=False))
    else:
        result = queue(args.allocation, args.server, args.pilot, args.root, args.allocation_sha256, args.smoke, args.limit)
        print(json.dumps(result, allow_nan=False))
        if any(x['exit_code'] != 0 for x in result['results']): raise SystemExit(1)


if __name__ == '__main__':
    main()

"""Run an unchanged command and forward its actual epoch JSON events."""
import argparse
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

from ecg_tracking import ECGTracker


def event_metrics(event):
    if not isinstance(event, dict):
        return None
    kind = event.get('event')
    axis = 'epoch' if kind == 'epoch_end' else 'batch' if kind in ('progress', 'metrics') else None
    step = event.get(axis) if axis else None
    if not isinstance(step, int) or isinstance(step, bool) or step < 0:
        return None
    values = event.get('metrics', event)
    if not isinstance(values, dict):
        return None
    aliases = {'train_loss': 'train/loss', 'val_loss': 'val/loss', 'lr': 'train/lr'}
    if axis == 'epoch':
        aliases['loss'] = 'train/loss'
    metrics = {aliases.get(k, f'{axis}/{k}'): v for k, v in values.items()
               if k not in ('event', axis) and isinstance(v, (int, float)) and not isinstance(v, bool)}
    metrics[axis] = step
    return metrics, step


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--name', required=True)
    p.add_argument('--metadata', default='{}', help='JSON object or @path')
    p.add_argument('--mode', choices=['online', 'offline', 'local', 'disabled'])
    p.add_argument('--workspace')
    p.add_argument('--logdir')
    p.add_argument('--jsonl', help='tail this existing event file instead of parsing stdout')
    p.add_argument('--final-json', help='existing result JSON to record once after command exit')
    p.add_argument('command', nargs=argparse.REMAINDER)
    a = p.parse_args(argv)
    cmd = a.command[1:] if a.command[:1] == ['--'] else a.command
    if not cmd:
        p.error('a command after -- is required')
    metadata = json.loads(Path(a.metadata[1:]).read_text() if a.metadata.startswith('@') else a.metadata)
    try:
        tracker = ECGTracker(a.name, metadata, mode=a.mode, workspace=a.workspace, logdir=a.logdir)
    except Exception:
        tracker = None

    def consume(line):
        try:
            parsed = event_metrics(json.loads(line))
            if parsed and tracker:
                metrics, step = parsed
                metrics['runtime/elapsed_seconds'] = time.monotonic() - started
                tracker.log(metrics, step=step)
        except (ValueError, TypeError):
            pass

    stop = threading.Event()
    def tail():
        offset = 0
        pending = ''
        while True:
            try:
                with open(a.jsonl, encoding='utf-8') as f:
                    f.seek(offset)
                    pending += f.read()
                    offset = f.tell()
                lines = pending.split('\n')
                pending = lines.pop()
                for line in lines:
                    consume(line)
            except (OSError, UnicodeError):
                pass
            if stop.is_set():
                if pending:
                    consume(pending)
                return
            stop.wait(.1)

    thread = None
    try:
        started = time.monotonic()
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=1, text=True, errors='replace')
        if a.jsonl:
            thread = threading.Thread(target=tail, daemon=True)
            thread.start()
        for line in proc.stdout:
            print(line, end='', flush=True)
            if not a.jsonl:
                consume(line)
        code = proc.wait()
    except OSError as e:
        print(str(e), file=sys.stderr)
        code = 127
    finally:
        stop.set()
        if thread:
            thread.join(timeout=2)
    if tracker:
        final = {'final_event/exit_code': code}
        def collect(value, prefix):
            if isinstance(value, dict):
                for key, item in value.items():
                    collect(item, prefix + '/' + str(key))
            elif isinstance(value, (int, float)) and not isinstance(value, bool):
                import math
                if math.isfinite(value):
                    final[prefix] = value
        if a.final_json:
            try:
                collect(json.loads(Path(a.final_json).read_text()), 'final_event')
            except (OSError, ValueError, TypeError):
                pass
        tracker.log(final)
        tracker.finish('completed' if code == 0 else 'failed')
    return code


if __name__ == '__main__':
    sys.exit(main())

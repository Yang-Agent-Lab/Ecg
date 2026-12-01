"""Non-blocking, process-isolated SwanLab adapter; see SWANLAB_USAGE.md."""
import json
import math
import os
from pathlib import Path
import queue
import subprocess
import sys
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parent.parent
FIELDS = ('study_line', 'stage', 'model', 'target', 'datasets', 'seed', 'version',
          'source_files', 'original_git_commit', 'import_git_commit')


def _safe(value):
    if isinstance(value, dict):
        return {str(k): _safe(v) for k, v in value.items()
                if not any(s in ''.join(c for c in str(k).lower() if c.isalnum())
                           for s in ('apikey', 'password', 'token', 'secret', 'authorization', 'cookie'))}
    if isinstance(value, (list, tuple)):
        return [_safe(v) for v in value]
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    # In particular, do not call .item() on tensors: it may synchronize the GPU.
    raise TypeError('Tracking accepts JSON primitives only, not tensors or nonfinite values')


def _atomic(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, allow_nan=False), encoding='utf-8')
    os.replace(tmp, path)


class ECGTracker:
    def __init__(self, experiment_name, config, project='ECG-Research', workspace=None,
                 mode=None, run_id=None, logdir=None, tags=None):
        self._closed = True
        self.spool_dir = None
        try:
            self._setup(experiment_name, config, project, workspace, mode, run_id, logdir, tags)
        except Exception:
            self._closed = True

    def _setup(self, experiment_name, config, project, workspace, mode, run_id, logdir, tags):
        settings = json.loads((ROOT / 'experiments' / 'configs' / 'tracking_config.json').read_text())
        self.project = project
        self.workspace = workspace or os.getenv('ECG_TRACKING_WORKSPACE') or settings.get('workspace')
        self.mode = mode or os.getenv('ECG_TRACKING_MODE') or settings.get('mode', 'online')
        base = Path(logdir or os.getenv('ECG_TRACKING_LOGDIR') or settings['logdir']).expanduser()
        base = base if base.is_absolute() else ROOT / base
        base.mkdir(parents=True, exist_ok=True)
        self.spool_dir = Path(tempfile.mkdtemp(prefix='ecg-', dir=base))
        metadata = {k: 'unknown' for k in FIELDS}
        metadata.update(_safe(config or {}))
        manifest = dict(name=experiment_name, config=metadata, project=project,
                        workspace=self.workspace, mode=self.mode, id=run_id,
                        tags=tags, log_dir=str((self.spool_dir / 'sdk').resolve()))
        _atomic(self.spool_dir / 'manifest.json', _safe(manifest))
        self._queue = queue.Queue(maxsize=4096)
        self._closed = False
        self._counter = 0
        self._writer = threading.Thread(target=self._write, daemon=True)
        self._writer.start()
        self._worker = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), '--worker', str(self.spool_dir.resolve())],
                                        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                        start_new_session=True, env={**os.environ, 'ECG_TRACKING_PARENT_PID': str(os.getpid())})

    @property
    def run_url(self):
        if self.spool_dir is None:
            return None
        p = self.spool_dir / 'run_url.txt'
        return p.read_text(encoding='utf-8').strip() if p.exists() else None

    def _write(self):
        while True:
            item = self._queue.get()
            try:
                if item is None:
                    return
                self._counter += 1
                _atomic(self.spool_dir / ('%012d.json' % self._counter), item)
            except Exception as exc:
                try:
                    _atomic(self.spool_dir / 'writer_error.json', {'error_type': type(exc).__name__})
                except Exception:
                    pass
            finally:
                self._queue.task_done()

    def log(self, metrics, step=None):
        if self._closed:
            return False
        try:
            payload = _safe(metrics)
            if not isinstance(payload, dict):
                return False
            self._queue.put_nowait({'kind': 'log', 'metrics': payload, 'step': step})
            return True
        except (TypeError, ValueError, queue.Full):
            return False

    def log_media(self, media, step=None):
        """Queue {'key': str, 'options': JSON object, 'caption': optional str}."""
        if self._closed:
            return False
        try:
            data = _safe(media)
            if (not isinstance(data, dict) or not isinstance(data.get('key'), str)
                    or not data['key'] or not isinstance(data.get('options'), dict)
                    or (data.get('caption') is not None and not isinstance(data['caption'], str))
                    or data != media):
                return False
            self._queue.put_nowait({'kind': 'echarts', 'media': data, 'step': step})
            return True
        except (TypeError, ValueError, queue.Full):
            return False

    def finish(self, status='completed'):
        if self._closed:
            return
        self._closed = True
        try:
            self._queue.put({'kind': 'finish', 'status': status}, timeout=1)
            self._queue.put(None, timeout=1)
        except queue.Full:
            try:
                _atomic(self.spool_dir / 'writer_error.json', {'error_type': 'QueueFull'})
            except OSError:
                pass
        self._writer.join(timeout=2)
        try:
            _atomic(self.spool_dir / 'finish_requested.json', {'writer_finished': not self._writer.is_alive()})
        except OSError:
            pass


def _execute(path):
    path = Path(path)
    _atomic(path / 'worker_phase.json', {'phase': 'import_sdk'})
    import swanlab
    manifest = json.loads((path / 'manifest.json').read_text())
    # On retries use the same explicit ID when supplied; do not invent experiment IDs.
    settings = swanlab.Settings(interactive=False, probe={'git': False, 'requirements': False})
    _atomic(path / 'worker_phase.json', {'phase': 'initialize_sdk'})
    run = swanlab.init(**manifest, public=False, on_online_error='offline', settings=settings)
    try:
        url = run.url
    except ValueError:
        url = None
    if url:
        (path / 'run_url.txt').write_text(str(url), encoding='utf-8')
    seen = set()
    batch_defined = set()
    _atomic(path / 'worker_phase.json', {'phase': 'send_events'})
    while True:
        for event_path in sorted(path.glob('[0-9]*.json')):
            if event_path.name in seen:
                continue
            event = json.loads(event_path.read_text())
            if event['kind'] == 'finish':
                _atomic(path / 'worker_phase.json', {'phase': 'finish_sdk'})
                state = {'completed': 'success', 'failed': 'crashed', 'aborted': 'aborted'}.get(event['status'], 'success')
                run.finish(state=state, async_log_timeout=1)
                try:
                    mode = run.mode
                except (AttributeError, ValueError, AssertionError):
                    mode = 'unknown'
                _atomic(path / 'worker_result.json', {'mode': mode,
                        'state': 'OFFLINE_SAVED' if mode == 'offline' else 'SDK_FINISHED_UNVERIFIED'})
                return
            if event['kind'] == 'echarts':
                class Chart:
                    def dump_options(self):
                        return json.dumps(event['media']['options'], ensure_ascii=False, allow_nan=False)
                run.log_echarts(key=event['media']['key'], data=Chart(),
                                caption=event['media'].get('caption'), step=event['step'])
            else:
                if 'batch' in event['metrics']:
                    for key in event['metrics']:
                        if key != 'batch' and key not in batch_defined:
                            run.define_metric(key, x_axis='batch')
                            batch_defined.add(key)
                run.log(event['metrics'], step=event['step'])
            seen.add(event_path.name)
        time.sleep(.1)


def _supervise(path):
    path = Path(path)
    parent = int(os.environ.get('ECG_TRACKING_PARENT_PID', '0'))
    child = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), '--execute', str(path)],
                             stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    state_path = path / 'worker_status.json'
    def state(status, reason=None):
        _atomic(state_path, {'state': status, 'supervisor_pid': os.getpid(), 'worker_pid': child.pid,
                             'reason': reason, 'updated_at': time.time()})
    state('running')
    deadline = None
    while child.poll() is None:
        parent_alive = False
        if parent:
            try:
                os.kill(parent, 0)
                parent_alive = True
            except (ProcessLookupError, PermissionError):
                pass
        if deadline is None and ((path / 'finish_requested.json').exists() or not parent_alive):
            deadline = time.monotonic() + 60
            state('flushing')
        if deadline is not None and time.monotonic() >= deadline:
            child.terminate()
            try:
                child.wait(timeout=2)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
            state('failed', 'flush_timeout_60s')
            return 1
        time.sleep(.1)
    error_path = path / 'worker_error.json'
    reason = None
    if child.returncode:
        try:
            reason = json.loads(error_path.read_text()).get('error_type')
        except (OSError, ValueError):
            reason = 'worker_exit_' + str(child.returncode)
    try:
        phase = json.loads((path / 'worker_phase.json').read_text()).get('phase')
    except (OSError, ValueError):
        phase = 'unknown'
    final_state = 'failed'
    if child.returncode == 0:
        try:
            final_state = json.loads((path / 'worker_result.json').read_text())['state']
        except (OSError, ValueError, KeyError):
            final_state = 'SDK_FINISHED_UNVERIFIED'
    state(final_state, (str(phase) + ':' + str(reason)) if reason else None)
    return child.returncode


if __name__ == '__main__' and len(sys.argv) == 3:
    if sys.argv[1] == '--worker':
        sys.exit(_supervise(sys.argv[2]))
    if sys.argv[1] == '--execute':
        try:
            _execute(sys.argv[2])
        except Exception as exc:
            try:
                _atomic(Path(sys.argv[2]) / 'worker_error.json', {'error_type': type(exc).__name__})
            except Exception:
                pass
            sys.exit(1)

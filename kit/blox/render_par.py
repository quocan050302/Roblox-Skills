"""[ENHANCED] Render EPDIR/scene.blend with HF1.ASYNC persistent Blender workers, dynamic chunking,
incremental verified frame ledger, lease/epoch ownership & legacy fallback:
- Persistent headless Blender workers (`render_worker.py --persistent`) eliminating repeated
  cold startup, `.blend` reload, and EEVEE shader warmup across dynamic chunks!
- Dynamic small-chunk work queue (`--dynamic-chunk`) with strict lease/epoch/attempt ownership:
  workers write to lease-scoped staged paths and the coordinator verifies ownership + Pillow decode
  + dimensions + SHA-256 BEFORE atomic `os.replace` promotion into `frames/%05d.jpg`!
- Incremental verified frame ledger (`FRAME_LEDGER.jsonl`) eliminating O(N^2) directory rescans!
- Automatic worker RSS recycling (`--max-worker-rss-mb`) & crash requeue + clean process-tree teardown.
- 100% preserved legacy fallback (`--legacy-render` or `BLOX_LEGACY_RENDER=1`) for matched A0/B10
  same-quality benchmarking and mock-Blender tests.

Usage:
  python render_par.py EPDIR [K=1] [--frames 0,30,60|10..40] [--out frames] [--resume]
                                   [--chunk-size 60] [--dynamic-chunk 16] [--timeout 1800]
                                   [--isolate-stale] [--legacy-render] [--order forward|reverse|shuffled]
                                   [--max-worker-rss-mb 5200] [--telemetry-out render_telemetry.json]
"""
import collections
import glob
import hashlib
import json
import math
import os
import queue
import random
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = Path(HERE).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / 'scripts'
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
import engine_info
import run_manifest
import runtime_paths

WORKER = os.path.join(HERE, 'render_worker.py')
EVENT_PREFIX = 'RBX_WORKER_EVENT:'
LEDGER_FILENAME = 'FRAME_LEDGER.jsonl'


def _expected_dims(spec):
    aspect = os.environ.get('BLOX_ASPECT') or spec.get('aspect', '9:16')
    if 'resolution' in spec and not os.environ.get('BLOX_ASPECT'):
        w, h = int(spec['resolution'][0]), int(spec['resolution'][1])
    elif aspect == '16:9':
        w, h = 1920, 1080
    else:
        w, h = 1080, 1920
    pct = int(os.environ.get('BLOX_RES_PERCENT', str(spec.get('res_percent', 100))))
    return (int(round(w * pct / 100.0)), int(round(h * pct / 100.0)))


def _valid_frame(out_dir, f, expected_dims=None):
    p = os.path.join(out_dir, f'{f:05d}.jpg')
    ok, _ = run_manifest.validate_jpeg_file(p, expected_dims=expected_dims)
    return ok


def _terminate_procs(procs):
    runtime_paths.terminate_process_tree(procs, grace_s=3.0)


def _sha256_file_fast(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _load_verified_ledger(ep, expected_render_key):
    """Load FRAME_LEDGER.jsonl keeping only the latest entry per frame matching expected_render_key."""
    lp = os.path.join(ep, LEDGER_FILENAME)
    out = {}
    if not os.path.isfile(lp):
        return out
    try:
        with open(lp, encoding='utf8') as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if expected_render_key and rec.get('render_key') != expected_render_key:
                    continue
                if rec.get('status') == 'PROMOTED' and isinstance(rec.get('frame'), int):
                    out[int(rec['frame'])] = rec
    except Exception:
        return {}
    return out


def _append_ledger_record(ep, rec):
    lp = os.path.join(ep, LEDGER_FILENAME)
    with open(lp, 'a', encoding='utf8') as fh:
        fh.write(json.dumps(rec, separators=(',', ':')) + '\n')


def _cleanup_staged_files(out_dir):
    for p in glob.glob(os.path.join(out_dir, '.staged_*.jpg')):
        try:
            os.remove(p)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Coordinator-Verified Staged Promotion Helper (Exported for Unit Testing!)
# ---------------------------------------------------------------------------

def promote_staged_frame(
    staged_path,
    out_dir,
    frame,
    epoch,
    attempt,
    active_leases,
    expected_dims=None,
    render_key='',
    worker_id=0,
    elapsed_s=0.0,
    rss_mb=None,
):
    """Verify active lease ownership + full Pillow JPEG decode + dims BEFORE atomic promotion.

    Rejects late/stale worker outputs whose `(epoch, attempt)` no longer owns `frame`!
    Returns `(ok, reason_or_record)`.
    """
    owner = active_leases.get(int(frame))
    if owner is None or owner != (int(epoch), int(attempt)):
        try:
            if os.path.exists(staged_path):
                os.remove(staged_path)
        except OSError:
            pass
        return False, f'stale_lease_rejected(got=({epoch},{attempt}),active={owner})'

    ok, info = run_manifest.validate_jpeg_file(staged_path, expected_dims=expected_dims)
    if not ok:
        try:
            if os.path.exists(staged_path):
                os.remove(staged_path)
        except OSError:
            pass
        return False, f'invalid_staged_jpeg({info})'

    file_sha = _sha256_file_fast(staged_path)
    file_sz = os.path.getsize(staged_path)
    dst = os.path.join(out_dir, f'{int(frame):05d}.jpg')
    os.replace(staged_path, dst)
    active_leases.pop(int(frame), None)
    rec = {
        'status': 'PROMOTED',
        'frame': int(frame),
        'dims': list(info),
        'bytes': int(file_sz),
        'sha256': file_sha,
        'render_key': str(render_key or ''),
        'epoch': int(epoch),
        'attempt': int(attempt),
        'worker_id': int(worker_id),
        'elapsed_s': round(float(elapsed_s), 4),
        'rss_mb': rss_mb,
        'ts_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
    }
    return True, rec


# ---------------------------------------------------------------------------
# Persistent Worker Pool + Dynamic Chunk Queue (HF1.ASYNC 10.2 & 10.4)
# ---------------------------------------------------------------------------

class _PersistentWorker:
    def __init__(self, wid, bl_bin, blend, out_dir, log_path, epoch):
        self.wid = int(wid)
        self.epoch = int(epoch)
        self.log_path = log_path
        self.log_fh = open(log_path, 'w', encoding='utf8')
        self.events = queue.Queue()
        self.started_at = time.perf_counter()
        self.ready_at = None
        self.last_rss_mb = None
        self.frames_rendered = 0
        self.alive = True
        self.cmd = [
            bl_bin, '-b', '--factory-startup', blend,
            '--python-exit-code', '1',
            '-P', WORKER, '--', '--persistent', out_dir, '--worker-id', str(self.wid),
        ]
        self.proc = subprocess.Popen(
            self.cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding='utf8',
            errors='replace',
            bufsize=1,
            **runtime_paths.popen_isolated_kwargs(),
        )
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()

    def _read_loop(self):
        try:
            for line in self.proc.stdout:
                self.log_fh.write(line)
                self.log_fh.flush()
                if line.startswith(EVENT_PREFIX):
                    try:
                        ev = json.loads(line[len(EVENT_PREFIX):].strip())
                        self.events.put(ev)
                    except Exception:
                        pass
        finally:
            self.events.put({'type': 'eof', 'worker_id': self.wid, 'rc': self.proc.poll()})

    def wait_ready(self, timeout_s=120.0):
        deadline = time.perf_counter() + float(timeout_s)
        while time.perf_counter() < deadline:
            rem = max(0.05, deadline - time.perf_counter())
            try:
                ev = self.events.get(timeout=min(0.5, rem))
            except queue.Empty:
                if self.proc.poll() is not None:
                    raise RuntimeError(f'Worker {self.wid} exited before ready (rc={self.proc.returncode}); see {self.log_path}')
                continue
            if ev.get('type') == 'ready':
                self.ready_at = time.perf_counter()
                self.last_rss_mb = ev.get('rss_mb')
                return ev
            if ev.get('type') == 'eof':
                rc = self.proc.wait()
                raise RuntimeError(f'Worker {self.wid} exited unexpectedly before ready (rc={rc}); see {self.log_path}')
        self.kill()
        raise TimeoutError(f'Blender persistent worker {self.wid} timed out waiting for ready ({timeout_s}s)')

    def send(self, payload):
        self.proc.stdin.write(json.dumps(payload, separators=(',', ':')) + '\n')
        self.proc.stdin.flush()

    def shutdown_clean(self, grace_s=8.0):
        self.alive = False
        try:
            if self.proc.poll() is None and self.proc.stdin and not self.proc.stdin.closed:
                self.send({'op': 'shutdown'})
                self.proc.stdin.close()
        except Exception:
            pass
        try:
            self.proc.wait(timeout=grace_s)
        except Exception:
            _terminate_procs([self.proc])
            try:
                self.proc.wait(timeout=5.0)
            except Exception:
                pass
        try:
            self.log_fh.close()
        except Exception:
            pass

    def kill(self):
        self.alive = False
        _terminate_procs([self.proc])
        try:
            self.proc.wait(timeout=5.0)
        except Exception:
            pass
        try:
            self.log_fh.close()
        except Exception:
            pass


def _run_persistent_pool(
    BL, blend, out_dir, todo, K, ep,
    *,
    expected_dims=None,
    render_key='',
    dyn_chunk=16,
    timeout_s=1800.0,
    max_rss_mb=5200.0,
    max_frame_retries=2,
):
    """Run K persistent headless Blender workers pulling dynamic chunks with lease ownership & incremental ledger."""
    t_pool0 = time.perf_counter()
    log_dir = os.path.join(ep, 'worker_logs')
    os.makedirs(log_dir, exist_ok=True)
    _cleanup_staged_files(out_dir)

    work_q = collections.deque(todo)
    attempts = {int(f): 0 for f in todo}
    active_leases = {}  # frame -> (epoch, attempt)
    completed = {}      # frame -> ledger record
    epoch_counter = 0
    worker_restarts = 0
    late_rejects = 0
    startup_times = []
    frame_times = []
    peak_rss_mb = 0.0
    lock = threading.Lock()
    fatal_err = []

    eff_k = max(1, min(int(K), len(todo)))

    def _next_chunk():
        with lock:
            if not work_q:
                return None, None
            # Adaptive tail taper: shrink chunk near end so no worker stalls at the finish line!
            rem = len(work_q)
            take = max(1, min(int(dyn_chunk), math.ceil(rem / float(max(1, eff_k * 2))) if rem <= int(dyn_chunk) * eff_k * 2 else int(dyn_chunk)))
            chunk = [work_q.popleft() for _ in range(min(take, rem))]
            nonlocal epoch_counter
            epoch_counter += 1
            ep_id = epoch_counter
            for fr in chunk:
                attempts[fr] = attempts.get(fr, 0) + 1
                active_leases[fr] = (ep_id, attempts[fr])
            return ep_id, chunk

    def _requeue_uncompleted(chunk, ep_id, reason):
        with lock:
            for fr in chunk:
                if fr in completed:
                    continue
                cur_own = active_leases.get(fr)
                if cur_own is not None and cur_own[0] == ep_id:
                    active_leases.pop(fr, None)
                if attempts.get(fr, 0) <= max_frame_retries:
                    work_q.appendleft(fr)
                else:
                    fatal_err.append(f'Frame {fr} exceeded max retries ({max_frame_retries}): {reason}')

    def _worker_thread(wid):
        nonlocal worker_restarts, late_rejects, peak_rss_mb
        spawn_idx = 0
        w = None
        try:
            while True:
                with lock:
                    if fatal_err:
                        return
                ep_id, chunk = _next_chunk()
                if not chunk:
                    return

                # Spawn or recycle worker if needed
                if w is None or (max_rss_mb > 0 and w.last_rss_mb is not None and w.last_rss_mb >= max_rss_mb):
                    if w is not None:
                        print(f'  [persistent w{wid}] recycling worker at RSS={w.last_rss_mb:.1f} MiB >= {max_rss_mb:.0f} MiB', flush=True)
                        w.shutdown_clean()
                        with lock:
                            worker_restarts += 1
                    lp = os.path.join(log_dir, f'persistent_w{wid}_s{spawn_idx:02d}.log')
                    spawn_idx += 1
                    t_s0 = time.perf_counter()
                    w = _PersistentWorker(wid, BL, blend, out_dir, lp, ep_id)
                    ready_ev = w.wait_ready(timeout_s=min(180.0, timeout_s))
                    dt_s = round(time.perf_counter() - t_s0, 3)
                    with lock:
                        startup_times.append(dt_s)
                        if ready_ev.get('rss_mb'):
                            peak_rss_mb = max(peak_rss_mb, float(ready_ev['rss_mb']))

                lease_id = f'w{wid}_e{ep_id}'
                att_map = {fr: active_leases[fr][1] for fr in chunk if fr in active_leases}
                # All frames in this chunk share attempt number or we use per-frame attempt via single-attempt groups:
                # For clean retry semantics, dispatch frames grouped by attempt number (usually all identical)
                att_val = max(att_map.values()) if att_map else 1
                with lock:
                    for fr in chunk:
                        active_leases[fr] = (ep_id, att_val)

                t_c0 = time.perf_counter()
                w.send({
                    'op': 'render_chunk',
                    'lease_id': lease_id,
                    'epoch': ep_id,
                    'attempt': att_val,
                    'frames': chunk,
                })

                chunk_done = False
                chunk_err = None
                while not chunk_done:
                    if (time.perf_counter() - t_c0) > timeout_s:
                        chunk_err = f'Worker {wid} timed out after {timeout_s}s on chunk {chunk[0]}..{chunk[-1]}'
                        w.kill()
                        w = None
                        break
                    try:
                        ev = w.events.get(timeout=0.5)
                    except queue.Empty:
                        if w.proc.poll() is not None:
                            chunk_err = f'Worker {wid} crashed (rc={w.proc.returncode}) on chunk {chunk[0]}..{chunk[-1]}; see {w.log_path}'
                            w.kill()
                            w = None
                            break
                        continue

                    et = ev.get('type')
                    if et == 'frame_staged':
                        fr = int(ev['frame'])
                        rss = ev.get('rss_mb')
                        if rss is not None:
                            w.last_rss_mb = float(rss)
                        with lock:
                            if rss is not None:
                                peak_rss_mb = max(peak_rss_mb, float(rss))
                            ok_p, res_p = promote_staged_frame(
                                ev['staged_path'], out_dir, fr, int(ev['epoch']), int(ev['attempt']),
                                active_leases, expected_dims=expected_dims, render_key=render_key,
                                worker_id=wid, elapsed_s=float(ev.get('elapsed_s', 0.0)), rss_mb=rss,
                            )
                            if ok_p:
                                completed[fr] = res_p
                                frame_times.append(float(ev.get('elapsed_s', 0.0)))
                                _append_ledger_record(ep, res_p)
                                done_n = len(completed)
                                if done_n == 1 or done_n % 15 == 0 or done_n == len(todo):
                                    print(
                                        f'  [persistent w{wid}] frame {fr:05d} promoted '
                                        f'({done_n}/{len(todo)}, {ev.get("elapsed_s", 0):.2f}s, rss={rss}MB)',
                                        flush=True,
                                    )
                            else:
                                if 'stale_lease' in str(res_p):
                                    late_rejects += 1
                                else:
                                    chunk_err = f'Frame {fr} validation failed: {res_p}'
                                    break
                        w.frames_rendered += 1
                    elif et == 'chunk_done':
                        if ev.get('rss_mb') is not None:
                            w.last_rss_mb = float(ev['rss_mb'])
                        chunk_done = True
                    elif et in ('eof', 'error'):
                        chunk_err = f'Worker {wid} exited prematurely ({ev}); see {w.log_path}'
                        w.kill()
                        w = None
                        break

                if chunk_err:
                    _requeue_uncompleted(chunk, ep_id, chunk_err)
                    if 'timed out' in chunk_err:
                        with lock:
                            fatal_err.append(f'Blender worker failure: {chunk_err}')
                        return
        except Exception as exc:
            with lock:
                fatal_err.append(f'Blender persistent worker {wid} failure: {exc}')
        finally:
            if w is not None:
                w.shutdown_clean()

    threads = [threading.Thread(target=_worker_thread, args=(wi,), daemon=True) for wi in range(eff_k)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    _cleanup_staged_files(out_dir)
    if fatal_err:
        sys.exit(fatal_err[0])

    total_s = round(time.perf_counter() - t_pool0, 3)
    rec_batch = {
        'mode': 'persistent_dynamic',
        'ts_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'workers_k': eff_k,
        'dyn_chunk': int(dyn_chunk),
        'frames_requested': len(todo),
        'frames_promoted': len(completed),
        'duration_s': total_s,
        'startup_times_s': startup_times,
        'worker_restarts': worker_restarts,
        'late_lease_rejects': late_rejects,
        'peak_rss_mb': round(peak_rss_mb, 1),
        'frame_time_p50_s': round(sorted(frame_times)[len(frame_times) // 2], 4) if frame_times else None,
        'frame_time_p95_s': round(sorted(frame_times)[min(len(frame_times) - 1, int(len(frame_times) * 0.95))], 4) if frame_times else None,
    }
    with open(os.path.join(ep, 'render_batches.jsonl'), 'a', encoding='utf8') as jf:
        jf.write(json.dumps(rec_batch) + '\n')
    return rec_batch


# ---------------------------------------------------------------------------
# Legacy Per-Batch Cold-Spawn Renderer (100% Preserved Fallback)
# ---------------------------------------------------------------------------

def _run_batch_legacy(BL, blend, out_dir, todo, K, ep, batch_idx=0, resume=False, timeout_s=900):
    if not todo:
        return
    log_dir = os.path.join(ep, 'worker_logs')
    os.makedirs(log_dir, exist_ok=True)
    ch = max(1, math.ceil(len(todo) / K))
    cmds, list_paths, parts = [], [], []
    for wi in range(K):
        part = todo[wi * ch:(wi + 1) * ch]
        if not part:
            continue
        lf_path = os.path.join(ep, f'.render_batch_{batch_idx}_w{wi}.txt')
        with open(lf_path, 'w', encoding='utf8') as fh:
            fh.write('\n'.join(map(str, part)) + '\n')
        list_paths.append(lf_path)
        parts.append(part)
        cmd = [
            BL, '-b', '--factory-startup', blend,
            '--python-exit-code', '1',
            '-P', WORKER, '--', out_dir, lf_path,
        ]
        if resume:
            cmd.append('--resume')
        cmds.append(cmd)

    procs, logs = [], []
    t0 = time.time()
    for wi, c in enumerate(cmds):
        lp = os.path.join(log_dir, f'batch_{batch_idx:04d}_w{wi}.log')
        lf = open(lp, 'w', encoding='utf8')
        logs.append((lp, lf))
        procs.append(subprocess.Popen(
            c, stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT, **runtime_paths.popen_isolated_kwargs(),
        ))

    rc_errors = []
    timed_out = False
    try:
        while True:
            alive = [p for p in procs if p.poll() is None]
            failed_now = [(wi, p.returncode) for wi, p in enumerate(procs) if p.returncode not in (None, 0)]
            if failed_now:
                _terminate_procs(procs)
                break
            if not alive:
                break
            if timeout_s and (time.time() - t0) > timeout_s:
                timed_out = True
                _terminate_procs(procs)
                break
            time.sleep(0.1)
    finally:
        for wi, p in enumerate(procs):
            rc = p.wait()
            logs[wi][1].close()
            if rc != 0:
                rc_errors.append((wi, rc, logs[wi][0]))
        for lp_tmp in list_paths:
            try:
                os.remove(lp_tmp)
            except OSError:
                pass

    rec = {
        'mode': 'legacy_batch',
        'batch': batch_idx,
        'ts_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'duration_s': round(time.time() - t0, 2),
        'workers': [
            {'worker': wi, 'frames': len(parts[wi]), 'first': parts[wi][0], 'last': parts[wi][-1],
             'rc': procs[wi].returncode, 'log': logs[wi][0]}
            for wi in range(len(procs))
        ],
        'timed_out': timed_out,
    }
    with open(os.path.join(ep, 'render_batches.jsonl'), 'a', encoding='utf8') as jf:
        jf.write(json.dumps(rec) + '\n')

    if timed_out:
        sys.exit(f'Blender worker failure: batch {batch_idx} timed out after {timeout_s}s; see {log_dir}')
    if rc_errors:
        for wi, rc, lp in rc_errors:
            tail = open(lp, encoding='utf8', errors='replace').read()[-900:]
            print(f'ERROR: Blender worker {wi} (batch {batch_idx}) exited with code {rc} ({lp}):\n{tail}', file=sys.stderr)
        sys.exit(f'Blender worker failure: {len(rc_errors)} worker(s) returned nonzero in batch {batch_idx}; see {log_dir}')


def main():
    BL = os.environ.get('BLENDER') or runtime_paths.detect_blender(REPO_ROOT / 'kit') or 'blender'
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    ep = os.path.abspath(sys.argv[1])
    K = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else 1
    K = max(1, min(K, 3))
    resume = '--resume' in sys.argv
    isolate_stale = '--isolate-stale' in sys.argv
    legacy_render = ('--legacy-render' in sys.argv) or (os.environ.get('BLOX_LEGACY_RENDER', '0') == '1')
    chunk_env = int(os.environ.get('BLOX_CHUNK_SIZE', '60'))
    chunk_size = int(sys.argv[sys.argv.index('--chunk-size') + 1]) if '--chunk-size' in sys.argv else chunk_env
    chunk_size = max(15, chunk_size)
    dyn_env = int(os.environ.get('BLOX_DYNAMIC_CHUNK', '16'))
    dyn_chunk = int(sys.argv[sys.argv.index('--dynamic-chunk') + 1]) if '--dynamic-chunk' in sys.argv else dyn_env
    dyn_chunk = max(1, dyn_chunk)
    timeout_env = os.environ.get('BLOX_WORKER_TIMEOUT', '1800')
    timeout_s = float(sys.argv[sys.argv.index('--timeout') + 1]) if '--timeout' in sys.argv else float(timeout_env)
    order = sys.argv[sys.argv.index('--order') + 1] if '--order' in sys.argv else 'forward'
    max_rss_mb = float(sys.argv[sys.argv.index('--max-worker-rss-mb') + 1]) if '--max-worker-rss-mb' in sys.argv else float(os.environ.get('BLOX_MAX_WORKER_RSS_MB', '5200'))
    telemetry_out = sys.argv[sys.argv.index('--telemetry-out') + 1] if '--telemetry-out' in sys.argv else None

    blend = os.path.join(ep, 'scene.blend')
    bl_low = os.path.basename(BL).lower()
    mock_bl = (
        bl_low in ('true', 'false', 'sleep')
        or bl_low.endswith(('.sh', '.py', '.cmd', '.bat'))
    )
    if not os.path.exists(blend) and not mock_bl:
        sys.exit(f'scene.blend not found in {ep}')

    use_persistent = (not legacy_render) and (not mock_bl)

    spec_p = os.path.join(ep, 'timed.json')
    spec = json.load(open(spec_p, encoding='utf8')) if os.path.exists(spec_p) else {}
    exp_dims = _expected_dims(spec) if spec else None
    t = time.time()
    render_summary = {}

    def _order_frames(flist):
        out_f = list(flist)
        if order == 'reverse':
            out_f.reverse()
        elif order == 'shuffled':
            random.Random(42).shuffle(out_f)
        return out_f

    if '--frames' in sys.argv:
        fr = []
        for x in sys.argv[sys.argv.index('--frames') + 1].split(','):
            a, _, b = x.partition('..')
            fr += list(range(int(a), int(b or a) + 1))
        sub = sys.argv[sys.argv.index('--out') + 1] if '--out' in sys.argv else 'stills'
        out_dir = os.path.join(ep, sub)
        os.makedirs(out_dir, exist_ok=True)
        todo = [f for f in fr if not (resume and _valid_frame(out_dir, f, exp_dims))]
        if not todo:
            print(f'resume: all {len(fr)} requested frames already valid in {out_dir}', flush=True)
            return
        todo = _order_frames(todo)
        if use_persistent:
            render_summary = _run_persistent_pool(
                BL, blend, out_dir, todo, K, ep, expected_dims=exp_dims, render_key='stills',
                dyn_chunk=min(dyn_chunk, max(1, len(todo))), timeout_s=timeout_s, max_rss_mb=max_rss_mb,
            )
        else:
            _run_batch_legacy(BL, blend, out_dir, todo, K, ep, batch_idx=0, resume=resume, timeout_s=timeout_s)
        expected = fr
    else:
        fps = int(spec.get('fps', 30))
        n = int(math.ceil(float(spec['dur']) * fps))
        sub = sys.argv[sys.argv.index('--out') + 1] if '--out' in sys.argv else 'frames'
        out_dir = os.path.join(ep, sub)
        os.makedirs(out_dir, exist_ok=True)

        eng = engine_info.collect_engine_info(invoked_file=__file__)
        settings = {
            'aspect': os.environ.get('BLOX_ASPECT', spec.get('aspect', '9:16')),
            'res_percent': int(os.environ.get('BLOX_RES_PERCENT', str(spec.get('res_percent', 100)))),
            'samples': int(os.environ.get('BLOX_SAMPLES', str(spec.get('samples', 20)))),
            'branding': os.environ.get('BLOX_BRANDING', str(int(bool(spec.get('branding', False))))),
            'fps': fps,
            'expected_dims': list(exp_dims) if exp_dims else None,
        }
        r_key, r_inputs = run_manifest.compute_render_key(ep, eng['engine_sha256'], settings=settings, blender_bin=BL)
        existing_mf = run_manifest.load_manifest(ep) if sub == 'frames' else None
        existing_jpgs = [f for f in os.listdir(out_dir) if f.endswith('.jpg')] if os.path.isdir(out_dir) else []

        if sub == 'frames' and resume and existing_jpgs:
            prev_key = existing_mf.get('render_key') if existing_mf else None
            if prev_key != r_key:
                if isolate_stale:
                    quarantine = os.path.join(ep, f'frames_stale_{int(time.time())}')
                    shutil.move(out_dir, quarantine)
                    os.makedirs(out_dir, exist_ok=True)
                    print(f'manifest mismatch ({str(prev_key)[:12]} != {r_key[:12]}): quarantined stale frames -> {quarantine}', flush=True)
                else:
                    sys.exit(
                        f'Stale frame cache mismatch: manifest key {str(prev_key)[:12]} != current {r_key[:12]}. '
                        f'Re-run with --clean-frames or --isolate-stale to avoid mixing stale frames.'
                    )

        if sub == 'frames':
            mf = run_manifest.build_manifest(
                ep, eng, r_key, r_inputs, expected_frames=n, expected_dims=exp_dims,
                out_subdir=sub, workers=K, seed=int(spec.get('seed', 0)),
            )
            run_manifest.write_atomic_json(os.path.join(ep, run_manifest.MANIFEST_FILENAME), mf)

        all_frames = list(range(n))
        ledger_cached = _load_verified_ledger(ep, r_key) if (resume and sub == 'frames') else {}
        todo = []
        invalid_cached = []
        for f in all_frames:
            fp = os.path.join(out_dir, f'{f:05d}.jpg')
            if resume and os.path.exists(fp):
                # Never trust mtime alone: verify either cryptographic SHA-256 against current render_key ledger
                # OR full Pillow decode + expected_dims!
                led = ledger_cached.get(f)
                if led is not None and exp_dims is not None and tuple(led.get('dims') or ()) == tuple(exp_dims):
                    if os.path.getsize(fp) == int(led.get('bytes', -1)) and _sha256_file_fast(fp) == led.get('sha256'):
                        continue
                ok, reason = run_manifest.validate_jpeg_file(fp, expected_dims=exp_dims)
                if ok:
                    continue
                invalid_cached.append((f, reason))
                try:
                    os.remove(fp)
                except OSError:
                    pass
            todo.append(f)

        skipped = len(all_frames) - len(todo)
        if invalid_cached:
            print(f'resume: invalidated {len(invalid_cached)} corrupt/mismatched cached frame(s): {invalid_cached[:5]}', flush=True)
        if skipped:
            print(f'resume: {skipped}/{n} valid decoded frames cached (key={r_key[:12]}), rendering {len(todo)} remaining', flush=True)
        if not todo:
            print(f'rendered with 0 procs (all {n} frames cached & decoded, key={r_key[:12]}) in 0.0 s; frames on disk {n}', flush=True)
            return

        todo = _order_frames(todo)
        if use_persistent:
            render_summary = _run_persistent_pool(
                BL, blend, out_dir, todo, K, ep,
                expected_dims=exp_dims, render_key=r_key,
                dyn_chunk=dyn_chunk, timeout_s=timeout_s, max_rss_mb=max_rss_mb,
            )
        else:
            step = chunk_size * K
            for bi, start_i in enumerate(range(0, len(todo), step)):
                batch = todo[start_i:start_i + step]
                tb = time.time()
                _run_batch_legacy(BL, blend, out_dir, batch, K, ep, batch_idx=bi, resume=False, timeout_s=timeout_s)
                done_now = sum(1 for f in all_frames if _valid_frame(out_dir, f, exp_dims))
                print(f'  chunk {bi}: rendered {len(batch)} frames in {time.time() - tb:.1f}s ({done_now}/{n} total)', flush=True)
        expected = all_frames

    # Independent final exact-N verification (fast incremental check + exact on-disk file audit)
    on_disk = sorted(glob.glob(os.path.join(out_dir, '*.jpg')))
    missing = []
    bad_reasons = []
    final_ledger = _load_verified_ledger(ep, render_key if 'render_key' in locals() else (r_key if 'r_key' in locals() else '')) if use_persistent else {}
    for f in expected:
        fp = os.path.join(out_dir, f'{f:05d}.jpg')
        if not os.path.isfile(fp):
            missing.append(f)
            if len(bad_reasons) < 5:
                bad_reasons.append(f'{f}:missing')
            continue
        led = final_ledger.get(f)
        if use_persistent and led is not None and os.path.getsize(fp) == int(led.get('bytes', -1)):
            if exp_dims is None or tuple(led.get('dims') or ()) == tuple(exp_dims):
                continue
        ok, reason = run_manifest.validate_jpeg_file(fp, expected_dims=exp_dims)
        if not ok:
            missing.append(f)
            if len(bad_reasons) < 5:
                bad_reasons.append(f'{f}:{reason}')

    wall_s = round(time.time() - t, 2)
    mode_tag = 'persistent_dynamic' if use_persistent else 'legacy_batch'
    print(
        f'rendered ({mode_tag}) with {K} procs in {wall_s} s; '
        f'frames on disk {len(on_disk)}; missing {len(missing)}',
        flush=True,
    )
    if telemetry_out:
        run_manifest.write_atomic_json(telemetry_out, {
            'mode': mode_tag,
            'workers': K,
            'order': order,
            'wall_s': wall_s,
            'expected_frames': len(expected),
            'frames_on_disk': len(on_disk),
            'missing': len(missing),
            'pool_summary': render_summary,
        })
    if missing:
        sys.exit(f'Missing {len(missing)} frames: {missing[:10]} ({", ".join(bad_reasons)})')


if __name__ == '__main__':
    main()

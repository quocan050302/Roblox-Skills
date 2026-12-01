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
import re
import shutil
import signal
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
import render_cache
import run_manifest
import runtime_paths
import task_scheduler

WORKER = os.path.join(HERE, 'render_worker.py')
EVENT_PREFIX = 'RBX_WORKER_EVENT:'
LEDGER_FILENAME = 'FRAME_LEDGER.jsonl'
_STAGED_NAME_RE = re.compile(r'^\.staged_(\d+)_e(\d+)_a(\d+)_p(\d+)\.jpg$')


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


def _load_verified_ledger(ep, expected_render_key, out_subdir=None):
    """Load FRAME_LEDGER.jsonl keeping only the latest valid entry per frame matching expected_render_key.

    Resilient to truncated/malformed JSON tail lines (skips corrupt lines instead of discarding valid prefix).
    When `expected_render_key` is empty, refuses to mix unrelated keys unless `out_subdir` is explicitly matched.
    """
    lp = os.path.join(ep, LEDGER_FILENAME)
    out = {}
    if not os.path.isfile(lp):
        return out
    try:
        with open(lp, encoding='utf8', errors='replace') as fh:
            for raw in fh:
                line = raw.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                if not isinstance(rec, dict):
                    continue
                if expected_render_key:
                    if rec.get('render_key') != expected_render_key:
                        continue
                elif out_subdir is not None:
                    if rec.get('out_subdir') not in (None, out_subdir):
                        continue
                if out_subdir is not None and rec.get('out_subdir') is not None and rec.get('out_subdir') != out_subdir:
                    continue
                if rec.get('status') == 'PROMOTED' and isinstance(rec.get('frame'), int):
                    out[int(rec['frame'])] = rec
    except Exception:
        return out
    return out


def _append_ledger_record(ep, rec):
    lp = os.path.join(ep, LEDGER_FILENAME)
    with open(lp, 'a', encoding='utf8') as fh:
        fh.write(json.dumps(rec, separators=(',', ':')) + '\n')
        fh.flush()


def _cleanup_staged_files(out_dir):
    for p in glob.glob(os.path.join(out_dir, '.staged_*.jpg')):
        try:
            os.remove(p)
        except OSError:
            pass


def _validate_out_subdir(ep, sub):
    """Ensure `--out` stays strictly within `ep` and is not a symlink/junction escape."""
    sub_s = str(sub or '').strip()
    if not sub_s or os.path.isabs(sub_s):
        raise ValueError(f'Unsafe --out path (must be relative subdir): {sub!r}')
    ep_root = Path(ep).resolve()
    cand = (ep_root / sub_s).resolve()
    runtime_paths.ensure_within(cand, ep_root)
    if cand.exists() and runtime_paths.is_reparse_point(cand):
        raise ValueError(f'Refusing symlink/junction output dir: {cand}')
    return str(cand)


def _validate_staged_path_contained(staged_path, out_dir):
    """Reject path traversal, symlink/reparse points, or unexpected staged filenames."""
    if not staged_path:
        return False, 'empty_staged_path'
    try:
        od = Path(out_dir).resolve()
        sp = Path(staged_path)
        if runtime_paths.is_reparse_point(sp):
            return False, 'staged_reparse_point_rejected'
        sp_res = sp.resolve()
        runtime_paths.ensure_within(sp_res, od)
        if not sp_res.name.startswith('.staged_') or not sp_res.name.endswith('.jpg'):
            return False, f'unexpected_staged_filename({sp_res.name})'
        return True, str(sp_res)
    except Exception as exc:
        return False, f'staged_containment_failed({exc})'


# ---------------------------------------------------------------------------
# Coordinator-Verified Two-Phase Staged Promotion (Off-Lock Decode & SHA-256!)
# ---------------------------------------------------------------------------

def validate_staged_frame_offlock(staged_path, out_dir, expected_dims=None):
    """Phase 1 (OFF-LOCK): Verify containment, full Pillow JPEG decode, dims, byte size & SHA-256."""
    ok_c, path_or_err = _validate_staged_path_contained(staged_path, out_dir)
    if not ok_c:
        return False, path_or_err, None
    ok, info = run_manifest.validate_jpeg_file(path_or_err, expected_dims=expected_dims)
    if not ok:
        try:
            if os.path.exists(path_or_err):
                os.remove(path_or_err)
        except OSError:
            pass
        return False, f'invalid_staged_jpeg({info})', None
    try:
        file_sha = _sha256_file_fast(path_or_err)
        file_sz = os.path.getsize(path_or_err)
    except OSError as exc:
        return False, f'staged_read_error({exc})', None
    return True, 'OK', {'path': path_or_err, 'dims': list(info), 'bytes': int(file_sz), 'sha256': file_sha}


def commit_validated_frame(
    validated_meta,
    out_dir,
    frame,
    epoch,
    attempt,
    active_leases,
    render_key='',
    out_subdir='frames',
    worker_id=0,
    elapsed_s=0.0,
    rss_mb=None,
    shot_key='',
):
    """Phase 2 (UNDER SHORT LOCK): Re-verify active lease ownership & atomically promote validated staged JPEG."""
    staged_path = validated_meta['path']
    owner = active_leases.get(int(frame))
    if owner is None or owner != (int(epoch), int(attempt)):
        try:
            if os.path.exists(staged_path):
                os.remove(staged_path)
        except OSError:
            pass
        return False, f'stale_lease_rejected(got=({epoch},{attempt}),active={owner})'

    dst = Path(out_dir).resolve() / f'{int(frame):05d}.jpg'
    try:
        runtime_paths.atomic_replace(Path(staged_path), dst)
    except OSError as exc:
        return False, f'atomic_promote_failed({exc})'

    active_leases.pop(int(frame), None)
    rec = {
        'status': 'PROMOTED',
        'frame': int(frame),
        'dims': list(validated_meta['dims']),
        'bytes': int(validated_meta['bytes']),
        'sha256': str(validated_meta['sha256']),
        'render_key': str(render_key or ''),
        'out_subdir': str(out_subdir or 'frames'),
        'shot_key': str(shot_key or ''),
        'epoch': int(epoch),
        'attempt': int(attempt),
        'worker_id': int(worker_id),
        'elapsed_s': round(float(elapsed_s), 4),
        'rss_mb': rss_mb,
        'ts_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
    }
    return True, rec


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
    out_subdir='frames',
):
    """Verify active lease ownership + containment + full Pillow JPEG decode + dims BEFORE atomic promotion.

    Preserved backward-compatible helper used by unit tests and single-step callers.
    """
    owner = active_leases.get(int(frame))
    if owner is None or owner != (int(epoch), int(attempt)):
        ok_c, safe_p = _validate_staged_path_contained(staged_path, out_dir)
        if ok_c and os.path.exists(safe_p):
            try:
                os.remove(safe_p)
            except OSError:
                pass
        return False, f'stale_lease_rejected(got=({epoch},{attempt}),active={owner})'

    ok_v, err_v, vmeta = validate_staged_frame_offlock(staged_path, out_dir, expected_dims=expected_dims)
    if not ok_v:
        return False, err_v
    return commit_validated_frame(
        vmeta, out_dir, frame, epoch, attempt, active_leases,
        render_key=render_key, out_subdir=out_subdir, worker_id=worker_id,
        elapsed_s=elapsed_s, rss_mb=rss_mb,
    )


# ---------------------------------------------------------------------------
# Adaptive Cost-Aware Chunking & Worker Budget Helpers (R3.R2.A2)
# ---------------------------------------------------------------------------

def _build_frame_to_shot_map(spec):
    """Map frame_idx -> shot_idx from timed.json so chunk scheduler can track heterogeneous per-shot costs."""
    shots = list((spec or {}).get('shots') or [])
    fps = int((spec or {}).get('fps', 30))
    if not shots:
        return {}
    cuts = [int(round(float(s.get('t0', 0.0)) * fps)) for s in shots]
    dur = float((spec or {}).get('dur', shots[-1].get('t1', 0.0)))
    cuts.append(max(cuts[-1] + 1, int(math.ceil(dur * fps))))
    f2s = {}
    for si, (a, b) in enumerate(zip(cuts, cuts[1:])):
        for f in range(a, b):
            f2s[f] = si
    return f2s


def estimate_chunk_cost(frame, frame_to_shot, shot_cost_ema, default_cost_s=5.0):
    """Estimate per-frame render wall cost (seconds) using observed per-shot EMA with global fallback."""
    si = frame_to_shot.get(int(frame), -1)
    if si in shot_cost_ema:
        return float(shot_cost_ema[si])
    if shot_cost_ema:
        return float(sum(shot_cost_ema.values()) / len(shot_cost_ema))
    return float(default_cost_s)


def choose_worker_budget(requested_k, n_todo, *, max_cap=3, avail_ram_gib=None, per_worker_ram_gib=2.6, os_reserve_gib=2.0):
    """Choose safe bounded worker count K honoring task size, cap, and live host RAM headroom."""
    k = max(1, min(int(requested_k), int(max_cap), max(1, int(n_todo))))
    if avail_ram_gib is not None and avail_ram_gib > 0:
        admitted = max(1, int((float(avail_ram_gib) - float(os_reserve_gib)) // max(1.0, float(per_worker_ram_gib))))
        k = max(1, min(k, admitted))
    return k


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
                try:
                    self.log_fh.write(line)
                    self.log_fh.flush()
                except Exception:
                    pass
                stripped = line.lstrip()
                if stripped.startswith(EVENT_PREFIX):
                    try:
                        ev = json.loads(stripped[len(EVENT_PREFIX):].strip())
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
            self._reader.join(timeout=2.0)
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
            self._reader.join(timeout=2.0)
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
    out_subdir='frames',
    dyn_chunk=16,
    timeout_s=1800.0,
    frame_timeout_s=None,
    max_rss_mb=5200.0,
    max_frame_retries=2,
    adaptive_chunks=True,
    target_chunk_s=50.0,
    frame_to_shot=None,
    frame_to_shot_key=None,
):
    """Run K persistent headless Blender workers with off-lock frame validation, cost-aware chunking,
    inactivity watchdog, strict chunk_done verification, and clean SIGINT/SIGTERM teardown (R3.R2.A2/A9)."""
    t_pool0 = time.perf_counter()
    log_dir = os.path.join(ep, 'worker_logs')
    os.makedirs(log_dir, exist_ok=True)
    journal_path = os.path.join(ep, 'JOB_JOURNAL.jsonl')
    _cleanup_staged_files(out_dir)

    work_q = collections.deque(todo)
    attempts = {int(f): 0 for f in todo}
    active_leases = {}  # frame -> (epoch, attempt)
    completed = {}      # frame -> ledger record
    f2s = dict(frame_to_shot or {})
    f2skey = dict(frame_to_shot_key or {})
    shot_cost_ema = {}  # shot_idx -> EMA frame wall seconds
    epoch_counter = 0
    worker_restarts = 0
    late_rejects = 0
    timeout_retries = 0
    startup_times = []
    frame_times = []
    validation_times_ms = []
    lock_wait_times_ms = []
    peak_rss_mb = 0.0
    lock = threading.Lock()
    stop_event = threading.Event()
    active_workers = {}  # wid -> _PersistentWorker
    fatal_err = []

    eff_k = max(1, min(int(K), len(todo)))
    inactivity_s = float(frame_timeout_s) if frame_timeout_s is not None else min(300.0, max(30.0, float(timeout_s)))

    task_scheduler.append_job_journal(journal_path, {
        'event': 'pool_start', 'workers_k': eff_k, 'frames_requested': len(todo),
        'dyn_chunk': int(dyn_chunk), 'adaptive_chunks': bool(adaptive_chunks),
        'render_key': str(render_key or ''), 'out_subdir': str(out_subdir),
    })

    def _kill_all_workers():
        stop_event.set()
        with lock:
            ws = list(active_workers.values())
        for wk in ws:
            try:
                wk.kill()
            except Exception:
                pass

    # Install SIGINT / SIGTERM cleanup handlers when running on main thread
    prev_handlers = {}
    if threading.current_thread() is threading.main_thread():
        def _sig_handler(signum, _frame):
            _kill_all_workers()
            raise KeyboardInterrupt(f'Signal {signum} received')
        for sig in (signal.SIGINT, getattr(signal, 'SIGTERM', None)):
            if sig is not None:
                try:
                    prev_handlers[sig] = signal.getsignal(sig)
                    signal.signal(sig, _sig_handler)
                except Exception:
                    pass

    def _next_chunk():
        t_lw = time.perf_counter()
        with lock:
            lock_wait_times_ms.append((time.perf_counter() - t_lw) * 1000.0)
            if stop_event.is_set() or not work_q:
                return None, None, None
            rem = len(work_q)
            tail_cap = max(1, min(int(dyn_chunk), math.ceil(rem / float(max(1, eff_k * 2))) if rem <= int(dyn_chunk) * eff_k * 2 else int(dyn_chunk)))
            if adaptive_chunks and shot_cost_ema and rem > 1:
                # Accumulate contiguous frames up to target_chunk_s (bounded [1, tail_cap]) so slow wide shots
                # yield smaller chunks and fast close-ups yield larger chunks (zero tail straggler!).
                chunk = []
                est_s = 0.0
                while work_q and len(chunk) < tail_cap:
                    nxt = work_q[0]
                    fc = estimate_chunk_cost(nxt, f2s, shot_cost_ema)
                    if chunk and (est_s + fc) > float(target_chunk_s):
                        break
                    chunk.append(work_q.popleft())
                    est_s += fc
            else:
                chunk = [work_q.popleft() for _ in range(min(tail_cap, rem))]
            nonlocal epoch_counter
            epoch_counter += 1
            ep_id = epoch_counter
            # Uniform attempt per chunk = max(attempts[fr]+1) so retry count & lease stay 100% synchronized!
            att_val = max(attempts.get(fr, 0) + 1 for fr in chunk)
            for fr in chunk:
                attempts[fr] = att_val
                active_leases[fr] = (ep_id, att_val)
            return ep_id, att_val, chunk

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
        nonlocal worker_restarts, late_rejects, timeout_retries, peak_rss_mb
        spawn_idx = 0
        w = None
        try:
            while not stop_event.is_set():
                with lock:
                    if fatal_err:
                        return
                ep_id, att_val, chunk = _next_chunk()
                if not chunk:
                    return

                # Spawn or recycle worker if needed
                if w is None or (max_rss_mb > 0 and w.last_rss_mb is not None and w.last_rss_mb >= max_rss_mb):
                    if w is not None:
                        print(f'  [persistent w{wid}] recycling worker at RSS={w.last_rss_mb:.1f} MiB >= {max_rss_mb:.0f} MiB', flush=True)
                        w.shutdown_clean()
                        with lock:
                            active_workers.pop(wid, None)
                            worker_restarts += 1
                    lp = os.path.join(log_dir, f'persistent_w{wid}_s{spawn_idx:02d}.log')
                    spawn_idx += 1
                    t_s0 = time.perf_counter()
                    w = _PersistentWorker(wid, BL, blend, out_dir, lp, ep_id)
                    with lock:
                        active_workers[wid] = w
                    ready_ev = w.wait_ready(timeout_s=min(180.0, timeout_s))
                    dt_s = round(time.perf_counter() - t_s0, 3)
                    with lock:
                        startup_times.append(dt_s)
                        if ready_ev.get('rss_mb'):
                            peak_rss_mb = max(peak_rss_mb, float(ready_ev['rss_mb']))

                lease_id = f'w{wid}_e{ep_id}_a{att_val}'
                t_c0 = time.perf_counter()
                t_last_progress = t_c0
                try:
                    w.send({
                        'op': 'render_chunk',
                        'lease_id': lease_id,
                        'epoch': ep_id,
                        'attempt': att_val,
                        'frames': chunk,
                    })
                except Exception as exc_send:
                    w.kill()
                    with lock:
                        active_workers.pop(wid, None)
                        worker_restarts += 1
                    w = None
                    _requeue_uncompleted(chunk, ep_id, f'send_failed:{exc_send}')
                    continue

                chunk_done = False
                chunk_err = None
                while not chunk_done and not stop_event.is_set():
                    now_p = time.perf_counter()
                    if (now_p - t_last_progress) > inactivity_s:
                        chunk_err = f'Worker {wid} inactive for {inactivity_s:.0f}s (no frame_staged) on chunk {chunk[0]}..{chunk[-1]}'
                        w.kill()
                        with lock:
                            active_workers.pop(wid, None)
                            worker_restarts += 1
                            timeout_retries += 1
                        w = None
                        break
                    if (now_p - t_c0) > timeout_s:
                        chunk_err = f'Worker {wid} chunk deadline exceeded ({timeout_s:.0f}s) on chunk {chunk[0]}..{chunk[-1]}'
                        w.kill()
                        with lock:
                            active_workers.pop(wid, None)
                            worker_restarts += 1
                            timeout_retries += 1
                        w = None
                        break
                    try:
                        ev = w.events.get(timeout=0.5)
                    except queue.Empty:
                        if w.proc.poll() is not None:
                            chunk_err = f'Worker {wid} crashed (rc={w.proc.returncode}) on chunk {chunk[0]}..{chunk[-1]}; see {w.log_path}'
                            w.kill()
                            with lock:
                                active_workers.pop(wid, None)
                                worker_restarts += 1
                            w = None
                            break
                        continue

                    et = ev.get('type')
                    if et == 'frame_staged':
                        t_last_progress = time.perf_counter()
                        try:
                            fr = int(ev['frame'])
                            ev_ep = int(ev['epoch'])
                            ev_att = int(ev['attempt'])
                            staged_p = str(ev['staged_path'])
                        except (KeyError, TypeError, ValueError) as exc_ev:
                            chunk_err = f'Worker {wid} malformed frame_staged event: {exc_ev}'
                            w.kill()
                            with lock:
                                active_workers.pop(wid, None)
                                worker_restarts += 1
                            w = None
                            break

                        rss = ev.get('rss_mb')
                        if rss is not None:
                            w.last_rss_mb = float(rss)

                        # Quick lease pre-check under short lock BEFORE off-lock decode/SHA-256
                        with lock:
                            cur_owner = active_leases.get(fr)
                        if cur_owner is None or cur_owner != (ev_ep, ev_att):
                            ok_c, safe_p = _validate_staged_path_contained(staged_p, out_dir)
                            if ok_c and os.path.exists(safe_p):
                                try:
                                    os.remove(safe_p)
                                except OSError:
                                    pass
                            with lock:
                                late_rejects += 1
                            continue

                        # PHASE 1 (OFF-LOCK): Full Pillow decode + dims + SHA-256 outside global mutex!
                        t_val0 = time.perf_counter()
                        ok_v, err_v, vmeta = validate_staged_frame_offlock(staged_p, out_dir, expected_dims=expected_dims)
                        val_ms = (time.perf_counter() - t_val0) * 1000.0
                        if not ok_v:
                            chunk_err = f'Frame {fr} validation failed: {err_v}'
                            # CRITICAL: kill worker immediately so stale frames/chunk_done cannot leak into next chunk!
                            w.kill()
                            with lock:
                                active_workers.pop(wid, None)
                                worker_restarts += 1
                            w = None
                            break

                        # PHASE 2 (SHORT LOCK): Re-verify active lease, atomic promote, append canonical ledger!
                        el_s = float(ev.get('elapsed_s', 0.0))
                        t_lw2 = time.perf_counter()
                        with lock:
                            lock_wait_times_ms.append((time.perf_counter() - t_lw2) * 1000.0)
                            validation_times_ms.append(val_ms)
                            if rss is not None:
                                peak_rss_mb = max(peak_rss_mb, float(rss))
                            ok_p, res_p = commit_validated_frame(
                                vmeta, out_dir, fr, ev_ep, ev_att, active_leases,
                                render_key=render_key, out_subdir=out_subdir, worker_id=wid,
                                elapsed_s=el_s, rss_mb=rss, shot_key=f2skey.get(fr, ''),
                            )
                            if ok_p:
                                completed[fr] = res_p
                                frame_times.append(el_s)
                                # Update per-shot EMA render cost for adaptive chunking
                                si_fr = f2s.get(fr, -1)
                                if si_fr >= 0 and el_s > 0.0:
                                    prev_ema = shot_cost_ema.get(si_fr)
                                    shot_cost_ema[si_fr] = el_s if prev_ema is None else (0.35 * el_s + 0.65 * prev_ema)
                                _append_ledger_record(ep, res_p)
                                done_n = len(completed)
                                should_log = (done_n == 1 or done_n % 15 == 0 or done_n == len(todo))
                            else:
                                should_log = False
                                if 'stale_lease' in str(res_p):
                                    late_rejects += 1
                                else:
                                    chunk_err = f'Frame {fr} commit failed: {res_p}'
                        if chunk_err:
                            w.kill()
                            with lock:
                                active_workers.pop(wid, None)
                                worker_restarts += 1
                            w = None
                            break
                        if should_log:
                            print(
                                f'  [persistent w{wid}] frame {fr:05d} promoted '
                                f'({done_n}/{len(todo)}, {el_s:.2f}s, val={val_ms:.1f}ms, rss={rss}MB)',
                                flush=True,
                            )
                        w.frames_rendered += 1
                    elif et == 'chunk_done':
                        if ev.get('rss_mb') is not None:
                            w.last_rss_mb = float(ev['rss_mb'])
                        # Strict protocol verification: epoch, attempt, lease_id AND all chunk frames promoted!
                        if int(ev.get('epoch', -1)) != ep_id or int(ev.get('attempt', -1)) != att_val or str(ev.get('lease_id', '')) != lease_id:
                            chunk_err = f'Worker {wid} mismatched chunk_done (got={ev}, expected=({lease_id},{ep_id},{att_val}))'
                            w.kill()
                            with lock:
                                active_workers.pop(wid, None)
                                worker_restarts += 1
                            w = None
                            break
                        with lock:
                            unpromoted = [fr for fr in chunk if fr not in completed]
                        if unpromoted:
                            chunk_err = f'Worker {wid} false chunk_done: {len(unpromoted)} unpromoted frame(s) {unpromoted[:5]}'
                            w.kill()
                            with lock:
                                active_workers.pop(wid, None)
                                worker_restarts += 1
                            w = None
                            break
                        chunk_done = True
                    elif et in ('eof', 'error'):
                        chunk_err = f'Worker {wid} exited prematurely ({ev}); see {w.log_path}'
                        w.kill()
                        with lock:
                            active_workers.pop(wid, None)
                            worker_restarts += 1
                        w = None
                        break

                if chunk_err:
                    task_scheduler.append_job_journal(journal_path, {
                        'event': 'chunk_error', 'worker_id': wid, 'epoch': ep_id, 'attempt': att_val, 'reason': chunk_err,
                    })
                    _requeue_uncompleted(chunk, ep_id, chunk_err)
        except Exception as exc:
            with lock:
                fatal_err.append(f'Blender persistent worker {wid} failure: {exc}')
        finally:
            if w is not None:
                w.shutdown_clean()
                with lock:
                    active_workers.pop(wid, None)

    threads = [threading.Thread(target=_worker_thread, args=(wi,), daemon=True) for wi in range(eff_k)]
    try:
        for th in threads:
            th.start()
        while any(th.is_alive() for th in threads):
            for th in threads:
                th.join(timeout=0.5)
    except KeyboardInterrupt:
        _kill_all_workers()
        for th in threads:
            th.join(timeout=3.0)
        _cleanup_staged_files(out_dir)
        task_scheduler.append_job_journal(journal_path, {'event': 'interrupted', 'frames_promoted': len(completed)})
        raise
    finally:
        for sig, prev in prev_handlers.items():
            try:
                signal.signal(sig, prev)
            except Exception:
                pass

    _cleanup_staged_files(out_dir)
    if fatal_err:
        task_scheduler.append_job_journal(journal_path, {'event': 'pool_failed', 'error': fatal_err[0]})
        sys.exit(fatal_err[0])

    total_s = round(time.perf_counter() - t_pool0, 3)
    rec_batch = {
        'mode': 'persistent_dynamic',
        'ts_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'workers_k': eff_k,
        'dyn_chunk': int(dyn_chunk),
        'adaptive_chunks': bool(adaptive_chunks),
        'frames_requested': len(todo),
        'frames_promoted': len(completed),
        'duration_s': total_s,
        'throughput_fps': round(len(completed) / max(0.001, total_s), 4),
        'startup_times_s': startup_times,
        'worker_restarts': worker_restarts,
        'timeout_retries': timeout_retries,
        'late_lease_rejects': late_rejects,
        'peak_rss_mb': round(peak_rss_mb, 1),
        'frame_time_p50_s': round(sorted(frame_times)[len(frame_times) // 2], 4) if frame_times else None,
        'frame_time_p95_s': round(sorted(frame_times)[min(len(frame_times) - 1, int(len(frame_times) * 0.95))], 4) if frame_times else None,
        'validation_offlock_p50_ms': round(sorted(validation_times_ms)[len(validation_times_ms) // 2], 2) if validation_times_ms else None,
        'lock_wait_p95_ms': round(sorted(lock_wait_times_ms)[min(len(lock_wait_times_ms) - 1, int(len(lock_wait_times_ms) * 0.95))], 3) if lock_wait_times_ms else None,
        'shot_cost_ema_s': {str(k): round(v, 3) for k, v in sorted(shot_cost_ema.items())},
        'promoted_sha256_map': {int(fr): rec['sha256'] for fr, rec in completed.items()},
    }
    rec_log = {k: v for k, v in rec_batch.items() if k != 'promoted_sha256_map'}
    with open(os.path.join(ep, 'render_batches.jsonl'), 'a', encoding='utf8') as jf:
        jf.write(json.dumps(rec_log) + '\n')
    task_scheduler.append_job_journal(journal_path, {'event': 'pool_complete', **{k: v for k, v in rec_log.items() if k != 'shot_cost_ema_s'}})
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
    t0 = time.monotonic()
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
            if timeout_s and (time.monotonic() - t0) > timeout_s:
                timed_out = True
                _terminate_procs(procs)
                break
            time.sleep(0.1)
    except BaseException:
        _terminate_procs(procs)
        raise
    finally:
        for wi, p in enumerate(procs):
            try:
                rc = p.wait(timeout=10)
            except Exception:
                _terminate_procs([p])
                rc = p.poll()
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
        'duration_s': round(time.monotonic() - t0, 2),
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
    fto_env = os.environ.get('BLOX_FRAME_TIMEOUT')
    frame_timeout_s = float(sys.argv[sys.argv.index('--frame-timeout') + 1]) if '--frame-timeout' in sys.argv else (float(fto_env) if fto_env else None)
    order = sys.argv[sys.argv.index('--order') + 1] if '--order' in sys.argv else 'forward'
    max_rss_mb = float(sys.argv[sys.argv.index('--max-worker-rss-mb') + 1]) if '--max-worker-rss-mb' in sys.argv else float(os.environ.get('BLOX_MAX_WORKER_RSS_MB', '5200'))
    telemetry_out = sys.argv[sys.argv.index('--telemetry-out') + 1] if '--telemetry-out' in sys.argv else None
    adaptive_chunks = ('--no-adaptive-chunks' not in sys.argv) and (os.environ.get('BLOX_ADAPTIVE_CHUNKS', '1') != '0')
    incremental = ('--incremental' in sys.argv) or (os.environ.get('BLOX_INCREMENTAL', '0') == '1')
    cache_dir = sys.argv[sys.argv.index('--cache-dir') + 1] if '--cache-dir' in sys.argv else None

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
    f2s = _build_frame_to_shot_map(spec)
    t = time.monotonic()
    render_summary = {}
    cache_stats = {}
    active_r_key = ''
    active_out_subdir = 'frames'
    promoted_in_run = set()

    def _order_frames(flist):
        out_f = list(flist)
        if order == 'reverse':
            out_f.reverse()
        elif order == 'shuffled':
            random.Random(42).shuffle(out_f)
        return out_f

    if '--frames' in sys.argv:
        fr_raw = []
        for x in sys.argv[sys.argv.index('--frames') + 1].split(','):
            x = x.strip()
            if not x:
                continue
            a, _, b = x.partition('..')
            fr_raw += list(range(int(a), int(b or a) + 1))
        # Deduplicate preserving order (fixes duplicate-frame lease clobbering!)
        fr = list(dict.fromkeys(fr_raw))
        sub = sys.argv[sys.argv.index('--out') + 1] if '--out' in sys.argv else 'stills'
        try:
            out_dir = _validate_out_subdir(ep, sub)
        except (ValueError, PermissionError) as exc:
            sys.exit(f'Invalid --out argument: {exc}')
        active_out_subdir = sub
        active_r_key = f'frames_subset:{sub}'
        os.makedirs(out_dir, exist_ok=True)
        todo = [f for f in fr if not (resume and _valid_frame(out_dir, f, exp_dims))]
        if not todo:
            print(f'resume: all {len(fr)} requested frames already valid in {out_dir}', flush=True)
            return
        todo = _order_frames(todo)
        if use_persistent:
            render_summary = _run_persistent_pool(
                BL, blend, out_dir, todo, K, ep, expected_dims=exp_dims,
                render_key=active_r_key, out_subdir=sub,
                dyn_chunk=min(dyn_chunk, max(1, len(todo))), timeout_s=timeout_s,
                frame_timeout_s=frame_timeout_s, max_rss_mb=max_rss_mb,
                adaptive_chunks=adaptive_chunks, frame_to_shot=f2s,
            )
            promoted_in_run = set((render_summary.get('promoted_sha256_map') or {}).keys())
        else:
            _run_batch_legacy(BL, blend, out_dir, todo, K, ep, batch_idx=0, resume=resume, timeout_s=timeout_s)
        expected = fr
    else:
        fps = int(spec.get('fps', 30))
        n = int(math.ceil(float(spec['dur']) * fps))
        sub = sys.argv[sys.argv.index('--out') + 1] if '--out' in sys.argv else 'frames'
        try:
            out_dir = _validate_out_subdir(ep, sub)
        except (ValueError, PermissionError) as exc:
            sys.exit(f'Invalid --out argument: {exc}')
        active_out_subdir = sub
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
        active_r_key = r_key
        existing_mf = run_manifest.load_manifest(ep) if sub == 'frames' else None
        existing_jpgs = [f for f in os.listdir(out_dir) if f.endswith('.jpg')] if os.path.isdir(out_dir) else []

        # R3.R2.A6/A7: Shot-level incremental dependency cache planning
        inc_plan = None
        f2skey = {}
        if incremental and sub == 'frames' and spec.get('shots'):
            croot = render_cache.resolve_default_cache_root(cache_dir)
            inc_plan = render_cache.plan_invalidation(
                ep, croot, eng['engine_sha256'], settings=settings, blender_bin=BL, expected_dims=exp_dims,
            )
            inc_plan['graph'].export_matrix(os.path.join(ep, 'CACHE_DEPENDENCY_MATRIX.json'))
            for sm in inc_plan['shot_entries']:
                for ff in range(int(sm['frame_start']), int(sm['frame_end'])):
                    f2skey[ff] = sm['shot_key']
            if existing_jpgs and (not existing_mf or existing_mf.get('render_key') != r_key):
                # Safely replace project frames/ (including stray unmanifested JPEGs) with fresh materialized cache hits + rendered misses
                if isolate_stale:
                    quarantine = os.path.join(ep, f'frames_stale_{int(time.time())}')
                    shutil.move(out_dir, quarantine)
                    os.makedirs(out_dir, exist_ok=True)
                else:
                    shutil.rmtree(out_dir)
                    os.makedirs(out_dir, exist_ok=True)
            mat_res = render_cache.materialize_verified_frame_set(inc_plan, out_dir, ep, r_key, out_subdir=sub)
            cache_stats = {
                'enabled': True,
                'cache_root': inc_plan['cache_root'],
                'total_shots': inc_plan['total_shots'],
                'hit_shots': inc_plan['hit_shots'],
                'miss_shots': inc_plan['miss_shots'],
                'quarantined_shots': inc_plan['quarantined_shots'],
                'reusable_frames': inc_plan['reusable_frames_count'],
                'render_frames': inc_plan['render_frames_count'],
                **mat_res,
            }
            print(
                f'  [shot-cache] hits={inc_plan["hit_shots"]}/{inc_plan["total_shots"]} shots '
                f'({mat_res["materialized_frames"]}/{n} frames via {mat_res["hardlinks"]} hardlinks, {mat_res["copies"]} copies), '
                f'misses={inc_plan["miss_shots"]} shots ({inc_plan["render_frames_count"]} frames to render)',
                flush=True,
            )
            # Treat materialized frames as valid cached entries for this render_key
            resume = True
        elif sub == 'frames' and resume and existing_jpgs:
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
            if inc_plan is not None:
                mf['global_render_key'] = inc_plan['global_render_key']
                mf['shot_keys'] = {sm['shot_id']: sm['shot_key'] for sm in inc_plan['shot_entries']}
                mf['incremental_cache'] = {k: v for k, v in cache_stats.items() if k != 'cache_root'}
            run_manifest.write_atomic_json(os.path.join(ep, run_manifest.MANIFEST_FILENAME), mf)

        all_frames = list(range(n))
        ledger_cached = _load_verified_ledger(ep, r_key, out_subdir=sub) if (resume and sub == 'frames') else {}
        todo = []
        invalid_cached = []
        for f in all_frames:
            fp = os.path.join(out_dir, f'{f:05d}.jpg')
            if resume and os.path.exists(fp):
                # Never trust mtime or byte size alone: verify cryptographic SHA-256 against current render_key ledger;
                # if ledger entry exists and SHA-256 mismatches -> FAIL CLOSED (invalidate & re-render, NEVER fall through!).
                led = ledger_cached.get(f)
                if led is not None:
                    if (
                        (exp_dims is None or tuple(led.get('dims') or ()) == tuple(exp_dims))
                        and os.path.getsize(fp) == int(led.get('bytes', -1))
                        and _sha256_file_fast(fp) == led.get('sha256')
                    ):
                        continue
                    invalid_cached.append((f, 'ledger_sha256_or_size_mismatch'))
                    try:
                        os.remove(fp)
                    except OSError:
                        pass
                    todo.append(f)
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

        if todo:
            todo = _order_frames(todo)
            if use_persistent:
                render_summary = _run_persistent_pool(
                    BL, blend, out_dir, todo, K, ep,
                    expected_dims=exp_dims, render_key=r_key, out_subdir=sub,
                    dyn_chunk=dyn_chunk, timeout_s=timeout_s, frame_timeout_s=frame_timeout_s,
                    max_rss_mb=max_rss_mb, adaptive_chunks=adaptive_chunks,
                    frame_to_shot=f2s, frame_to_shot_key=f2skey,
                )
                promoted_in_run = set((render_summary.get('promoted_sha256_map') or {}).keys())
            else:
                step = chunk_size * K
                for bi, start_i in enumerate(range(0, len(todo), step)):
                    batch = todo[start_i:start_i + step]
                    tb = time.monotonic()
                    _run_batch_legacy(BL, blend, out_dir, batch, K, ep, batch_idx=bi, resume=False, timeout_s=timeout_s)
                    done_now = sum(1 for f in all_frames if _valid_frame(out_dir, f, exp_dims))
                    print(f'  chunk {bi}: rendered {len(batch)} frames in {time.monotonic() - tb:.1f}s ({done_now}/{n} total)', flush=True)
        else:
            print(f'rendered with 0 procs (all {n} frames cached & verified, key={r_key[:12]}) in 0.0 s; frames on disk {n}', flush=True)
        expected = all_frames

    # Independent final exact-N verification (NEVER trusts byte size alone: verifies SHA-256 or full Pillow decode!)
    on_disk = sorted(glob.glob(os.path.join(out_dir, '*.jpg')))
    missing = []
    bad_reasons = []
    final_ledger = _load_verified_ledger(ep, active_r_key, out_subdir=active_out_subdir) if use_persistent else {}
    for f in expected:
        fp = os.path.join(out_dir, f'{f:05d}.jpg')
        if not os.path.isfile(fp):
            missing.append(f)
            if len(bad_reasons) < 5:
                bad_reasons.append(f'{f}:missing')
            continue
        led = final_ledger.get(f)
        if use_persistent and led is not None:
            if (
                (exp_dims is None or tuple(led.get('dims') or ()) == tuple(exp_dims))
                and os.path.getsize(fp) == int(led.get('bytes', -1))
                and _sha256_file_fast(fp) == led.get('sha256')
            ):
                continue
            # Fail closed immediately on post-promotion ledger SHA-256/size/dims mismatch (rejects even valid-JPEG swaps)
            missing.append(f)
            if len(bad_reasons) < 5:
                bad_reasons.append(f'{f}:ledger_sha256_or_size_mismatch')
            continue
        ok, reason = run_manifest.validate_jpeg_file(fp, expected_dims=exp_dims)
        if not ok:
            missing.append(f)
            if len(bad_reasons) < 5:
                bad_reasons.append(f'{f}:{reason}')

    # Publish newly rendered missed shots into content-addressed shot cache after full verification passes!
    if not missing and incremental and active_out_subdir == 'frames' and 'inc_plan' in locals() and inc_plan is not None:
        croot = render_cache.resolve_default_cache_root(cache_dir)
        pub_cnt = 0
        for sm in inc_plan['shot_entries']:
            res_pub = render_cache.publish_shot_cache_entry(croot, sm, out_dir, expected_dims=exp_dims)
            if res_pub.get('published'):
                pub_cnt += 1
        cache_stats['shots_published'] = pub_cnt

    wall_s = round(time.monotonic() - t, 2)
    mode_tag = 'persistent_dynamic' if use_persistent else 'legacy_batch'
    print(
        f'rendered ({mode_tag}) with {K} procs in {wall_s} s; '
        f'frames on disk {len(on_disk)}; missing {len(missing)}',
        flush=True,
    )
    if telemetry_out:
        clean_summary = {k: v for k, v in (render_summary or {}).items() if k != 'promoted_sha256_map'}
        run_manifest.write_atomic_json(telemetry_out, {
            'mode': mode_tag,
            'workers': K,
            'order': order,
            'wall_s': wall_s,
            'expected_frames': len(expected),
            'frames_on_disk': len(on_disk),
            'missing': len(missing),
            'pool_summary': clean_summary,
            'shot_cache': cache_stats,
        })
    if missing:
        sys.exit(f'Missing {len(missing)} frames: {missing[:10]} ({", ".join(bad_reasons)})')


if __name__ == '__main__':
    main()

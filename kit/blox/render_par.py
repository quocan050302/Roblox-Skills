"""[ENHANCED] Render EPDIR/scene.blend in K bounded parallel Blender processes with A0-A2 hardening:
- Blender 5.3-safe atomic Python render worker (`--factory-startup --python-exit-code 1 -P render_worker.py`)
- Immutable render manifest binding (`render_manifest.json`) preventing stale-frame mixing on `--resume`
- Full Pillow JPEG decode + expected-dimension validation (catches truncated/corrupt >1KB JPEGs)
- Preserved per-batch per-worker logs (`worker_logs/batch_BBBB_wW.log`) + `render_batches.jsonl`
- Strict worker timeout, exit-code propagation, and sibling cancellation on failure
- Metal/GPU-safe chunking (`--chunk-size 90` default)

Usage:
  python render_par.py EPDIR [K=1] [--frames 0,30,60|10..40] [--out frames] [--resume]
                                   [--chunk-size 90] [--timeout 900] [--isolate-stale]
"""
import glob
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = Path(HERE).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / 'scripts'
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
import engine_info
import run_manifest

WORKER = os.path.join(HERE, 'render_worker.py')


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
    for p in procs:
        if p.poll() is None:
            try:
                if hasattr(os, 'killpg'):
                    os.killpg(os.getpgid(p.pid), signal.SIGTERM)
                else:
                    p.terminate()
            except OSError:
                pass
    deadline = time.time() + 3.0
    for p in procs:
        while p.poll() is None and time.time() < deadline:
            time.sleep(0.05)
        if p.poll() is None:
            try:
                if hasattr(os, 'killpg'):
                    os.killpg(os.getpgid(p.pid), signal.SIGKILL)
                else:
                    p.kill()
            except OSError:
                pass


def _run_batch(BL, blend, out_dir, todo, K, ep, batch_idx=0, resume=False, timeout_s=900):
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
            c, stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True,
        ))

    rc_errors = []
    timed_out = False
    try:
        while True:
            alive = [p for p in procs if p.poll() is None]
            # Fail fast & reap siblings if any worker already exited nonzero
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
    BL = os.environ.get('BLENDER') or 'blender'
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    ep = os.path.abspath(sys.argv[1])
    K = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else 1
    K = max(1, min(K, 3))
    resume = '--resume' in sys.argv
    isolate_stale = '--isolate-stale' in sys.argv
    chunk_size = int(sys.argv[sys.argv.index('--chunk-size') + 1]) if '--chunk-size' in sys.argv else 90
    chunk_size = max(15, chunk_size)
    timeout_env = os.environ.get('BLOX_WORKER_TIMEOUT', '900')
    timeout_s = float(sys.argv[sys.argv.index('--timeout') + 1]) if '--timeout' in sys.argv else float(timeout_env)

    blend = os.path.join(ep, 'scene.blend')
    mock_bl = os.path.basename(BL) in ('true', 'false', 'sleep') or BL.endswith('.sh') or BL.endswith('.py')
    if not os.path.exists(blend) and not mock_bl:
        sys.exit(f'scene.blend not found in {ep}')

    spec_p = os.path.join(ep, 'timed.json')
    spec = json.load(open(spec_p, encoding='utf8')) if os.path.exists(spec_p) else {}
    exp_dims = _expected_dims(spec) if spec else None
    t = time.time()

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
        _run_batch(BL, blend, out_dir, todo, K, ep, batch_idx=0, resume=resume, timeout_s=timeout_s)
        expected = fr
    else:
        fps = int(spec.get('fps', 30))
        n = int(math.ceil(float(spec['dur']) * fps))
        sub = sys.argv[sys.argv.index('--out') + 1] if '--out' in sys.argv else 'frames'
        out_dir = os.path.join(ep, sub)
        os.makedirs(out_dir, exist_ok=True)

        # Compute immutable render key & verify resume manifest compatibility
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
        # Quarantine or flag corrupt frames on resume so they get re-rendered cleanly
        todo = []
        invalid_cached = []
        for f in all_frames:
            fp = os.path.join(out_dir, f'{f:05d}.jpg')
            if resume and os.path.exists(fp):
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

        step = chunk_size * K
        for bi, start_i in enumerate(range(0, len(todo), step)):
            batch = todo[start_i:start_i + step]
            tb = time.time()
            _run_batch(BL, blend, out_dir, batch, K, ep, batch_idx=bi, resume=False, timeout_s=timeout_s)
            done_now = sum(1 for f in all_frames if _valid_frame(out_dir, f, exp_dims))
            print(f'  chunk {bi}: rendered {len(batch)} frames in {time.time() - tb:.1f}s ({done_now}/{n} total)', flush=True)
        expected = all_frames

    # Final strict validation: decode every expected frame + reject corrupt/missing
    on_disk = sorted(glob.glob(os.path.join(out_dir, '*.jpg')))
    missing = []
    bad_reasons = []
    for f in expected:
        ok, reason = run_manifest.validate_jpeg_file(os.path.join(out_dir, f'{f:05d}.jpg'), expected_dims=exp_dims)
        if not ok:
            missing.append(f)
            if len(bad_reasons) < 5:
                bad_reasons.append(f'{f}:{reason}')
    print(
        f'rendered with {K} procs in {round(time.time() - t, 1)} s; '
        f'frames on disk {len(on_disk)}; missing {len(missing)}',
        flush=True,
    )
    if missing:
        sys.exit(f'Missing {len(missing)} frames: {missing[:10]} ({", ".join(bad_reasons)})')


if __name__ == '__main__':
    main()

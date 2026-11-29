"""[ENHANCED] Render EPDIR/scene.blend in K bounded parallel Blender processes with:
- Blender 5.3-safe Python render worker (`--factory-startup --python-exit-code 1 -P render_worker.py`)
- strict worker exit-code checking (never ignores Blender crashes)
- per-worker logs (render_w*.log)
- checkpoint & resume (--resume skips already-rendered valid frames >= 1 KB)
- Metal/GPU-safe chunking (--chunk-size 90 default: flushes GPU memory periodically & checkpoints cleanly)

Usage:
  python render_par.py EPDIR [K=1] [--frames 0,30,60|10..40] [--out frames] [--resume] [--chunk-size 90]
"""
import glob
import json
import math
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
WORKER = os.path.join(HERE, 'render_worker.py')


def _valid_frame(out_dir, f):
    p = os.path.join(out_dir, f'{f:05d}.jpg')
    return os.path.exists(p) and os.path.getsize(p) >= 1000


def _run_batch(BL, blend, out_dir, todo, K, ep, batch_idx=0, resume=False):
    if not todo:
        return
    ch = max(1, math.ceil(len(todo) / K))
    cmds, list_paths = [], []
    for wi in range(K):
        part = todo[wi * ch:(wi + 1) * ch]
        if not part:
            continue
        lf_path = os.path.join(ep, f'.render_batch_{batch_idx}_w{wi}.txt')
        with open(lf_path, 'w', encoding='utf8') as fh:
            fh.write('\n'.join(map(str, part)) + '\n')
        list_paths.append(lf_path)
        cmd = [
            BL, '-b', '--factory-startup', blend,
            '--python-exit-code', '1',
            '-P', WORKER, '--', out_dir, lf_path,
        ]
        if resume:
            cmd.append('--resume')
        cmds.append(cmd)

    procs, logs = [], []
    for wi, c in enumerate(cmds):
        lp = os.path.join(ep, f'render_w{wi}.log')
        lf = open(lp, 'w', encoding='utf8')
        logs.append((lp, lf))
        procs.append(subprocess.Popen(c, stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT))

    rc_errors = []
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

    if rc_errors:
        for wi, rc, lp in rc_errors:
            tail = open(lp, encoding='utf8', errors='replace').read()[-900:]
            print(f'ERROR: Blender worker {wi} (batch {batch_idx}) exited with code {rc} ({lp}):\n{tail}', file=sys.stderr)
        sys.exit(f'Blender worker failure: {len(rc_errors)} worker(s) returned nonzero in batch {batch_idx}')


def main():
    BL = os.environ.get('BLENDER') or 'blender'
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    ep = os.path.abspath(sys.argv[1])
    K = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else 1
    K = max(1, min(K, 3))
    resume = '--resume' in sys.argv
    chunk_size = int(sys.argv[sys.argv.index('--chunk-size') + 1]) if '--chunk-size' in sys.argv else 90
    chunk_size = max(15, chunk_size)
    blend = os.path.join(ep, 'scene.blend')
    if not os.path.exists(blend) and os.path.basename(BL) not in ('true', 'false'):
        sys.exit(f'scene.blend not found in {ep}')
    t = time.time()

    if '--frames' in sys.argv:
        fr = []
        for x in sys.argv[sys.argv.index('--frames') + 1].split(','):
            a, _, b = x.partition('..')
            fr += list(range(int(a), int(b or a) + 1))
        sub = sys.argv[sys.argv.index('--out') + 1] if '--out' in sys.argv else 'stills'
        out_dir = os.path.join(ep, sub)
        os.makedirs(out_dir, exist_ok=True)
        todo = [f for f in fr if not (resume and _valid_frame(out_dir, f))]
        if not todo:
            print(f'resume: all {len(fr)} requested frames already present in {out_dir}', flush=True)
            return
        _run_batch(BL, blend, out_dir, todo, K, ep, batch_idx=0, resume=resume)
        expected = fr
    else:
        spec = json.load(open(os.path.join(ep, 'timed.json'), encoding='utf8'))
        fps = int(spec.get('fps', 30))
        n = int(math.ceil(float(spec['dur']) * fps))
        sub = sys.argv[sys.argv.index('--out') + 1] if '--out' in sys.argv else 'frames'
        out_dir = os.path.join(ep, sub)
        os.makedirs(out_dir, exist_ok=True)
        all_frames = list(range(n))
        todo = [f for f in all_frames if not (resume and _valid_frame(out_dir, f))]
        skipped = len(all_frames) - len(todo)
        if skipped:
            print(f'resume: {skipped}/{n} valid frames cached, rendering remaining {len(todo)} frames', flush=True)
        if not todo:
            print(f'rendered with 0 procs (all {n} frames cached) in 0.0 s; frames on disk {n}', flush=True)
            return
        step = chunk_size * K
        for bi, start_i in enumerate(range(0, len(todo), step)):
            batch = todo[start_i:start_i + step]
            tb = time.time()
            _run_batch(BL, blend, out_dir, batch, K, ep, batch_idx=bi, resume=resume)
            done_now = sum(1 for f in all_frames if _valid_frame(out_dir, f))
            print(f'  chunk {bi}: rendered {len(batch)} frames in {time.time() - tb:.1f}s ({done_now}/{n} total)', flush=True)
        expected = all_frames

    on_disk = sorted(glob.glob(os.path.join(out_dir, '*.jpg')))
    missing = [f for f in expected if not _valid_frame(out_dir, f)]
    print(
        f'rendered with {K} procs in {round(time.time() - t, 1)} s; '
        f'frames on disk {len(on_disk)}; missing {len(missing)}',
        flush=True,
    )
    if missing:
        sys.exit(f'Missing {len(missing)} frames: {missing[:10]}')


if __name__ == '__main__':
    main()

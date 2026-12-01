"""[ENHANCED] Headless Blender 5.x frame render worker invoked by render_par.py (A0-A2 + HF1.ASYNC).

Supports two clean modes:
  1. Legacy one-shot mode (100% preserved for fallback & matched A0/B10 benchmarks):
       render_worker.py -- <out_dir> <frame_list_file> [--resume]
  2. HF1.ASYNC Persistent worker mode (eliminates cold Blender startup + shader warmup per chunk!):
       render_worker.py -- --persistent <out_dir> [--worker-id 0]
     Reads bounded JSON-line commands from stdin (`render_chunk` / `shutdown`), renders each frame
     atomically to a lease-scoped staged path (`.staged_<frame>_e<epoch>_a<attempt>_p<pid>.jpg`),
     verifies JPEG SOI/EOI markers, reports per-frame timing & RSS via `RBX_WORKER_EVENT:<json>`
     to stdout, and lets the coordinator validate & atomically promote ownership-verified frames!
"""
import ctypes
import json
import os
import platform
import sys
import time
import bpy

EVENT_PREFIX = 'RBX_WORKER_EVENT:'


def _valid_jpeg_markers(path):
    if not os.path.isfile(path):
        return False
    sz = os.path.getsize(path)
    if sz < 128:
        return False
    with open(path, 'rb') as fh:
        head = fh.read(2)
        fh.seek(max(0, sz - 2))
        tail = fh.read(2)
    return head == b'\xff\xd8' and tail == b'\xff\xd9'


def _process_rss_mb():
    """Return current Blender worker RSS in MiB (cross-platform Windows/POSIX, stdlib-only)."""
    try:
        if platform.system() == 'Windows':
            class _PMC(ctypes.Structure):
                _fields_ = [
                    ('cb', ctypes.c_ulong),
                    ('PageFaultCount', ctypes.c_ulong),
                    ('PeakWorkingSetSize', ctypes.c_size_t),
                    ('WorkingSetSize', ctypes.c_size_t),
                    ('QuotaPeakPagedPoolUsage', ctypes.c_size_t),
                    ('QuotaPagedPoolUsage', ctypes.c_size_t),
                    ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t),
                    ('QuotaNonPagedPoolUsage', ctypes.c_size_t),
                    ('PagefileUsage', ctypes.c_size_t),
                    ('PeakPagefileUsage', ctypes.c_size_t),
                ]
            pmc = _PMC()
            pmc.cb = ctypes.sizeof(pmc)
            hproc = ctypes.windll.kernel32.GetCurrentProcess()
            if ctypes.windll.psapi.GetProcessMemoryInfo(hproc, ctypes.byref(pmc), pmc.cb):
                return round(pmc.WorkingSetSize / (1024.0 * 1024.0), 1)
        else:
            import resource
            ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            if platform.system() == 'Darwin':
                return round(ru / (1024.0 * 1024.0), 1)
            return round(ru / 1024.0, 1)
    except Exception:
        pass
    return None


def _emit(payload):
    # Leading newline prevents Blender C stdout without trailing newline from corrupting EVENT_PREFIX!
    sys.stdout.write('\n' + EVENT_PREFIX + json.dumps(payload, separators=(',', ':')) + '\n')
    sys.stdout.flush()


def _run_persistent(out_dir, worker_id=0):
    os.makedirs(out_dir, exist_ok=True)
    sc = bpy.context.scene
    sc.render.image_settings.file_format = 'JPEG'
    sc.render.image_settings.quality = 93
    sc.render.use_file_extension = True
    pid = os.getpid()

    _emit({
        'type': 'ready',
        'worker_id': int(worker_id),
        'pid': pid,
        'res': [int(sc.render.resolution_x), int(sc.render.resolution_y), int(sc.render.resolution_percentage)],
        'samples': int(getattr(sc.eevee, 'taa_render_samples', 0)),
        'engine': str(sc.render.engine),
        'rss_mb': _process_rss_mb(),
    })

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            cmd = json.loads(line)
        except Exception as exc:
            _emit({'type': 'error', 'worker_id': int(worker_id), 'error': f'invalid_json:{exc}'})
            raise SystemExit(2)

        op = str(cmd.get('op') or '')
        if op == 'shutdown':
            _emit({'type': 'shutdown_ack', 'worker_id': int(worker_id), 'pid': pid, 'rss_mb': _process_rss_mb()})
            return
        if op == 'ping':
            _emit({'type': 'pong', 'worker_id': int(worker_id), 'pid': pid, 'rss_mb': _process_rss_mb()})
            continue
        if op != 'render_chunk':
            _emit({'type': 'error', 'worker_id': int(worker_id), 'error': f'unsupported_op:{op}'})
            raise SystemExit(2)

        lease_id = str(cmd.get('lease_id') or '')
        epoch = int(cmd.get('epoch', 1))
        attempt = int(cmd.get('attempt', 1))
        frames = [int(x) for x in (cmd.get('frames') or [])]
        t_chunk = time.perf_counter()
        rendered = 0

        for f in frames:
            tf = time.perf_counter()
            staged_base = os.path.join(out_dir, f'.staged_{f:05d}_e{epoch}_a{attempt}_p{pid}')
            staged_path = staged_base + '.jpg'
            if os.path.exists(staged_path):
                try:
                    os.remove(staged_path)
                except OSError:
                    pass
            sc.frame_set(f)
            sc.render.filepath = staged_base
            bpy.ops.render.render(write_still=True)
            if not _valid_jpeg_markers(staged_path):
                raise RuntimeError(f'Frame {f} missing or truncated after render: {staged_path}')
            rendered += 1
            _emit({
                'type': 'frame_staged',
                'worker_id': int(worker_id),
                'lease_id': lease_id,
                'epoch': epoch,
                'attempt': attempt,
                'frame': f,
                'staged_path': staged_path,
                'elapsed_s': round(time.perf_counter() - tf, 4),
                'rss_mb': _process_rss_mb(),
            })

        _emit({
            'type': 'chunk_done',
            'worker_id': int(worker_id),
            'lease_id': lease_id,
            'epoch': epoch,
            'attempt': attempt,
            'rendered': rendered,
            'chunk_elapsed_s': round(time.perf_counter() - t_chunk, 4),
            'rss_mb': _process_rss_mb(),
        })


def _run_legacy(out_dir, list_file, resume=False):
    os.makedirs(out_dir, exist_ok=True)
    with open(list_file, encoding='utf8') as fh:
        frames = [int(x.strip()) for x in fh.read().splitlines() if x.strip()]

    sc = bpy.context.scene
    sc.render.image_settings.file_format = 'JPEG'
    sc.render.image_settings.quality = 93
    sc.render.use_file_extension = True

    pid = os.getpid()
    t0 = time.time()
    rendered = 0
    for idx, f in enumerate(frames):
        dst = os.path.join(out_dir, f'{f:05d}.jpg')
        if resume and _valid_jpeg_markers(dst):
            continue
        tf = time.time()
        tmp_base = os.path.join(out_dir, f'.tmp_{f:05d}_{pid}')
        tmp_dst = tmp_base + '.jpg'
        if os.path.exists(tmp_dst):
            os.remove(tmp_dst)
        sc.frame_set(f)
        sc.render.filepath = tmp_base
        bpy.ops.render.render(write_still=True)
        if not _valid_jpeg_markers(tmp_dst):
            raise RuntimeError(f'Frame {f} missing or truncated after render: {tmp_dst}')
        os.replace(tmp_dst, dst)
        rendered += 1
        if rendered == 1 or rendered % 10 == 0 or idx == len(frames) - 1:
            print(f'[render_worker] frame {f} ({idx + 1}/{len(frames)}) in {time.time() - tf:.2f}s', flush=True)
    print(f'[render_worker] done: rendered {rendered}/{len(frames)} frames in {time.time() - t0:.1f}s', flush=True)


def main():
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    if '--persistent' in argv:
        idx = argv.index('--persistent')
        if idx + 1 >= len(argv):
            raise SystemExit('Usage: render_worker.py -- --persistent <out_dir> [--worker-id 0]')
        out_dir = os.path.abspath(argv[idx + 1])
        wid = int(argv[argv.index('--worker-id') + 1]) if '--worker-id' in argv else 0
        _run_persistent(out_dir, worker_id=wid)
        return

    if len(argv) < 2:
        raise SystemExit('Usage: render_worker.py -- <out_dir> <frame_list_file> [--resume]')
    out_dir = os.path.abspath(argv[0])
    list_file = os.path.abspath(argv[1])
    resume = '--resume' in argv
    _run_legacy(out_dir, list_file, resume=resume)


if __name__ == '__main__':
    main()

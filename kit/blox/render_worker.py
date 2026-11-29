"""[ENHANCED] Headless Blender 5.x frame render worker invoked by render_par.py.

A0-A2 Hardening:
  - Renders each frame to a same-filesystem temp file (`.tmp_<frame>_<pid>.jpg`),
    verifies non-empty JPEG SOI/EOI markers (`\xff\xd8` ... `\xff\xd9`), then
    atomically promotes via `os.replace` so crashed/interrupted workers never
    leave truncated/corrupt JPEGs in `frames/`.
  - Uses `--factory-startup --python-exit-code 1` to avoid Blender 5.3 macOS CLI
    `-a`/`-f` break events.
"""
import os
import sys
import time
import bpy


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


def main():
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    if len(argv) < 2:
        raise SystemExit('Usage: render_worker.py -- <out_dir> <frame_list_file> [--resume]')
    out_dir = os.path.abspath(argv[0])
    list_file = os.path.abspath(argv[1])
    resume = '--resume' in argv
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


if __name__ == '__main__':
    main()

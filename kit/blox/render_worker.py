"""[ENHANCED] Headless Blender 5.x frame render worker invoked by render_par.py.
Uses `bpy.ops.render.render(write_still=True)` per frame inside `--factory-startup`
to avoid Blender 5.3 macOS CLI `-a`/`-f` internal break events, while supporting
frame-level checkpoint skipping and explicit error exits (`--python-exit-code 1`).
"""
import os
import sys
import time
import bpy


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

    t0 = time.time()
    rendered = 0
    for idx, f in enumerate(frames):
        dst = os.path.join(out_dir, f'{f:05d}.jpg')
        if resume and os.path.exists(dst) and os.path.getsize(dst) >= 1000:
            continue
        tf = time.time()
        sc.frame_set(f)
        sc.render.filepath = os.path.join(out_dir, f'{f:05d}')
        bpy.ops.render.render(write_still=True)
        if not (os.path.exists(dst) and os.path.getsize(dst) >= 1000):
            raise RuntimeError(f'Frame {f} missing or empty after render: {dst}')
        rendered += 1
        if rendered == 1 or rendered % 10 == 0 or idx == len(frames) - 1:
            print(f'[render_worker] frame {f} ({idx + 1}/{len(frames)}) in {time.time() - tf:.2f}s', flush=True)
    print(f'[render_worker] done: rendered {rendered}/{len(frames)} frames in {time.time() - t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()


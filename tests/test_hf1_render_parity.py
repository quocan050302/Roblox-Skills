"""HF1.ASYNC Render Determinism, Persistent vs Legacy Pixel Parity & Streamcopy Music-Free Bit-Exact Video Tests."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.io import wavfile

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / 'scripts'
KIT_BLOX = REPO_ROOT / 'kit' / 'blox'
for _p in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import doctor


def _video_stream_framemd5(mp4_path: Path) -> str:
    """Compute bit-exact elementary video packet hashes via FFmpeg `-c copy -f framemd5`."""
    ffmpeg = shutil.which('ffmpeg') or 'ffmpeg'
    out = subprocess.check_output(
        [ffmpeg, '-v', 'error', '-i', str(mp4_path), '-map', '0:v:0', '-c', 'copy', '-f', 'framemd5', '-'],
        text=True, timeout=60,
    )
    return '\n'.join(ln for ln in out.splitlines() if not ln.startswith('#'))


class HF1RenderParityAndStreamcopyTests(unittest.TestCase):
    def test_streamcopy_music_free_bit_exact_video_and_premix_cache(self):
        """Verify post.py zero-copy pass-through, bit-exact streamcopy `_music_free.mp4`, zero music leak, and `--mix-only` reuse."""
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / 'proj_sc'
            d.mkdir(parents=True)
            fps = 30
            dur = 0.6
            n = int(np.ceil(dur * fps))
            spec = {
                'dur': dur,
                'fps': fps,
                'aspect': '9:16',
                'branding': False,
                'captions': False,
                'export_music_free': True,
                'use_sound_director': True,
                'music_policy': {'mode': 'auto', 'genre': 'phonk', 'allow_network': False, 'require_external_music': False},
                'shots': [{'t0': 0.0, 't1': dur, 'text': 'Hello test.', 'set': 'S', 'actors': []}],
            }
            (d / 'timed.json').write_text(json.dumps(spec), encoding='utf8')
            (d / 'words.json').write_text(json.dumps([['Hello', 0.05, 0.25], ['test.', 0.26, 0.50]]), encoding='utf8')
            sr = 24000
            t = np.arange(int(round(dur * sr))) / sr
            vo = (0.30 * np.sin(2 * np.pi * 320 * t)).astype(np.float32)
            wavfile.write(d / 'vo.wav', sr, vo)

            import sound_director
            sound_director.prepare_audio_plan(str(d), spec=spec, allow_network=False)

            fdir = d / 'frames'
            fdir.mkdir()
            for i in range(n):
                arr = np.full((160, 90, 3), (30 + i * 7, 80 + i * 4, 140), dtype=np.uint8)
                arr[::4, ::4] = 230
                Image.fromarray(arr).save(fdir / f'{i:05d}.jpg', quality=93)

            env = {**os.environ, 'BLOX_CAPTIONS': '0', 'BLOX_BRANDING': '0', 'BLOX_POST_WORKERS': '1'}
            # 1. Pre-mix via `--mix-only` (simulating overlap with Blender render!)
            r_mix = subprocess.run([sys.executable, str(KIT_BLOX / 'post.py'), str(d), '--mix-only'], env=env, capture_output=True, text=True)
            self.assertEqual(r_mix.returncode, 0, r_mix.stderr + r_mix.stdout)
            self.assertTrue((d / 'mix.wav').is_file())
            self.assertTrue((d / 'stems' / 'MIX_MUSIC_FREE.wav').is_file())

            # 2. Full post.py -> MUST reuse pre-mix, use zero-copy pass-through, and streamcopy music_free!
            r_post = subprocess.run([sys.executable, str(KIT_BLOX / 'post.py'), str(d)], env=env, capture_output=True, text=True)
            self.assertEqual(r_post.returncode, 0, r_post.stderr + r_post.stdout)
            am = json.loads((d / 'audio_manifest.json').read_text(encoding='utf8'))
            self.assertTrue(am['passthrough_zero_copy'])
            self.assertTrue(am['premixed_reused'])
            self.assertTrue(am['music_free_streamcopy'])

            main_mp4 = d / 'out' / 'proj_sc.mp4'
            mf_mp4 = d / 'out' / 'proj_sc_music_free.mp4'
            self.assertTrue(main_mp4.is_file() and mf_mp4.is_file())

            # Bit-exact elementary H.264 video packets between main and music-free!
            md5_main = _video_stream_framemd5(main_mp4)
            md5_mf = _video_stream_framemd5(mf_mp4)
            self.assertTrue(len(md5_main.splitlines()) >= n)
            self.assertEqual(md5_main, md5_mf, 'Music-free streamcopy video packets diverged from main MP4!')

            # Verify MIX_MUSIC_FREE.wav actually removed the music stem cleanly (normalize int16/float32 to [-1, 1])
            def _to_f32(a):
                return (a.astype(np.float32) / 32768.0) if np.issubdtype(a.dtype, np.integer) else a.astype(np.float32)
            _, full_a = wavfile.read(d / 'mix.wav')
            _, mf_a = wavfile.read(d / 'stems' / 'MIX_MUSIC_FREE.wav')
            _, mus_a = wavfile.read(d / 'stems' / 'MUSIC_STEM.wav')
            self.assertGreater(float(np.abs(_to_f32(mus_a)).max()), 0.01, 'Expected audible music stem')
            self.assertGreater(float(np.mean(np.abs(_to_f32(full_a) - _to_f32(mf_a)))), 0.001)

            # 3. Mutate audio spec -> pre-mix cache MUST invalidate cleanly (`premixed_reused=False`)!
            spec['music_duck_db'] = -18.0
            (d / 'timed.json').write_text(json.dumps(spec), encoding='utf8')
            r_post2 = subprocess.run([sys.executable, str(KIT_BLOX / 'post.py'), str(d)], env=env, capture_output=True, text=True)
            self.assertEqual(r_post2.returncode, 0, r_post2.stderr + r_post2.stdout)
            am2 = json.loads((d / 'audio_manifest.json').read_text(encoding='utf8'))
            self.assertFalse(am2['premixed_reused'])

    def test_blender_persistent_vs_legacy_and_frame_order_parity(self):
        """Render a real 4-frame animated Blender scene in legacy, persistent forward, reverse, shuffled, & resumed modes and prove pixel parity!"""
        blender = doctor.detect_blender()
        if not blender:
            self.skipTest('Blender not installed')

        make_scene_py = r"""
import bpy, math, sys
out_blend = sys.argv[sys.argv.index('--') + 1]
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o, do_unlink=True)
sc = bpy.context.scene
sc.render.engine = 'BLENDER_EEVEE'
sc.render.resolution_x = 180
sc.render.resolution_y = 320
sc.render.resolution_percentage = 100
if hasattr(sc.eevee, 'taa_render_samples'):
    sc.eevee.taa_render_samples = 4
sc.frame_start = 0
sc.frame_end = 3

bpy.ops.mesh.primitive_cube_add(size=2.0, location=(0, 0, 0))
cube = bpy.context.active_object
for f in range(4):
    cube.location = (f * 0.4 - 0.6, 0.0, 0.2 * math.sin(f))
    cube.rotation_euler = (0.0, 0.0, f * 0.35)
    cube.keyframe_insert('location', frame=f)
    cube.keyframe_insert('rotation_euler', frame=f)

ld = bpy.data.lights.new('Sun', 'SUN'); ld.energy = 3.5
lo = bpy.data.objects.new('Sun', ld); sc.collection.objects.link(lo)
lo.rotation_euler = (0.6, 0.2, 0.4)

cd = bpy.data.cameras.new('Cam'); cam = bpy.data.objects.new('Cam', cd)
sc.collection.objects.link(cam); sc.camera = cam
cam.location = (0, -7, 2.2)
cam.rotation_euler = (1.3, 0, 0)

bpy.ops.wm.save_as_mainfile(filepath=out_blend)
"""
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            blend_p = d / 'scene.blend'
            mk_p = d / 'mk.py'
            mk_p.write_text(make_scene_py, encoding='utf8')
            r_mk = subprocess.run(
                [blender, '-b', '--factory-startup', '--python-exit-code', '1', '-P', str(mk_p), '--', str(blend_p)],
                capture_output=True, text=True, timeout=120,
            )
            self.assertEqual(r_mk.returncode, 0, r_mk.stderr + r_mk.stdout)
            (d / 'timed.json').write_text(json.dumps({
                'dur': 4.0 / 30.0, 'fps': 30, 'resolution': [180, 320], 'res_percent': 100, 'samples': 4, 'shots': [],
            }), encoding='utf8')

            env = {**os.environ, 'BLENDER': blender, 'BLOX_RES_PERCENT': '100', 'BLOX_SAMPLES': '4'}
            env.pop('BLOX_ASPECT', None)

            def _run_mode(out_sub, extra_args):
                cmd = [sys.executable, str(KIT_BLOX / 'render_par.py'), str(d), '1', '--out', out_sub] + extra_args
                r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=180)
                self.assertEqual(r.returncode, 0, f'Mode {out_sub} failed:\n{r.stdout[-900:]}\n{r.stderr[-900:]}')
                return {f: np.asarray(Image.open(d / out_sub / f'{f:05d}.jpg').convert('RGB'), dtype=np.float32) for f in range(4)}

            imgs_leg = _run_mode('out_legacy', ['--legacy-render'])
            imgs_fwd = _run_mode('out_pers_fwd', ['--dynamic-chunk', '2', '--order', 'forward'])
            imgs_rev = _run_mode('out_pers_rev', ['--dynamic-chunk', '2', '--order', 'reverse'])
            imgs_shf = _run_mode('out_pers_shf', ['--dynamic-chunk', '2', '--order', 'shuffled'])

            # Simulate mid-run interrupt & --resume on default `frames`
            _run_mode('frames', ['--dynamic-chunk', '2'])
            (d / 'frames' / '00001.jpg').unlink()
            (d / 'frames' / '00003.jpg').unlink()
            imgs_res = _run_mode('frames', ['--resume', '--dynamic-chunk', '2'])

            for label, imgs in (
                ('persistent_forward', imgs_fwd),
                ('persistent_reverse', imgs_rev),
                ('persistent_shuffled', imgs_shf),
                ('persistent_resumed', imgs_res),
            ):
                for f in range(4):
                    mad = float(np.mean(np.abs(imgs[f] - imgs_leg[f])))
                    self.assertLessEqual(mad, 0.5, f'Pixel parity drift in {label} frame {f}: MAD={mad:.4f}')


if __name__ == '__main__':
    unittest.main()

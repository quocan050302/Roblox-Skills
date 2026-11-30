#!/usr/bin/env python3
"""Comprehensive A0-A2 negative-control, manifest invalidation, and adapter-parity tests."""
import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.io import wavfile

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = REPO_ROOT / 'scripts'
KIT = REPO_ROOT / 'kit'
sys.path.insert(0, str(SCRIPTS))
import engine_info
import run_manifest
import verify as verify_mod


def _make_valid_project(d: Path, dur=0.5, w=90, h=160, branding=False, speech=True,
                        float_wav=False, silent_vo=False, loop_frames=False):
    """Build a minimal complete valid project directory with real JPEGs, WAV, and encoded MP4."""
    d.mkdir(parents=True, exist_ok=True)
    fps = 30
    n = int(np.ceil(dur * fps))
    spec = {
        'dur': dur,
        'fps': fps,
        'aspect': '9:16',
        'branding': branding,
        'captions': False,
        'shots': [{'t0': 0.0, 't1': dur, 'text': 'Hello world.' if speech else '', 'set': 'S', 'actors': []}],
    }
    (d / 'timed.json').write_text(json.dumps(spec), encoding='utf8')
    (d / 'compile.log').write_text('MISSING anims []\nCLASH frames 0\n', encoding='utf8')
    (d / 'clash.txt').write_text('', encoding='utf8')
    (d / 'scene.blend').write_bytes(b'BLENDER-DUMMY-SCENE-BYTES-v1')

    frames_dir = d / 'frames'
    frames_dir.mkdir(exist_ok=True)
    for i in range(n):
        c = 40 if loop_frames else (30 + (i * 11) % 200)
        im = Image.new('RGB', (w, h), (c, (c + 60) % 255, (c + 120) % 255))
        # Add checkerboard contrast so std > 2.0
        arr = np.asarray(im).copy()
        arr[::4, ::4, :] = (255 - c) % 255
        Image.fromarray(arr).save(frames_dir / f'{i:05d}.jpg', quality=92)

    if speech:
        (d / 'words.json').write_text(json.dumps([['Hello', 0.05, 0.22], ['world.', 0.24, min(dur - 0.02, 0.45)]]), encoding='utf8')
        sr = 24000
        t = np.arange(int(round(dur * sr))) / sr
        sig = np.zeros_like(t, dtype=np.float32) if silent_vo else (0.35 * np.sin(2 * np.pi * 240 * t)).astype(np.float32)
        if float_wav:
            wavfile.write(d / 'vo.wav', sr, sig)
        else:
            wavfile.write(d / 'vo.wav', sr, (sig * 32767).astype(np.int16))
        (d / '.voice_kokoro').write_text('af_heart', encoding='utf8')
    else:
        (d / 'words.json').write_text('[]', encoding='utf8')

    # Write matching render manifest
    eng = engine_info.collect_engine_info()
    r_key, r_inputs = run_manifest.compute_render_key(d, eng['engine_sha256'], settings={'fps': fps})
    mf = run_manifest.build_manifest(d, eng, r_key, r_inputs, expected_frames=n, expected_dims=(w, h))
    run_manifest.write_atomic_json(d / run_manifest.MANIFEST_FILENAME, mf)

    # Run real post.py to produce valid MP4
    r = subprocess.run(
        [sys.executable, str(KIT / 'blox/post.py'), str(d)],
        env={**os.environ, 'BLOX_CAPTIONS': '0', 'BLOX_BRANDING': '1' if branding else '0', 'BLOX_POST_WORKERS': '1'},
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        raise RuntimeError(f'fixture post.py failed: {r.stderr}\n{r.stdout}')
    return n


class A0A2ReliabilityTests(unittest.TestCase):
    def test_valid_project_and_normalized_float_wav_pass(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / 'proj_float'
            _make_valid_project(d, dur=0.5, float_wav=True)
            res = verify_mod.verify_project(d, expect_w=90, expect_h=160, expect_fps=30, branding_flag=False)
            self.assertEqual(res['status'], 'PASS', res['failures'])
            self.assertEqual(res['checks']['voice_only_metrics']['dtype'], 'float32')
            self.assertEqual(res['checks']['video']['decoded_frames'], 15)
            self.assertEqual(res['checks']['human_visual_review'], 'PENDING_HUMAN_REVIEW')

    def test_truncated_gt_1kb_jpeg_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / 'proj_trunc'
            _make_valid_project(d, dur=0.5)
            # Corrupt frame 5 into a >2KB file without valid JPEG EOI
            (d / 'frames' / '00005.jpg').write_bytes(b'\xff\xd8' + b'X' * 2500)
            ok, reason = run_manifest.validate_jpeg_file(d / 'frames' / '00005.jpg', (90, 160))
            self.assertFalse(ok)
            res = verify_mod.verify_project(d, expect_w=90, expect_h=160, expect_fps=30, branding_flag=False)
            self.assertEqual(res['status'], 'FAIL')
            self.assertTrue(any('Corrupt or wrong-dimension' in f for f in res['failures']), res['failures'])
            r = subprocess.run([sys.executable, str(KIT / 'blox/post.py'), str(d)], capture_output=True, text=True)
            self.assertNotEqual(r.returncode, 0)

    def test_wrong_dimension_jpeg_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / 'proj_dim'
            _make_valid_project(d, dur=0.5)
            Image.new('RGB', (120, 160), (80, 90, 100)).save(d / 'frames' / '00003.jpg')
            res = verify_mod.verify_project(d, expect_w=90, expect_h=160, expect_fps=30, branding_flag=False)
            self.assertEqual(res['status'], 'FAIL')
            self.assertTrue(any('Corrupt or wrong-dimension' in f for f in res['failures']), res['failures'])

    def test_missing_middle_frame_and_extra_stale_frame_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / 'proj_mid'
            _make_valid_project(d, dur=0.5)
            (d / 'frames' / '00007.jpg').unlink()
            res = verify_mod.verify_project(d, expect_w=90, expect_h=160, expect_fps=30, branding_flag=False)
            self.assertEqual(res['status'], 'FAIL')
            self.assertTrue(any('Missing rendered frames' in f for f in res['failures']))
            r = subprocess.run([sys.executable, str(KIT / 'blox/post.py'), str(d)], capture_output=True, text=True)
            self.assertNotEqual(r.returncode, 0)

            # Restore middle frame and inject an extra stale frame 00099.jpg
            Image.new('RGB', (90, 160), (90, 90, 90)).save(d / 'frames' / '00007.jpg')
            Image.new('RGB', (90, 160), (90, 90, 90)).save(d / 'frames' / '00099.jpg')
            res2 = verify_mod.verify_project(d, expect_w=90, expect_h=160, expect_fps=30, branding_flag=False)
            self.assertEqual(res2['status'], 'FAIL')
            self.assertTrue(any('extra/stale' in f for f in res2['failures']), res2['failures'])
            r2 = subprocess.run([sys.executable, str(KIT / 'blox/post.py'), str(d)], capture_output=True, text=True)
            self.assertNotEqual(r2.returncode, 0)
            self.assertIn('extra source frames', r2.stderr)

    def test_corrupt_comp_frame_rejected_and_old_mp4_preserved(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / 'proj_comp'
            _make_valid_project(d, dur=0.5)
            mp4 = d / 'out' / 'proj_comp.mp4'
            orig_sha = run_manifest.sha256_file(mp4)
            (d / 'comp' / '00002.jpg').write_bytes(b'CORRUPT' * 400)
            import importlib.util
            pspec = importlib.util.spec_from_file_location('blox_post_test', KIT / 'blox/post.py')
            pmod = importlib.util.module_from_spec(pspec)
            pspec.loader.exec_module(pmod)
            with self.assertRaises(SystemExit):
                pmod.encode(str(d), str(d / 'mix.wav'), str(mp4), use_branding=False)
            self.assertEqual(run_manifest.sha256_file(mp4), orig_sha)

    def test_stale_manifest_after_scene_edit_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / 'proj_stale'
            _make_valid_project(d, dur=0.5)
            (d / 'scene.blend').write_bytes(b'MODIFIED-SCENE-BYTES-v2')
            res = verify_mod.verify_project(d, expect_w=90, expect_h=160, expect_fps=30, branding_flag=False)
            self.assertEqual(res['status'], 'FAIL')
            self.assertTrue(any('Stale render_manifest' in f for f in res['failures']), res['failures'])
            if os.name == 'nt':
                fake_bl = d / 'fake_ok.cmd'
                fake_bl.write_text('@echo off\r\nexit /b 0\r\n', encoding='utf8')
                bl_str = str(fake_bl)
            else:
                bl_str = '/usr/bin/true'
            r = subprocess.run(
                [sys.executable, str(KIT / 'blox/render_par.py'), str(d), '1', '--resume'],
                env={**os.environ, 'BLENDER': bl_str},
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(r.returncode, 0)
            self.assertIn('Stale frame cache mismatch', r.stderr)

    def test_wrong_codec_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / 'proj_codec'
            _make_valid_project(d, dur=0.5)
            bad_mp4 = d / 'out' / 'proj_codec.mp4'
            subprocess.run(
                ['ffmpeg', '-v', 'error', '-y', '-framerate', '30', '-i', str(d / 'comp/%05d.jpg'),
                 '-i', str(d / 'mix.wav'), '-c:v', 'mpeg4', '-c:a', 'aac', '-ar', '48000', '-ac', '2',
                 '-t', '0.5', str(bad_mp4)],
                check=True,
            )
            res = verify_mod.verify_project(d, expect_w=90, expect_h=160, expect_fps=30, branding_flag=False)
            self.assertEqual(res['status'], 'FAIL')
            self.assertTrue(any('Video codec mpeg4 != h264' in f for f in res['failures']), res['failures'])

    def test_missing_evidence_files_never_silently_skipped(self):
        for target_file, expected_msg in [
            ('compile.log', 'Missing required compile.log'),
            ('clash.txt', 'Missing required clash.txt'),
            ('words.json', 'Missing required words.json'),
            ('timed.json', 'Missing required timed.json'),
        ]:
            with tempfile.TemporaryDirectory() as td:
                d = Path(td) / 'proj_miss'
                _make_valid_project(d, dur=0.5)
                (d / target_file).unlink()
                res = verify_mod.verify_project(d, expect_w=90, expect_h=160, expect_fps=30, branding_flag=False)
                self.assertEqual(res['status'], 'FAIL', target_file)
                self.assertTrue(any(expected_msg in f for f in res['failures']), (target_file, res['failures']))

    def test_silent_speech_hidden_by_music_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / 'proj_silvo'
            _make_valid_project(d, dur=0.5, silent_vo=True)
            res = verify_mod.verify_project(d, expect_w=90, expect_h=160, expect_fps=30, branding_flag=False)
            self.assertEqual(res['status'], 'FAIL')
            self.assertTrue(any('Silent vo.wav' in f for f in res['failures']), res['failures'])

    def test_invalid_word_timings_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / 'proj_badw'
            _make_valid_project(d, dur=0.5)
            (d / 'words.json').write_text(json.dumps([['late', 0.4, 0.45], ['early', 0.1, 0.2]]), encoding='utf8')
            res = verify_mod.verify_project(d, expect_w=90, expect_h=160, expect_fps=30, branding_flag=False)
            self.assertEqual(res['status'], 'FAIL')
            self.assertTrue(any('Invalid word timing' in f for f in res['failures']), res['failures'])

    def test_intentional_no_voice_and_intentional_loop_pass(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / 'proj_novoice'
            _make_valid_project(d, dur=0.5, speech=False, loop_frames=True)
            # Without --loop, identical endpoints fail
            res_fail = verify_mod.verify_project(d, expect_w=90, expect_h=160, expect_fps=30,
                                                 branding_flag=False, no_voice=True, is_loop=False)
            self.assertEqual(res_fail['status'], 'FAIL')
            # With --loop and --no-voice, passes cleanly
            res_ok = verify_mod.verify_project(d, expect_w=90, expect_h=160, expect_fps=30,
                                               branding_flag=False, no_voice=True, is_loop=True)
            self.assertEqual(res_ok['status'], 'PASS', res_ok['failures'])

    def test_worker_timeout_kills_hung_worker(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / 'proj_hang'
            d.mkdir()
            (d / 'timed.json').write_text('{"dur":0.1}', encoding='utf8')
            if os.name == 'nt':
                hang_bin = d / 'fake_blender_hang.cmd'
                hang_bin.write_text(
                    '@echo off\r\nif "%~1"=="--version" (echo FakeBlender 5.3 & exit /b 0)\r\n'
                    f'"{sys.executable}" -c "import time; time.sleep(15)"\r\n',
                    encoding='utf8',
                )
            else:
                hang_bin = d / 'fake_blender_hang.sh'
                hang_bin.write_text('#!/bin/sh\nif [ "${1:-}" = "--version" ]; then echo "FakeBlender 5.3"; exit 0; fi\nsleep 15\n', encoding='utf8')
                hang_bin.chmod(hang_bin.stat().st_mode | stat.S_IXUSR)
            r = subprocess.run(
                [sys.executable, str(KIT / 'blox/render_par.py'), str(d), '1', '--timeout', '1'],
                env={**os.environ, 'BLENDER': str(hang_bin)},
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertNotEqual(r.returncode, 0)
            self.assertIn('timed out', r.stderr)

    def test_dual_adapter_canonical_runner_parity(self):
        with tempfile.TemporaryDirectory() as td:
            env_clean = {k: v for k, v in os.environ.items() if not k.startswith('BLOX_')}
            env_clean['BLOX_PROCS'] = '1'
            # Direct scripts/run.py
            r_dir = subprocess.check_output(
                [sys.executable, str(SCRIPTS / 'run.py'), td, '--print-effective-config'],
                env=env_clean, text=True,
            )
            # Legacy kit/run.py forwarding
            r_kit = subprocess.check_output(
                [sys.executable, str(KIT / 'run.py'), td, '--print-effective-config'],
                env=env_clean, text=True,
            )
            d_dir = json.loads(r_dir)
            d_kit = json.loads(r_kit)
            self.assertEqual(d_dir['engine']['engine_sha256'], d_kit['engine']['engine_sha256'])
            self.assertEqual(d_dir['config'], d_kit['config'])
            self.assertFalse(d_dir['config']['captions'])
            self.assertFalse(d_dir['config']['branding'])

            # If local Antigravity + Codex adapter runtimes exist, verify live parity natively on Windows & macOS!
            if os.name == 'nt':
                anti_py = Path.home() / '.gemini/config/skills/roblox-animation/.venv/Scripts/python.exe'
                anti_run = Path.home() / '.gemini/config/skills/roblox-animation/scripts/run.py'
                codex_candidates = [
                    Path.home() / '.codex/skills/roblox-animation/scripts/run.cmd',
                    Path.home() / '.agents/skills/roblox-animation/scripts/run.cmd',
                ]
                codex_cmd = next((p for p in codex_candidates if p.is_file()), None)
                if codex_cmd and anti_py.is_file() and anti_run.is_file():
                    r_anti = subprocess.check_output(
                        [str(anti_py), str(anti_run), td, '--print-effective-config'],
                        env=env_clean, text=True,
                    )
                    r_codex = subprocess.check_output(
                        ['cmd', '/c', str(codex_cmd), td, '--print-effective-config'],
                        env=env_clean, text=True,
                    )
                    da, dc = json.loads(r_anti), json.loads(r_codex)
                    self.assertEqual(da['engine']['agent_adapter'], 'antigravity')
                    self.assertEqual(dc['engine']['agent_adapter'], 'codex')
                    self.assertEqual(da['engine']['engine_sha256'], dc['engine']['engine_sha256'])
                    self.assertEqual(da['engine']['git_commit'], dc['engine']['git_commit'])
                    self.assertEqual(da['config'], dc['config'])
            else:
                codex_run = Path.home() / '.agents/skills/roblox-animation/scripts/run.sh'
                anti_py = Path.home() / '.gemini/config/skills/roblox-animation/.venv/bin/python'
                anti_run = Path.home() / '.gemini/config/skills/roblox-animation/scripts/run.py'
                if codex_run.is_file() and anti_py.is_file() and anti_run.is_file():
                    r_anti = subprocess.check_output(
                        [str(anti_py), str(anti_run), td, '--print-effective-config'],
                        env=env_clean, text=True,
                    )
                    r_codex = subprocess.check_output(
                        [str(codex_run), td, '--print-effective-config'],
                        env=env_clean, text=True,
                    )
                    da, dc = json.loads(r_anti), json.loads(r_codex)
                    self.assertEqual(da['engine']['adapter'] if 'adapter' in da['engine'] else da['engine']['agent_adapter'], 'antigravity')
                    self.assertEqual(dc['engine']['agent_adapter'], 'codex')
                    self.assertEqual(da['engine']['engine_sha256'], dc['engine']['engine_sha256'])
                    self.assertEqual(da['engine']['git_commit'], dc['engine']['git_commit'])
                    self.assertEqual(da['config'], dc['config'])


if __name__ == '__main__':
    unittest.main(verbosity=2)

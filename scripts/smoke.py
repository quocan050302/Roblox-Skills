#!/usr/bin/env python3
"""Unified regression & failure-propagation smoke tests for `roblox-animation`.

Verifies both Antigravity and Codex invariants against the Single Source of Truth engine:
1. Nonzero Blender worker exit propagates as failure.
2. Zero-exit Blender without rendered frames fails with missing-frame diagnostic.
3. Post-production rejects incomplete source frame sequences.
4. Fractional voice duration keeps all end-card frames when branding=True.
5. Fractional voice duration keeps exact timeline frames when branding=False.
6. User-supplied vo.wav + words.json is preserved untouched.
7. BLOX_PROCS override respects safe [1..3] limits.
8. Unified engine fingerprint is deterministic and non-empty.
"""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / 'kit'
SCRIPTS = ROOT / 'scripts'

spec = importlib.util.spec_from_file_location('blox_runner', KIT / 'run.py')
run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run)

sys.path.insert(0, str(SCRIPTS))
import engine_info


def _make_mock_blender(tmp_dir: Path, exit_code: int = 0) -> str:
    if os.name == 'nt':
        p = tmp_dir / f'mock_blender_{exit_code}.cmd'
        p.write_text(
            f'@echo off\r\nif "%~1"=="--version" (echo FakeBlender 5.3.0 & exit /b 0)\r\nexit /b {exit_code}\r\n',
            encoding='utf8',
        )
        return str(p)
    p = tmp_dir / f'mock_blender_{exit_code}.sh'
    p.write_text(
        f'#!/bin/sh\nif [ "${{1:-}}" = "--version" ]; then echo "FakeBlender 5.3.0"; exit 0; fi\nexit {exit_code}\n',
        encoding='utf8',
    )
    p.chmod(0o755)
    return str(p)


class UnifiedSmokeTests(unittest.TestCase):
    def test_workers_failure_is_failure(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / 'timed.json').write_text('{"dur":0.1}', encoding='utf8')
            fake_bl = _make_mock_blender(d, exit_code=1)
            r = subprocess.run(
                [sys.executable, str(KIT / 'blox/render_par.py'), td, '1'],
                env={**os.environ, 'BLENDER': fake_bl},
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(r.returncode, 0)
            self.assertIn('worker failure', r.stderr)

    def test_success_without_frames_is_failure(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / 'timed.json').write_text('{"dur":0.1}', encoding='utf8')
            fake_bl = _make_mock_blender(d, exit_code=0)
            r = subprocess.run(
                [sys.executable, str(KIT / 'blox/render_par.py'), td, '1'],
                env={**os.environ, 'BLENDER': fake_bl},
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(r.returncode, 0)
            self.assertIn('Missing 3 frames', r.stderr)

    def test_post_rejects_incomplete_frames(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / 'timed.json').write_text('{"dur":0.1}', encoding='utf8')
            (d / 'words.json').write_text('[]', encoding='utf8')
            (d / 'frames').mkdir()
            r = subprocess.run(
                [sys.executable, str(KIT / 'blox/post.py'), td],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(r.returncode, 0)
            self.assertIn('Missing 3 source frames', r.stderr)

    def test_fractional_voice_duration_keeps_end_card_frames(self):
        from PIL import Image
        import numpy as np
        from scipy.io import wavfile

        pspec = importlib.util.spec_from_file_location('blox_post', KIT / 'blox/post.py')
        post = importlib.util.module_from_spec(pspec)
        pspec.loader.exec_module(post)
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / 'timed.json').write_text('{"dur":0.137,"branding":true}', encoding='utf8')
            (d / 'comp').mkdir()
            for i in range(23):
                Image.new('RGB', (90, 160), (50 + i, 80, 120)).save(d / 'comp' / f'{i:05d}.jpg')
            wavfile.write(d / 'mix.wav', 48000, np.zeros((int(0.737 * 48000), 2), np.float32))
            post.encode(td, str(d / 'mix.wav'), str(d / 'test.mp4'), use_branding=True)
            probe = json.loads(subprocess.check_output(
                ['ffprobe', '-v', 'error', '-select_streams', 'v',
                 '-show_entries', 'stream=nb_frames', '-of', 'json', str(d / 'test.mp4')],
                text=True,
            ))
            self.assertEqual(int(probe['streams'][0]['nb_frames']), 23)

    def test_fractional_voice_duration_keeps_clean_frames(self):
        from PIL import Image
        import numpy as np
        from scipy.io import wavfile

        pspec = importlib.util.spec_from_file_location('blox_post_clean', KIT / 'blox/post.py')
        post = importlib.util.module_from_spec(pspec)
        pspec.loader.exec_module(post)
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / 'timed.json').write_text('{"dur":0.137,"branding":false}', encoding='utf8')
            (d / 'comp').mkdir()
            for i in range(5):
                Image.new('RGB', (90, 160), (40 + i * 10, 90, 140)).save(d / 'comp' / f'{i:05d}.jpg')
            wavfile.write(d / 'mix.wav', 48000, np.zeros((int(0.137 * 48000), 2), np.float32))
            post.encode(td, str(d / 'mix.wav'), str(d / 'clean.mp4'), use_branding=False)
            probe = json.loads(subprocess.check_output(
                ['ffprobe', '-v', 'error', '-select_streams', 'v',
                 '-show_entries', 'stream=nb_frames', '-of', 'json', str(d / 'clean.mp4')],
                text=True,
            ))
            self.assertEqual(int(probe['streams'][0]['nb_frames']), 5)

    def test_supplied_voice_preserved(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            voice = b'user recording fixture'
            words = b'[["hello",0,1]]'
            (d / 'vo.wav').write_bytes(voice)
            (d / 'words.json').write_bytes(words)
            p = run.Project(td)
            self.assertTrue(p.own_voice())
            p.voice()
            self.assertEqual((d / 'vo.wav').read_bytes(), voice)
            self.assertEqual((d / 'words.json').read_bytes(), words)

    def test_worker_override_respects_limit(self):
        old = os.environ.get('BLOX_PROCS')
        try:
            for val, want in [('1', 1), ('99', 3), ('0', 1)]:
                os.environ['BLOX_PROCS'] = val
                self.assertEqual(run.procs(), want)
        finally:
            if old is None:
                os.environ.pop('BLOX_PROCS', None)
            else:
                os.environ['BLOX_PROCS'] = old

    def test_engine_info_deterministic(self):
        a = engine_info.collect_engine_info(invoked_file=__file__)
        b = engine_info.collect_engine_info(invoked_file=__file__)
        self.assertEqual(a['engine_sha256'], b['engine_sha256'])
        self.assertEqual(len(a['engine_sha256']), 64)
        self.assertGreaterEqual(a['engine_files_count'], 15)


if __name__ == '__main__':
    unittest.main(verbosity=2)

"""R3.R2.A4 & A5 Unit + Negative-Control Tests: Music-Free Stem Freshness, Encoder Probe, Release QA Strictness."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.io import wavfile

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / 'scripts'))
sys.path.insert(0, str(REPO_ROOT / 'kit' / 'blox'))

import captions  # noqa: E402
import environment_qa  # noqa: E402
import post  # noqa: E402
import run_manifest  # noqa: E402


class TestR3R2PostAndQAHardening(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.root = Path(self.td.name)

    def tearDown(self):
        self.td.cleanup()

    def test_01_mix_cache_meta_binds_music_free_stem_sha256(self):
        d = self.root / 'ep'
        (d / 'stems').mkdir(parents=True)
        wav = d / 'mix.wav'
        mf_wav = d / 'stems' / 'MIX_MUSIC_FREE.wav'
        sr = 48000
        sig = np.zeros((sr // 10, 2), dtype=np.int16)
        wavfile.write(wav, sr, sig)
        wavfile.write(mf_wav, sr, sig)

        meta = post._write_mix_cache_meta(str(d), 'akey_1', str(wav), sig.astype(np.float64) / 32768.0, 0.2)
        self.assertEqual(meta['mix_music_free_sha256'], run_manifest.sha256_file(mf_wav))
        self.assertEqual(meta['mix_music_free_bytes'], mf_wav.stat().st_size)

        # Mutate MIX_MUSIC_FREE.wav preserving exact size -> SHA-256 MUST mismatch!
        raw = bytearray(mf_wav.read_bytes())
        raw[-1] ^= 0x55
        mf_wav.write_bytes(bytes(raw))
        self.assertNotEqual(run_manifest.sha256_file(mf_wav), meta['mix_music_free_sha256'])

    def test_02_encoder_real_probe_and_selection(self):
        self.assertTrue(post.probe_video_encoder('libx264'))
        self.assertFalse(post.probe_video_encoder('nonexistent_fake_codec_xyz'))
        args_x264 = post.select_video_encoder_args('libx264')
        self.assertEqual(args_x264[:2], ['-c:v', 'libx264'])

    def test_03_caption_font_cache_returns_same_object(self):
        f1 = captions._load_font(48)
        f2 = captions._load_font(48)
        self.assertIs(f1, f2)

    def test_04_environment_qa_release_forbids_stills_fallback(self):
        ep = self.root / 'ep_qa'
        (ep / 'stills').mkdir(parents=True)
        Image.new('RGB', (64, 64), (50, 90, 120)).save(ep / 'stills' / '00000.jpg', 'JPEG')
        self.assertIsNotNone(environment_qa._frame_path(ep, 0, allow_stills=True))
        self.assertIsNone(environment_qa._frame_path(ep, 0, allow_stills=False))


if __name__ == '__main__':
    unittest.main()

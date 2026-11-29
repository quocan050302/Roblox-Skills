#!/usr/bin/env python3
"""Unit tests for R2.A4 music rights gate, procedural synthesis, and beat analyzer accuracy."""
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.io import wavfile

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / 'scripts'))
import beat_analyzer
import music_registry


class R2A4MusicAndBeatTests(unittest.TestCase):
    def test_synthetic_120bpm_click_track_detected_accurately(self):
        sr = 22050
        dur = 12.0
        n = int(sr * dur)
        y = np.zeros(n, dtype=np.float32)
        # Exact 120.0 BPM = beat every 0.500 s
        for k in range(int(dur * 2)):
            i0 = int(round(k * 0.5 * sr))
            cl = min(int(0.03 * sr), n - i0)
            if cl > 0:
                t = np.arange(cl) / sr
                y[i0:i0 + cl] += (np.sin(2 * np.pi * (1000 if k % 4 == 0 else 650) * t) * np.exp(-t * 90)).astype(np.float32)
        with tempfile.TemporaryDirectory() as td:
            wp = Path(td) / 'click_120.wav'
            wavfile.write(str(wp), sr, (y * 28000).astype(np.int16))
            bm = beat_analyzer.analyze_track(wp, fps=30)
            self.assertTrue(bm['validation_ok'], bm['validation_errors'])
            self.assertAlmostEqual(bm['bpm'], 120.0, delta=1.5)
            self.assertGreater(bm['tempo_confidence'], 0.25)
            # Check beat accuracy against true 0.5s grid
            errs_ms = [min(abs(b - round(b * 2) * 0.5) * 1000.0 for _ in [0]) for b in bm['beats_s'][1:-1]]
            self.assertLess(float(np.median(errs_ms)), 20.0, f'Median beat error too high: {errs_ms[:8]}')

    def test_snap_accent_respects_tolerance_and_protected_dialogue(self):
        beats = [0.0, 0.5, 1.0, 1.5, 2.0]
        # 1.04s is 1.2 frames away from 1.0s -> snaps cleanly
        s1 = beat_analyzer.snap_accent_with_constraints(1.04, beats, fps=30, max_shift_frames=2)
        self.assertTrue(s1['snapped'])
        self.assertAlmostEqual(s1['final_t'], 1.0, places=3)
        # 1.22s is 6.6 frames away -> does NOT snap
        s2 = beat_analyzer.snap_accent_with_constraints(1.22, beats, fps=30, max_shift_frames=2)
        self.assertFalse(s2['snapped'])
        self.assertEqual(s2['reason'], 'outside_tolerance')
        # Protected speech interval blocks snap
        s3 = beat_analyzer.snap_accent_with_constraints(1.04, beats, fps=30, max_shift_frames=2, protected_intervals=[(0.95, 1.02)])
        self.assertFalse(s3['snapped'])
        self.assertEqual(s3['reason'], 'protected_interval')

    def test_music_rights_gate_blocks_unlicensed_and_redistribution(self):
        ncs = music_registry.get_track('NCS-PHONK-01')
        ok_ugc, _ = music_registry.validate_music_rights(ncs, require_redistribution=False)
        self.assertTrue(ok_ugc)
        ok_git, errs_git = music_registry.validate_music_rights(ncs, require_redistribution=True)
        self.assertFalse(ok_git)
        self.assertTrue(any('redistribution_in_skill' in e for e in errs_git))

        bad = {'track_id': 'PIRATED-1', 'origin': 'unknown', 'rights': {'use_in_ugc_video': False}}
        ok_bad, _ = music_registry.validate_music_rights(bad)
        self.assertFalse(ok_bad)


if __name__ == '__main__':
    unittest.main()

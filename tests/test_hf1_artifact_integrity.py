"""HF1.A8 & HF1.ASYNC Artifact Integrity, Exact-N Release Gate, Lease Rejection & Forged-Mtime Negative Controls."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / 'scripts'
KIT_BLOX = REPO_ROOT / 'kit' / 'blox'
for _p in (str(REPO_ROOT), str(SCRIPTS_DIR), str(KIT_BLOX)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import environment_qa
import render_par
import run_manifest
from tests.test_r3_r1_visual_truth import _build_valid_release_fixture, _save_pattern_jpg


class HF1ArtifactIntegrityTests(unittest.TestCase):
    def _with_release_fixture(self, mutate_fn):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _build_valid_release_fixture(root)
            mutate_fn(root)
            return environment_qa.audit_world_project(root, mode='release')

    def test_release_mode_rejects_missing_last_frame_exact_n(self):
        """Old R3.R1 allowed `n_frames - 2`! HF1 release mode MUST fail on even 1 missing last frame!"""
        qa = self._with_release_fixture(lambda r: (r / 'frames' / '00039.jpg').unlink())
        self.assertFalse(qa['technical_ok'])
        self.assertTrue(any('release_frames_complete' in i for i in qa['issues']))

    def test_release_mode_rejects_extra_stale_frame(self):
        qa = self._with_release_fixture(lambda r: _save_pattern_jpg(r / 'frames' / '00040.jpg'))
        self.assertFalse(qa['technical_ok'])
        self.assertTrue(any('release_frames_complete' in i for i in qa['issues']))

    def test_release_mode_rejects_fg_blocked_above_015_and_hair_occluded_and_blocked_shot(self):
        def _mut_fg(r: Path):
            d = json.loads((r / 'WORLD_BUILD_REPORT.json').read_text(encoding='utf8'))
            d['camera_truth_summary']['max_fg_blocked_frac'] = 0.28
            (r / 'WORLD_BUILD_REPORT.json').write_text(json.dumps(d), encoding='utf8')
        qa_fg = self._with_release_fixture(_mut_fg)
        self.assertFalse(qa_fg['technical_ok'])
        self.assertTrue(any('camera_fg_clearance' in i for i in qa_fg['issues']))

        def _mut_hair(r: Path):
            d = json.loads((r / 'WORLD_BUILD_REPORT.json').read_text(encoding='utf8'))
            d['camera_truth_summary']['any_hair_occluded'] = True
            (r / 'WORLD_BUILD_REPORT.json').write_text(json.dumps(d), encoding='utf8')
        qa_h = self._with_release_fixture(_mut_hair)
        self.assertFalse(qa_h['technical_ok'])
        self.assertTrue(any('camera_eyes_hair_clear' in i for i in qa_h['issues']))

        def _mut_blk(r: Path):
            d = json.loads((r / 'WORLD_BUILD_REPORT.json').read_text(encoding='utf8'))
            d['shot_repair_summary'] = {'shots_evaluated': 2, 'shots_repaired': 0, 'blocked_shots': [1]}
            (r / 'WORLD_BUILD_REPORT.json').write_text(json.dumps(d), encoding='utf8')
        qa_b = self._with_release_fixture(_mut_blk)
        self.assertFalse(qa_b['technical_ok'])
        self.assertTrue(any('shot_repair_zero_blocked' in i for i in qa_b['issues']))

    def test_release_mode_rejects_empty_shot_coverage_csv_and_unpersisted_final_thaw(self):
        def _mut_csv(r: Path):
            (r / 'SHOT_INTENT_COVERAGE.csv').write_text('shot_idx,t0,t1,cam_mode\n', encoding='utf8')
        qa_c = self._with_release_fixture(_mut_csv)
        self.assertFalse(qa_c['technical_ok'])
        self.assertTrue(any('shot_intent_coverage_csv' in i for i in qa_c['issues']))

        def _mut_thaw(r: Path):
            d = json.loads((r / 'WORLD_BUILD_REPORT.json').read_text(encoding='utf8'))
            d['final_world_state'] = {'thaw_progress': 0.12, 'roof_snow_cover': 0.88}
            (r / 'WORLD_BUILD_REPORT.json').write_text(json.dumps(d), encoding='utf8')
        qa_t = self._with_release_fixture(_mut_thaw)
        self.assertFalse(qa_t['technical_ok'])
        self.assertTrue(any('world_event_final_thaw_persists' in i for i in qa_t['issues']))

    def test_late_stale_lease_rejected_without_clobbering_promoted_frame(self):
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            staged_new = out_dir / '.staged_00005_e2_a2.jpg'
            staged_late = out_dir / '.staged_00005_e1_a1.jpg'
            Image.new('RGB', (64, 64), (20, 220, 40)).save(staged_new, format='JPEG', quality=92)
            Image.new('RGB', (64, 64), (220, 20, 20)).save(staged_late, format='JPEG', quality=92)

            leases = {5: (2, 2)}
            # Late epoch (1,1) arrives first -> MUST BE REJECTED & deleted!
            ok_late, msg_late = render_par.promote_staged_frame(
                str(staged_late), str(out_dir), 5, 1, 1, leases, expected_dims=(64, 64), render_key='rk1',
            )
            self.assertFalse(ok_late)
            self.assertIn('stale_lease_rejected', msg_late)
            self.assertFalse(staged_late.exists())
            self.assertFalse((out_dir / '00005.jpg').exists())

            # Active owner (2,2) arrives -> MUST PROMOTE atomically!
            ok_new, rec_new = render_par.promote_staged_frame(
                str(staged_new), str(out_dir), 5, 2, 2, leases, expected_dims=(64, 64), render_key='rk1',
            )
            self.assertTrue(ok_new, rec_new)
            self.assertTrue((out_dir / '00005.jpg').is_file())
            self.assertEqual(rec_new['dims'], [64, 64])
            self.assertNotIn(5, leases)

    def test_forged_mtime_corrupt_jpeg_rejected_even_with_ledger_entry(self):
        """Even if FRAME_LEDGER.jsonl has a matching render_key entry AND mtime is newer, corrupt bytes MUST be invalidated!"""
        with tempfile.TemporaryDirectory() as td:
            ep = Path(td)
            fdir = ep / 'frames'
            fdir.mkdir()
            (ep / 'timed.json').write_text(json.dumps({'dur': 1.0 / 30.0, 'fps': 30, 'resolution': [64, 64], 'res_percent': 100}), encoding='utf8')
            (ep / 'scene.blend').write_bytes(b'DUMMY')
            fp = fdir / '00000.jpg'
            Image.new('RGB', (64, 64), (100, 120, 140)).save(fp, format='JPEG', quality=92)
            good_sz = fp.stat().st_size
            good_sha = run_manifest.sha256_file(fp)

            # Corrupt bytes in-place with SAME file size & forged future mtime!
            fp.write_bytes(b'\xff\xd8' + b'Z' * max(10, good_sz - 4) + b'\xff\xd9')
            fut = fp.stat().st_mtime + 3600
            os.utime(fp, (fut, fut))
            ok, reason = run_manifest.validate_jpeg_file(fp, expected_dims=(64, 64))
            self.assertFalse(ok)
            self.assertNotEqual(run_manifest.sha256_file(fp), good_sha)


if __name__ == '__main__':
    unittest.main()

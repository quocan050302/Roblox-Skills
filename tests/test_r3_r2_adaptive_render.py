"""R3.R2.A2 & A9 Unit + Negative-Control Tests: Off-Lock Validation, Adaptive Chunking, Security & Recovery."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / 'scripts'))
sys.path.insert(0, str(REPO_ROOT / 'kit' / 'blox'))

import render_par  # noqa: E402
import run_manifest  # noqa: E402
import task_scheduler  # noqa: E402


def _write_valid_jpg(path: Path, dims=(64, 64), color=(30, 80, 140)):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new('RGB', dims, color).save(path, 'JPEG', quality=92)


class TestR3R2AdaptiveRenderAndRecovery(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.root = Path(self.td.name)

    def tearDown(self):
        self.td.cleanup()

    def test_01_offlock_validation_and_two_phase_commit(self):
        out = self.root / 'frames'
        staged = out / '.staged_00007_e1_a1_p1234.jpg'
        _write_valid_jpg(staged, (64, 64), (100, 120, 140))

        ok_v, err_v, vmeta = render_par.validate_staged_frame_offlock(str(staged), str(out), expected_dims=(64, 64))
        self.assertTrue(ok_v, err_v)
        self.assertEqual(vmeta['dims'], [64, 64])
        self.assertEqual(vmeta['sha256'], run_manifest.sha256_file(staged))

        leases = {7: (1, 1)}
        ok_c, rec = render_par.commit_validated_frame(
            vmeta, str(out), 7, 1, 1, leases, render_key='rk_test', out_subdir='frames', worker_id=0, elapsed_s=1.25,
        )
        self.assertTrue(ok_c, rec)
        self.assertEqual(rec['frame'], 7)
        self.assertEqual(rec['out_subdir'], 'frames')
        self.assertNotIn(7, leases)
        self.assertTrue((out / '00007.jpg').is_file())
        self.assertFalse(staged.exists())

    def test_02_negative_path_traversal_and_unexpected_staged_filename_rejected(self):
        out = self.root / 'frames'
        out.mkdir(parents=True, exist_ok=True)
        outside = self.root / '.staged_00001_e1_a1_p9.jpg'
        _write_valid_jpg(outside)
        ok_c, msg_c = render_par._validate_staged_path_contained(str(outside), str(out))
        self.assertFalse(ok_c)
        self.assertIn('containment', msg_c)

        bad_name = out / '00001.jpg'
        _write_valid_jpg(bad_name)
        ok_n, msg_n = render_par._validate_staged_path_contained(str(bad_name), str(out))
        self.assertFalse(ok_n)
        self.assertIn('unexpected_staged_filename', msg_n)

        with self.assertRaises((ValueError, PermissionError)):
            render_par._validate_out_subdir(str(self.root), '../escape')
        with self.assertRaises((ValueError, PermissionError)):
            render_par._validate_out_subdir(str(self.root), str(self.root))

    def test_03_negative_truncated_ledger_tail_recovered_without_losing_prefix(self):
        ep = self.root / 'ep'
        ep.mkdir()
        lp = ep / 'FRAME_LEDGER.jsonl'
        good_rec = {
            'status': 'PROMOTED', 'frame': 3, 'dims': [64, 64], 'bytes': 999,
            'sha256': 'abc123', 'render_key': 'rk1', 'out_subdir': 'frames',
        }
        # Append one valid line + one truncated crash-tail JSON line!
        lp.write_text(json.dumps(good_rec) + '\n{"status":"PROMOTED","frame":4,"trun', encoding='utf8')
        loaded = render_par._load_verified_ledger(str(ep), 'rk1', out_subdir='frames')
        self.assertIn(3, loaded)
        self.assertNotIn(4, loaded)
        # Unrelated out_subdir MUST NOT leak across directories
        loaded_stills = render_par._load_verified_ledger(str(ep), 'rk1', out_subdir='stills')
        self.assertEqual(loaded_stills, {})

    def test_04_adaptive_chunk_cost_and_worker_budget(self):
        spec = {
            'fps': 30, 'dur': 6.0,
            'shots': [{'t0': 0.0, 't1': 3.0}, {'t0': 3.0, 't1': 6.0}],
        }
        f2s = render_par._build_frame_to_shot_map(spec)
        self.assertEqual(f2s[0], 0)
        self.assertEqual(f2s[89], 0)
        self.assertEqual(f2s[90], 1)
        ema = {0: 12.0, 1: 3.0}
        self.assertAlmostEqual(render_par.estimate_chunk_cost(10, f2s, ema), 12.0)
        self.assertAlmostEqual(render_par.estimate_chunk_cost(100, f2s, ema), 3.0)

        self.assertEqual(render_par.choose_worker_budget(3, 100, avail_ram_gib=4.8, per_worker_ram_gib=2.6, os_reserve_gib=2.0), 1)
        self.assertEqual(render_par.choose_worker_budget(3, 100, avail_ram_gib=7.5, per_worker_ram_gib=2.6, os_reserve_gib=2.0), 2)
        self.assertEqual(render_par.choose_worker_budget(3, 1, avail_ram_gib=32.0), 1)

    def test_05_durable_job_journal_recovers_malformed_tail(self):
        jp = self.root / 'JOB_JOURNAL.jsonl'
        task_scheduler.append_job_journal(jp, {'event': 'pool_start', 'workers_k': 2})
        task_scheduler.append_job_journal(jp, {'event': 'pool_complete', 'frames_promoted': 10})
        with jp.open('a', encoding='utf8') as fh:
            fh.write('{"event":"corrupt_partial\n')
        rows, bad = task_scheduler.load_job_journal(jp)
        self.assertEqual(len(rows), 2)
        self.assertEqual(bad, 1)
        self.assertEqual(rows[0]['event'], 'pool_start')


if __name__ == '__main__':
    unittest.main()

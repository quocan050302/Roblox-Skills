"""R3.R2.A8 & A9 Unit + Negative-Control Tests: Chapter Partition, Resource Admission, Timeout Isolation."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / 'scripts'))

import chapter_runner  # noqa: E402
import run_manifest  # noqa: E402
import task_scheduler  # noqa: E402


class TestR3R2ChapterAndResources(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.root = Path(self.td.name)

    def tearDown(self):
        self.td.cleanup()

    def _make_90s_spec(self, proj: Path):
        proj.mkdir(parents=True, exist_ok=True)
        shots = []
        for i in range(18):
            shots.append({
                't0': float(i * 5), 't1': float((i + 1) * 5), 'set': 'W', 'mood': 'sunny',
                'text': f'Shot {i}.',
                'world_cam': {'mode': 'aerial_establish'},
                'actors': [{'who': 'Kai', 'at': [0.0, 0.0], 'anim': 'walk'}],
            })
        spec = {
            'title': 'ChapterTest90s', 'fps': 30, 'dur': 90.0, 'aspect': '9:16', 'res_percent': 100, 'samples': 10,
            'cast': {'Kai': {'height': 1.0}},
            'world': {'world_id': 'w_ch_test', 'world_events': [{'id': 'ev_mid', 'action': 'sunlight_shift', 't0': 25.0, 't1': 40.0, 'value': 0.8}]},
            'shots': shots,
        }
        (proj / 'timed.json').write_text(json.dumps(spec), encoding='utf8')
        (proj / 'words.json').write_text('[]', encoding='utf8')
        return spec

    def test_01_plan_chapters_contiguous_90s_and_crossing_event(self):
        proj = self.root / 'ep90'
        self._make_90s_spec(proj)
        mf = chapter_runner.plan_chapters(proj, max_chapter_seconds=30.0)
        self.assertEqual(mf['total_frames'], 2700)
        self.assertEqual(len(mf['chapters']), 3)
        self.assertEqual(mf['chapters'][0]['frame_start'], 0)
        self.assertEqual(mf['chapters'][0]['frame_end'], 900)
        self.assertEqual(mf['chapters'][1]['frame_start'], 900)
        self.assertEqual(mf['chapters'][1]['frame_end'], 1800)
        self.assertEqual(mf['chapters'][2]['frame_start'], 1800)
        self.assertEqual(mf['chapters'][2]['frame_end'], 2700)
        # World event t0=25..40s crosses chapter 0 -> chapter 1 seam!
        self.assertIn('ev_mid', mf['chapters'][0]['seam_out']['crossing_events'])
        self.assertIn('ev_mid', mf['chapters'][1]['seam_out']['crossing_events'])

    def test_02_negative_non_contiguous_chapter_splits_rejected(self):
        proj = self.root / 'ep_bad'
        self._make_90s_spec(proj)
        with self.assertRaises(ValueError):
            chapter_runner.plan_chapters(proj, explicit_shot_splits=[(0, 5), (6, 18)])

    def test_03_single_chapter_state_validation_catches_tamper(self):
        proj = self.root / 'ep_ch_val'
        self._make_90s_spec(proj)
        mf = chapter_runner.plan_chapters(proj, explicit_shot_splits=[(0, 1), (1, 18)])
        ch0 = mf['chapters'][0]
        ch_dir = proj / ch0['out_subdir']
        ch_dir.mkdir(parents=True, exist_ok=True)
        hashes = {}
        for f in range(ch0['frame_start'], ch0['frame_end']):
            fp = ch_dir / f'{f:05d}.jpg'
            Image.new('RGB', (32, 32), (20, 40, 60)).save(fp, 'JPEG')
            hashes[str(f)] = run_manifest.sha256_file(fp)
        (ch_dir.parent / 'chapter_state.json').write_text(json.dumps({
            'chapter_key': ch0['chapter_key'], 'frame_sha256': hashes,
        }), encoding='utf8')
        ok, cnt, why = chapter_runner._validate_chapter_complete(proj, ch0, (32, 32))
        self.assertTrue(ok, why)
        self.assertEqual(cnt, 150)

        # Flip 1 byte in frame 10 -> MUST fail!
        fp10 = ch_dir / '00010.jpg'
        raw = bytearray(fp10.read_bytes())
        raw[-2] ^= 0xFF
        fp10.write_bytes(bytes(raw))
        ok2, _, why2 = chapter_runner._validate_chapter_complete(proj, ch0, (32, 32))
        self.assertFalse(ok2)
        self.assertIn('sha256_mismatch', why2)

    def test_04_resource_admission_disk_exhaustion_simulated(self):
        ok, msg, snap = task_scheduler.check_resource_admission(
            [self.root], estimated_disk_gib=999999.0, require_ram_gib=0.1, strict_ram_reserve=False,
        )
        self.assertFalse(ok)
        self.assertIn('BLOCKED_RESOURCE', msg)
        self.assertIn('vram_status', snap)


if __name__ == '__main__':
    unittest.main()

"""R3.R2.A6 & A7 Unit + Negative-Control Tests: Shot-Level Dependency Graph & Content-Addressed Cache."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / 'scripts'))

import render_cache  # noqa: E402
import run_manifest  # noqa: E402


def _make_project(proj: Path, *, cam0_yaw=20.0, music_duck=-12.0, captions=False, shirt_r=0.2, dur_s0=2.0):
    proj.mkdir(parents=True, exist_ok=True)
    spec = {
        'title': 'CacheTest', 'fps': 10, 'dur': dur_s0 + 2.0, 'aspect': '9:16', 'res_percent': 100, 'samples': 8,
        'captions': captions, 'caption_style': 'rbx_dynamic_story' if captions else 'legacy',
        'branding': False, 'music_duck_db': music_duck, 'export_music_free': True,
        'cast': {'Kai': {'shirt': [shirt_r, 0.4, 0.8], 'height': 1.0}},
        'shots': [
            {
                't0': 0.0, 't1': dur_s0, 'set': 'Plz', 'mood': 'sunny', 'text': 'Hello world.',
                'world_cam': {'mode': 'world_cu', 'subject': 'Kai', 'yaw': cam0_yaw},
                'actors': [{'who': 'Kai', 'at': [0.0, 0.0], 'anim': 'idle'}],
            },
            {
                't0': dur_s0, 't1': dur_s0 + 2.0, 'set': 'Plz', 'mood': 'sunny', 'text': 'Second shot.',
                'world_cam': {'mode': 'world_mcu', 'subject': 'Kai', 'yaw': -25.0},
                'actors': [{'who': 'Kai', 'at': [0.0, 0.0], 'anim': 'wave'}],
            },
        ],
    }
    (proj / 'timed.json').write_text(json.dumps(spec, indent=2), encoding='utf8')
    (proj / 'scene.blend').write_bytes(b'FAKE_BLEND_V1')
    (proj / 'vo.wav').write_bytes(b'RIFF_VO_BYTES')
    (proj / 'words.json').write_text(json.dumps([['Hello', 0.1, 0.5], ['Second', dur_s0 + 0.1, dur_s0 + 0.6]]), encoding='utf8')
    return spec


def _populate_frames(frames_dir: Path, n: int, dims=(64, 64), seed_val=10):
    frames_dir.mkdir(parents=True, exist_ok=True)
    for f in range(n):
        Image.new('RGB', dims, ((seed_val + f * 5) % 255, 80, 140)).save(frames_dir / f'{f:05d}.jpg', 'JPEG', quality=92)


class TestR3R2IncrementalShotCache(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.root = Path(self.td.name)
        self.proj = self.root / 'proj'
        self.cache = self.root / 'shot_cache'
        self.settings = {'aspect': '9:16', 'res_percent': 100, 'samples': 8, 'fps': 10, 'expected_dims': [64, 64]}
        _make_project(self.proj)
        _populate_frames(self.proj / 'frames', 40, (64, 64))

    def tearDown(self):
        self.td.cleanup()

    def _publish_all(self):
        plan = render_cache.plan_invalidation(
            self.proj, self.cache, 'eng_test', settings=self.settings, expected_dims=(64, 64),
        )
        for sm in plan['shot_entries']:
            render_cache.publish_shot_cache_entry(self.cache, sm, self.proj / 'frames', expected_dims=(64, 64))
        return plan

    def test_01_noop_rerun_reuses_100pct_frames(self):
        self._publish_all()
        p2 = render_cache.plan_invalidation(self.proj, self.cache, 'eng_test', settings=self.settings, expected_dims=(64, 64))
        self.assertEqual(p2['hit_shots'], 2)
        self.assertEqual(p2['miss_shots'], 0)
        self.assertEqual(p2['reusable_frames_count'], 40)
        self.assertEqual(p2['render_frames_count'], 0)

        out2 = self.root / 'mat_frames'
        res = render_cache.materialize_verified_frame_set(p2, out2, self.proj, 'rk_mat')
        self.assertEqual(res['materialized_frames'], 40)
        self.assertEqual(run_manifest.sha256_file(out2 / '00000.jpg'), run_manifest.sha256_file(self.proj / 'frames' / '00000.jpg'))

    def test_02_music_only_and_caption_only_changes_invalidate_zero_3d_frames(self):
        self._publish_all()
        k0 = run_manifest.compute_stage_cache_keys(self.proj, 'eng_test', settings=self.settings)

        # Music-only change -> audio_key changes, 0 3D frames invalidated!
        _make_project(self.proj, music_duck=-16.5)
        k_mus = run_manifest.compute_stage_cache_keys(self.proj, 'eng_test', settings=self.settings)
        self.assertNotEqual(k0['audio_key'], k_mus['audio_key'])
        p_mus = render_cache.plan_invalidation(self.proj, self.cache, 'eng_test', settings=self.settings, expected_dims=(64, 64))
        self.assertEqual(p_mus['render_frames_count'], 0)

        # Caption-only change -> composite_key changes, audio_key & 3D frames preserved!
        _make_project(self.proj, music_duck=-16.5, captions=True)
        k_cap = run_manifest.compute_stage_cache_keys(self.proj, 'eng_test', settings=self.settings)
        self.assertEqual(k_mus['audio_key'], k_cap['audio_key'])
        self.assertNotEqual(k_mus['composite_key'], k_cap['composite_key'])
        p_cap = render_cache.plan_invalidation(self.proj, self.cache, 'eng_test', settings=self.settings, expected_dims=(64, 64))
        self.assertEqual(p_cap['render_frames_count'], 0)

    def test_03_isolated_one_shot_camera_edit_invalidates_only_edited_shot(self):
        self._publish_all()
        _make_project(self.proj, cam0_yaw=42.0)  # Edit ONLY shot 0 camera yaw!
        p_ed = render_cache.plan_invalidation(self.proj, self.cache, 'eng_test', settings=self.settings, expected_dims=(64, 64))
        self.assertEqual(p_ed['hit_shots'], 1)
        self.assertEqual(p_ed['miss_shots'], 1)
        self.assertEqual([m['shot_idx'] for m in p_ed['misses']], [0])
        self.assertEqual([h['shot_idx'] for h in p_ed['hits']], [1])
        self.assertEqual(p_ed['render_frames'], list(range(0, 20)))
        self.assertEqual(p_ed['reusable_frames'], list(range(20, 40)))

    def test_04_global_outfit_or_duration_change_invalidates_all_shots_fail_closed(self):
        self._publish_all()
        # Global cast outfit change -> global_render_key changes -> ALL shots invalidated!
        _make_project(self.proj, shirt_r=0.95)
        p_out = render_cache.plan_invalidation(self.proj, self.cache, 'eng_test', settings=self.settings, expected_dims=(64, 64))
        self.assertEqual(p_out['hit_shots'], 0)
        self.assertEqual(p_out['render_frames_count'], 40)

        # Narration duration shift -> cut_frames changes -> ALL shots invalidated!
        _make_project(self.proj, dur_s0=2.5)
        p_dur = render_cache.plan_invalidation(self.proj, self.cache, 'eng_test', settings=self.settings, expected_dims=(64, 64))
        self.assertEqual(p_dur['hit_shots'], 0)

    def test_05_negative_same_size_corrupt_cached_jpeg_quarantined_and_missed(self):
        p0 = self._publish_all()
        sk0 = p0['shot_entries'][0]['shot_key']
        cached_jpg = self.cache / 'shots' / sk0 / '00005.jpg'
        raw = bytearray(cached_jpg.read_bytes())
        orig_len = len(raw)
        raw[orig_len // 2] ^= 0xFF  # Single-byte flip preserving EXACT byte size!
        cached_jpg.write_bytes(bytes(raw))
        self.assertEqual(cached_jpg.stat().st_size, orig_len)

        p_chk = render_cache.plan_invalidation(self.proj, self.cache, 'eng_test', settings=self.settings, expected_dims=(64, 64))
        self.assertEqual(p_chk['quarantined_shots'], 1)
        self.assertEqual(p_chk['hit_shots'], 1)
        self.assertTrue((self.cache / 'quarantine').is_dir())
        self.assertGreaterEqual(len(list((self.cache / 'quarantine').iterdir())), 1)

    def test_06_lru_prune_dry_run_and_pinned_protection(self):
        plan = self._publish_all()
        # Pin shot 0 explicitly
        render_cache._touch_lru_index(self.cache, plan['shot_entries'][0]['shot_key'], 20, 1000, pin=True)
        dry = render_cache.prune_cache(self.cache, max_bytes=1, dry_run=True)
        self.assertEqual(len(dry['evicted']), 1)
        self.assertEqual(dry['evicted'][0]['shot_key'], plan['shot_entries'][1]['shot_key'])
        # Dry run must NOT delete anything
        self.assertTrue((self.cache / 'shots' / plan['shot_entries'][1]['shot_key']).is_dir())

        real = render_cache.prune_cache(self.cache, max_bytes=1, dry_run=False)
        self.assertEqual(len(real['evicted']), 1)
        self.assertTrue((self.cache / 'shots' / plan['shot_entries'][0]['shot_key']).is_dir())
        self.assertFalse((self.cache / 'shots' / plan['shot_entries'][1]['shot_key']).is_dir())


if __name__ == '__main__':
    unittest.main()

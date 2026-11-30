"""R3.R1 A7 Strict Visual Truth & Real Negative-Control Gate Suite.

Verifies that `scripts/environment_qa.py` in `release` mode passes ONLY when all genuine visual,
semantic, causal, contact, and integrity proofs exist — and FAILS CLOSED on every single
negative control (missing files, stale hashes, NaN, corrupt JPEGs, fake color-split light,
disabled-event camera-only cut, missing 2nd event, wrong-direction event, floating/sliding actor).
"""
from __future__ import annotations

import csv
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / 'scripts'
for _p in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import environment_qa
import world_director
from kit.blox.world.world_schema import compute_world_plan_hash


def _save_pattern_jpg(path: Path, rgb_left=(70, 165, 65), rgb_right=(210, 232, 250), size=(135, 240)):
    path.parent.mkdir(parents=True, exist_ok=True)
    w, h = size
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    # Sky top 30%
    arr[: int(h * 0.3), :, :] = (130, 190, 245)
    # Ground bottom 70% with subtle gradient so std_luma > 0.02
    yy = np.linspace(-18, 18, h - int(h * 0.3), dtype=np.int16)[:, None, None]
    left = np.clip(np.array(rgb_left, dtype=np.int16) + yy, 0, 255).astype(np.uint8)
    right = np.clip(np.array(rgb_right, dtype=np.int16) + yy, 0, 255).astype(np.uint8)
    arr[int(h * 0.3):, : w // 2, :] = left
    arr[int(h * 0.3):, w // 2 :, :] = right
    Image.fromarray(arr, mode='RGB').save(path, format='JPEG', quality=90)


def _build_valid_release_fixture(root: Path) -> Dict:
    wspec = world_director.build_summer_winter_valley_world(seed=101, grid_size=36)
    wspec['world_events'] = [
        {'id': 'ev_frost', 'action': 'frost_advance', 't0': 1.0, 't1': 2.0, 'value': 0.9},
        {'id': 'ev_bloom', 'action': 'bloom_wave', 't0': 2.5, 't1': 3.5, 'value': 0.9},
    ]
    wspec['required_semantic_evidence'] = {
        'region_ids': ['summer_west', 'winter_east'],
        'event_ids': ['ev_frost', 'ev_bloom'],
    }
    plan_sha = compute_world_plan_hash(wspec)
    timed = {
        'dur': 4.0,
        'fps': 10,
        'world': wspec,
        'shots': [
            {
                't0': 0.0, 't1': 2.0, 'set': 'WorldValley', 'cam': 'est',
                'world_cam': {'mode': 'aerial_establish'},
                'actors': [{'who': 'Hero', 'at': [-8, 0], 'walkTo': [0, 0], 'anim': 'walk'}],
            },
            {
                't0': 2.0, 't1': 4.0, 'set': 'WorldValley', 'cam': 'ws',
                'world_cam': {'mode': 'bridge_track', 'subject': 'Hero'},
                'actors': [{'who': 'Hero', 'at': [0, 0], 'anim': 'idle'}],
            },
        ],
    }
    (root / 'timed.json').write_text(json.dumps(timed, indent=2), encoding='utf8')
    (root / 'WORLD_PLAN.json').write_text(json.dumps({**wspec, 'world_plan_sha256': plan_sha}, indent=2), encoding='utf8')
    (root / 'WORLD_BUILD_REPORT.json').write_text(json.dumps({
        'schema_version': '1.1',
        'world_id': wspec['world_id'],
        'layout': wspec['layout'],
        'world_plan_sha256': plan_sha,
        'region_ids': ['summer_west', 'winter_east'],
        'terrain_verts': 1296,
        'terrain_faces': 1225,
        'vegetation': {'enabled': True, 'instanced_only': True},
        'node_lint_issues': [],
        'node_validation': {'ok': True, 'lint_issues': [], 'modifier_warnings': []},
        'camera_truth_summary': {'samples': 4, 'any_inside_mesh': False, 'any_hair_occluded': False, 'min_face_vis': 0.88, 'max_fg_blocked_frac': 0.05},
    }, indent=2), encoding='utf8')
    (root / 'WORLD_CAMERA_TRACE.json').write_text(json.dumps([
        {'shot_idx': 0, 'local_frame': 0, 'eye': [0, -40, 20], 'target': [0, 0, 2], 'bvh_adjusted': False},
        {'shot_idx': 1, 'local_frame': 0, 'eye': [-6, -12, 4], 'target': [0, 0, 3], 'bvh_adjusted': False},
    ], indent=2), encoding='utf8')
    (root / 'clash.txt').write_text('', encoding='utf8')
    (root / 'scene_metrics.json').write_text(json.dumps({
        'fps': 10, 'frames': 40, 'resolution': [135, 240], 'res_percent': 100,
        'world_plan_sha256': plan_sha,
        'samples': [
            {'frame': 0, 'shot_idx': 0, 't': 0.0, 'actors': {'Hero': {'foot_contact_error_z': 0.02, 'sole_source': 'evaluated_foot_mesh', 'seated': False}}},
            {'frame': 20, 'shot_idx': 1, 't': 2.0, 'actors': {'Hero': {'foot_contact_error_z': 0.01, 'sole_source': 'evaluated_foot_mesh', 'seated': False}}},
        ],
    }, indent=2), encoding='utf8')

    with open(root / 'CONTACT_TRACE.csv', 'w', encoding='utf8', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=['frame', 't', 'shot_idx', 'actor', 'anim', 'seated', 'foot_contact_error_z', 'foot_slide_rate'])
        w.writeheader()
        w.writerow({'frame': 0, 't': 0.0, 'shot_idx': 0, 'actor': 'Hero', 'anim': 'walk', 'seated': False, 'foot_contact_error_z': 0.02, 'foot_slide_rate': 0.8})
        w.writerow({'frame': 20, 't': 2.0, 'shot_idx': 1, 'actor': 'Hero', 'anim': 'idle', 'seated': False, 'foot_contact_error_z': 0.01, 'foot_slide_rate': 0.0})

    (root / 'SHOT_INTENT_COVERAGE.csv').write_text('shot_idx,t0,t1,cam_mode\n0,0,2,aerial_establish\n1,2,4,bridge_track\n', encoding='utf8')

    # Semantic region mask grid: top 25% sky (0), bottom 75% left=summer_west(1) & right=winter_east(2)
    grid = [[0] * 12 for _ in range(20)]
    for y in range(5, 20):
        for x in range(12):
            grid[y][x] = 1 if x < 6 else 2
    (root / 'WORLD_REGION_MASKS.json').write_text(json.dumps({
        'schema_version': '1.1',
        'world_id': wspec['world_id'],
        'world_plan_sha256': plan_sha,
        'region_ids': ['summer_west', 'winter_east'],
        'samples': [
            {'frame': 10, 't': 1.0, 'shot_idx': 0, 'region_coverage': {'summer_west': 0.375, 'winter_east': 0.375}, 'mask_grid': grid},
            {'frame': 30, 't': 3.0, 'shot_idx': 1, 'region_coverage': {'summer_west': 0.30, 'winter_east': 0.40}, 'mask_grid': grid},
        ],
    }, indent=2), encoding='utf8')

    # Complete rendered frame sequence (40 frames)
    for f in range(40):
        _save_pattern_jpg(root / 'frames' / f'{f:05d}.jpg')

    # Matched-camera causal event pairs for BOTH ev_frost and ev_bloom
    cdir = root / 'EVENT_CAUSAL_PAIRS'
    _save_pattern_jpg(cdir / 'ev_frost_pre.jpg', rgb_left=(70, 165, 65), rgb_right=(180, 210, 235))
    _save_pattern_jpg(cdir / 'ev_frost_post.jpg', rgb_left=(150, 195, 235), rgb_right=(225, 240, 252))
    _save_pattern_jpg(cdir / 'ev_frost_disabled.jpg', rgb_left=(70, 165, 65), rgb_right=(180, 210, 235))

    _save_pattern_jpg(cdir / 'ev_bloom_pre.jpg', rgb_left=(150, 195, 235), rgb_right=(225, 240, 252))
    _save_pattern_jpg(cdir / 'ev_bloom_post.jpg', rgb_left=(190, 165, 70), rgb_right=(130, 175, 95))
    _save_pattern_jpg(cdir / 'ev_bloom_disabled.jpg', rgb_left=(150, 195, 235), rgb_right=(225, 240, 252))

    (cdir / 'manifest.json').write_text(json.dumps({
        'schema_version': '1.1',
        'world_id': wspec['world_id'],
        'world_plan_sha256': plan_sha,
        'events': [
            {
                'id': 'ev_frost', 'action': 'frost_advance', 't0': 1.0, 't1': 2.0,
                'fixed_cam_eye': [0, -40, 20], 'fixed_cam_target': [0, 0, 2],
                'files': {'pre': 'ev_frost_pre.jpg', 'post': 'ev_frost_post.jpg', 'disabled': 'ev_frost_disabled.jpg'},
                'metrics': {'mean_abs_diff_post_vs_disabled': 0.20, 'luma_delta_causal': 0.12, 'warm_delta_causal': -0.15, 'white_delta_causal': 0.25},
                'state_post': {'snow_cover_shift': 0.65, 'sky_warmth': -0.5},
                'state_disabled': {'snow_cover_shift': 0.0, 'sky_warmth': 0.0},
            },
            {
                'id': 'ev_bloom', 'action': 'bloom_wave', 't0': 2.5, 't1': 3.5,
                'fixed_cam_eye': [0, -40, 20], 'fixed_cam_target': [0, 0, 2],
                'files': {'pre': 'ev_bloom_pre.jpg', 'post': 'ev_bloom_post.jpg', 'disabled': 'ev_bloom_disabled.jpg'},
                'metrics': {'mean_abs_diff_post_vs_disabled': 0.24, 'luma_delta_causal': -0.02, 'warm_delta_causal': 0.30, 'white_delta_causal': -0.30},
                'state_post': {'snow_cover_shift': -0.45, 'sky_warmth': 0.75},
                'state_disabled': {'snow_cover_shift': 0.65, 'sky_warmth': -0.5},
            },
        ],
    }, indent=2), encoding='utf8')
    return {'plan_sha': plan_sha}


class R3R1VisualTruthNegativeControlTests(unittest.TestCase):
    def _with_fixture(self, mutate_fn):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _build_valid_release_fixture(root)
            mutate_fn(root)
            return environment_qa.audit_world_project(root, mode='release')

    def test_valid_release_fixture_passes_and_emits_sheets_and_honest_human_pending(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _build_valid_release_fixture(root)
            qa = environment_qa.audit_world_project(root, mode='release')
            self.assertTrue(qa['technical_ok'], f'Valid release fixture failed unexpectedly: {qa["issues"]}')
            self.assertEqual(qa['human_visual_review'], 'PENDING_HUMAN_REVIEW')
            self.assertTrue((root / 'ENVIRONMENT_QA_REPORT.json').is_file())
            self.assertTrue((root / 'VISUAL_TRUTH_MATRIX.csv').is_file())
            self.assertTrue((root / 'REGION_MASK_SHEET.png').is_file())
            self.assertTrue((root / 'WORLD_QA_SHEET.jpg').is_file())

    def test_negative_control_missing_clash_txt_fails(self):
        qa = self._with_fixture(lambda r: (r / 'clash.txt').unlink())
        self.assertFalse(qa['technical_ok'])
        self.assertTrue(any('clash' in i.lower() for i in qa['issues']))

    def test_negative_control_missing_scene_metrics_fails(self):
        qa = self._with_fixture(lambda r: (r / 'scene_metrics.json').unlink())
        self.assertFalse(qa['technical_ok'])

    def test_negative_control_missing_camera_trace_fails(self):
        qa = self._with_fixture(lambda r: (r / 'WORLD_CAMERA_TRACE.json').unlink())
        self.assertFalse(qa['technical_ok'])

    def test_negative_control_missing_frames_in_release_mode_fails(self):
        qa = self._with_fixture(lambda r: shutil.rmtree(r / 'frames'))
        self.assertFalse(qa['technical_ok'])
        self.assertTrue(any('release_frames_complete' in i for i in qa['issues']))

    def test_negative_control_stale_world_plan_hash_fails(self):
        def _mut(r: Path):
            d = json.loads((r / 'WORLD_BUILD_REPORT.json').read_text(encoding='utf8'))
            d['world_plan_sha256'] = 'deadbeef' * 8
            (r / 'WORLD_BUILD_REPORT.json').write_text(json.dumps(d), encoding='utf8')
        qa = self._with_fixture(_mut)
        self.assertFalse(qa['technical_ok'])
        self.assertTrue(any('plan_hash_consistency' in i for i in qa['issues']))

    def test_negative_control_nan_metric_fails(self):
        def _mut(r: Path):
            txt = (r / 'scene_metrics.json').read_text(encoding='utf8').replace('0.02', 'NaN', 1)
            (r / 'scene_metrics.json').write_text(txt, encoding='utf8')
        qa = self._with_fixture(_mut)
        self.assertFalse(qa['technical_ok'])

    def test_negative_control_corrupt_jpeg_fails(self):
        def _mut(r: Path):
            (r / 'frames' / '00010.jpg').write_bytes(b'\xff\xd8NOT_A_REAL_JPEG_BYTES')
        qa = self._with_fixture(_mut)
        self.assertFalse(qa['technical_ok'])
        self.assertTrue(any('frames_decode_clean' in i for i in qa['issues']))

    def test_negative_control_fake_color_split_without_two_real_semantic_regions_fails(self):
        """Even if RGB frame looks green on left & blue on right (fake spotlights!), 1 semantic region MUST FAIL!"""
        def _mut(r: Path):
            rm = json.loads((r / 'WORLD_REGION_MASKS.json').read_text(encoding='utf8'))
            rm['region_ids'] = ['summer_west']
            for sm in rm['samples']:
                sm['region_coverage'] = {'summer_west': 0.75}
                sm['mask_grid'] = [[1 if y >= 5 else 0 for _ in range(12)] for y in range(20)]
            (r / 'WORLD_REGION_MASKS.json').write_text(json.dumps(rm), encoding='utf8')
        qa = self._with_fixture(_mut)
        self.assertFalse(qa['technical_ok'])
        self.assertTrue(any('semantic_region_coverage' in i or 'same_frame_dual_region_truth' in i for i in qa['issues']))

    def test_negative_control_disabled_event_camera_cut_spoof_fails(self):
        """When event is disabled (`post == disabled`), independent pixel diff is 0 -> MUST FAIL!"""
        def _mut(r: Path):
            cdir = r / 'EVENT_CAUSAL_PAIRS'
            shutil.copyfile(cdir / 'ev_frost_disabled.jpg', cdir / 'ev_frost_post.jpg')
        qa = self._with_fixture(_mut)
        self.assertFalse(qa['technical_ok'])
        self.assertTrue(any('causal_event_ev_frost' in i for i in qa['issues']))

    def test_negative_control_missing_second_event_fails(self):
        def _mut(r: Path):
            mp = r / 'EVENT_CAUSAL_PAIRS' / 'manifest.json'
            m = json.loads(mp.read_text(encoding='utf8'))
            m['events'] = [e for e in m['events'] if e['id'] != 'ev_bloom']
            mp.write_text(json.dumps(m), encoding='utf8')
        qa = self._with_fixture(_mut)
        self.assertFalse(qa['technical_ok'])
        self.assertTrue(any('causal_event_ev_bloom' in i for i in qa['issues']))

    def test_negative_control_wrong_direction_event_fails(self):
        def _mut(r: Path):
            mp = r / 'EVENT_CAUSAL_PAIRS' / 'manifest.json'
            m = json.loads(mp.read_text(encoding='utf8'))
            for e in m['events']:
                if e['id'] == 'ev_bloom':
                    e['state_post']['snow_cover_shift'] = 0.90  # increased snow during bloom_wave!
            mp.write_text(json.dumps(m), encoding='utf8')
        qa = self._with_fixture(_mut)
        self.assertFalse(qa['technical_ok'])
        self.assertTrue(any('causal_event_ev_bloom' in i for i in qa['issues']))

    def test_negative_control_floating_actor_and_sliding_actor_fail(self):
        def _mut_float(r: Path):
            m = json.loads((r / 'scene_metrics.json').read_text(encoding='utf8'))
            m['samples'][0]['actors']['Hero']['foot_contact_error_z'] = 0.85
            (r / 'scene_metrics.json').write_text(json.dumps(m), encoding='utf8')
        qa_f = self._with_fixture(_mut_float)
        self.assertFalse(qa_f['technical_ok'])
        self.assertTrue(any('foot_contact_sole_err' in i for i in qa_f['issues']))

        def _mut_slide(r: Path):
            with open(r / 'CONTACT_TRACE.csv', 'w', encoding='utf8', newline='') as fh:
                w = csv.DictWriter(fh, fieldnames=['frame', 't', 'shot_idx', 'actor', 'anim', 'seated', 'foot_contact_error_z', 'foot_slide_rate'])
                w.writeheader()
                w.writerow({'frame': 20, 't': 2.0, 'shot_idx': 1, 'actor': 'Hero', 'anim': 'idle', 'seated': False, 'foot_contact_error_z': 0.01, 'foot_slide_rate': 5.2})
        qa_s = self._with_fixture(_mut_slide)
        self.assertFalse(qa_s['technical_ok'])
        self.assertTrue(any('foot_slide_audit' in i for i in qa_s['issues']))

    def test_negative_control_missing_foot_samples_fails(self):
        def _mut(r: Path):
            m = json.loads((r / 'scene_metrics.json').read_text(encoding='utf8'))
            m['samples'] = [{'frame': 0, 'shot_idx': 0, 't': 0.0, 'actors': {'Hero': {'in_frame': True}}}]
            (r / 'scene_metrics.json').write_text(json.dumps(m), encoding='utf8')
        qa = self._with_fixture(_mut)
        self.assertFalse(qa['technical_ok'])
        self.assertTrue(any('foot_samples_present' in i for i in qa['issues']))


if __name__ == '__main__':
    unittest.main()

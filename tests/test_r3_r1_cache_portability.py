"""R3.R1 A8 Tests: Hardened Terrain Cache Integrity, Granular Invalidation, Fail-Closed Upstream & Task Scheduler."""
from __future__ import annotations

import builtins
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / 'scripts'
for _p in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_manifest
import task_scheduler
import world_director
import world_preflight
from kit.blox.world import terrain_adapter


class R3R1CachePortabilityTests(unittest.TestCase):
    def test_terrain_cache_hit_and_one_byte_tamper_rejection(self):
        w = world_director.build_summer_winter_valley_world(seed=101, grid_size=36)
        with tempfile.TemporaryDirectory() as td:
            cdir = Path(td)
            f1 = terrain_adapter.build_terrain_field(w, cache_dir=cdir)
            self.assertEqual(f1.upstream_meta['cache_status'], 'miss_generated')
            self.assertTrue((cdir / 'world_terrain_cache.npz').is_file())
            self.assertTrue((cdir / 'world_terrain_cache.json').is_file())

            # Identical spec -> verified cryptographic cache hit
            f2 = terrain_adapter.build_terrain_field(w, cache_dir=cdir, strict_cache=True)
            self.assertEqual(f2.upstream_meta['cache_status'], 'hit')
            self.assertEqual(f1.terrain_hash(), f2.terrain_hash())

            # 1-byte tamper in .npz MUST fail strict verification!
            npz_p = cdir / 'world_terrain_cache.npz'
            raw = bytearray(npz_p.read_bytes())
            raw[len(raw) // 2] ^= 0xFF
            npz_p.write_bytes(bytes(raw))

            with self.assertRaises(terrain_adapter.TerrainCacheIntegrityError):
                terrain_adapter.verify_terrain_cache(cdir, w, expected_shape=(36, 36))
            with self.assertRaises(terrain_adapter.TerrainCacheIntegrityError):
                terrain_adapter.build_terrain_field(w, cache_dir=cdir, strict_cache=True)

            # Non-strict mode detects tamper, logs invalidation reason, and safely regenerates
            f3 = terrain_adapter.build_terrain_field(w, cache_dir=cdir, strict_cache=False)
            self.assertEqual(f3.upstream_meta['cache_status'], 'invalidated_regenerated')
            self.assertIn('mismatch', str(f3.upstream_meta.get('cache_invalidation_reason', '')).lower())
            self.assertEqual(f1.terrain_hash(), f3.terrain_hash())

    def test_granular_cache_invalidation_matrix(self):
        with tempfile.TemporaryDirectory() as td:
            proj = Path(td)
            w = world_director.build_summer_winter_valley_world(seed=101, grid_size=36)
            spec = {
                'dur': 6.0, 'fps': 30, 'aspect': '9:16',
                'cast': {'Hero': {'skin': [0.9, 0.7, 0.5], 'shirt': [0.2, 0.4, 0.8], 'pants': [0.1, 0.1, 0.2], 'hair': 'short'}},
                'world': w,
                'music_policy': {'mode': 'auto'},
                'shots': [{'t0': 0.0, 't1': 6.0, 'set': 'WorldValley', 'world_cam': {'mode': 'aerial_establish'}, 'actors': [{'who': 'Hero', 'at': [0, 0], 'anim': 'idle'}]}],
            }
            (proj / 'timed.json').write_text(json.dumps(spec), encoding='utf8')
            (proj / 'words.json').write_text('[]', encoding='utf8')
            world_preflight.run_world_preflight(proj, export_terrain_bundle=False)
            k0 = run_manifest.compute_stage_cache_keys(proj, 'eng_test')

            # 1. Audio-only mutation -> terrain_cache_key UNCHANGED, audio_key CHANGED!
            spec_aud = json.loads(json.dumps(spec))
            spec_aud['music_policy'] = {'mode': 'none'}
            (proj / 'timed.json').write_text(json.dumps(spec_aud), encoding='utf8')
            k_aud = run_manifest.compute_stage_cache_keys(proj, 'eng_test')
            self.assertEqual(k0['terrain_cache_key'], k_aud['terrain_cache_key'])
            self.assertNotEqual(k0['audio_key'], k_aud['audio_key'])

            # 2. Camera-only mutation -> terrain_cache_key UNCHANGED!
            spec_cam = json.loads(json.dumps(spec))
            spec_cam['shots'][0]['world_cam']['lens'] = 38.0
            (proj / 'timed.json').write_text(json.dumps(spec_cam), encoding='utf8')
            k_cam = run_manifest.compute_stage_cache_keys(proj, 'eng_test')
            self.assertEqual(k0['terrain_cache_key'], k_cam['terrain_cache_key'])

            # 3. Seed mutation -> terrain_cache_key CHANGED!
            spec_seed = json.loads(json.dumps(spec))
            spec_seed['world']['seed'] = 999
            (proj / 'timed.json').write_text(json.dumps(spec_seed), encoding='utf8')
            k_seed = run_manifest.compute_stage_cache_keys(proj, 'eng_test')
            self.assertNotEqual(k0['terrain_cache_key'], k_seed['terrain_cache_key'])

            # 4. Biome override mutation -> terrain_cache_key CHANGED!
            spec_bio = json.loads(json.dumps(spec))
            spec_bio['world']['biome_override']['split_x'] = 10.0
            (proj / 'timed.json').write_text(json.dumps(spec_bio), encoding='utf8')
            k_bio = run_manifest.compute_stage_cache_keys(proj, 'eng_test')
            self.assertNotEqual(k0['terrain_cache_key'], k_bio['terrain_cache_key'])

    def test_require_upstream_fails_closed_when_scipy_missing_and_no_cache(self):
        w = world_director.build_summer_winter_valley_world(seed=101, grid_size=32)
        with mock.patch.object(terrain_adapter, 'run_upstream_terrain_generator', side_effect=ModuleNotFoundError("No module named 'scipy'", name='scipy')):
            with self.assertRaises(RuntimeError) as ctx:
                terrain_adapter.build_terrain_field(w, cache_dir=None, require_upstream=True)
            self.assertIn('FAIL-CLOSED', str(ctx.exception))

    def test_task_scheduler_dag_and_timeout_process_kill(self):
        with tempfile.TemporaryDirectory() as td:
            out_d = Path(td)
            sched = task_scheduler.BoundedDAGScheduler(out_d, max_cpu_python=2, max_blender=1)
            tasks = [
                task_scheduler.TaskSpec(
                    id='t_fast_a', resource_class='cpu_python',
                    cmd=[sys.executable, '-c', 'print("A_OK")'], timeout_s=15.0,
                ),
                task_scheduler.TaskSpec(
                    id='t_fast_b', resource_class='cpu_python',
                    cmd=[sys.executable, '-c', 'print("B_OK")'], deps=['t_fast_a'], timeout_s=15.0,
                ),
                task_scheduler.TaskSpec(
                    id='t_timeout', resource_class='cpu_python',
                    cmd=[sys.executable, '-c', 'import time; time.sleep(30)'], timeout_s=1.0, allow_fail=True,
                ),
            ]
            import asyncio
            rep = asyncio.run(sched.run_dag(tasks))
            by_id = {t['id']: t for t in rep['tasks']}
            self.assertEqual(by_id['t_fast_a']['status'], 'PASS')
            self.assertEqual(by_id['t_fast_b']['status'], 'PASS')
            self.assertEqual(by_id['t_timeout']['status'], 'FAIL')
            self.assertIn('Timed out', str(by_id['t_timeout'].get('error_tail', '')))
            self.assertTrue((out_d / 'TASK_EXECUTION_LEDGER.json').is_file())
            self.assertTrue((out_d / 'RESOURCE_TELEMETRY.jsonl').is_file())


if __name__ == '__main__':
    unittest.main()

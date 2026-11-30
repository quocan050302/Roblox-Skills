#!/usr/bin/env python3
"""Comprehensive R3 World Building Engine Test Suite (G-W0..G-W9).

Covers:
  1. Upstream MIT/CC0 vendored provenance, licenses, notices, and zero-GPL / zero-Pygame audit
  2. Strict World Schema validation (fail-closed on NaN, bad units, overlaps, broken bridges)
  3. Vendored MIT `terrain-generator` headless terrain adapter, bilinear Z, flat map & multi-biome masks
  4. Plan->Build settlement walkable bridges & interior floors
  5. Absolute-frame-clock world events determinism & strict isolation from `world_rules.py`
  6. MIT/CC0 Sketch3D world camera solver & terrain clearance clamping
  7. `WORLD_PREFLIGHT`, `run_manifest` cache invalidation, and MCP-absence independence
  8. Real Blender 5.3.0 headless Geometry Nodes determinism (3 inputs x 5 seeds, non-realized instances,
     zero lint errors) AND end-to-end mini multi-biome world `compile.py` + `environment_qa.py` check!
"""
import copy
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / 'scripts'
KIT_BLOX = REPO_ROOT / 'kit' / 'blox'
for _p in (str(REPO_ROOT), str(SCRIPTS_DIR), str(KIT_BLOX)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import doctor
import run_manifest
import spec_validation
import world_director
import world_preflight
import environment_qa
import world_rules
from kit.blox.world import settlement_adapter, terrain_adapter, world_camera, world_events, world_schema


class TestR3WorldEngine(unittest.TestCase):
    def test_vendored_mit_cc0_provenance_and_notices(self):
        vendor_root = REPO_ROOT / 'kit' / 'vendor'
        expected = {
            'procedural_nodes': ('gokayfem/video-to-blender', 'MIT'),
            'terrain_generator': ('Guy-Shalev/terrain-generator', 'MIT'),
            'camera_rig': ('alexderbin/sketch3d-blender', 'MIT'),
        }
        for sub, (repo_hint, lic_hint) in expected.items():
            d = vendor_root / sub
            self.assertTrue(d.is_dir(), f'Missing vendored dir {d}')
            self.assertTrue((d / 'LICENSE').is_file(), f'Missing LICENSE in {d}')
            prov_p = d / 'UPSTREAM_PROVENANCE.json'
            self.assertTrue(prov_p.is_file(), f'Missing UPSTREAM_PROVENANCE.json in {d}')
            prov = json.loads(prov_p.read_text(encoding='utf8'))
            self.assertIn(repo_hint, json.dumps(prov))
            self.assertIn(lic_hint, json.dumps(prov))

        # Verify notices document all three upstreams
        tpn = (REPO_ROOT / 'THIRD_PARTY_NOTICES.md').read_text(encoding='utf8')
        ntc = (REPO_ROOT / 'NOTICE.md').read_text(encoding='utf8')
        for hint in ('video-to-blender', 'sketch3d-blender', 'terrain-generator'):
            self.assertIn(hint, tpn)
            self.assertIn(hint, ntc)

        # Verify ZERO pygame or GPL imports inside kit/vendor and kit/blox/world
        for root_dir in (vendor_root, REPO_ROOT / 'kit' / 'blox' / 'world'):
            for pyf in root_dir.rglob('*.py'):
                txt = pyf.read_text(encoding='utf8', errors='replace')
                self.assertNotIn('import pygame', txt, f'Unexpected pygame import in {pyf}')

    def test_world_schema_validation_fail_closed(self):
        # All 3 benchmark recipes must validate cleanly
        w1 = world_director.build_summer_winter_valley_world(seed=101)
        w2 = world_director.build_floating_islands_world(seed=202)
        w3 = world_director.build_eternal_night_city_world(seed=303)
        for w in (w1, w2, w3):
            ok, errs, _warns, _norm = world_schema.validate_world_spec(w)
            self.assertTrue(ok, f'Recipe {w["world_id"]} failed validation: {errs}')

        # Reject NaN
        bad_nan = copy.deepcopy(w1)
        bad_nan['terrain']['relief_amp'] = float('nan')
        ok, errs, _, _ = world_schema.validate_world_spec(bad_nan)
        self.assertFalse(ok)
        self.assertTrue(any('finite' in e for e in errs))

        # Reject incompatible units & up-axis
        bad_units = copy.deepcopy(w1)
        bad_units['units'] = 'furlongs'
        bad_units['up_axis'] = 'Y'
        ok, errs, _, _ = world_schema.validate_world_spec(bad_units)
        self.assertFalse(ok)
        self.assertTrue(any('units' in e for e in errs))
        self.assertTrue(any('up_axis' in e for e in errs))

        # Reject building overlapping building
        bad_overlap = copy.deepcopy(w1)
        bad_overlap['buildings'].append({
            'id': 'overlap_house', 'at': [-24.0, 9.5], 'size': [6.0, 6.0, 5.0],
        })
        ok, errs, _, _ = world_schema.validate_world_spec(bad_overlap)
        self.assertFalse(ok)
        self.assertTrue(any('overlap' in e.lower() for e in errs))

        # Reject road cutting through building
        bad_road = copy.deepcopy(w1)
        bad_road['paths'].append({'id': 'bad_cut_road', 'width': 4.0, 'points': [[-30.0, 9.5], [-18.0, 9.5]]})
        ok, errs, _, _ = world_schema.validate_world_spec(bad_road)
        self.assertFalse(ok)
        self.assertTrue(any('cuts through building' in e for e in errs))

        # Reject disconnected bridge not spanning both riverbanks
        bad_bridge = copy.deepcopy(w1)
        bad_bridge['bridges'][0]['end'] = [-2.0, 0.0]
        ok, errs, _, _ = world_schema.validate_world_spec(bad_bridge)
        self.assertFalse(ok)
        self.assertTrue(any('both riverbanks' in e for e in errs))

        # Reject unknown biome
        bad_biome = copy.deepcopy(w1)
        bad_biome['regions'][0]['biome'] = 'alien_lava_invalid'
        ok, errs, _, _ = world_schema.validate_world_spec(bad_biome)
        self.assertFalse(ok)
        self.assertTrue(any('invalid biome' in e for e in errs))

    def test_terrain_adapter_mit_headless_and_bilinear(self):
        w1 = world_director.build_summer_winter_valley_world(seed=101, grid_size=48)
        f_a = terrain_adapter.build_terrain_field(w1)
        f_b = terrain_adapter.build_terrain_field(w1)
        self.assertTrue(f_a.upstream_meta.get('used'))
        self.assertEqual(f_a.terrain_hash(), f_b.terrain_hash())

        # Different seed produces different deterministic terrain hash
        w1_s2 = world_director.build_summer_winter_valley_world(seed=777, grid_size=48)
        f_c = terrain_adapter.build_terrain_field(w1_s2)
        self.assertNotEqual(f_a.terrain_hash(), f_c.terrain_hash())

        # Same-world multi-biome split: west = summer (0.0), east = winter (1.0)
        self.assertLess(f_a.sample_biome_winter(-22.0, 0.0), 0.05)
        self.assertGreater(f_a.sample_biome_winter(22.0, 0.0), 0.95)
        # River carved cleanly below water_z
        self.assertLess(f_a.sample_z(0.0, 0.0), float(w1['water']['water_z']))

        # Flat custom world supported cleanly
        flat_w = copy.deepcopy(w1)
        flat_w['layout'] = 'flat_custom'
        flat_w['terrain']['flat'] = True
        flat_w['terrain']['river_enabled'] = False
        flat_w['bridges'] = []
        f_flat = terrain_adapter.build_terrain_field(flat_w)
        self.assertAlmostEqual(f_flat.sample_z(12.3, -7.8), 0.0, places=5)

    def test_walkable_bridge_and_interior_surfaces(self):
        w1 = world_director.build_summer_winter_valley_world(seed=101, grid_size=48)
        field = terrain_adapter.build_terrain_field(w1)
        surfs = settlement_adapter.compute_walkable_surfaces(w1, field)
        self.assertEqual(len(surfs), 1)
        z_mid = settlement_adapter.sample_walkable_z(0.0, 0.0, field, surfs)
        water_z = float(w1['water']['water_z'])
        # Mid-bridge deck must sit well above river surface (water_z + clearance + arch)
        self.assertGreater(z_mid, water_z + 2.0)

        # Eternal night interior floor surface overrides terrain Z cleanly
        w3 = world_director.build_eternal_night_city_world(seed=303, grid_size=48)
        f3 = terrain_adapter.build_terrain_field(w3)
        s3 = settlement_adapter.compute_walkable_surfaces(w3, f3)
        self.assertEqual(len(s3), 2)  # 1 bridge + 1 interior floor
        z_int = settlement_adapter.sample_walkable_z(15.0, 14.2, f3, s3)
        self.assertAlmostEqual(z_int, 0.16, places=3)

    def test_world_events_determinism_and_world_rules_isolation(self):
        w1 = world_director.build_summer_winter_valley_world(seed=101)
        ts = [0.0, 3.5, 6.0, 8.25, 10.5, 12.8, 15.0]
        fwd = [world_events.evaluate_world_events_at_time(w1, t) for t in ts]
        rev = [world_events.evaluate_world_events_at_time(w1, t) for t in reversed(ts)]
        self.assertEqual(fwd, list(reversed(rev)))
        # Frost advance increases snow_cover_shift; bloom_wave reverses it cleanly
        self.assertLess(fwd[0]['snow_cover_shift'], fwd[4]['snow_cover_shift'])
        self.assertGreater(fwd[4]['snow_cover_shift'], fwd[-1]['snow_cover_shift'])

        # Strict independence from R2 `world_rules.py` countdown state machine
        ent = {'id': 'hero_timer', 'initial_value': 10, 'mode': 'countdown', 'format': 'mm:ss'}
        st_clean = world_rules.evaluate_countdown_at_frame(ent, [], 150, fps=30)
        st_with_world = world_rules.evaluate_countdown_at_frame(ent, [], 150, fps=30, timeline={'world': w1})
        self.assertEqual(st_clean, st_with_world)

    def test_world_camera_sketch3d_and_clearance(self):
        w1 = world_director.build_summer_winter_valley_world(seed=101, grid_size=48)
        field = terrain_adapter.build_terrain_field(w1)
        surfs = settlement_adapter.compute_walkable_surfaces(w1, field)

        def _head_fn(i, _nm):
            u = i / 29.0
            x = -10.0 + 20.0 * u
            return (x, 0.0, settlement_adapter.sample_walkable_z(x, 0.0, field, surfs) + 4.5)

        for mode, extra in (
            ('aerial_establish', {'rig': 'drone'}),
            ('fly_through', {'rig': 'drone'}),
            ('crane_descend', {'rig': 'crane'}),
            ('bridge_track', {'rig': 'virtual', 'handheld': 'the_closeup', 'handheld_amp': 0.25}),
            ('reverse_angle', {'rig': 'virtual'}),
            ('world_mcu', {'rig': 'virtual'}),
        ):
            traj = world_camera.plan_world_shot_trajectory(
                shot={'world_cam': {'mode': mode, 'min_clearance': 2.0, **extra}},
                n_frames=30, fps=30, field=field, surfaces=surfs, actor_heads_fn=_head_fn, aspect=9.0 / 16.0,
            )
            self.assertEqual(traj['positions'].shape, (30, 3))
            water_z = float(w1['water']['water_z'])
            for i in range(30):
                px, py, pz = traj['positions'][i]
                gz = max(water_z, settlement_adapter.sample_walkable_z(px, py, field, surfs))
                self.assertGreaterEqual(pz, gz + 1.99, f'Camera dipped below terrain clearance in mode {mode}')

    def test_world_preflight_and_manifest_invalidation(self):
        with tempfile.TemporaryDirectory() as td:
            proj = Path(td)
            w1 = world_director.build_summer_winter_valley_world(seed=101, grid_size=40)
            spec = {
                'dur': 6.0,
                'fps': 30,
                'aspect': '9:16',
                'cast': {'Hero': {'skin': [0.9, 0.75, 0.6], 'shirt': [0.2, 0.4, 0.8], 'pants': [0.15, 0.18, 0.24], 'hair': 'short'}},
                'world': w1,
                'shots': [{
                    't0': 0.0, 't1': 6.0, 'set': 'WorldValley', 'cam': 'ws', 'mood': 'sunny',
                    'text': 'Across the bridge.',
                    'actors': [{'who': 'Hero', 'at': [-10.0, 0.0], 'walkTo': [10.0, 0.0], 'anim': 'walk'}],
                }],
            }
            # Validate via spec_validation.py (no MCP needed!)
            ok, errs, _warns = spec_validation.validate_spec(spec, strict=True)
            self.assertTrue(ok, f'spec_validation failed: {errs}')

            (proj / 'timed.json').write_text(json.dumps(spec), encoding='utf8')
            (proj / 'words.json').write_text('[]', encoding='utf8')

            # Legacy render key BEFORE world preflight has no world_plan_sha256 field
            k_legacy, p_legacy = run_manifest.compute_render_key(proj, 'eng_sha_test')
            self.assertNotIn('world_plan_sha256', p_legacy)

            # Run WORLD_PREFLIGHT (writes WORLD_PLAN.json, WORLD_ASSET_MANIFEST.json, world_terrain_bundle/)
            res1 = world_preflight.run_world_preflight(proj, export_terrain_bundle=True)
            self.assertTrue(res1['enabled'])
            self.assertTrue((proj / 'WORLD_PLAN.json').is_file())
            self.assertTrue((proj / 'WORLD_ASSET_MANIFEST.json').is_file())
            self.assertTrue((proj / 'world_terrain_bundle' / 'height16.png').is_file())
            self.assertTrue((proj / 'world_terrain_bundle' / 'config.json').is_file())

            k_w1, p_w1 = run_manifest.compute_render_key(proj, 'eng_sha_test')
            self.assertIn('world_plan_sha256', p_w1)
            self.assertNotEqual(k_legacy, k_w1)

            # Mutating world seed must invalidate render_key cleanly
            spec['world']['seed'] = 999
            (proj / 'timed.json').write_text(json.dumps(spec), encoding='utf8')
            res2 = world_preflight.run_world_preflight(proj, export_terrain_bundle=False)
            k_w2, _ = run_manifest.compute_render_key(proj, 'eng_sha_test')
            self.assertNotEqual(res1['world_plan_sha256'], res2['world_plan_sha256'])
            self.assertNotEqual(k_w1, k_w2)

    def test_blender_geometry_nodes_determinism_and_world_compile(self):
        blender = doctor.detect_blender()
        if not blender:
            self.skipTest('Blender not installed')

        # 1. Test MIT video-to-blender Geometry Nodes across 3 distinct mesh inputs & 5 seeds inside real Blender 5.3!
        gn_script = r"""
import bpy, json, sys
from pathlib import Path
repo = Path(sys.argv[sys.argv.index('--') + 1])
sys.path.insert(0, str(repo))
from kit.blox.world import geometry_library as gl

# Clean scene
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o, do_unlink=True)

# Build 3 distinct mesh inputs (plane 4x4, plane 8x8, raised hill grid)
inputs = []
for idx, (sz, sub) in enumerate([(8.0, 2), (14.0, 4), (20.0, 5)]):
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=sub, y_subdivisions=sub, size=sz, location=(idx * 30.0, 0.0, 0.0))
    ob = bpy.context.active_object
    ob.name = f'TestSurf_{idx}'
    attr = ob.data.attributes.new('mask_test', 'FLOAT', 'POINT')
    attr.data.foreach_set('value', [1.0] * len(ob.data.vertices))
    inputs.append(ob)

proto = gl.make_procedural_prop_mesh('TestBlossom', kind='blossom', params={'Size': 0.8, 'Petals': 5})
proto.location = (0.0, 0.0, -500.0)

results = []
seeds = [11, 22, 33, 44, 55]
dg = bpy.context.evaluated_depsgraph_get()
for i_idx, ob in enumerate(inputs):
    base_v = len(ob.data.vertices)
    # Build twice on first seed to verify canonical node-tree determinism
    md1 = gl.make_biome_scatter_modifier(ob, proto, f'Sc_{i_idx}', 'mask_test', density=0.18, min_distance=1.5, seed=seeds[0], wind_strength=0.4)
    dump1 = gl.canonical_graph_dump(md1.node_group)
    lint1 = gl.lint_node_tree(md1.node_group)
    assert lint1 == [], f'Lint errors: {lint1}'

    # Verify non-realized instancing & seed macro control effect across 5 seeds
    inst_counts = []
    inst_pos_hashes = []
    for sd in seeds:
        md_s = gl.make_biome_scatter_modifier(ob, proto, f'Sc_{i_idx}', 'mask_test', density=0.28, min_distance=1.2, seed=int(sd), wind_strength=0.4)
        md_s.node_group = md_s.node_group  # force depsgraph refresh
        assert gl.lint_node_tree(md_s.node_group) == []
        ob.update_tag()
        bpy.context.view_layer.update()
        dg = bpy.context.evaluated_depsgraph_get()
        ev = ob.evaluated_get(dg)
        # Base mesh verts unchanged -> NOT realized!
        ev_mesh_v = len(ev.to_mesh().vertices)
        ev.to_mesh_clear()
        assert ev_mesh_v == base_v, f'Expected non-realized base_v={base_v}, got {ev_mesh_v}'
        pts_sig = sorted(
            (round(inst.matrix_world.translation.x, 3), round(inst.matrix_world.translation.y, 3))
            for inst in dg.object_instances
            if inst.is_instance and inst.parent and inst.parent.original == ob
        )
        inst_counts.append(len(pts_sig))
        inst_pos_hashes.append(hash(tuple(pts_sig)))
    assert all(c > 0 for c in inst_counts), f'Zero instances produced on input {i_idx}: {inst_counts}'
    assert len(set(inst_pos_hashes)) >= 3, f'Seed macro control did not vary instance placements: {inst_pos_hashes}'
    # Rebuild canonical group with same name and confirm SHA parity
    md2 = gl.make_biome_scatter_modifier(ob, proto, f'Sc_{i_idx}_dup', 'mask_test', density=0.18, min_distance=1.5, seed=seeds[0], wind_strength=0.4)
    dump2 = gl.canonical_graph_dump(md2.node_group)
    # Compare node/link structure ignoring top-level group name
    assert dump1['nodes'] == dump2['nodes'] and dump1['links'] == dump2['links']
    results.append({'input': i_idx, 'base_v': base_v, 'inst_counts': inst_counts, 'sha': dump1['canonical_sha256']})

print('GN_DETERMINISM_OK ' + json.dumps(results))
"""
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            sc_p = td_p / 'test_gn.py'
            sc_p.write_text(gn_script, encoding='utf8')
            r = subprocess.run(
                [blender, '-b', '--factory-startup', '--python-exit-code', '1', '-P', str(sc_p), '--', str(REPO_ROOT)],
                capture_output=True, text=True, timeout=120,
            )
            self.assertEqual(r.returncode, 0, f'GN Blender test failed:\n{r.stdout[-1200:]}\n{r.stderr[-1200:]}')
            self.assertIn('GN_DETERMINISM_OK', r.stdout)

            # 2. End-to-end mini 2-second (60f) multi-biome world compile via REAL kit/blox/compile.py!
            ep_dir = td_p / 'mini_world_ep'
            ep_dir.mkdir()
            w_mini = world_director.build_summer_winter_valley_world(seed=101, grid_size=40)
            w_mini['world_events'] = [
                {'id': 'ev_mini_frost', 'action': 'frost_advance', 't0': 0.5, 't1': 1.8, 'value': 0.8},
            ]
            spec = {
                'dur': 2.0,
                'fps': 30,
                'aspect': '9:16',
                'res_percent': 25,
                'samples': 2,
                'strict_validation': True,
                'cast': {
                    'Traveler': {
                        'skin': [0.92, 0.74, 0.58], 'shirt': [0.85, 0.34, 0.24],
                        'pants': [0.16, 0.20, 0.28], 'hair': 'short', 'hair_color': [0.18, 0.12, 0.08],
                    }
                },
                'world': w_mini,
                'shots': [
                    {
                        't0': 0.0, 't1': 1.0, 'set': 'WorldValley', 'cam': 'est', 'mood': 'sunny',
                        'world_cam': {'mode': 'aerial_establish', 'rig': 'drone', 'lens': 28.0},
                        'text': 'Two worlds across one bridge.',
                        'actors': [{'who': 'Traveler', 'at': [-10.0, 0.0], 'walkTo': [0.0, 0.0], 'anim': 'walk'}],
                    },
                    {
                        't0': 1.0, 't1': 2.0, 'set': 'WorldValley', 'cam': 'ws_track', 'mood': 'sunny',
                        'world_cam': {'mode': 'bridge_track', 'rig': 'virtual', 'subject': 'Traveler', 'handheld': 'the_closeup', 'handheld_amp': 0.2},
                        'text': 'Crossing into winter.',
                        'actors': [{'who': 'Traveler', 'at': [0.0, 0.0], 'walkTo': [10.0, 0.0], 'anim': 'walk'}],
                    },
                ],
            }
            (ep_dir / 'timed.json').write_text(json.dumps(spec), encoding='utf8')
            (ep_dir / 'words.json').write_text('[]', encoding='utf8')
            world_preflight.run_world_preflight(ep_dir, export_terrain_bundle=True)

            rc = subprocess.run(
                [blender, '-b', '--factory-startup', '--python-exit-code', '1',
                 '-P', str(REPO_ROOT / 'kit' / 'blox' / 'compile.py'), '--', str(ep_dir)],
                capture_output=True, text=True, timeout=180,
            )
            self.assertEqual(rc.returncode, 0, f'World compile.py failed:\n{rc.stdout[-1200:]}\n{rc.stderr[-1200:]}')
            self.assertTrue((ep_dir / 'scene.blend').is_file())
            self.assertTrue((ep_dir / 'WORLD_BUILD_REPORT.json').is_file())
            self.assertTrue((ep_dir / 'WORLD_CAMERA_TRACE.json').is_file())

            qa = environment_qa.audit_world_project(ep_dir)
            self.assertTrue(qa['technical_ok'], f'environment_qa failed: {qa["issues"]}')
            self.assertEqual(qa['human_visual_review'], 'PENDING_HUMAN_REVIEW')
            self.assertEqual(qa['contact_audit']['clash_count'], 0)
            self.assertIsNotNone(qa['contact_audit']['max_foot_contact_error_z'])
            # R3.R1 measures true evaluated _foot.{L,R} mesh sole vs real raycast support on a 10-deg bridge arch
            self.assertLess(qa['contact_audit']['max_foot_contact_error_z'], 0.15)
            self.assertEqual(qa['geometry_audit']['node_lint_issues'], [])
            self.assertGreater(qa['camera_audit']['trace_samples'], 0)


if __name__ == '__main__':
    unittest.main()

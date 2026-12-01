"""HF1.A6 World Event Continuity, Full-Thaw Persistence & Voice-Retimed Anchor Binding Tests."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / 'scripts'
for _p in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import doctor
import voice_adapters
import world_director
from kit.blox.world import world_events


class HF1WorldContinuityTests(unittest.TestCase):
    def test_full_thaw_persists_to_final_frame_and_supports_chapter_offset(self):
        wspec = world_director.build_summer_winter_valley_world(seed=42, grid_size=24)
        wspec['world_events'] = [
            {'id': 'ev_frost', 'action': 'frost_advance', 't0': 4.0, 't1': 7.0, 'value': 0.9},
            {'id': 'ev_bloom', 'action': 'bloom_wave', 't0': 14.0, 't1': 19.0, 'value': 1.0},
        ]
        # Before bloom: frosty, zero thaw
        st_pre = world_events.evaluate_world_events_at_time(wspec, 8.0)
        self.assertEqual(st_pre['thaw_progress'], 0.0)
        self.assertGreater(st_pre['snow_cover_shift'], 0.5)
        self.assertEqual(st_pre['roof_snow_cover'], 1.0)

        # Post-bloom at final frame t=36s: full thaw MUST persist cleanly!
        st_end = world_events.evaluate_world_events_at_time(wspec, 36.0)
        self.assertGreaterEqual(st_end['thaw_progress'], 0.98)
        self.assertLessEqual(st_end['snow_cover_shift'], -0.95)
        self.assertEqual(st_end['roof_snow_cover'], 0.0)
        self.assertEqual(st_end['weather_intensity'], 0.0)

        # Disabled bloom control at t=36s: remains frosty (causal truth!)
        st_dis = world_events.evaluate_world_events_at_time(wspec, 36.0, disable_event_ids=['ev_bloom'])
        self.assertEqual(st_dis['thaw_progress'], 0.0)
        self.assertGreater(st_dis['snow_cover_shift'], 0.5)

        # Chapter offset continuity: chapter 2 starting at offset 20.0s inherits full thaw at local t=0.0s!
        w_ch2 = dict(wspec, chapter_offset_s=20.0)
        st_ch2 = world_events.evaluate_world_events_at_time(w_ch2, 0.0)
        self.assertGreaterEqual(st_ch2['thaw_progress'], 0.98)
        self.assertEqual(st_ch2['roof_snow_cover'], 0.0)

        # CSV export
        with tempfile.TemporaryDirectory() as td:
            csv_p = Path(td) / 'WORLD_EVENT_TRACE.csv'
            world_events.export_world_event_trace_csv(wspec, dur_s=36.0, fps=30, out_csv=csv_p)
            lines = csv_p.read_text(encoding='utf8').splitlines()
            self.assertGreater(len(lines), 10)
            self.assertIn('thaw_progress', lines[0])

    def test_voice_retime_remaps_anchored_and_numeric_world_events(self):
        old_shots = [
            {'t0': 0.0, 't1': 2.0},
            {'t0': 2.0, 't1': 5.0},
            {'t0': 5.0, 't1': 8.0},
        ]
        # Voice retiming stretched shot 1 from 3.0s to 5.0s!
        new_shots = [
            {'t0': 0.0, 't1': 2.5},
            {'t0': 2.5, 't1': 7.5},
            {'t0': 7.5, 't1': 11.5},
        ]
        sp = {
            'dur': 11.5,
            'shots': new_shots,
            'world': {
                'world_events': [
                    {'id': 'ev_num', 'action': 'frost_advance', 't0': 3.5, 't1': 5.0, 'value': 0.9},
                    {'id': 'ev_anc', 'action': 'bloom_wave', 'anchor': 'shot:2@0.25', 'dur': 2.5, 't0': 5.75, 't1': 8.25, 'value': 1.0},
                ],
            },
        }
        remapped = voice_adapters._remap_spec_after_retime(sp, old_shots, new_shots)
        self.assertGreaterEqual(remapped, 2)
        ev_num = sp['world']['world_events'][0]
        ev_anc = sp['world']['world_events'][1]
        # Shot 1 midpoint (3.5 in [2,5]) -> midpoint of [2.5, 7.5] = 5.0!
        self.assertAlmostEqual(ev_num['t0'], 5.0, places=2)
        self.assertAlmostEqual(ev_num['t1'], 7.5, places=2)
        # Shot 2 @ 25% ([7.5, 11.5]) -> 7.5 + 0.25*4.0 = 8.5!
        self.assertAlmostEqual(ev_anc['t0'], 8.5, places=2)
        self.assertAlmostEqual(ev_anc['t1'], 11.0, places=2)

    def test_blender_thaw_shader_nodes_wired_on_terrain_roof_and_pines(self):
        blender = doctor.detect_blender()
        if not blender:
            self.skipTest('Blender not installed')

        script = r"""
import bpy, sys
from pathlib import Path

repo = Path(sys.argv[sys.argv.index('--') + 1])
sys.path.insert(0, str(repo))
sys.path.insert(0, str(repo / 'scripts'))

import world_director
from kit.blox.world import builder

for o in list(bpy.data.objects):
    bpy.data.objects.remove(o, do_unlink=True)
sc = bpy.context.scene
wspec = world_director.build_summer_winter_valley_world(seed=77, grid_size=24)
wspec['terrain']['require_upstream'] = False
wspec['world_events'] = [{'id': 'ev_bloom', 'action': 'bloom_wave', 't0': 1.0, 't1': 2.0, 'value': 1.0}]
rt = builder.build_world_in_scene(sc, wspec)

# Verify terrain has ctl_thaw_progress, pine snowcap has ctl_snowcap_thaw, winter roof uses MULTIPLY ctl_roof_snow
assert rt.terrain_mat.node_tree.nodes.get('ctl_thaw_progress') is not None
m_cap = bpy.data.materials.get('RBX_Veg_SnowCap')
assert m_cap is not None and m_cap.node_tree.nodes.get('ctl_snowcap_thaw') is not None
m_roof = bpy.data.materials.get('RBX_Arch_WinterRoofSnow')
assert m_roof is not None and m_roof.node_tree.nodes.get('ctl_roof_snow') is not None

# Apply full thaw at t=5.0s and verify ALL THREE shader controls updated!
rt.weather_rig.apply_state_now(5.0)
assert rt.terrain_mat.node_tree.nodes['ctl_thaw_progress'].outputs[0].default_value >= 0.99
assert m_cap.node_tree.nodes['ctl_snowcap_thaw'].outputs[0].default_value >= 0.99
assert m_roof.node_tree.nodes['ctl_roof_snow'].outputs[0].default_value <= 0.01
print('HF1_THAW_SHADERS_OK')
"""
        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / 'test_thaw.py'
            sp.write_text(script, encoding='utf8')
            r = subprocess.run(
                [blender, '-b', '--factory-startup', '--python-exit-code', '1', '-P', str(sp), '--', str(REPO_ROOT)],
                capture_output=True, text=True, timeout=120,
            )
            self.assertEqual(r.returncode, 0, f'Thaw shader test failed:\n{r.stdout[-1200:]}\n{r.stderr[-1200:]}')
            self.assertIn('HF1_THAW_SHADERS_OK', r.stdout)


if __name__ == '__main__':
    unittest.main()

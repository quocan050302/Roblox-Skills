"""HF1.A3-A5 Living World Dressing & Emotional Character Acting Tests (Real Blender)."""
from __future__ import annotations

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


class HF1LivingWorldAndActingTests(unittest.TestCase):
    def test_blender_living_world_dressing_and_emotional_poses(self):
        blender = doctor.detect_blender()
        if not blender:
            self.skipTest('Blender not installed')

        script = r"""
import bpy, sys
from pathlib import Path
from mathutils import Vector

repo = Path(sys.argv[sys.argv.index('--') + 1])
sys.path.insert(0, str(repo))
sys.path.insert(0, str(repo / 'kit' / 'blox'))
sys.path.insert(0, str(repo / 'scripts'))

import chars, world_director
from kit.blox.world import builder, camera_truth

def _clear():
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)

sc = bpy.context.scene

# 1. Underwater school: chalkboard, student desks, and animated orbiting fish
_clear()
w_u = world_director.compose_universal_world(
    world_id='test_underwater_school',
    layout='underwater_habitat',
    seed=51,
    terrain={'grid_w': 24, 'grid_h': 24, 'relief_amp': 2.0, 'use_upstream_terrain_gen': False, 'require_upstream': False, 'river_enabled': False, 'flat': True},
    regions=[
        {'id': 'coral_reef', 'biome': 'coral_reef', 'medium': 'underwater', 'x_range': [-60, 60], 'y_range': [-60, 60]},
        {'id': 'school_dome', 'biome': 'reef_interior_dry', 'medium': 'indoor', 'polygon': [[-8, 2], [8, 2], [8, 14], [-8, 14]]},
    ],
    buildings=[{'id': 'dome_hall', 'family': 'reef_dome_hall', 'at': [0.0, 8.0], 'size': [14.0, 11.0, 8.0], 'open_front': True, 'roof_kind': 'dome'}],
    interiors=[{'id': 'dome_room', 'at': [0.0, 8.0], 'size': [12.0, 10.0, 7.6]}],
    vegetation={'enabled': False},
)
rt_u = builder.build_world_in_scene(sc, w_u)
names_u = {o.name for o in bpy.data.objects}
assert any(n.startswith('SchoolChalkboard_') for n in names_u), f'Missing underwater classroom chalkboard: {sorted(names_u)[:20]}'
assert any(n.startswith('SchoolDesks_') for n in names_u), 'Missing underwater student desks'
assert sum(1 for n in names_u if n.startswith('WorldFish_')) >= 8, 'Missing underwater swimming fish'
# Deterministic motion check on fish
f0_ob = bpy.data.objects['WorldFish_0']
rt_u.weather_rig.apply_state_now(0.0); p0 = tuple(f0_ob.location)
rt_u.weather_rig.apply_state_now(3.0); p3 = tuple(f0_ob.location)
rt_u.weather_rig.apply_state_now(0.0); p0_b = tuple(f0_ob.location)
assert p0 != p3 and p0 == p0_b, f'Fish motion not deterministic: {p0}, {p3}, {p0_b}'

# 2. Market street: striped stalls, colorful goods, overhead banners
_clear()
w_m = world_director.compose_universal_world(
    world_id='test_market_street',
    layout='urban_street_block',
    seed=52,
    terrain={'grid_w': 24, 'grid_h': 24, 'relief_amp': 0.5, 'use_upstream_terrain_gen': False, 'require_upstream': False, 'river_enabled': False, 'flat': True},
    regions=[
        {'id': 'street_lane', 'biome': 'urban_cobble', 'medium': 'air', 'x_range': [-60, 60], 'y_range': [-60, 60]},
        {'id': 'market_plaza', 'biome': 'market_plaza', 'medium': 'air', 'polygon': [[-18, -8], [18, -8], [18, 22], [-18, 22]]},
    ],
    buildings=[{'id': 'shop_1', 'family': 'market_shopfront', 'at': [-14.0, 26.0], 'size': [9.0, 7.0, 7.0]}],
    vegetation={'enabled': False},
)
rt_m = builder.build_world_in_scene(sc, w_m)
names_m = {o.name for o in bpy.data.objects}
assert sum(1 for n in names_m if n.startswith('MarketStall_')) >= 4, 'Missing market stalls'
assert 'MarketOverheadBanners' in names_m, 'Missing overhead street banners'

# 3. Sky islands: drifting layered clouds + waterfall
_clear()
w_s = world_director.build_floating_islands_world(seed=53, grid_size=24)
w_s['terrain']['require_upstream'] = False
w_s['vegetation'] = {'enabled': False}
rt_s = builder.build_world_in_scene(sc, w_s)
names_s = {o.name for o in bpy.data.objects}
assert sum(1 for n in names_s if n.startswith('WorldSkyCloud_')) >= 4, 'Missing layered sky clouds'
assert 'SkyIslandWaterfall' in names_s, 'Missing sky island waterfall'

# 4. Valley + HF1.A5 emotional character poses (never blocking own face!)
_clear()
w_v = world_director.build_summer_winter_valley_world(seed=54, grid_size=24)
w_v['terrain']['require_upstream'] = False
w_v['vegetation'] = {'enabled': False}
rt_v = builder.build_world_in_scene(sc, w_v)
names_v = {o.name for o in bpy.data.objects}
assert any(n.startswith('BridgeSignBoard_') for n in names_v), 'Missing bridge warning sign'
assert 'VillageFlowersYellow' in names_v, 'Missing summer cottage flowerbeds'

luna = chars.make_char('Luna', {'skin': (0.95, 0.80, 0.68), 'shirt': (0.65, 0.50, 0.85), 'pants': (0.2, 0.22, 0.35), 'hair': 'long'})
assert all(ch.get('rbx_owner') == 'Luna' for ch in chars.body_parts(luna)), 'Missing rbx_owner metadata on character parts'

cd = bpy.data.cameras.new('C'); cam = bpy.data.objects.new('C', cd); sc.collection.objects.link(cam); sc.camera = cam
gz = rt_v.walkable_z(-16.0, 0.0)
cam.location = Vector((-14.0, -6.2, gz + 4.8))
cam.rotation_euler = (Vector((-16.0, 0.0, gz + 4.3)) - cam.location).to_track_quat('-Z', 'Y').to_euler()

for idx, anim in enumerate(('shiver_cold', 'plead_reach', 'refuse_block', 'reach_partner', 'relief_warm')):
    chars.place(luna, idx, (-16.0, 0.0, gz), 0.0)
    chars.pose(luna, idx, anim, 0.5)
    sc.frame_set(idx)
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    fv = camera_truth.evaluate_face_vis(sc, dg, cam, luna, 'Luna', cast_names={'Luna'})
    assert fv['face_vis'] >= 0.75, f'Pose {anim} occluded actor own face: {fv}'

chars.pose_mix(luna, 10, 'shiver_cold', 0.4, 'relief_warm', 0.4, 0.5)
print('HF1_LIVING_WORLD_AND_ACTING_OK')
"""
        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / 'test_lw.py'
            sp.write_text(script, encoding='utf8')
            r = subprocess.run(
                [blender, '-b', '--factory-startup', '--python-exit-code', '1', '-P', str(sp), '--', str(REPO_ROOT)],
                capture_output=True, text=True, timeout=180,
            )
            self.assertEqual(r.returncode, 0, f'Living world / acting test failed:\n{r.stdout[-1200:]}\n{r.stderr[-1200:]}')
            self.assertIn('HF1_LIVING_WORLD_AND_ACTING_OK', r.stdout)


if __name__ == '__main__':
    unittest.main()

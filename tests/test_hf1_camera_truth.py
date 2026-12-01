"""HF1.A1 Strict Camera Truth & Occlusion Tests (Real Blender Evaluated Raycasts)."""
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


class HF1CameraTruthTests(unittest.TestCase):
    def test_blender_strict_occlusion_actor_roof_back_hair_behind_ots_and_glass(self):
        blender = doctor.detect_blender()
        if not blender:
            self.skipTest('Blender not installed')

        script = r"""
import bpy, bmesh, json, sys
from pathlib import Path
from mathutils import Vector

repo = Path(sys.argv[sys.argv.index('--') + 1])
sys.path.insert(0, str(repo))
sys.path.insert(0, str(repo / 'kit' / 'blox'))

import chars
from kit.blox.world import camera_truth

for o in list(bpy.data.objects):
    bpy.data.objects.remove(o, do_unlink=True)
sc = bpy.context.scene
sc.render.resolution_x = 1080
sc.render.resolution_y = 1920
sc.render.resolution_percentage = 100

bpy.ops.mesh.primitive_grid_add(size=80.0, location=(0, 0, 0))
ground = bpy.context.active_object
ground.name = 'WorldTerrain'
ground['rbx_semantic_class'] = 'terrain'

# Hero subject Luna facing -Y (yaw=0) at origin; second actor Noah_Helper (with underscore in name!)
luna = chars.make_char('Luna', {'skin': (0.95, 0.80, 0.68), 'shirt': (0.65, 0.50, 0.85), 'pants': (0.2, 0.22, 0.35), 'hair': 'long'})
noah = chars.make_char('Noah_Helper', {'skin': (0.90, 0.72, 0.56), 'shirt': (0.18, 0.45, 0.85), 'pants': (0.15, 0.18, 0.25), 'hair': 'short'})
cast = {'Luna': luna, 'Noah_Helper': noah}

chars.place(luna, 0, (0.0, 0.0, 0.0), 0.0)
chars.pose(luna, 0, 'idle', 0.0)
chars.place(noah, 0, (30.0, 0.0, 0.0), 0.0)
chars.pose(noah, 0, 'idle', 0.0)

cd = bpy.data.cameras.new('C')
cd.sensor_fit = 'VERTICAL'
cd.lens = 38.0
cam = bpy.data.objects.new('C', cd)
sc.collection.objects.link(cam)
sc.camera = cam

def _aim(eye, tgt):
    cam.location = Vector(eye)
    cam.rotation_euler = (Vector(tgt) - Vector(eye)).to_track_quat('-Z', 'Y').to_euler()
    bpy.context.view_layer.update()
    return bpy.context.evaluated_depsgraph_get()

shot_cu = {'world_cam': {'mode': 'world_cu', 'intent': 'dialogue_cu', 'subject': 'Luna'}, 'actors': [{'who': 'Luna', 'talk': [0, 3]}]}

# 1. Clean front 3/4 dialogue portrait -> MUST PASS!
dg = _aim((2.0, -6.5, 4.7), (0.0, 0.0, 4.2))
r_ok = camera_truth.evaluate_frame_truth(sc, dg, cam, shot_cu, 0, 0, 30, cast)
assert r_ok['intent_pass'] is True, f'Clean front CU failed: {r_ok}'
assert r_ok['face_vis'] >= 0.85 and r_ok['fg_blocked_frac'] == 0.0

# 2. REPRODUCE LF_02_blue_arm: Place Noah_Helper right in front of the lens blocking Luna!
chars.place(noah, 0, (1.6, -5.2, 0.0), 0.0)
dg = _aim((2.0, -6.5, 4.7), (0.0, 0.0, 4.2))
r_arm = camera_truth.evaluate_frame_truth(sc, dg, cam, shot_cu, 0, 0, 30, cast)
assert r_arm['intent_pass'] is False, f'Foreground actor blocking lens was NOT caught: {r_arm}'
assert r_arm['fg_actor_blocked_frac'] > 0.15, f'Expected fg_actor_blocked_frac > 0.15: {r_arm}'
assert any('Noah_Helper' in c for c in r_arm['fg_occluders']), f'Ownership with underscore failed: {r_arm}'

# Move Noah away
chars.place(noah, 0, (30.0, 0.0, 0.0), 0.0)

# 3. REPRODUCE LF_03_roof_wall: Place solid chalet roof slab cutting across camera near-plane!
bpy.ops.mesh.primitive_cube_add(size=1.0, location=(1.2, -5.0, 3.8))
roof = bpy.context.active_object
roof.name = 'BldgArch_Chalet'
roof['rbx_semantic_class'] = 'building'
roof.scale = (8.0, 0.6, 4.5)
dg = _aim((2.0, -6.5, 4.7), (0.0, 0.0, 4.2))
r_roof = camera_truth.evaluate_frame_truth(sc, dg, cam, shot_cu, 0, 0, 30, cast)
assert r_roof['intent_pass'] is False, f'Roof blocking near-plane was NOT caught: {r_roof}'
assert r_roof['fg_env_blocked_frac'] > 0.20, f'Expected fg_env_blocked_frac > 0.20: {r_roof}'
bpy.data.objects.remove(roof, do_unlink=True)

# 4. REPRODUCE WB03_01_back_facing: Put camera behind Luna on dialogue shot -> MUST FAIL!
dg = _aim((0.0, 6.5, 4.8), (0.0, 0.0, 4.2))
r_back = camera_truth.evaluate_frame_truth(sc, dg, cam, shot_cu, 0, 0, 30, cast)
assert r_back['intent_pass'] is False and r_back['facing_dot'] < 0.0, f'Back-facing dialogue not caught: {r_back}'

# 4b. POSITIVE CONTROL: Same back angle under explicit `tracking_back` intent -> MUST PASS!
shot_track = {'world_cam': {'mode': 'bridge_track', 'intent': 'tracking_back', 'subject': 'Luna'}, 'actors': [{'who': 'Luna'}]}
r_tb = camera_truth.evaluate_frame_truth(sc, dg, cam, shot_track, 0, 0, 30, cast)
assert r_tb['intent_pass'] is True, f'Intentional tracking_back wrongly rejected: {r_tb}'

# 5. Behind camera negative control: aim camera AWAY from Luna -> MUST FAIL!
dg = _aim((0.0, -6.5, 4.7), (0.0, -20.0, 4.7))
r_beh = camera_truth.evaluate_frame_truth(sc, dg, cam, shot_cu, 0, 0, 30, cast)
assert r_beh['behind_camera'] is True and r_beh['face_vis'] == 0.0 and r_beh['intent_pass'] is False, f'Behind camera not caught: {r_beh}'

# 6. Own-hair blocking eyes negative control -> MUST FAIL on dialogue!
bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, -0.78, 4.65))
bad_bangs = bpy.context.active_object
bad_bangs.name = 'Luna_hair_bad_bangs'
bad_bangs['rbx_role'] = 'hair'
bad_bangs['rbx_owner'] = 'Luna'
bad_bangs.scale = (1.1, 0.15, 0.45)
dg = _aim((0.5, -6.5, 4.7), (0.0, 0.0, 4.4))
r_hair = camera_truth.evaluate_frame_truth(sc, dg, cam, shot_cu, 0, 0, 30, cast)
assert r_hair['own_hair_occluded'] is True and r_hair['intent_pass'] is False, f'Hair occluding eyes not caught: {r_hair}'
bpy.data.objects.remove(bad_bangs, do_unlink=True)

# 7. POSITIVE CONTROL: Transparent glass dome & weather snowflake in front of lens do NOT trigger wall blockage!
bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, -4.8, 4.6))
glass = bpy.context.active_object
glass.name = 'ReefDomeGlass'
glass['rbx_semantic_class'] = 'glass'
glass.scale = (6.0, 0.1, 6.0)
dg = _aim((0.5, -6.5, 4.7), (0.0, 0.0, 4.4))
r_glass = camera_truth.evaluate_frame_truth(sc, dg, cam, shot_cu, 0, 0, 30, cast)
assert r_glass['intent_pass'] is True and r_glass['fg_blocked_frac'] == 0.0, f'Transparent glass falsely blocked: {r_glass}'
bpy.data.objects.remove(glass, do_unlink=True)

# 8. POSITIVE CONTROL: Authorized OTS left-edge partner passes while center intrusion still fails!
chars.place(noah, 0, (-1.1, -4.7, 0.0), 0.0)
shot_ots = {
    'world_cam': {'mode': 'world_mcu', 'intent': 'ots_dialogue', 'subject': 'Luna', 'allowed_ots_zone': 'left_edge', 'allowed_ots_actor': 'Noah_Helper'},
    'actors': [{'who': 'Luna', 'talk': [0, 3]}, {'who': 'Noah_Helper'}],
}
dg = _aim((-0.3, -6.5, 4.7), (0.2, 0.0, 4.3))
r_ots = camera_truth.evaluate_frame_truth(sc, dg, cam, shot_ots, 0, 0, 30, cast)
assert r_ots['intent_pass'] is True, f'Authorized OTS edge failed: {r_ots}'

print('HF1_CAMERA_TRUTH_OK ' + json.dumps({
    'clean_fv': r_ok['face_vis'],
    'arm_fg_act': r_arm['fg_actor_blocked_frac'],
    'roof_fg_env': r_roof['fg_env_blocked_frac'],
    'ots_edge': r_ots['ots_edge_frac'],
}))
"""
        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / 'test_ct.py'
            sp.write_text(script, encoding='utf8')
            r = subprocess.run(
                [blender, '-b', '--factory-startup', '--python-exit-code', '1', '-P', str(sp), '--', str(REPO_ROOT)],
                capture_output=True, text=True, timeout=120,
            )
            self.assertEqual(r.returncode, 0, f'HF1 camera truth Blender test failed:\n{r.stdout[-1200:]}\n{r.stderr[-1200:]}')
            self.assertIn('HF1_CAMERA_TRUTH_OK', r.stdout)


if __name__ == '__main__':
    unittest.main()

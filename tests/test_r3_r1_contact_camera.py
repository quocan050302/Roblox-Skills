"""R3.R1 A5 & A6 Tests: Independent Evaluated Foot Contact, Foot Slide, Arm Reach, OBB, Camera Truth & Parity."""
from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / 'scripts'
for _p in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import doctor
from kit.blox.world import camera_truth, contact_solver


class R3R1ContactCameraTests(unittest.TestCase):
    def test_filleted_path_standoff_obb_and_yaw_unwrap(self):
        fp = contact_solver.FilletedPath([[0, 0], [10, 0], [10, 10]], fillet_radius=2.0)
        self.assertGreater(fp.total_length, 16.0)
        self.assertLess(fp.total_length, 20.0)  # corner fillet cuts distance smoothly
        p_mid = fp.sample(0.5)
        self.assertGreater(p_mid[0], 7.0)
        self.assertGreater(p_mid[1], 0.1)

        yaws = contact_solver.unwrap_yaw_deg([175.0, -175.0, -165.0])
        self.assertAlmostEqual(yaws[1], 185.0, places=4)
        self.assertAlmostEqual(yaws[2], 195.0, places=4)

        sx, sy, syaw = contact_solver.compute_standoff_point((10.0, 0.0), (0.0, 0.0), standoff_studs=2.0)
        self.assertAlmostEqual(sx, 8.0, places=4)
        self.assertAlmostEqual(sy, 0.0, places=4)
        self.assertAlmostEqual(syaw, 90.0, places=2)  # facing +X = yaw +90 deg

        I = np.eye(3)
        self.assertEqual(contact_solver.obb_depth([0, 0, 0], I, [1, 1, 1], [3, 0, 0], I, [1, 1, 1]), 0.0)
        ov = contact_solver.obb_depth([0, 0, 0], I, [1, 1, 1], [1.4, 0, 0], I, [1, 1, 1])
        self.assertAlmostEqual(ov, 0.6, places=5)

    def test_camera_compat_kinematics_and_cut_report(self):
        euls = camera_truth.compat_euler_sequence([(1.2, 0.0, 3.0), (1.2, 0.0, -3.05)])
        self.assertLess(abs(euls[1][2] - euls[0][2]), 0.5)

        # Spike velocity gets clamped cleanly
        pts = np.array([[0, 0, 5], [0, 0, 5], [100, 0, 5], [100, 0, 5]], dtype=float)
        clamped, stats = camera_truth.clamp_camera_kinematics(pts, fps=30.0, max_vel=30.0, max_accel=90.0)
        self.assertGreater(stats['clamped_steps'], 0)
        self.assertLess(clamped[2, 0], 10.0)

        # Jump-cut detected (<30 deg & <1.4x dist on same subject)
        jc = camera_truth.cut_report([0, -10, 4], [0, 0, 4], [1.5, -10.5, 4], [0, 0, 4], same_subject=True)
        self.assertTrue(jc['jump_cut_warning'])
        # Clean 55-deg cut passes
        ok_c = camera_truth.cut_report([0, -10, 4], [0, 0, 4], [9, -6, 4], [0, 0, 4], same_subject=True)
        self.assertFalse(ok_c['jump_cut_warning'])

    def test_blender_real_evaluated_sole_contact_arm_ik_face_vis_and_inside_mesh_parity(self):
        blender = doctor.detect_blender()
        if not blender:
            self.skipTest('Blender not installed')

        script = r"""
import bpy, bmesh, json, sys
from pathlib import Path
from mathutils import Vector
from mathutils.bvhtree import BVHTree

repo = Path(sys.argv[sys.argv.index('--') + 1])
sys.path.insert(0, str(repo))
sys.path.insert(0, str(repo / 'kit' / 'blox'))

import chars
from kit.blox.world import contact_solver, camera_truth

for o in list(bpy.data.objects):
    bpy.data.objects.remove(o, do_unlink=True)
sc = bpy.context.scene

# Ground plane at Z = 0.0
bpy.ops.mesh.primitive_grid_add(size=40.0, location=(0, 0, 0))
ground = bpy.context.active_object
ground.name = 'WorldTerrain'

# Closed box at (20, 0, 2) for +Z parity inside-mesh test
bpy.ops.mesh.primitive_cube_add(size=4.0, location=(20.0, 0.0, 2.0))
box = bpy.context.active_object
bm = bmesh.new()
bm.from_mesh(box.data)
bm.transform(box.matrix_world)
bvh_box = BVHTree.FromBMesh(bm)
bm.free()
assert camera_truth.point_inside_mesh_parity((20.0, 0.0, 2.0), bvh_box) is True
assert camera_truth.point_inside_mesh_parity((0.0, 0.0, 2.0), bvh_box) is False

# Character standing grounded on Z=0
arm = chars.make_char('Alex', {'skin': (0.9, 0.74, 0.58), 'shirt': (0.2, 0.5, 0.8), 'pants': (0.15, 0.18, 0.25), 'hair': 'short'})
chars.place(arm, 0, (0.0, 0.0, 0.0), 0.0)
chars.pose(arm, 0, 'idle', 0.0)
sc.frame_set(0)
bpy.context.view_layer.update()
dg = bpy.context.evaluated_depsgraph_get()

shot = {'actors': [{'who': 'Alex', 'anim': 'idle', 'reach_anchor': 'door_knob'}]}
anchors = {'door_knob': (-1.8, -1.6, 3.2)}
rows_g = contact_solver.evaluate_actor_contacts_at_frame(sc, dg, 0, 0.0, 0, shot, {'Alex': arm}, walkable_fn=lambda x, y: 0.0, contact_anchors=anchors)
assert rows_g[0]['sole_source'] == 'evaluated_foot_mesh'
assert rows_g[0]['foot_contact_error_z'] < 0.05, f'Grounded sole error too high: {rows_g[0]}'
dist_before = rows_g[0]['hand_anchor_dist']

# Apply world-space 2-bone arm IK reach toward door_knob -> hand moves dramatically closer!
contact_solver.solve_world_arm_reach(arm, 0, 'R', anchors['door_knob'], weight=1.0)
bpy.context.view_layer.update()
dg = bpy.context.evaluated_depsgraph_get()
rows_ik = contact_solver.evaluate_actor_contacts_at_frame(sc, dg, 0, 0.0, 0, shot, {'Alex': arm}, walkable_fn=lambda x, y: 0.0, contact_anchors=anchors)
dist_after = rows_ik[0]['hand_anchor_dist']
assert dist_after < dist_before - 0.3, f'Arm IK did not reach anchor: before={dist_before} after={dist_after}'

# Independent grounding negative control: lift armature +0.85 studs -> error must report ~0.85!
arm.location.z = 0.85
bpy.context.view_layer.update()
dg = bpy.context.evaluated_depsgraph_get()
rows_f = contact_solver.evaluate_actor_contacts_at_frame(sc, dg, 0, 0.0, 0, shot, {'Alex': arm}, walkable_fn=lambda x, y: 0.0)
assert abs(rows_f[0]['planted_signed_dist'] - 0.85) < 0.08, f'Floating detection failed: {rows_f[0]}'

# Reset grounded and test face_vis, eyes_vis, fg_void
arm.location.z = 0.0
bpy.context.view_layer.update()
cd = bpy.data.cameras.new('C')
cam = bpy.data.objects.new('C', cd)
sc.collection.objects.link(cam)
sc.camera = cam
cam.location = Vector((0.0, -7.0, 4.6))
cam.rotation_euler = (Vector((0.0, 0.0, 4.6)) - cam.location).to_track_quat('-Z', 'Y').to_euler()
bpy.context.view_layer.update()
dg = bpy.context.evaluated_depsgraph_get()

fv = camera_truth.evaluate_face_vis(sc, dg, cam, arm, 'Alex')
ev = camera_truth.evaluate_eyes_vis(sc, dg, cam, arm, 'Alex')
fg = camera_truth.evaluate_fg_void(sc, dg, cam, cast_names={'Alex'})
assert fv['face_vis'] >= 0.75, f'Clear front face_vis too low: {fv}'
assert ev['eyes_vis'] >= 0.5 and not ev['own_hair_occluded'], f'Clear eyes failed: {ev}'
assert fg['fg_blocked_frac'] == 0.0, f'Clear fg blocked: {fg}'

# Foot-slide negative control: idle actor translated 1.5 studs in 0.2s -> slide_rate ~ 7.5 studs/s!
r0 = dict(rows_g[0]); r0['frame'] = 0; r0['t'] = 0.0
r1 = dict(rows_g[0]); r1['frame'] = 6; r1['t'] = 0.2
r1['foot_l_xy'] = [r0['foot_l_xy'][0] + 1.5, r0['foot_l_xy'][1]]
r1['foot_r_xy'] = [r0['foot_r_xy'][0] + 1.5, r0['foot_r_xy'][1]]
sl_sum = contact_solver.annotate_foot_slide([r0, r1])
assert sl_sum['max_foot_slide_rate'] > 6.5, f'Foot-slide negative control failed: {sl_sum}'

print('CONTACT_CAMERA_BLENDER_OK ' + json.dumps({'grounded': rows_g[0]['foot_contact_error_z'], 'ik_before': dist_before, 'ik_after': dist_after, 'face_vis': fv['face_vis'], 'slide': sl_sum['max_foot_slide_rate']}))
"""
        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / 'test_cc.py'
            sp.write_text(script, encoding='utf8')
            r = subprocess.run(
                [blender, '-b', '--factory-startup', '--python-exit-code', '1', '-P', str(sp), '--', str(REPO_ROOT)],
                capture_output=True, text=True, timeout=120,
            )
            self.assertEqual(r.returncode, 0, f'Blender contact/camera test failed:\n{r.stdout[-1200:]}\n{r.stderr[-1200:]}')
            self.assertIn('CONTACT_CAMERA_BLENDER_OK', r.stdout)


if __name__ == '__main__':
    unittest.main()

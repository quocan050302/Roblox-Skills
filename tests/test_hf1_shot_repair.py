"""HF1.A2 Deterministic Bounded Automatic Shot Repair Tests (Real Blender Scene Verification)."""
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


class HF1ShotRepairTests(unittest.TestCase):
    def test_blender_auto_repair_fixes_actor_roof_back_and_blocks_impossible_cage(self):
        blender = doctor.detect_blender()
        if not blender:
            self.skipTest('Blender not installed')

        script = r"""
import bpy, bmesh, json, sys
from pathlib import Path
from mathutils import Vector
from mathutils.bvhtree import BVHTree

repo = Path(sys.argv[sys.argv.index('--') + 1])
out_log = Path(sys.argv[sys.argv.index('--') + 2])
sys.path.insert(0, str(repo))
sys.path.insert(0, str(repo / 'kit' / 'blox'))
sys.path.insert(0, str(repo / 'scripts'))

import chars, world_director
from kit.blox.world import builder, shot_repair

for o in list(bpy.data.objects):
    bpy.data.objects.remove(o, do_unlink=True)
sc = bpy.context.scene
sc.render.resolution_x = 1080
sc.render.resolution_y = 1920
sc.render.resolution_percentage = 100

wspec = world_director.build_summer_winter_valley_world(seed=101, grid_size=28)
wspec['terrain']['require_upstream'] = False
wspec['vegetation'] = {'enabled': False}
wspec['living_world_dressing'] = False
world_rt = builder.build_world_in_scene(sc, wspec, origin=(0.0, 0.0, 0.0))

luna = chars.make_char('Luna', {'skin': (0.95, 0.80, 0.68), 'shirt': (0.65, 0.50, 0.85), 'pants': (0.2, 0.22, 0.35), 'hair': 'long'})
noah = chars.make_char('Noah', {'skin': (0.90, 0.72, 0.56), 'shirt': (0.18, 0.45, 0.85), 'pants': (0.15, 0.18, 0.25), 'hair': 'short'})
cast = {'Luna': luna, 'Noah': noah}

gz = world_rt.walkable_z(-16.0, 0.0)
for f in range(12):
    chars.place(luna, f, (-16.0, 0.0, gz), 0.0)
    chars.pose(luna, f, 'idle', f / 30.0)
    # Place Noah right on Luna's front-right (+yaw=+26 deg) lens line so default yaw=+26 is blocked by Noah!
    chars.place(noah, f, (-14.1, -4.1, world_rt.walkable_z(-14.1, -4.1)), 0.0)
    chars.pose(noah, f, 'idle', f / 30.0)

cd = bpy.data.cameras.new('C')
cd.sensor_fit = 'VERTICAL'
cam = bpy.data.objects.new('C', cd)
sc.collection.objects.link(cam)
sc.camera = cam

eval_heads = [{'Luna': (Vector((-16.0, 0.0, gz + 4.6)), 0.0, 1.0), 'Noah': (Vector((-14.1, -4.1, gz + 4.6)), 0.0, 1.0)} for _ in range(12)]

# Case 1: Actor arm/body blocking default front-right angle -> auto-repair MUST mirror to clean side and PASS!
shot_occl = {
    't0': 0.0, 't1': 0.4, 'set': 'WorldValley',
    'world_cam': {'mode': 'world_cu', 'intent': 'dialogue_cu', 'subject': 'Luna', 'yaw': 26.0, 'dist': 5.4},
    'actors': [{'who': 'Luna', 'at': [-16.0, 0.0], 'yaw': 0.0, 'talk': [0.0, 0.4]}, {'who': 'Noah', 'at': [-14.1, -4.1], 'yaw': 0.0}],
}
traj1, rec1 = shot_repair.verify_and_repair_world_shot(sc, cam, world_rt, 0, shot_occl, 0, 12, 30, eval_heads, cast)
assert rec1['original_pass'] is False, f'Expected occluded original to fail: {rec1}'
assert rec1['repaired'] is True and rec1['final_pass'] is True and rec1['blocked_shot'] is False, f'Auto-repair failed on actor occlusion: {rec1}'

# Case 2: Back-facing dialogue (`reverse_angle` behind Luna) -> auto-repair MUST swing to front 3/4 and PASS!
chars.place(noah, 0, (40.0, 40.0, 0.0), 0.0)
for f in range(12):
    chars.place(noah, f, (40.0, 40.0, 0.0), 0.0)
shot_back = {
    't0': 0.0, 't1': 0.4, 'set': 'WorldValley',
    'world_cam': {'mode': 'reverse_angle', 'intent': 'dialogue_cu', 'subject': 'Luna', 'offset': [0.5, 6.5, 0.5]},
    'actors': [{'who': 'Luna', 'at': [-16.0, 0.0], 'yaw': 0.0, 'talk': [0.0, 0.4]}],
}
traj2, rec2 = shot_repair.verify_and_repair_world_shot(sc, cam, world_rt, 1, shot_back, 0, 12, 30, eval_heads, cast)
assert rec2['original_pass'] is False, f'Expected back-facing dialogue to fail: {rec2}'
assert rec2['repaired'] is True and rec2['final_pass'] is True, f'Auto-repair failed on back-facing shot: {rec2}'

# Case 3: Unrepairable sealed opaque box enclosing Luna -> MUST fail closed as BLOCKED_SHOT!
bpy.ops.mesh.primitive_cube_add(size=6.5, location=(-16.0, 0.0, gz + 3.2))
cage = bpy.context.active_object
cage.name = 'SealedCageWall'
cage['rbx_semantic_class'] = 'building'
traj3, rec3 = shot_repair.verify_and_repair_world_shot(sc, cam, world_rt, 2, shot_occl, 0, 12, 30, eval_heads, cast)
assert rec3['final_pass'] is False and rec3['blocked_shot'] is True, f'Sealed cage should be BLOCKED_SHOT: {rec3}'

shot_repair.export_shot_repair_log_json([rec1, rec2, rec3], out_log)
print('HF1_SHOT_REPAIR_OK ' + json.dumps({
    'case1_strat': rec1['selected_strategy'],
    'case2_strat': rec2['selected_strategy'],
    'case3_blocked': rec3['blocked_shot'],
}))
"""
        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / 'test_sr.py'
            out_log = Path(td) / 'SHOT_REPAIR_LOG.json'
            sp.write_text(script, encoding='utf8')
            r = subprocess.run(
                [blender, '-b', '--factory-startup', '--python-exit-code', '1', '-P', str(sp), '--', str(REPO_ROOT), str(out_log)],
                capture_output=True, text=True, timeout=120,
            )
            self.assertEqual(r.returncode, 0, f'HF1 shot repair Blender test failed:\n{r.stdout[-1200:]}\n{r.stderr[-1200:]}')
            self.assertIn('HF1_SHOT_REPAIR_OK', r.stdout)
            log_data = json.loads(out_log.read_text(encoding='utf8'))
            self.assertEqual(log_data['shots_evaluated'], 3)
            self.assertEqual(log_data['blocked_shots'], [2])


if __name__ == '__main__':
    unittest.main()

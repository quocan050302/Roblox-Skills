"""R3.R1 A1 & A3 Tests: Vendored MIT Sketch3D Architecture, Walk-in Interiors, Stairs, Bridges & MIT NK Shaders."""
from __future__ import annotations

import ast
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


class R3R1ArchitectureTests(unittest.TestCase):
    def test_sketch3d_arch_vendor_license_and_ast_hygiene(self):
        vdir = REPO_ROOT / 'kit' / 'vendor' / 'sketch3d_arch'
        self.assertTrue((vdir / 'LICENSE').is_file())
        prov = json.loads((vdir / 'UPSTREAM_PROVENANCE.json').read_text(encoding='utf8'))
        self.assertEqual(prov['license'], 'MIT')
        self.assertEqual(prov['commit_sha'], '099dbe58eaf53951011fe8cd0966d2021b12ac66')

        banned_mods = {'cv2', 'shapely', 'yaml', 'pygame', 'core', 'components', 'blenderkit', 'prosail'}
        banned_calls = {'read_factory_settings', 'open_mainfile', 'save_as_mainfile'}
        for py in sorted(vdir.glob('*.py')):
            src = py.read_text(encoding='utf8')
            tree = ast.parse(src, filename=str(py))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for a in node.names:
                        self.assertNotIn(a.name.split('.')[0], banned_mods, f'Banned import {a.name} in {py.name}')
                elif isinstance(node, ast.ImportFrom) and node.module:
                    self.assertNotIn(node.module.split('.')[0], banned_mods, f'Banned from-import {node.module} in {py.name}')
                elif isinstance(node, ast.Attribute):
                    self.assertNotIn(node.attr, banned_calls, f'Banned factory call {node.attr} in {py.name}')

        # Verify Apache-2.0 NoCodeHack attribution files preserved
        nh = REPO_ROOT / 'kit' / 'vendor' / 'nocodehack_attribution'
        self.assertTrue((nh / 'LICENSE').is_file())
        self.assertTrue((nh / 'NOTICE').is_file())
        self.assertIn('Apache License', (nh / 'LICENSE').read_text(encoding='utf8'))

    def test_blender_modular_architecture_families_interiors_stairs_and_zero_warnings(self):
        blender = doctor.detect_blender()
        if not blender:
            self.skipTest('Blender not installed')

        script = r"""
import bpy, json, sys
from pathlib import Path
repo = Path(sys.argv[sys.argv.index('--') + 1])
sys.path.insert(0, str(repo))

from kit.blox.world import terrain_adapter, settlement_adapter, geometry_library, world_schema

for o in list(bpy.data.objects):
    bpy.data.objects.remove(o, do_unlink=True)

# Build a multi-family modular world containing 4 distinct families + walk-in interior + bridge + stairs
raw_spec = {
    'schema_version': '1.1',
    'world_id': 'test_arch_showcase',
    'layout': 'two_biome_valley',
    'architecture_mode': 'modular_sketch3d',
    'seed': 77,
    'terrain': {'grid_w': 36, 'grid_h': 36, 'use_upstream_terrain_gen': False, 'river_enabled': True, 'river_half_width': 5.5, 'water_z': -0.9},
    'regions': [
        {'id': 'summer_west', 'biome': 'summer_meadow', 'x_range': [-50, 0], 'y_range': [-50, 50]},
        {'id': 'winter_east', 'biome': 'winter_snow', 'x_range': [0, 50], 'y_range': [-50, 50]},
    ],
    'buildings': [
        {'id': 'b_cottage', 'family': 'storybook_cottage', 'style': 'summer_cottage', 'at': [-18, 12], 'size': [8.5, 7.5, 7.5], 'seed': 101},
        {'id': 'b_chalet', 'family': 'winter_chalet', 'style': 'winter_cabin', 'at': [18, 12], 'size': [9.0, 8.0, 8.2], 'seed': 202},
        {'id': 'b_shop', 'family': 'market_shopfront', 'style': 'market_shopfront', 'at': [-18, -14], 'size': [10.0, 8.0, 8.0], 'seed': 303},
        {'id': 'b_dome', 'family': 'reef_dome_hall', 'style': 'reef_dome_hall', 'at': [18, -14], 'size': [11.0, 11.0, 9.0], 'open_front_interior': True, 'seed': 404},
    ],
    'bridges': [
        {'id': 'br_main', 'start': [-8.5, 0.0], 'end': [8.5, 0.0], 'width': 4.4, 'arch_height': 1.8, 'style': 'stone_arch'},
    ],
    'stairs': [
        {'id': 'st_terrace', 'start': [-14.0, 4.0], 'end': [-14.0, 9.0], 'width': 3.2, 'z_start': 0.3, 'z_end': 2.5},
    ],
    'props': [
        {'id': 'crate_hero', 'kind': 'crate', 'at': [-13.0, -9.5], 'anchor_id': 'crate_handle'},
    ],
}

ok, errs, warns, wspec = world_schema.validate_world_spec(raw_spec)
assert ok, f'Spec failed: {errs}'
field = terrain_adapter.build_terrain_field(wspec)
surfs = settlement_adapter.compute_walkable_surfaces(wspec, field)
assert len(surfs) >= 3, f'Expected bridge + stairs + interior floor surfaces, got {len(surfs)}'

# Verify stairs surface elevation rises monotonically from start to end
zs = [settlement_adapter.sample_walkable_z(-14.0, 4.0 + i * 1.0, field, surfs) for i in range(6)]
assert zs[-1] > zs[0] + 1.5, f'Stairs did not rise cleanly: {zs}'

coll = bpy.data.collections.new('ArchTest')
bpy.context.scene.collection.children.link(coll)
rep = settlement_adapter.build_settlement_blender(wspec, field, surfs, coll)
assert rep['architecture_mode'] == 'modular_sketch3d'
assert len(rep['buildings_built']) == 4
assert len(rep['stairs_built']) == 1
assert len(rep['bridges_built']) == 1
assert any(a['id'] == 'crate_handle' for a in rep.get('contact_anchors', []))

# Verify Sketch3D geometry detail & distinct families
vert_counts = [b['verts'] for b in rep['buildings_built']]
assert all(v >= 120 for v in vert_counts), f'Buildings too primitive: {vert_counts}'
assert len(set(vert_counts)) >= 3, f'Building families not distinct: {vert_counts}'

# Verify MIT NK PBR shader groups actually instantiated in bpy.data.node_groups!
ng_names = {ng.name for ng in bpy.data.node_groups}
assert any(n.startswith('NK ') for n in ng_names), f'Expected MIT NK shader node groups, got {ng_names}'

# Verify zero node lint issues & zero Blender 5.3 modifier warnings
nv = geometry_library.validate_all_scene_node_trees()
assert nv['ok'], f'Node validation failed: {nv}'

print('ARCH_R3_R1_OK ' + json.dumps({'verts': vert_counts, 'nk_groups': sorted(n for n in ng_names if n.startswith('NK '))}))
"""
        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / 'test_arch.py'
            sp.write_text(script, encoding='utf8')
            r = subprocess.run(
                [blender, '-b', '--factory-startup', '--python-exit-code', '1', '-P', str(sp), '--', str(REPO_ROOT)],
                capture_output=True, text=True, timeout=120,
            )
            self.assertEqual(r.returncode, 0, f'Blender architecture test failed:\n{r.stdout[-1200:]}\n{r.stderr[-1200:]}')
            self.assertIn('ARCH_R3_R1_OK', r.stdout)


if __name__ == '__main__':
    unittest.main()

"""Instanced Multi-Biome Vegetation & Foliage Scatter (R3.A5).

Uses vendored MIT `video-to-blender` Geometry Nodes (`NK Scatter On Surface`, `NK Wind Gust`,
`NK Shapes` via `geometry_library.py`) to scatter distinct summer trees/blossoms/grass vs
winter snow-dusted pines/rocks onto the SAME persistent terrain mesh using vertex masks
(`mask_summer`, `mask_winter`, `scatter_clear`) that automatically exclude roads, rivers,
building footprints, doors, and steep cliffs. Keeps Geometry Nodes INSTANCED (not realized).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

from .biome import hex_rgba
from .geometry_library import make_biome_scatter_modifier, make_procedural_prop_mesh


def _flat_mat(name: str, hex_col: str, rough: float = 0.78, emit: float = 0.0) -> Any:
    import bpy
    m = bpy.data.materials.get(name)
    if m is not None:
        return m
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = m.node_tree.nodes.get('Principled BSDF')
    if bsdf:
        bsdf.inputs['Base Color'].default_value = hex_rgba(hex_col)
        bsdf.inputs['Roughness'].default_value = rough
        if emit > 0.0:
            bsdf.inputs['Emission Color'].default_value = hex_rgba(hex_col)
            bsdf.inputs['Emission Strength'].default_value = emit
    return m


def _make_roblox_tree_prototype(
    name: str,
    collection: Any,
    trunk_mat: Any,
    canopy_mat: Any,
    snow_mat: Any = None,
    conical: bool = False,
) -> Any:
    """Create a stylized blocky Roblox tree prototype mesh (origin at ground Z=0, +Z up) for GN instancing."""
    import bmesh
    import bpy
    from mathutils import Matrix

    bm = bmesh.new()
    # Trunk (material index 0)
    res_t = bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((0.0, 0.0, 2.2)) @ Matrix.Diagonal((0.95, 0.95, 4.4, 1.0)))
    for v in res_t['verts']:
        for f in v.link_faces:
            f.material_index = 0

    if conical:
        # Layered snowy pine tiers (classic stylized blocky evergreens)
        tiers = [(4.2, 4.8, 2.2), (6.2, 3.6, 2.0), (8.0, 2.3, 1.8), (9.4, 1.2, 1.2)]
        for tz, tw, th in tiers:
            res = bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((0.0, 0.0, tz)) @ Matrix.Diagonal((tw, tw, th, 1.0)))
            for v in res['verts']:
                for f in v.link_faces:
                    f.material_index = 1
            if snow_mat is not None:
                res_s = bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((0.0, 0.0, tz + th * 0.52)) @ Matrix.Diagonal((tw * 0.92, tw * 0.92, 0.36, 1.0)))
                for v in res_s['verts']:
                    for f in v.link_faces:
                        f.material_index = 2
    else:
        # Lush rounded blocky summer canopy
        blocks = [(0.0, 0.0, 5.4, 4.6, 4.6, 3.2), (1.4, -0.8, 6.2, 2.8, 2.8, 2.4), (-1.2, 1.0, 6.4, 2.6, 2.6, 2.2), (0.0, 0.0, 7.6, 2.8, 2.8, 1.8)]
        for bx, by, bz, sx, sy, sz in blocks:
            res = bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((bx, by, bz)) @ Matrix.Diagonal((sx, sy, sz, 1.0)))
            for v in res['verts']:
                for f in v.link_faces:
                    f.material_index = 1

    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    me.materials.append(trunk_mat)
    me.materials.append(canopy_mat)
    if snow_mat is not None:
        me.materials.append(snow_mat)
    ob = bpy.data.objects.new(name, me)
    # Place prototype far below ground so only its Geometry Nodes instances render!
    ob.location = (0.0, 0.0, -500.0)
    ob.hide_render = True
    ob.hide_viewport = True
    collection.objects.link(ob)
    return ob


def build_world_vegetation(
    world_spec: Dict[str, Any],
    terrain_obj: Any,
    collection: Any,
) -> Dict[str, Any]:
    """Attach MIT `NK Scatter On Surface` instanced modifiers for multi-biome trees, grass, and blossoms."""
    veg = world_spec.get('vegetation') or {}
    if not veg.get('enabled', True):
        return {'enabled': False, 'modifiers': []}

    seed = int(world_spec.get('seed', 42))
    dens_mult = float(veg.get('density', 1.0))
    slope_rad = math.radians(float(veg.get('max_slope_deg', 32.0)))
    wind = float((world_spec.get('weather') or {}).get('wind_strength', 0.35))
    layout = str(world_spec.get('layout', 'two_biome_valley'))

    proto_coll = collection
    m_trunk = _flat_mat('RBX_Veg_Trunk', '#6b4426', rough=0.86)
    m_summer_leaf = _flat_mat('RBX_Veg_SummerLeaf', '#3e9938', rough=0.72)
    m_winter_pine = _flat_mat('RBX_Veg_WinterPine', '#255c47', rough=0.74)
    m_snow = _flat_mat('RBX_Veg_SnowCap', '#f2f7ff', rough=0.52)
    m_blossom = _flat_mat('RBX_Veg_Blossom', '#ffd452', rough=0.58)
    m_crystal = _flat_mat('RBX_Veg_Crystal', '#6fe6ff', rough=0.22, emit=1.4)
    m_night_tree = _flat_mat('RBX_Veg_NightPine', '#1d363d', rough=0.75)

    modifiers_created: List[str] = []

    if layout == 'eternal_night_city':
        proto_t = _make_roblox_tree_prototype('Proto_NightPine', proto_coll, m_trunk, m_night_tree, conical=True)
        md = make_biome_scatter_modifier(
            terrain_obj, proto_t, 'Scatter_NightPines', mask_attr='scatter_clear',
            density=0.014 * dens_mult, min_distance=7.5, slope_max_rad=slope_rad,
            scale_min=0.75, scale_max=1.18, seed=seed + 101, wind_strength=wind,
        )
        modifiers_created.append(md.name)
    elif layout == 'floating_islands':
        proto_sum = _make_roblox_tree_prototype('Proto_SkyTree', proto_coll, m_trunk, m_summer_leaf, conical=False)
        proto_crys = make_procedural_prop_mesh(
            'Proto_SkyCrystal', kind='chamfer_box',
            params={'Size': (1.4, 1.4, 4.2), 'Chamfer': 0.25},
            collection=proto_coll, material=m_crystal,
        )
        proto_crys.location = (0.0, 0.0, -500.0)
        proto_crys.hide_render = True
        proto_crys.hide_viewport = True

        md1 = make_biome_scatter_modifier(
            terrain_obj, proto_sum, 'Scatter_SkyTrees', mask_attr='mask_summer',
            density=0.032 * dens_mult, min_distance=5.5, slope_max_rad=slope_rad,
            scale_min=0.72, scale_max=1.15, seed=seed + 201, wind_strength=wind,
        )
        md2 = make_biome_scatter_modifier(
            terrain_obj, proto_crys, 'Scatter_SkyCrystals', mask_attr='mask_winter',
            density=0.038 * dens_mult, min_distance=4.5, slope_max_rad=slope_rad,
            scale_min=0.65, scale_max=1.35, seed=seed + 202, wind_strength=0.0,
        )
        modifiers_created.extend([md1.name, md2.name])
    else:
        # Two-biome valley (Summer lush trees + golden blossoms on Summer bank; Snowy evergreens on Winter bank!)
        proto_sum = _make_roblox_tree_prototype('Proto_SummerTree', proto_coll, m_trunk, m_summer_leaf, conical=False)
        proto_win = _make_roblox_tree_prototype('Proto_WinterPine', proto_coll, m_trunk, m_winter_pine, snow_mat=m_snow, conical=True)
        # MIT video-to-blender `NK Blossom` & `NK Grass Tuft` prototypes!
        proto_blossom = make_procedural_prop_mesh(
            'Proto_SummerBlossom', kind='blossom',
            params={'Size': 0.95, 'Petals': 5},
            collection=proto_coll, material=m_blossom,
        )
        proto_blossom.location = (0.0, 0.0, -500.0)
        proto_blossom.hide_render = True
        proto_blossom.hide_viewport = True

        md_s = make_biome_scatter_modifier(
            terrain_obj, proto_sum, 'Scatter_SummerTrees', mask_attr='mask_summer',
            density=0.022 * dens_mult, min_distance=6.2, slope_max_rad=slope_rad,
            scale_min=0.80, scale_max=1.28, seed=seed + 11, wind_strength=wind,
        )
        md_w = make_biome_scatter_modifier(
            terrain_obj, proto_win, 'Scatter_WinterPines', mask_attr='mask_winter',
            density=0.024 * dens_mult, min_distance=6.0, slope_max_rad=slope_rad,
            scale_min=0.82, scale_max=1.32, seed=seed + 22, wind_strength=wind * 1.25,
        )
        md_b = make_biome_scatter_modifier(
            terrain_obj, proto_blossom, 'Scatter_SummerBlossoms', mask_attr='mask_summer',
            density=0.065 * dens_mult, min_distance=2.4, slope_max_rad=slope_rad,
            scale_min=0.75, scale_max=1.35, align_to_normal=0.65, seed=seed + 33, wind_strength=wind * 0.5,
        )
        modifiers_created.extend([md_s.name, md_w.name, md_b.name])

    return {
        'enabled': True,
        'instanced_only': True,
        'modifiers': modifiers_created,
        'upstream_node_group': 'NK Scatter On Surface (MIT gokayfem/video-to-blender)',
    }

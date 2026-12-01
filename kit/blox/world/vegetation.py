"""Instanced Multi-Biome Vegetation, Grass, Thawing Pine Snowcaps & Coral Scatter (R3.A5 / R3.R1 / HF1.A6).

Uses vendored MIT `video-to-blender` Geometry Nodes (`NK Scatter On Surface`, `NK Wind Gust`,
`NK Foliage Mound`, `NK Grass Tuft`, `NK Blossom`, `NK Root Tip Gradient` via `geometry_library.py`)
to scatter biome-appropriate flora onto the SAME persistent terrain mesh using vertex masks.
HF1.A6: Winter pine snowcaps (`RBX_Veg_SnowCap`) carry a dynamic `ctl_snowcap_thaw` shader node
so when `bloom_wave` / `snow_melt` fires, winter trees genuinely shed their white snowcaps into
lush sunlit pine foliage!
"""
from __future__ import annotations

import math
from typing import Any, Dict, List

from .biome import hex_rgba
from .geometry_library import (
    make_biome_scatter_modifier,
    make_procedural_prop_mesh,
    make_root_tip_grass_material,
)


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


def _make_thawing_snowcap_mat(name: str = 'RBX_Veg_SnowCap') -> Any:
    """Dynamic pine snowcap material blending snowy white -> lush sunlit green via `ctl_snowcap_thaw` (HF1.A6)."""
    import bpy
    m = bpy.data.materials.get(name)
    if m is None:
        m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    N, L = nt.nodes.new, nt.links.new
    out = N('ShaderNodeOutputMaterial'); out.location = (520, 0)
    bsdf = N('ShaderNodeBsdfPrincipled'); bsdf.location = (240, 0)
    L(bsdf.outputs['BSDF'], out.inputs['Surface'])
    ctl = N('ShaderNodeValue'); ctl.name = 'ctl_snowcap_thaw'; ctl.label = 'ctl_snowcap_thaw'
    ctl.outputs[0].default_value = 0.0; ctl.location = (-280, 0)
    mx = N('ShaderNodeMix'); mx.data_type = 'RGBA'; mx.location = (-20, 80)
    mx.inputs['A'].default_value = hex_rgba('#f2f7ff')  # winter snow
    mx.inputs['B'].default_value = hex_rgba('#3b9b36')  # thawed lush green foliage
    L(ctl.outputs[0], mx.inputs['Factor'])
    L(mx.outputs['Result'], bsdf.inputs['Base Color'])
    mr = N('ShaderNodeMapRange'); mr.location = (-20, -140)
    mr.inputs['To Min'].default_value = 0.52; mr.inputs['To Max'].default_value = 0.74
    L(ctl.outputs[0], mr.inputs['Value'])
    L(mr.outputs['Result'], bsdf.inputs['Roughness'])
    return m


def _hide_proto(ob: Any) -> Any:
    ob.location = (0.0, 0.0, -500.0)
    ob.hide_render = True
    ob.hide_viewport = True
    return ob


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
    res_t = bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((0.0, 0.0, 2.2)) @ Matrix.Diagonal((0.95, 0.95, 4.4, 1.0)))
    for v in res_t['verts']:
        for f in v.link_faces:
            f.material_index = 0

    if conical:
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
    collection.objects.link(ob)
    return _hide_proto(ob)


def _make_coral_stalk_prototype(name: str, collection: Any, mat_a: Any, mat_b: Any) -> Any:
    """Create a vibrant stylized coral cluster prototype for underwater reef habitats."""
    import bmesh
    import bpy
    from mathutils import Matrix

    bm = bmesh.new()
    stalks = [
        (0.0, 0.0, 1.6, 0.65, 0.65, 3.2, 0),
        (0.7, 0.3, 1.2, 0.50, 0.50, 2.4, 1),
        (-0.6, 0.4, 1.0, 0.48, 0.48, 2.0, 0),
        (0.2, -0.6, 0.9, 0.55, 0.55, 1.8, 1),
        (0.0, 0.0, 3.1, 1.50, 0.70, 0.55, 1),
    ]
    for x, y, z, sx, sy, sz, mi in stalks:
        res = bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((x, y, z)) @ Matrix.Diagonal((sx, sy, sz, 1.0)))
        for v in res['verts']:
            for f in v.link_faces:
                f.material_index = mi
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    me.materials.append(mat_a)
    me.materials.append(mat_b)
    ob = bpy.data.objects.new(name, me)
    collection.objects.link(ob)
    return _hide_proto(ob)


def build_world_vegetation(
    world_spec: Dict[str, Any],
    terrain_obj: Any,
    collection: Any,
) -> Dict[str, Any]:
    """Attach MIT `NK Scatter On Surface` instanced modifiers for trees, grass tufts, shrubs, blossoms, or coral."""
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
    m_summer_leaf = _flat_mat('RBX_Veg_SummerLeaf', '#3b9b36', rough=0.72)
    m_winter_pine = _flat_mat('RBX_Veg_WinterPine', '#245c48', rough=0.74)
    m_snow = _make_thawing_snowcap_mat('RBX_Veg_SnowCap')
    m_blossom = _flat_mat('RBX_Veg_Blossom', '#ffd452', rough=0.56)
    m_crystal = _flat_mat('RBX_Veg_Crystal', '#6fe6ff', rough=0.22, emit=1.4)
    m_night_tree = _flat_mat('RBX_Veg_NightPine', '#1d363d', rough=0.75)
    m_grass = make_root_tip_grass_material('RBX_Veg_GrassGradient', '#2d6a22', '#90d848', roughness=0.58)
    m_bush = _flat_mat('RBX_Veg_FoliageMound', '#469e3d', rough=0.74)

    modifiers_created: List[str] = []

    if layout == 'underwater_habitat':
        m_coral_pink = _flat_mat('RBX_Veg_CoralPink', '#ff6e78', rough=0.52, emit=0.25)
        m_coral_amber = _flat_mat('RBX_Veg_CoralAmber', '#ffaa44', rough=0.50, emit=0.20)
        m_coral_violet = _flat_mat('RBX_Veg_CoralViolet', '#b668ff', rough=0.48, emit=0.28)
        m_kelp = make_root_tip_grass_material('RBX_Veg_KelpGradient', '#145c52', '#4be2be', roughness=0.45)

        proto_coral = _make_coral_stalk_prototype('Proto_ReefCoral', proto_coll, m_coral_pink, m_coral_amber)
        proto_coral_v = _make_coral_stalk_prototype('Proto_ReefCoralViolet', proto_coll, m_coral_violet, m_coral_pink)
        proto_kelp = _hide_proto(make_procedural_prop_mesh(
            'Proto_ReefKelp', kind='grass_tuft',
            params={'Height': 3.8, 'Blades': 7, 'Spread': 0.62},
            collection=proto_coll, material=m_kelp,
        ))
        md_c = make_biome_scatter_modifier(
            terrain_obj, proto_coral, 'Scatter_ReefCorals', mask_attr='mask_summer',
            density=0.042 * dens_mult, min_distance=4.2, slope_max_rad=slope_rad,
            scale_min=0.80, scale_max=1.45, seed=seed + 401, wind_strength=0.15,
        )
        md_cv = make_biome_scatter_modifier(
            terrain_obj, proto_coral_v, 'Scatter_ReefCoralsViolet', mask_attr='mask_summer',
            density=0.025 * dens_mult, min_distance=5.2, slope_max_rad=slope_rad,
            scale_min=0.75, scale_max=1.30, seed=seed + 403, wind_strength=0.12,
        )
        md_k = make_biome_scatter_modifier(
            terrain_obj, proto_kelp, 'Scatter_ReefKelp', mask_attr='mask_summer',
            density=0.064 * dens_mult, min_distance=2.8, slope_max_rad=slope_rad,
            scale_min=0.85, scale_max=1.50, seed=seed + 402, wind_strength=0.60,
        )
        modifiers_created.extend([md_c.name, md_cv.name, md_k.name])

    elif layout == 'urban_street_block':
        proto_bush = _hide_proto(make_procedural_prop_mesh(
            'Proto_UrbanShrub', kind='foliage_mound',
            params={'Radius': 1.15, 'Lobes': 4},
            collection=proto_coll, material=m_bush,
        ))
        proto_tree = _make_roblox_tree_prototype('Proto_UrbanTree', proto_coll, m_trunk, m_summer_leaf, conical=False)
        md_u1 = make_biome_scatter_modifier(
            terrain_obj, proto_tree, 'Scatter_UrbanTrees', mask_attr='scatter_clear',
            density=0.012 * dens_mult, min_distance=9.0, slope_max_rad=slope_rad,
            scale_min=0.78, scale_max=1.12, seed=seed + 501, wind_strength=wind * 0.7,
        )
        md_u2 = make_biome_scatter_modifier(
            terrain_obj, proto_bush, 'Scatter_UrbanShrubs', mask_attr='scatter_clear',
            density=0.028 * dens_mult, min_distance=4.2, slope_max_rad=slope_rad,
            scale_min=0.72, scale_max=1.12, seed=seed + 502, wind_strength=wind * 0.4,
        )
        modifiers_created.extend([md_u1.name, md_u2.name])

    elif layout == 'eternal_night_city':
        proto_t = _make_roblox_tree_prototype('Proto_NightPine', proto_coll, m_trunk, m_night_tree, conical=True)
        md = make_biome_scatter_modifier(
            terrain_obj, proto_t, 'Scatter_NightPines', mask_attr='scatter_clear',
            density=0.016 * dens_mult, min_distance=7.2, slope_max_rad=slope_rad,
            scale_min=0.75, scale_max=1.18, seed=seed + 101, wind_strength=wind,
        )
        modifiers_created.append(md.name)

    elif layout == 'floating_islands':
        proto_sum = _make_roblox_tree_prototype('Proto_SkyTree', proto_coll, m_trunk, m_summer_leaf, conical=False)
        proto_crys = _hide_proto(make_procedural_prop_mesh(
            'Proto_SkyCrystal', kind='chamfer_box',
            params={'Size': (1.4, 1.4, 4.2), 'Chamfer': 0.25},
            collection=proto_coll, material=m_crystal,
        ))
        proto_grass = _hide_proto(make_procedural_prop_mesh(
            'Proto_SkyGrass', kind='grass_tuft',
            params={'Height': 1.05, 'Blades': 6, 'Spread': 0.45},
            collection=proto_coll, material=m_grass,
        ))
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
        md3 = make_biome_scatter_modifier(
            terrain_obj, proto_grass, 'Scatter_SkyGrass', mask_attr='mask_summer',
            density=0.075 * dens_mult, min_distance=2.2, slope_max_rad=slope_rad,
            scale_min=0.75, scale_max=1.25, align_to_normal=0.5, seed=seed + 203, wind_strength=wind,
        )
        modifiers_created.extend([md1.name, md2.name, md3.name])

    else:
        proto_sum = _make_roblox_tree_prototype('Proto_SummerTree', proto_coll, m_trunk, m_summer_leaf, conical=False)
        proto_win = _make_roblox_tree_prototype('Proto_WinterPine', proto_coll, m_trunk, m_winter_pine, snow_mat=m_snow, conical=True)
        proto_blossom = _hide_proto(make_procedural_prop_mesh(
            'Proto_SummerBlossom', kind='blossom',
            params={'Size': 0.95, 'Petals': 5},
            collection=proto_coll, material=m_blossom,
        ))
        proto_grass = _hide_proto(make_procedural_prop_mesh(
            'Proto_SummerGrass', kind='grass_tuft',
            params={'Height': 1.15, 'Blades': 6, 'Spread': 0.5},
            collection=proto_coll, material=m_grass,
        ))
        proto_mound = _hide_proto(make_procedural_prop_mesh(
            'Proto_SummerBush', kind='foliage_mound',
            params={'Radius': 1.25, 'Lobes': 4},
            collection=proto_coll, material=m_bush,
        ))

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
            density=0.055 * dens_mult, min_distance=2.6, slope_max_rad=slope_rad,
            scale_min=0.75, scale_max=1.35, align_to_normal=0.65, seed=seed + 33, wind_strength=wind * 0.5,
        )
        md_g = make_biome_scatter_modifier(
            terrain_obj, proto_grass, 'Scatter_SummerGrass', mask_attr='mask_summer',
            density=0.075 * dens_mult, min_distance=2.2, slope_max_rad=slope_rad,
            scale_min=0.75, scale_max=1.30, align_to_normal=0.55, seed=seed + 44, wind_strength=wind * 0.85,
        )
        md_m = make_biome_scatter_modifier(
            terrain_obj, proto_mound, 'Scatter_SummerBushes', mask_attr='mask_summer',
            density=0.015 * dens_mult, min_distance=5.8, slope_max_rad=slope_rad,
            scale_min=0.75, scale_max=1.20, seed=seed + 55, wind_strength=wind * 0.35,
        )
        modifiers_created.extend([md_s.name, md_w.name, md_b.name, md_g.name, md_m.name])

    return {
        'enabled': True,
        'instanced_only': True,
        'modifiers': modifiers_created,
        'upstream_node_group': 'NK Scatter On Surface + NK Grass Tuft + NK Foliage Mound + NK Root Tip Gradient (MIT gokayfem/video-to-blender)',
    }

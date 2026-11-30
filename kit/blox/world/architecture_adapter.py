"""R3.R1 Advanced Modular Architecture, Interior & Street Adapter (A1 + A3).

Directly reuses vendored MIT upstream modules:
  - `kit/vendor/sketch3d_arch/{arch_core, arch_elems, house_geom, house_build, bridges_stairs}`
    (alexderbin/sketch3d-blender, commit 099dbe58 — boolean-free real recessed windows/doors,
    straight-skeleton pitched/hipped roofs with eaves, jetties, half-timbering, balconies,
    chimneys, vaulted stone skybridges, adaptive-tread street stairs)
  - `kit/vendor/procedural_nodes/library/materials.py`
    (gokayfem/video-to-blender, commit bfeca3ff — MIT `NK Stucco`, `NK Stone`, `NK Terracotta`,
    `NK Wood Grain`, `NK Stripes`, `NK Glow Glass`)

Zero factory resets (`read_factory_settings` never called), zero cv2/shapely/yaml dependencies,
and full semantic ID tagging (`rbx_region_id`, `rbx_semantic_class`, `rbx_building_id`) for
strict A7 Visual Truth verification.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from .biome import hex_rgba
from .terrain_adapter import TerrainField


def _ensure_procedural_nodes_path() -> None:
    pn = str(REPO_ROOT / 'kit' / 'vendor' / 'procedural_nodes')
    if pn not in sys.path:
        sys.path.insert(0, pn)


def _srgb_to_lin_rgb(c: Tuple[float, float, float]) -> Tuple[float, float, float]:
    def _l(v: float) -> float:
        return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4
    return (_l(c[0]), _l(c[1]), _l(c[2]))


def _build_role_pbr_materials(world_spec: Dict[str, Any]) -> Dict[str, Any]:
    """Build reusable MIT `video-to-blender` shader materials for Sketch3D architectural roles."""
    import bpy
    _ensure_procedural_nodes_path()
    from library import materials as nk_mat

    layout = str(world_spec.get('layout', 'two_biome_valley'))
    base_glow = 6.5 if layout == 'eternal_night_city' else (4.2 if layout == 'underwater_habitat' else 2.6)

    def _vertex_tinted_nk(name: str, grp_fn, scale: float, extra_inputs: Dict[str, Any], mix_col_attr: bool = True) -> Any:
        m = bpy.data.materials.get(name)
        if m is not None:
            return m
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        nt = m.node_tree
        nt.nodes.clear()
        N, L = nt.nodes.new, nt.links.new
        out = N('ShaderNodeOutputMaterial')
        out.location = (700, 0)
        bsdf = N('ShaderNodeBsdfPrincipled')
        bsdf.location = (420, 0)
        L(bsdf.outputs['BSDF'], out.inputs['Surface'])

        tc = N('ShaderNodeTexCoord')
        tc.location = (-680, 120)
        grp = N('ShaderNodeGroup')
        grp.node_tree = grp_fn()
        grp.location = (-260, 120)
        if 'Vector' in grp.inputs:
            L(tc.outputs['Object'], grp.inputs['Vector'])
        if 'Scale' in grp.inputs:
            grp.inputs['Scale'].default_value = float(scale)
        for k, v in extra_inputs.items():
            if k in grp.inputs:
                grp.inputs[k].default_value = v

        if mix_col_attr and 'Color' in grp.outputs:
            vc = N('ShaderNodeVertexColor')
            vc.layer_name = 'Col'
            vc.location = (-260, 340)
            mix = N('ShaderNodeMix')
            mix.data_type = 'RGBA'
            mix.blend_type = 'MULTIPLY'
            mix.location = (120, 180)
            mix.inputs['Factor'].default_value = 0.88
            L(vc.outputs['Color'], mix.inputs['A'])
            L(grp.outputs['Color'], mix.inputs['B'])
            # Brighten slightly after multiply so rich stylized colors pop cleanly in EEVEE
            hue = N('ShaderNodeHueSaturation')
            hue.location = (260, 180)
            hue.inputs['Value'].default_value = 1.45
            hue.inputs['Saturation'].default_value = 1.08
            L(mix.outputs['Result'], hue.inputs['Color'])
            L(hue.outputs['Color'], bsdf.inputs['Base Color'])
        elif 'Color' in grp.outputs:
            L(grp.outputs['Color'], bsdf.inputs['Base Color'])

        if 'Roughness' in grp.outputs:
            L(grp.outputs['Roughness'], bsdf.inputs['Roughness'])
        if 'Normal' in grp.outputs:
            L(grp.outputs['Normal'], bsdf.inputs['Normal'])
        return m

    mats: Dict[str, Any] = {}
    mats['wall'] = _vertex_tinted_nk(
        'RBX_Arch_NKStucco', nk_mat.stucco, scale=0.35,
        extra_inputs={'Color': (0.94, 0.92, 0.88, 1.0), 'Mottle': 0.16, 'Grime': 0.35, 'Grime Height': 1.4, 'Bump': 0.14, 'Use Local': 0.0},
    )
    mats['finish'] = _vertex_tinted_nk(
        'RBX_Arch_NKStone', nk_mat.stone, scale=0.45,
        extra_inputs={'Color': (0.85, 0.85, 0.85, 1.0), 'Stone Scale': 2.6, 'Variation': 0.25, 'Edge Wear': 0.4, 'Bump': 0.28, 'Use Local': 0.0},
    )
    mats['roof_warm'] = _vertex_tinted_nk(
        'RBX_Arch_NKTerracotta', nk_mat.terracotta, scale=0.55,
        extra_inputs={'Color': (0.92, 0.86, 0.82, 1.0), 'Dark Color': (0.65, 0.52, 0.45, 1.0), 'Bloom': 0.18, 'Bump': 0.22},
    )
    mats['wood'] = _vertex_tinted_nk(
        'RBX_Arch_NKWood', nk_mat.wood_grain, scale=0.55,
        extra_inputs={'Light Color': (0.92, 0.82, 0.72, 1.0), 'Dark Color': (0.58, 0.46, 0.36, 1.0), 'Ring Scale': 14.0, 'Bump': 0.16, 'Use Local': 0.0},
    )
    mats['stripes'] = _vertex_tinted_nk(
        'RBX_Arch_NKStripes', nk_mat.stripes, scale=0.65,
        extra_inputs={'Color A': hex_rgba('#c93d2b'), 'Color B': hex_rgba('#f5eedc'), 'Width': 0.55, 'Weave': 0.18},
        mix_col_attr=False,
    )
    # Dedicated standalone MIT NK materials (mix_col_attr=False) for bridges, stairs, cobble roads & props
    mats['bridge_wood'] = _vertex_tinted_nk(
        'RBX_Arch_NKBridgeWood', nk_mat.wood_grain, scale=0.65,
        extra_inputs={'Light Color': hex_rgba('#b07544'), 'Dark Color': hex_rgba('#754724'), 'Ring Scale': 12.0, 'Bump': 0.18, 'Use Local': 0.0},
        mix_col_attr=False,
    )
    mats['bridge_rail'] = _vertex_tinted_nk(
        'RBX_Arch_NKBridgeRail', nk_mat.wood_grain, scale=0.75,
        extra_inputs={'Light Color': hex_rgba('#7a4b28'), 'Dark Color': hex_rgba('#4d2e17'), 'Ring Scale': 14.0, 'Bump': 0.16, 'Use Local': 0.0},
        mix_col_attr=False,
    )
    mats['pier_stone'] = _vertex_tinted_nk(
        'RBX_Arch_NKPierStone', nk_mat.stone, scale=0.48,
        extra_inputs={'Color': hex_rgba('#9c9b95'), 'Stone Scale': 2.4, 'Variation': 0.22, 'Edge Wear': 0.35, 'Bump': 0.26, 'Use Local': 0.0},
        mix_col_attr=False,
    )
    mats['road_cobble'] = _vertex_tinted_nk(
        'RBX_Arch_NKRoadCobble', nk_mat.stone, scale=0.55,
        extra_inputs={'Color': hex_rgba('#b5a48b'), 'Stone Scale': 3.2, 'Variation': 0.24, 'Edge Wear': 0.30, 'Bump': 0.20, 'Use Local': 0.0},
        mix_col_attr=False,
    )

    # Snow-capped winter roof shader: blends crisp slate roof with thick snow accumulation on upward slopes + ctl_snow_shift!
    m_wr = bpy.data.materials.get('RBX_Arch_WinterRoofSnow')
    if m_wr is None:
        m_wr = bpy.data.materials.new('RBX_Arch_WinterRoofSnow')
        m_wr.use_nodes = True
        nt = m_wr.node_tree
        nt.nodes.clear()
        N, L = nt.nodes.new, nt.links.new
        out = N('ShaderNodeOutputMaterial'); out.location = (740, 0)
        bsdf = N('ShaderNodeBsdfPrincipled'); bsdf.location = (460, 0)
        L(bsdf.outputs['BSDF'], out.inputs['Surface'])
        geom = N('ShaderNodeNewGeometry'); geom.location = (-560, 140)
        sep = N('ShaderNodeSeparateXYZ'); sep.location = (-360, 140)
        L(geom.outputs['Normal'], sep.inputs['Vector'])
        mr = N('ShaderNodeMapRange'); mr.location = (-140, 140)
        mr.inputs['From Min'].default_value = 0.42
        mr.inputs['From Max'].default_value = 0.72
        mr.clamp = True
        L(sep.outputs['Z'], mr.inputs['Value'])
        ctl_s = N('ShaderNodeValue'); ctl_s.name = 'ctl_roof_snow'; ctl_s.outputs[0].default_value = 0.0
        ctl_s.location = (-140, -80)
        add_s = N('ShaderNodeMath'); add_s.operation = 'ADD'; add_s.use_clamp = True; add_s.location = (60, 100)
        L(mr.outputs['Result'], add_s.inputs[0]); L(ctl_s.outputs[0], add_s.inputs[1])
        mix_c = N('ShaderNodeMix'); mix_c.data_type = 'RGBA'; mix_c.location = (240, 140)
        mix_c.inputs['A'].default_value = hex_rgba('#344257')
        mix_c.inputs['B'].default_value = hex_rgba('#f3f8ff')
        L(add_s.outputs[0], mix_c.inputs['Factor'])
        L(mix_c.outputs['Result'], bsdf.inputs['Base Color'])
        bsdf.inputs['Roughness'].default_value = 0.56
    mats['roof_winter'] = m_wr

    # Glass / Warm Interior Glow driven by MIT `NK Glow Glass` + `ctl_lantern_glow`!
    m_gl = bpy.data.materials.get('RBX_WorldLanternEmit')
    if m_gl is None:
        m_gl = bpy.data.materials.new('RBX_WorldLanternEmit')
    m_gl.use_nodes = True
    nt = m_gl.node_tree
    nt.nodes.clear()
    N, L = nt.nodes.new, nt.links.new
    out = N('ShaderNodeOutputMaterial'); out.location = (640, 0)
    bsdf = N('ShaderNodeBsdfPrincipled'); bsdf.location = (340, 0)
    L(bsdf.outputs['BSDF'], out.inputs['Surface'])
    gg = N('ShaderNodeGroup')
    gg.node_tree = nk_mat.glow_glass()
    gg.location = (-60, 80)
    gg.inputs['Core Color'].default_value = hex_rgba('#ffd685')
    gg.inputs['Rim Color'].default_value = hex_rgba('#d47f2a')
    gg.inputs['Glass Color'].default_value = hex_rgba('#ffcf78')
    gg.inputs['Rim'].default_value = 0.65
    val = N('ShaderNodeValue')
    val.name = 'ctl_lantern_glow'
    val.label = 'ctl_lantern_glow'
    val.outputs[0].default_value = float(base_glow)
    val.location = (-300, -40)
    L(val.outputs[0], gg.inputs['Strength'])
    L(gg.outputs['Color'], bsdf.inputs['Base Color'])
    L(gg.outputs['Roughness'], bsdf.inputs['Roughness'])
    L(gg.outputs['Emission'], bsdf.inputs['Emission Color'])
    L(gg.outputs['Emission Strength'], bsdf.inputs['Emission Strength'])
    mats['glass'] = m_gl

    # Metal, Opening recess, Reef glass dome
    def _simple_mat(name: str, hex_c: str, rough: float = 0.5, metal: float = 0.0, alpha: float = 1.0, emit: float = 0.0) -> Any:
        m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
        m.use_nodes = True
        bs = m.node_tree.nodes.get('Principled BSDF')
        if bs:
            bs.inputs['Base Color'].default_value = hex_rgba(hex_c)
            bs.inputs['Roughness'].default_value = rough
            bs.inputs['Metallic'].default_value = metal
            if emit > 0.0:
                bs.inputs['Emission Color'].default_value = hex_rgba(hex_c)
                bs.inputs['Emission Strength'].default_value = emit
            if alpha < 1.0:
                bs.inputs['Alpha'].default_value = alpha
                try:
                    m.surface_render_method = 'BLENDED'
                except Exception:
                    pass
        return m

    mats['metal'] = _simple_mat('RBX_Arch_Iron', '#2c313b', rough=0.40, metal=0.78)
    mats['opening'] = _simple_mat('RBX_Arch_Opening', '#1b1d24', rough=0.92)
    mats['reef_glass'] = _simple_mat('RBX_Arch_ReefGlass', '#7ce8ff', rough=0.12, alpha=0.42, emit=0.55)
    mats['coral'] = _simple_mat('RBX_Arch_Coral', '#e86f5c', rough=0.72)
    mats['floor'] = mats['wood']
    return mats


def _assign_sketch3d_role_materials(ob: Any, mats: Dict[str, Any], is_winter: bool = False) -> None:
    """Map Sketch3D's `sk_role` face attribute cleanly onto MIT `video-to-blender` PBR material slots."""
    me = ob.data
    slot_order = [
        mats['wall'],                                    # 0 wall
        mats['finish'],                                  # 1 finish / plinth / chimney
        mats['roof_winter'] if is_winter else mats['roof_warm'],  # 2 roof
        mats['wood'],                                    # 3 wood / beams / doors / shutters
        mats['metal'],                                   # 4 metal / railings
        mats['glass'],                                   # 5 glass / warm lit windows
        mats['finish'],                                  # 6 mortar
        mats['finish'],                                  # 7 rubble
        mats['floor'],                                   # 8 floor
        mats['opening'],                                 # 9 deep recessed opening
        mats['reef_glass'],                              # 10 water/glass dome
    ]
    me.materials.clear()
    for m in slot_order:
        me.materials.append(m)
    role_attr = me.attributes.get('sk_role')
    if role_attr is not None:
        roles = np.zeros(len(me.polygons), dtype=np.int32)
        role_attr.data.foreach_get('value', roles)
        clipped = np.clip(roles, 0, len(slot_order) - 1)
        me.polygons.foreach_set('material_index', clipped.tolist())


def _rot_footprint(cx: float, cy: float, sx: float, sy: float, yaw_deg: float) -> List[List[float]]:
    """Return CCW 2D footprint vertices around (cx, cy) with edge 0 facing -Y (front street)."""
    hx, hy = sx * 0.5, sy * 0.5
    ang = math.radians(yaw_deg)
    ca, sa = math.cos(ang), math.sin(ang)
    local = [(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)]
    return [[cx + lx * ca - ly * sa, cy + lx * sa + ly * ca] for lx, ly in local]


def _family_program(
    bld: Dict[str, Any],
    idx: int,
    bx: float,
    by: float,
    gz: float,
    bw: float,
    world_seed: int,
    layout: str,
) -> Tuple[Dict[str, Any], str, bool]:
    """Translate a declarative R3.R1 building spec into a genuine Sketch3D `house_build.house()` program."""
    fam = str(bld.get('family') or bld.get('style') or (
        'night_sanctum' if layout == 'eternal_night_city'
        else ('reef_dome_hall' if layout == 'underwater_habitat'
              else ('market_shopfront' if layout == 'urban_street_block'
                    else ('winter_chalet' if bw >= 0.5 else 'storybook_cottage')))
    )).lower()

    sx, sy, sz_h = [float(v) for v in bld.get('size', [8.4, 7.2, 6.8])]
    yaw = float(bld.get('yaw', 0.0))
    seed = int(bld.get('seed', world_seed * 37 + idx * 19 + 7))
    F = _rot_footprint(bx, by, sx, sy, yaw)

    is_winter = ('winter' in fam) or bool(bld.get('snow_roof')) or (layout in ('two_biome_valley', 'floating_islands') and bw >= 0.5 and 'summer' not in fam)
    is_night = ('night' in fam) or (layout == 'eternal_night_city')

    # Coherent stylized Roblox-meets-storybook palettes per family
    if is_night:
        col = {
            'wall': [0.28, 0.32, 0.42], 'plinth': [0.20, 0.23, 0.30], 'roof': [0.18, 0.21, 0.28],
            'wood': [0.24, 0.18, 0.14], 'glass': [1.0, 0.82, 0.44], 'metal': [0.18, 0.20, 0.24], 'finish': [0.26, 0.30, 0.38],
        }
        floors = int(bld.get('floors', 3 if sz_h >= 11.0 else 2))
        roof_kind = str(bld.get('roof_kind', 'hip' if floors >= 3 else 'gable'))
        pitch, ov = 46.0, 0.55
        fach, jetty, balcony, shop = False, 0.15, None, None
    elif 'market' in fam or 'shop' in fam:
        col = {
            'wall': [0.92, 0.85, 0.72], 'plinth': [0.54, 0.50, 0.46], 'roof': [0.72, 0.30, 0.20],
            'wood': [0.36, 0.22, 0.14], 'glass': [0.96, 0.86, 0.62], 'metal': [0.22, 0.24, 0.28], 'finish': [0.68, 0.62, 0.54],
        }
        floors = int(bld.get('floors', 2))
        roof_kind = str(bld.get('roof_kind', 'gable'))
        pitch, ov = 32.0, 0.55
        fach, jetty = True, 0.28
        balcony = {'floor': 1, 'd': 1.05} if bld.get('balcony', True) else None
        shop = {'bay': 2.6, 'w': 1.75, 'h': 2.35, 'kind': 'round'}
    elif 'reef' in fam or 'school' in fam:
        col = {
            'wall': [0.80, 0.88, 0.92], 'plinth': [0.38, 0.48, 0.56], 'roof': [0.22, 0.52, 0.66],
            'wood': [0.32, 0.44, 0.52], 'glass': [0.98, 0.88, 0.62], 'metal': [0.28, 0.38, 0.46], 'finish': [0.52, 0.64, 0.72],
        }
        floors = int(bld.get('floors', 2))
        roof_kind = str(bld.get('roof_kind', 'hip'))
        pitch, ov = 28.0, 0.45
        fach, jetty, balcony, shop = False, 0.0, None, None
    elif 'sky' in fam or 'observatory' in fam:
        col = {
            'wall': [0.82, 0.88, 0.94] if is_winter else [0.88, 0.84, 0.74],
            'plinth': [0.46, 0.50, 0.56], 'roof': [0.24, 0.44, 0.64] if is_winter else [0.34, 0.56, 0.40],
            'wood': [0.32, 0.22, 0.14], 'glass': [0.95, 0.90, 0.64], 'metal': [0.26, 0.30, 0.38], 'finish': [0.62, 0.66, 0.72],
        }
        floors = int(bld.get('floors', 2))
        roof_kind = str(bld.get('roof_kind', 'hip'))
        pitch, ov = 44.0, 0.68
        fach, jetty = True, 0.24
        balcony = {'floor': 1, 'd': 1.0}
        shop = None
    elif is_winter:
        col = {
            'wall': [0.76, 0.82, 0.89], 'plinth': [0.42, 0.46, 0.54], 'roof': [0.24, 0.30, 0.42],
            'wood': [0.30, 0.20, 0.13], 'glass': [1.0, 0.82, 0.46], 'metal': [0.22, 0.24, 0.28], 'finish': [0.56, 0.62, 0.70],
        }
        floors = int(bld.get('floors', 2))
        roof_kind = str(bld.get('roof_kind', 'gable'))
        pitch, ov = 42.0, 0.82
        fach, jetty = True, 0.22
        balcony = {'floor': 1, 'd': 0.95} if (idx % 2 == 0) else None
        shop = None
    else:
        # Storybook summer cottage
        col = {
            'wall': [0.93, 0.86, 0.74], 'plinth': [0.52, 0.48, 0.44], 'roof': [0.74, 0.30, 0.20],
            'wood': [0.36, 0.22, 0.13], 'glass': [1.0, 0.86, 0.54], 'metal': [0.24, 0.25, 0.28], 'finish': [0.70, 0.62, 0.52],
        }
        floors = int(bld.get('floors', 2))
        roof_kind = str(bld.get('roof_kind', 'gable'))
        pitch, ov = 38.0, 0.65
        fach, jetty = True, 0.26
        balcony = {'floor': 1, 'd': 0.95} if (idx % 2 == 1) else None
        shop = {'bay': 2.8, 'w': 1.65, 'h': 2.25, 'kind': 'round'} if (idx == 0) else None

    h0 = max(2.8, min(4.2, sz_h / max(floors, 1) * 1.12))
    fh = max(2.4, min(3.4, (sz_h - h0) / max(floors - 1, 1))) if floors > 1 else 2.8
    eaves = [True, False, True, False] if roof_kind == 'gable' else [True, True, True, True]

    prog = {
        'id': idx + 1,
        'seed': seed,
        'kind': fam,
        'z0': float(gz + 0.18),
        'zb': float(gz - 1.4),
        'floors': floors,
        'h0': h0,
        'fh': fh,
        't': 0.42,
        'F': F,
        'edge': ['street', 'court', 'court', 'court'],
        'front': 0,
        'door_edge': 0,
        'roof': {'kind': roof_kind, 'pitch': pitch, 'ov': ov, 'eaves': eaves},
        'win': {'bay': 2.35, 'w': 1.05, 'h': 1.35, 'sill': 0.88, 'kind': 'round' if is_night else 'rect'},
        'door': {'w': 1.45, 'h': 2.45, 'kind': 'round'},
        'shop': bld.get('shop', shop),
        'fach': bld.get('fach', fach),
        'jetty': float(bld.get('jetty', jetty)),
        'balcony': bld.get('balcony', balcony),
        'chimney': bool(bld.get('chimney', not ('reef' in fam))),
        'col': col,
    }
    return prog, fam, is_winter


def _region_id_at(world_spec: Dict[str, Any], x: float, y: float) -> str:
    """Resolve most-specific region ID (polygon regions take priority over broad bounding boxes)."""
    regs = list(world_spec.get('regions') or [])
    # Pass 1: specific polygon regions (last-declared wins, matching TerrainField.sample_region_id)
    for reg in reversed(regs):
        if reg.get('polygon'):
            rid = str(reg.get('id') or '')
            pts = reg['polygon']
            inside = False
            j = len(pts) - 1
            for i in range(len(pts)):
                xi, yi = float(pts[i][0]), float(pts[i][1])
                xj, yj = float(pts[j][0]), float(pts[j][1])
                if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / max(yj - yi, 1e-9) + xi):
                    inside = not inside
                j = i
            if inside:
                return rid
    # Pass 2: rectangular regions (narrower / later-declared wins)
    for reg in reversed(regs):
        if not reg.get('polygon'):
            rid = str(reg.get('id') or '')
            xr = reg.get('x_range', [-999, 999])
            yr = reg.get('y_range', [-999, 999])
            if float(xr[0]) <= x <= float(xr[1]) and float(yr[0]) <= y <= float(yr[1]):
                return rid
    return 'default'


def build_modular_settlement_blender(
    world_spec: Dict[str, Any],
    field: TerrainField,
    surfaces: List[Any],
    collection: Any,
    origin: Tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> Dict[str, Any]:
    """Build real MIT Sketch3D modular architecture, vaulted bridges, stairs, curbed roads & furnished interiors."""
    import bmesh
    import bpy
    from mathutils import Matrix

    from kit.vendor.sketch3d_arch import arch_core as BA
    from kit.vendor.sketch3d_arch import arch_elems as AE
    from kit.vendor.sketch3d_arch import bridges_stairs as BS
    from kit.vendor.sketch3d_arch import house_build as HB

    ox, oy, oz = origin
    sc = bpy.context.scene
    BA.SCENE[0] = sc
    mats = _build_role_pbr_materials(world_spec)
    layout = str(world_spec.get('layout', 'two_biome_valley'))
    world_seed = int(world_spec.get('seed', 42))

    report: Dict[str, Any] = {
        'architecture_mode': 'modular_sketch3d',
        'upstream_architecture': 'alexderbin/sketch3d-blender@099dbe58 (MIT) + gokayfem/video-to-blender@bfeca3ff (MIT)',
        'bridges_built': [],
        'stairs_built': [],
        'buildings_built': [],
        'interiors_built': [],
        'paths_built': [],
        'props_built': [],
        'lantern_lights': [],
        'doors': [],
        'total_arch_verts': 0,
        'total_arch_faces': 0,
    }

    def _box(bm: Any, center: Tuple[float, float, float], size: Tuple[float, float, float], rot_z: float = 0.0) -> None:
        m = Matrix.Translation(center) @ Matrix.Rotation(rot_z, 4, 'Z') @ Matrix.Diagonal((size[0], size[1], size[2], 1.0))
        bmesh.ops.create_cube(bm, size=1.0, matrix=m)

    def _link_bm(bm: Any, name: str, mat: Any, sem_cls: str, reg_id: str = 'shared', bevel: float = 0.03) -> Any:
        me = bpy.data.meshes.new(name)
        bm.to_mesh(me)
        bm.free()
        if mat is not None:
            me.materials.append(mat)
        ob = bpy.data.objects.new(name, me)
        ob['rbx_semantic_class'] = sem_cls
        ob['rbx_region_id'] = reg_id
        collection.objects.link(ob)
        if bevel > 0.0:
            md = ob.modifiers.new('Bevel', 'BEVEL')
            md.width = bevel
            md.segments = 1
            md.limit_method = 'ANGLE'
        report['total_arch_verts'] += len(me.vertices)
        report['total_arch_faces'] += len(me.polygons)
        return ob

    # 1. Bridges: Arched Walkable Bridges combining Sketch3D vaulted piers/abutments + timber/stone deck & contact rails!
    surf_by_id = {s.surface_id: s for s in surfaces if s.kind == 'bridge'}
    K_stone = {
        'STONE': BA.rc((0.56, 0.54, 0.50), 'finish'),
        'STONE_D': BA.rc((0.42, 0.40, 0.38), 'finish'),
        'ROOF': BA.rc((0.30, 0.34, 0.42), 'roof'),
        'HOLE': BA.rc((0.08, 0.08, 0.10), 'opening'),
    }
    for i, br in enumerate(world_spec.get('bridges') or []):
        bid = str(br.get('id') or f'bridge_{i}')
        surf = surf_by_id.get(bid)
        if surf is None:
            continue
        ang = math.atan2(surf.dy, surf.dx)
        n_planks = max(10, int(round(surf.length / 0.80)))
        bm_deck = bmesh.new()
        bm_rail = bmesh.new()
        bm_pier = bmesh.new()

        # Continuous arched walkable deck slab (exact top at oz + pz(u), zero seam gaps for shoes or raycasts!)
        n_arc = max(16, int(round(surf.length / 0.75)))
        hw_d = surf.width * 0.5
        thick_d = 0.36
        ring_prev = None
        for k in range(n_arc + 1):
            u = k / float(n_arc)
            px = surf.x0 + surf.dx * u
            py = surf.y0 + surf.dy * u
            pz = surf.z_start + (surf.z_end - surf.z_start) * u + surf.arch_height * math.sin(math.pi * u)
            lx, ly = ox + px - surf.nx * hw_d, oy + py - surf.ny * hw_d
            rx, ry = ox + px + surf.nx * hw_d, oy + py + surf.ny * hw_d
            v_tl = bm_deck.verts.new((lx, ly, oz + pz))
            v_tr = bm_deck.verts.new((rx, ry, oz + pz))
            v_br = bm_deck.verts.new((rx, ry, oz + pz - thick_d))
            v_bl = bm_deck.verts.new((lx, ly, oz + pz - thick_d))
            ring_cur = (v_tl, v_tr, v_br, v_bl)
            if ring_prev is not None:
                p_tl, p_tr, p_br, p_bl = ring_prev
                bm_deck.faces.new((p_tl, v_tl, v_tr, p_tr))  # top walkable surface (+Z normal)
                bm_deck.faces.new((p_bl, p_br, v_br, v_bl))  # underside (-Z normal)
                bm_deck.faces.new((p_tl, p_bl, v_bl, v_tl))  # left side
                bm_deck.faces.new((p_tr, v_tr, v_br, p_br))  # right side
            else:
                bm_deck.faces.new((v_tl, v_tr, v_br, v_bl))  # start cap
            if k == n_arc:
                bm_deck.faces.new((v_tl, v_bl, v_br, v_tr))  # end cap
            ring_prev = ring_cur
            if k % 3 == 0 or k == n_arc:
                for side in (-1.0, 1.0):
                    rx_p = px + surf.nx * side * (surf.width * 0.5 - 0.18)
                    ry_p = py + surf.ny * side * (surf.width * 0.5 - 0.18)
                    _box(bm_rail, (ox + rx_p, oy + ry_p, oz + pz + 0.88), (0.30, 0.30, 1.80), rot_z=ang)
        n_segs = 12
        for k in range(n_segs):
            um = (k + 0.5) / n_segs
            px = surf.x0 + surf.dx * um
            py = surf.y0 + surf.dy * um
            pz = surf.z_start + (surf.z_end - surf.z_start) * um + surf.arch_height * math.sin(math.pi * um)
            seg_l = surf.length / n_segs + 0.12
            for side in (-1.0, 1.0):
                rx = px + surf.nx * side * (surf.width * 0.5 - 0.18)
                ry = py + surf.ny * side * (surf.width * 0.5 - 0.18)
                _box(bm_rail, (ox + rx, oy + ry, oz + pz + 1.65), (seg_l, 0.24, 0.24), rot_z=ang)
                _box(bm_rail, (ox + rx, oy + ry, oz + pz + 0.95), (seg_l, 0.18, 0.18), rot_z=ang)

        # Sketch3D MIT vaulted under-arch + stone piers tucked strictly beneath the walkable deck
        if br.get('vaulted_stone', True):
            acc_v = BA.Acc()
            z_vault_top = min(surf.z_start, surf.z_end) - 1.22
            AE.skybridge(
                acc_v,
                (ox + surf.x0, oy + surf.y0),
                (ox + surf.x1, oy + surf.y1),
                oz + z_vault_top,
                surf.width + 0.65,
                K_stone,
                pointed=(layout == 'floating_islands'),
            )
            ob_v = acc_v.obj(f'BridgeVault_{bid}', collection)
            _assign_sketch3d_role_materials(ob_v, mats, is_winter=False)
            ob_v['rbx_semantic_class'] = 'bridge'
            ob_v['rbx_region_id'] = 'bridge_crossing'
            report['total_arch_verts'] += len(ob_v.data.vertices)
            report['total_arch_faces'] += len(ob_v.data.polygons)

        for u_pier in (0.04, 0.33, 0.67, 0.96):
            px = surf.x0 + surf.dx * u_pier
            py = surf.y0 + surf.dy * u_pier
            pz_top = surf.z_start + (surf.z_end - surf.z_start) * u_pier + surf.arch_height * math.sin(math.pi * u_pier) - 0.36
            gz = field.sample_z(px, py)
            pz_bot = min(gz - 2.0, pz_top - 4.0)
            h_p = max(1.0, pz_top - pz_bot)
            _box(bm_pier, (ox + px, oy + py, oz + pz_bot + h_p * 0.5), (1.45, surf.width + 0.55, h_p), rot_z=ang)

        bmesh.ops.recalc_face_normals(bm_deck, faces=bm_deck.faces)
        _link_bm(bm_deck, f'BridgeDeck_{bid}', mats['bridge_wood'], 'bridge', 'bridge_crossing', bevel=0.0)
        _link_bm(bm_rail, f'BridgeRail_{bid}', mats['bridge_rail'], 'bridge_rail', 'bridge_crossing', bevel=0.02)
        _link_bm(bm_pier, f'BridgePier_{bid}', mats['pier_stone'], 'bridge', 'bridge_crossing', bevel=0.04)
        report['bridges_built'].append({
            'id': bid, 'start': [surf.x0, surf.y0, round(surf.z_start, 3)],
            'end': [surf.x1, surf.y1, round(surf.z_end, 3)], 'length': round(surf.length, 2), 'width': surf.width,
        })

    # 2. Adaptive-Tread Ground-Following Stairs via MIT Sketch3D `BS.stairs()`
    stairs_cfg = list(world_spec.get('stairs') or [])
    if stairs_cfg:
        edges_st = []
        for si, st in enumerate(stairs_cfg):
            p0, p1 = st['start'], st['end']
            span = math.hypot(float(p1[0]) - float(p0[0]), float(p1[1]) - float(p0[1]))
            edges_st.append({
                'pts': [[ox + float(p0[0]), oy + float(p0[1])], [ox + float(p1[0]), oy + float(p1[1])]],
                'w': float(st.get('width', 3.4)),
                'stairs': [[0.0, span]],
            })
        class _TerrainRel:
            def height(self, x, y):
                xa = np.atleast_1d(np.asarray(x, float))
                ya = np.atleast_1d(np.asarray(y, float))
                return np.array([oz + field.sample_z(float(xx - ox), float(yy - oy)) for xx, yy in zip(xa, ya)], dtype=float)
        ob_st = BS.stairs({'streets': {'edges': edges_st}}, _TerrainRel(), rise=0.35)
        if ob_st is not None:
            # Move into world collection
            for c_old in list(ob_st.users_collection):
                c_old.objects.unlink(ob_st)
            collection.objects.link(ob_st)
            _assign_sketch3d_role_materials(ob_st, mats, is_winter=False)
            ob_st['rbx_semantic_class'] = 'stairs'
            ob_st['rbx_region_id'] = 'shared'
            report['total_arch_verts'] += len(ob_st.data.vertices)
            report['total_arch_faces'] += len(ob_st.data.polygons)
            report['stairs_built'].append({'count': len(stairs_cfg), 'faces': len(ob_st.data.polygons)})

    # 3. Curbed Cobblestone Roads & Sidewalk Verges (following terrain cleanly with raised stone curbs!)
    for i, pth in enumerate(world_spec.get('paths') or []):
        pid = str(pth.get('id') or f'path_{i}')
        pts = pth.get('points') or []
        pw = float(pth.get('width', 3.4))
        curbs = bool(pth.get('curbs', layout in ('urban_street_block', 'two_biome_valley', 'eternal_night_city')))
        bm_road = bmesh.new()
        bm_curb = bmesh.new()
        segs = 0
        for a, b in zip(pts[:-1], pts[1:]):
            ax, ay, bx, by = float(a[0]), float(a[1]), float(b[0]), float(b[1])
            seg_len = math.hypot(bx - ax, by - ay)
            if seg_len < 0.2:
                continue
            ang = math.atan2(by - ay, bx - ax)
            nx_, ny_ = -math.sin(ang), math.cos(ang)
            n_sub = max(2, int(round(seg_len / 1.4)))
            for k in range(n_sub):
                u = (k + 0.5) / n_sub
                px, py = ax + (bx - ax) * u, ay + (by - ay) * u
                if any(s.sample_if_on(px, py, margin=-0.3) is not None for s in surf_by_id.values()):
                    continue
                pz = field.sample_z(px, py)
                _box(bm_road, (ox + px, oy + py, oz + pz - 0.11), (seg_len / n_sub + 0.14, pw, 0.24), rot_z=ang)
                if curbs:
                    for side in (-1.0, 1.0):
                        cx = px + nx_ * side * (pw * 0.5 + 0.32)
                        cy = py + ny_ * side * (pw * 0.5 + 0.32)
                        _box(bm_curb, (ox + cx, oy + cy, oz + pz + 0.04), (seg_len / n_sub + 0.06, 0.36, 0.24), rot_z=ang)
                segs += 1
        if len(bm_road.verts):
            _link_bm(bm_road, f'RoadCobble_{pid}', mats['road_cobble'], 'road', 'shared', bevel=0.02)
        else:
            bm_road.free()
        if len(bm_curb.verts):
            _link_bm(bm_curb, f'RoadCurb_{pid}', mats['pier_stone'], 'road_curb', 'shared', bevel=0.02)
        else:
            bm_curb.free()
        report['paths_built'].append({'id': pid, 'segments': segs, 'curbs': curbs})

    # 4. Modular Stylized Buildings via REAL MIT Sketch3D `house_build.house()` + `arch_core` portals/domes!
    for i, bld in enumerate(world_spec.get('buildings') or []):
        bid = str(bld.get('id') or f'bldg_{i}')
        bx, by = float(bld['at'][0]), float(bld['at'][1])
        sx, sy, sz_h = [float(v) for v in bld.get('size', [8.4, 7.2, 6.8])]
        yaw_deg = float(bld.get('yaw', 0.0))
        yaw_rad = math.radians(yaw_deg)
        gz = field.sample_z(bx, by)
        bw = field.sample_biome_winter(bx, by)
        reg_id = _region_id_at(world_spec, bx, by)
        prog, fam, is_winter = _family_program(bld, i, ox + bx, oy + by, oz + gz, bw, world_seed, layout)

        if bld.get('open_front') or bld.get('open_door'):
            # Walk-in open-front modular hall using Sketch3D `arch_core.wall_panel` + `roof_gable` (real arched doorway & window recesses!)
            acc = BA.Acc()
            wt = 0.52
            c_rot, s_rot = math.cos(yaw_rad), math.sin(yaw_rad)
            def _wp(lx: float, ly: float) -> Tuple[float, float]:
                return (ox + bx + lx * c_rot - ly * s_rot, oy + by + lx * s_rot + ly * c_rot)

            c_wall = BA.rc(tuple(prog['col']['wall']), 'wall')
            c_roof = BA.rc(tuple(prog['col']['roof']), 'roof')
            c_wood = BA.rc(tuple(prog['col']['wood']), 'wood')
            c_fin = BA.rc(tuple(prog['col']['plinth']), 'finish')
            c_gl = BA.rc(tuple(prog['col']['glass']), 'glass')

            # Back wall with glowing recessed windows
            p_bl, p_br = _wp(-sx * 0.5, sy * 0.5), _wp(sx * 0.5, sy * 0.5)
            p_fl, p_fr = _wp(-sx * 0.5, -sy * 0.5), _wp(sx * 0.5, -sy * 0.5)
            z_lo, z_hi = oz + gz - 1.2, oz + gz + sz_h
            # Back, Left, Right walls via Sketch3D wall_panel with real through-window openings!
            BA.wall_panel(acc, p_br, p_bl, z_lo, z_hi, wt,
                          [(sx * 0.28, oz + gz + 2.6, 1.5, 1.6, 'round'), (sx * 0.72, oz + gz + 2.6, 1.5, 1.6, 'round')], c_wall)
            BA.wall_panel(acc, p_bl, p_fl, z_lo, z_hi, wt,
                          [(sy * 0.5, oz + gz + 2.6, 1.6, 1.6, 'round')], c_wall)
            BA.wall_panel(acc, p_fr, p_br, z_lo, z_hi, wt,
                          [(sy * 0.5, oz + gz + 2.6, 1.6, 1.6, 'round')], c_wall)
            # Front wall with REAL wide arched open doorway (4.6 wide x 6.2 high!) so character & camera pass cleanly!
            BA.wall_panel(acc, p_fl, p_fr, z_lo, z_hi, wt,
                          [(sx * 0.5, oz + gz + 0.1, min(4.6, sx * 0.48), min(6.2, sz_h - 1.6), 'round')], c_wall)
            # Pitched gable roof or glass reef dome
            if 'reef' in fam or str(bld.get('roof_kind')) == 'dome':
                BA.lathe(
                    acc,
                    (ox + bx, oy + by),
                    BA.dome_profile('hemi', max(sx, sy) * 0.54, min(sx, sy) * 0.36),
                    z_hi - 0.1,
                    BA.rc((0.45, 0.88, 1.0), 'water'),
                    n=20,
                )
            else:
                BA.roof_gable(acc, _wp(-sx * 0.5, 0.0), _wp(sx * 0.5, 0.0), sy * 0.5, z_hi - 0.1, 30.0, c_roof)
            # Glowing hearth/altar or classroom whiteboard lantern inside back wall
            acc.box(_wp(0.0, sy * 0.30), (c_rot, s_rot), 2.4, 1.2, oz + gz + 0.4, oz + gz + 2.8, c_gl)
            # Threshold step & foundation plinth
            acc.box((ox + bx, oy + by), (c_rot, s_rot), sx + 0.6, sy + 0.6, oz + gz - 1.2, oz + gz + 0.16, c_fin)
            ob_b = acc.obj(f'BldgArch_{bid}', collection)
            _assign_sketch3d_role_materials(ob_b, mats, is_winter=is_winter)
        else:
            # Full MIT Sketch3D `house_build.house()` — recessed glazed windows, mullions, doors, jetties, balconies, gables, chimneys!
            acc = BA.Acc()
            HB.house(acc, prog)
            ob_b = acc.obj(f'BldgArch_{bid}', collection)
            _assign_sketch3d_role_materials(ob_b, mats, is_winter=is_winter)

            # Striped shop awning via MIT `NK Stripes` when building is a market_shopfront!
            if 'market' in fam or 'shop' in fam:
                bm_aw = bmesh.new()
                c_rot, s_rot = math.cos(yaw_rad), math.sin(yaw_rad)
                ax_ = ox + bx + (0.0 * c_rot - (-sy * 0.5 - 1.1) * s_rot)
                ay_ = oy + by + (0.0 * s_rot + (-sy * 0.5 - 1.1) * c_rot)
                m_aw = Matrix.Translation((ax_, ay_, oz + gz + 3.05)) @ Matrix.Rotation(yaw_rad, 4, 'Z') @ Matrix.Rotation(math.radians(18.0), 4, 'X') @ Matrix.Diagonal((sx * 0.82, 2.1, 0.14, 1.0))
                bmesh.ops.create_cube(bm_aw, size=1.0, matrix=m_aw)
                _link_bm(bm_aw, f'Awning_{bid}', mats['stripes'], 'building_awning', reg_id, bevel=0.01)

        ob_b['rbx_semantic_class'] = 'building'
        ob_b['rbx_building_id'] = bid
        ob_b['rbx_building_family'] = fam
        ob_b['rbx_region_id'] = reg_id
        report['total_arch_verts'] += len(ob_b.data.vertices)
        report['total_arch_faces'] += len(ob_b.data.polygons)

        c_rot, s_rot = math.cos(yaw_rad), math.sin(yaw_rad)
        door_x = bx - (-sy * 0.5 - 0.6) * s_rot
        door_y = by + (-sy * 0.5 - 0.6) * c_rot
        report['doors'].append({'building_id': bid, 'pos': [round(door_x, 2), round(door_y, 2), round(gz, 2)]})
        report['buildings_built'].append({
            'id': bid, 'family': fam, 'at': [bx, by, round(gz, 3)], 'size': [sx, sy, sz_h],
            'verts': len(ob_b.data.vertices), 'faces': len(ob_b.data.polygons), 'open_front': bool(bld.get('open_front') or bld.get('open_door')),
            'region_id': reg_id,
        })

    # 5. Furnished Walk-In Interiors (floors, desks/counters/benches, warm interior lights)
    for i, inter in enumerate(world_spec.get('interiors') or []):
        iid = str(inter.get('id') or f'interior_{i}')
        ix, iy = float(inter['at'][0]), float(inter['at'][1])
        sx, sy, sz_h = [float(v) for v in inter.get('size', [10.4, 9.0, 8.0])]
        fz = float(inter.get('floor_z', field.sample_z(ix, iy) + 0.16))
        reg_id = _region_id_at(world_spec, ix, iy)
        bm_fl = bmesh.new()
        _box(bm_fl, (ox + ix, oy + iy, oz + fz - 0.16), (sx, sy, 0.32))
        # Furnished interior desks / workbenches / tables flanking the center walkway
        for fx_off in (-sx * 0.30, sx * 0.30):
            _box(bm_fl, (ox + ix + fx_off, oy + iy + 0.8, oz + fz + 1.05), (2.2, 1.4, 0.18))
            for lx_ in (-0.9, 0.9):
                for ly_ in (-0.55, 0.55):
                    _box(bm_fl, (ox + ix + fx_off + lx_, oy + iy + 0.8 + ly_, oz + fz + 0.50), (0.16, 0.16, 1.0))
        _link_bm(bm_fl, f'InteriorFurnished_{iid}', mats['bridge_wood'], 'interior', reg_id, bevel=0.02)

        ld = bpy.data.lights.new(f'InteriorLight_{iid}', 'POINT')
        ld.color = (1.0, 0.84, 0.56)
        ld.energy = 3400.0
        ld.shadow_soft_size = 1.4
        lo = bpy.data.objects.new(f'InteriorLight_{iid}', ld)
        lo.location = (ox + ix, oy + iy - 0.6, oz + fz + sz_h - 1.6)
        collection.objects.link(lo)
        report['lantern_lights'].append(lo.name)
        report['interiors_built'].append({'id': iid, 'at': [ix, iy, round(fz, 3)], 'region_id': reg_id})

    # 6. Declarative Interactive Props (crates, coral pillars, street stalls, pedestals, market counters)
    for i, pr in enumerate(world_spec.get('props') or []):
        pid = str(pr.get('id') or f'prop_{i}')
        px, py = float(pr['at'][0]), float(pr['at'][1])
        pz = field.sample_z(px, py) + float(pr.get('z_offset', 0.0))
        kind = str(pr.get('kind', 'crate'))
        reg_id = _region_id_at(world_spec, px, py)
        bm_p = bmesh.new()
        if kind == 'coral_cluster':
            for dx, dy, hh, rr in ((0.0, 0.0, 2.8, 0.9), (0.9, 0.5, 2.0, 0.7), (-0.8, 0.4, 1.6, 0.65)):
                _box(bm_p, (ox + px + dx, oy + py + dy, oz + pz + hh * 0.5), (rr, rr, hh))
            _link_bm(bm_p, f'Prop_{pid}', mats['coral'], 'prop', reg_id, bevel=0.08)
        elif kind == 'pedestal':
            _box(bm_p, (ox + px, oy + py, oz + pz + 1.1), (1.4, 1.4, 2.2))
            _link_bm(bm_p, f'Prop_{pid}', mats['pier_stone'], 'prop', reg_id, bevel=0.04)
        else:
            # Market crate / barrel / wooden supply box
            _box(bm_p, (ox + px, oy + py, oz + pz + 0.75), (1.5, 1.5, 1.5))
            _link_bm(bm_p, f'Prop_{pid}', mats['bridge_wood'], 'prop', reg_id, bevel=0.04)
        report['props_built'].append({'id': pid, 'kind': kind, 'at': [px, py, round(pz, 3)]})
        if pr.get('anchor_id'):
            report.setdefault('contact_anchors', []).append({
                'id': str(pr['anchor_id']),
                'at': [ox + px, oy + py, oz + pz + 1.5],
                'kind': kind,
            })

    # 7. Street Lanterns (with MIT `NK Glow Glass` dynamic emission + warm point lights)
    lantern_spots = list(world_spec.get('lanterns') or [])
    if not lantern_spots:
        for br in world_spec.get('bridges') or []:
            s0, s1 = br.get('start', [-8, 0]), br.get('end', [8, 0])
            lantern_spots.append([float(s0[0]) - 1.2, float(s0[1]) + 2.8])
            lantern_spots.append([float(s1[0]) + 1.2, float(s1[1]) + 2.8])
    for li, lpt in enumerate(lantern_spots[:12]):
        lx, ly = float(lpt[0]), float(lpt[1])
        lz = field.sample_z(lx, ly)
        reg_id = _region_id_at(world_spec, lx, ly)
        bm_p = bmesh.new()
        bm_g = bmesh.new()
        _box(bm_p, (ox + lx, oy + ly, oz + lz + 2.6), (0.28, 0.28, 5.2))
        _box(bm_p, (ox + lx, oy + ly, oz + lz + 5.4), (0.98, 0.98, 0.26))
        _box(bm_g, (ox + lx, oy + ly, oz + lz + 4.9), (0.64, 0.64, 0.78))
        _link_bm(bm_p, f'LanternPost_{li}', mats['metal'], 'lantern', reg_id, bevel=0.02)
        _link_bm(bm_g, f'LanternBulb_{li}', mats['glass'], 'lantern_glow', reg_id, bevel=0.02)
        if li < 6:
            ld = bpy.data.lights.new(f'WorldLanternLight_{li}', 'POINT')
            ld.color = (1.0, 0.78, 0.44)
            ld.energy = 1800.0 if layout == 'eternal_night_city' else 420.0
            ld.shadow_soft_size = 0.65
            lo = bpy.data.objects.new(f'WorldLanternLight_{li}', ld)
            lo.location = (ox + lx, oy + ly, oz + lz + 4.8)
            collection.objects.link(lo)
            report['lantern_lights'].append(lo.name)

    BA.SCENE[0] = None
    return report


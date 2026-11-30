"""Analytic Water Shader & CIE Optical River/Underwater Surface Builder (R3.A5 / R3.R1.A4).

Integrates vendored MIT `kit.vendor.sketch3d_arch.water_optics` (from `alexderbin/sketch3d-blender`
@ `099dbe58`) for physically grounded CIE RGB water absorption & IOR presets across rivers,
canals, coastal bays, and submerged underwater ceilings. Zero fluid simulation overhead.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

from kit.vendor.sketch3d_arch import water_optics as WO
from .biome import hex_rgba
from .terrain_adapter import TerrainField


def _optical_water_rgba(world_spec: Dict[str, Any], wcfg: Dict[str, Any]) -> Tuple[Tuple[float, float, float, float], float, str]:
    layout = str(world_spec.get('layout', 'two_biome_valley'))
    default_preset = {
        'eternal_night_city': 'north_sea',
        'underwater_habitat': 'lagoon',
        'two_biome_valley': 'mountain_lake',
    }.get(layout, 'coastal')
    preset_name = str(wcfg.get('optics_preset') or default_preset)
    if preset_name not in WO.PRESETS:
        preset_name = default_preset
    p = WO.PRESETS[preset_name]
    try:
        r, g, b = WO.water_rgb(p, depth=float(wcfg.get('optical_depth', 2.4)))
        # Lift luminance gracefully for stylized cartoon clarity while keeping CIE hue ratios
        mx = max(r, g, b, 1e-4)
        boost = min(0.78 / mx, 3.2) if layout != 'eternal_night_city' else min(0.46 / mx, 2.2)
        rgba = (min(1.0, max(0.03, r * boost)), min(1.0, max(0.06, g * boost)), min(1.0, max(0.10, b * boost)), 1.0)
        ior = float(WO.ior(salinity=float(p.get('salinity', 0.0))))
        return rgba, ior, preset_name
    except Exception:
        base_hex = '#1c5a82' if layout == 'eternal_night_city' else '#2a9fd6'
        return hex_rgba(base_hex), 1.333, 'fallback'


def build_world_water(
    world_spec: Dict[str, Any],
    field: TerrainField,
    collection: Any,
    origin: Tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> Optional[Dict[str, Any]]:
    """Create analytic river/canal or underwater surface canopy & dynamic flow/caustic nodes."""
    wcfg = world_spec.get('water') or {}
    if not wcfg.get('enabled', False):
        return None

    import bmesh
    import bpy

    ox, oy, oz = origin
    terr = world_spec.get('terrain') or {}
    bounds = world_spec.get('bounds') or {'x': [-60.0, 60.0], 'y': [-60.0, 60.0]}
    layout = str(world_spec.get('layout', 'two_biome_valley'))
    mode = str(wcfg.get('mode') or ('underwater_canopy' if layout == 'underwater_habitat' else 'river'))
    water_z = float(wcfg.get('water_z', 24.0 if mode == 'underwater_canopy' else terr.get('water_z', -0.9)))

    bm = bmesh.new()
    if mode == 'underwater_canopy':
        # Rippling overhead sea surface far above reef floor so upward/wide shots see ocean light shafts
        x0, x1 = float(bounds['x'][0]), float(bounds['x'][1])
        y0, y1 = float(bounds['y'][0]), float(bounds['y'][1])
        nx_seg, ny_seg = 16, 16
        grid = []
        for iy in range(ny_seg + 1):
            y = y0 + (y1 - y0) * (iy / float(ny_seg))
            row = []
            for ix in range(nx_seg + 1):
                x = x0 + (x1 - x0) * (ix / float(nx_seg))
                row.append(bm.verts.new((ox + x, oy + y, oz + water_z)))
            grid.append(row)
        for iy in range(ny_seg):
            for ix in range(nx_seg):
                bm.faces.new((grid[iy][ix], grid[iy][ix + 1], grid[iy + 1][ix + 1], grid[iy + 1][ix]))
    else:
        rhw = float(terr.get('river_half_width', 6.5)) + 3.2
        y0, y1 = float(bounds['y'][0]), float(bounds['y'][1])
        ny_seg = 48
        nx_seg = 8
        grid = []
        for iy in range(ny_seg + 1):
            y = y0 + (y1 - y0) * (iy / float(ny_seg))
            rcx = field.river_center_x(y)
            row = []
            for ix in range(nx_seg + 1):
                x = rcx - rhw + (2.0 * rhw) * (ix / float(nx_seg))
                row.append(bm.verts.new((ox + x, oy + y, oz + water_z)))
            grid.append(row)
        for iy in range(ny_seg):
            for ix in range(nx_seg):
                bm.faces.new((grid[iy][ix], grid[iy][ix + 1], grid[iy + 1][ix + 1], grid[iy + 1][ix]))

    me = bpy.data.meshes.new('WorldWaterMesh')
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True

    rgba, ior_val, preset_name = _optical_water_rgba(world_spec, wcfg)
    mat = bpy.data.materials.get('RBX_WorldWaterMat') or bpy.data.materials.new('RBX_WorldWaterMat')
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    N, L = nt.nodes.new, nt.links.new

    out = N('ShaderNodeOutputMaterial')
    out.location = (640, 0)
    bsdf = N('ShaderNodeBsdfPrincipled')
    bsdf.location = (340, 0)
    bsdf.inputs['Base Color'].default_value = rgba
    bsdf.inputs['Roughness'].default_value = 0.08 if mode != 'underwater_canopy' else 0.14
    if 'IOR' in bsdf.inputs:
        bsdf.inputs['IOR'].default_value = ior_val
    if 'Specular IOR Level' in bsdf.inputs:
        bsdf.inputs['Specular IOR Level'].default_value = 0.85
    if 'Coat Weight' in bsdf.inputs:
        bsdf.inputs['Coat Weight'].default_value = 0.65
    bsdf.inputs['Alpha'].default_value = 0.84 if mode != 'underwater_canopy' else 0.42
    if mode == 'underwater_canopy' and 'Emission Color' in bsdf.inputs and 'Emission Strength' in bsdf.inputs:
        bsdf.inputs['Emission Color'].default_value = hex_rgba('#64e2f5')
        ctl_c = N('ShaderNodeValue')
        ctl_c.name = 'ctl_caustic_strength'
        ctl_c.label = 'ctl_caustic_strength'
        ctl_c.outputs[0].default_value = 0.65
        ctl_c.location = (60, 220)
        L(ctl_c.outputs[0], bsdf.inputs['Emission Strength'])
    try:
        mat.surface_render_method = 'BLENDED'
    except Exception:
        pass
    L(bsdf.outputs['BSDF'], out.inputs['Surface'])

    tc = N('ShaderNodeTexCoord')
    tc.location = (-600, 0)
    flow_val = N('ShaderNodeValue')
    flow_val.name = 'ctl_water_flow'
    flow_val.label = 'ctl_water_flow'
    flow_val.outputs[0].default_value = 0.0
    flow_val.location = (-600, -180)

    comb = N('ShaderNodeCombineXYZ')
    comb.location = (-400, -180)
    L(flow_val.outputs[0], comb.inputs['Y'])

    vadd = N('ShaderNodeVectorMath')
    vadd.operation = 'ADD'
    vadd.location = (-220, 0)
    L(tc.outputs['Object'], vadd.inputs[0])
    L(comb.outputs['Vector'], vadd.inputs[1])

    nz = N('ShaderNodeTexNoise')
    nz.location = (-40, 0)
    nz.inputs['Scale'].default_value = 0.35
    nz.inputs['Detail'].default_value = 4.0
    L(vadd.outputs['Vector'], nz.inputs['Vector'])

    bump = N('ShaderNodeBump')
    bump.location = (140, -100)
    bump.inputs['Strength'].default_value = 0.22
    bump.inputs['Distance'].default_value = 0.14
    L(nz.outputs['Fac'], bump.inputs['Height'])
    L(bump.outputs['Normal'], bsdf.inputs['Normal'])

    me.materials.append(mat)
    ob = bpy.data.objects.new('WorldWater', me)
    ob['rbx_semantic_class'] = 'water'
    ob['rbx_region_id'] = 'water'
    collection.objects.link(ob)
    return {
        'object_name': ob.name,
        'material_name': mat.name,
        'water_z': water_z,
        'mode': mode,
        'optics_preset': preset_name,
        'ior': round(ior_val, 4),
        'flow_speed': float(wcfg.get('flow_speed', 1.2)),
    }

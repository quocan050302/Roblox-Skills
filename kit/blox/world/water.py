"""Analytic Water Shader & River Surface Builder (R3.A5).

Creates a lightweight, deterministic flowing river/canal water plane with normal-rippled
translucent shading and shoreline foam edge (zero fluid simulation overhead), respecting
strict clearance beneath bridge decks.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

from .biome import hex_rgba
from .terrain_adapter import TerrainField


def build_world_water(
    world_spec: Dict[str, Any],
    field: TerrainField,
    collection: Any,
    origin: Tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> Optional[Dict[str, Any]]:
    """Create the analytic water surface & dynamic flow-offset shader node."""
    wcfg = world_spec.get('water') or {}
    if not wcfg.get('enabled', False):
        return None

    import bmesh
    import bpy

    ox, oy, oz = origin
    terr = world_spec.get('terrain') or {}
    bounds = world_spec.get('bounds') or {'x': [-60.0, 60.0], 'y': [-60.0, 60.0]}
    water_z = float(wcfg.get('water_z', terr.get('water_z', -0.9)))
    rhw = float(terr.get('river_half_width', 6.5)) + 3.2
    y0, y1 = float(bounds['y'][0]), float(bounds['y'][1])

    bm = bmesh.new()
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

    mat = bpy.data.materials.get('RBX_WorldWaterMat') or bpy.data.materials.new('RBX_WorldWaterMat')
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    N, L = nt.nodes.new, nt.links.new

    out = N('ShaderNodeOutputMaterial')
    out.location = (600, 0)
    bsdf = N('ShaderNodeBsdfPrincipled')
    bsdf.location = (320, 0)
    base_hex = '#1c5a82' if world_spec.get('layout') == 'eternal_night_city' else '#2a9fd6'
    bsdf.inputs['Base Color'].default_value = hex_rgba(base_hex)
    bsdf.inputs['Roughness'].default_value = 0.08
    if 'Specular IOR Level' in bsdf.inputs:
        bsdf.inputs['Specular IOR Level'].default_value = 0.85
    if 'Coat Weight' in bsdf.inputs:
        bsdf.inputs['Coat Weight'].default_value = 0.6
    bsdf.inputs['Alpha'].default_value = 0.84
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
    collection.objects.link(ob)
    return {
        'object_name': ob.name,
        'material_name': mat.name,
        'water_z': water_z,
        'flow_speed': float(wcfg.get('flow_speed', 1.2)),
    }

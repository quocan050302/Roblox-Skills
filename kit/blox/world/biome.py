"""Same-World Multi-Biome PBR Material System & Dynamic Snow/Wetness/Bloom Controls (R3.A4).

Builds ONE persistent Blender shader material per terrain mesh reading the named point attribute
`biome_winter` (`0.0` warm/summer -> `1.0` cold/winter) plus dynamic Value nodes (`ctl_snow_shift`,
`ctl_wetness`, `ctl_bloom_shift`) keyframed deterministically from `world_events.py`.
Zero separate disconnected backdrops — both climate zones coexist in the exact same coordinates.
"""
from __future__ import annotations

from typing import Any, Dict, Tuple


def _lin(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def hex_rgba(h: str, a: float = 1.0) -> Tuple[float, float, float, float]:
    s = h.lstrip('#')
    return (_lin(int(s[0:2], 16) / 255.0), _lin(int(s[2:4], 16) / 255.0), _lin(int(s[4:6], 16) / 255.0), a)


BIOME_PALETTES: Dict[str, Dict[str, Any]] = {
    'summer_meadow': {
        'ground_a': '#55a638',
        'ground_b': '#78bf42',
        'cliff': '#8a7a63',
        'roughness': 0.84,
        'accent': '#f2c94c',
    },
    'winter_snow': {
        'ground_a': '#eef6ff',
        'ground_b': '#cfe3f8',
        'cliff': '#72859c',
        'roughness': 0.58,
        'accent': '#9ad1ff',
    },
    'sky_emerald': {
        'ground_a': '#3da862',
        'ground_b': '#64cf7d',
        'cliff': '#6a7280',
        'roughness': 0.78,
        'accent': '#ffd166',
    },
    'sky_crystal': {
        'ground_a': '#c8ebff',
        'ground_b': '#92d2ff',
        'cliff': '#5c6b8a',
        'roughness': 0.35,
        'accent': '#7af0ff',
    },
    'night_basalt': {
        'ground_a': '#2c3240',
        'ground_b': '#3b4254',
        'cliff': '#222633',
        'roughness': 0.42,
        'accent': '#ffaa44',
    },
    'night_lantern': {
        'ground_a': '#353c4e',
        'ground_b': '#48526a',
        'cliff': '#272c3b',
        'roughness': 0.32,
        'accent': '#ffbf5e',
    },
    'autumn_woods': {
        'ground_a': '#b56d2c',
        'ground_b': '#d48d3b',
        'cliff': '#786250',
        'roughness': 0.86,
        'accent': '#e0533c',
    },
    'temperate_park': {
        'ground_a': '#5a9e40',
        'ground_b': '#72b050',
        'cliff': '#82786a',
        'roughness': 0.85,
        'accent': '#f4d35e',
    },
    'desert_dunes': {
        'ground_a': '#d8b473',
        'ground_b': '#e8ca8e',
        'cliff': '#9e734c',
        'roughness': 0.90,
        'accent': '#f09d51',
    },
}


def build_multi_biome_terrain_material(
    world_spec: Dict[str, Any],
    name: str = 'RBX_WorldMultiBiomeMat',
) -> Any:
    """Create a Blender ShaderNodeTree blending Region 0 and Region 1 via `biome_winter` + dynamic event controls."""
    import bpy

    regions = world_spec.get('regions') or []
    b0 = str(regions[0].get('biome', 'summer_meadow')) if regions else 'summer_meadow'
    b1 = str(regions[1].get('biome', 'winter_snow')) if len(regions) > 1 else b0
    pal0 = BIOME_PALETTES.get(b0, BIOME_PALETTES['summer_meadow'])
    pal1 = BIOME_PALETTES.get(b1, BIOME_PALETTES['winter_snow'])

    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    N, L = nt.nodes.new, nt.links.new

    out = N('ShaderNodeOutputMaterial')
    out.location = (800, 0)
    bsdf = N('ShaderNodeBsdfPrincipled')
    bsdf.location = (520, 0)
    L(bsdf.outputs['BSDF'], out.inputs['Surface'])

    # Procedural noise for organic ground breakup (world coordinates -> consistent across camera cuts!)
    tc = N('ShaderNodeTexCoord')
    tc.location = (-900, 100)
    nz = N('ShaderNodeTexNoise')
    nz.location = (-680, 160)
    nz.inputs['Scale'].default_value = 0.14
    nz.inputs['Detail'].default_value = 5.0
    nz.inputs['Roughness'].default_value = 0.55
    L(tc.outputs['Object'], nz.inputs['Vector'])

    # Region 0 color (e.g. vibrant summer meadow)
    m0 = N('ShaderNodeMix')
    m0.data_type = 'RGBA'
    m0.location = (-400, 260)
    m0.inputs['A'].default_value = hex_rgba(pal0['ground_a'])
    m0.inputs['B'].default_value = hex_rgba(pal0['ground_b'])
    L(nz.outputs['Fac'], m0.inputs['Factor'])

    # Region 1 color (e.g. crisp winter snow)
    m1 = N('ShaderNodeMix')
    m1.data_type = 'RGBA'
    m1.location = (-400, 40)
    m1.inputs['A'].default_value = hex_rgba(pal1['ground_a'])
    m1.inputs['B'].default_value = hex_rgba(pal1['ground_b'])
    L(nz.outputs['Fac'], m1.inputs['Factor'])

    # Named attribute `biome_winter` + dynamic `ctl_snow_shift` (keyframed by world_events!)
    attr_bw = N('ShaderNodeAttribute')
    attr_bw.attribute_name = 'biome_winter'
    attr_bw.location = (-680, -180)

    ctl_snow = N('ShaderNodeValue')
    ctl_snow.name = 'ctl_snow_shift'
    ctl_snow.label = 'ctl_snow_shift'
    ctl_snow.outputs[0].default_value = 0.0
    ctl_snow.location = (-680, -340)

    add_sw = N('ShaderNodeMath')
    add_sw.operation = 'ADD'
    add_sw.use_clamp = True
    add_sw.location = (-400, -200)
    L(attr_bw.outputs['Fac'], add_sw.inputs[0])
    L(ctl_snow.outputs[0], add_sw.inputs[1])

    # Blend Region 0 and Region 1 cleanly
    m_biomes = N('ShaderNodeMix')
    m_biomes.data_type = 'RGBA'
    m_biomes.location = (-100, 140)
    L(add_sw.outputs[0], m_biomes.inputs['Factor'])
    L(m0.outputs['Result'], m_biomes.inputs['A'])
    L(m1.outputs['Result'], m_biomes.inputs['B'])

    # Riverbank / slope rock reveal (when Z < -0.35 or steep normal)
    geom = N('ShaderNodeNewGeometry')
    geom.location = (-680, -520)
    sep_n = N('ShaderNodeSeparateXYZ')
    sep_n.location = (-480, -520)
    L(geom.outputs['Normal'], sep_n.inputs['Vector'])
    mr_slope = N('ShaderNodeMapRange')
    mr_slope.location = (-260, -520)
    mr_slope.inputs['From Min'].default_value = 0.72
    mr_slope.inputs['From Max'].default_value = 0.90
    mr_slope.inputs['To Min'].default_value = 1.0
    mr_slope.inputs['To Max'].default_value = 0.0
    mr_slope.clamp = True
    L(sep_n.outputs['Z'], mr_slope.inputs['Value'])

    m_rock = N('ShaderNodeMix')
    m_rock.data_type = 'RGBA'
    m_rock.location = (180, 140)
    m_rock.inputs['B'].default_value = hex_rgba(pal0['cliff'])
    L(mr_slope.outputs['Result'], m_rock.inputs['Factor'])
    L(m_biomes.outputs['Result'], m_rock.inputs['A'])

    L(m_rock.outputs['Result'], bsdf.inputs['Base Color'])

    # Dynamic roughness modulated by biome + `ctl_wetness`
    ctl_wet = N('ShaderNodeValue')
    ctl_wet.name = 'ctl_wetness'
    ctl_wet.label = 'ctl_wetness'
    ctl_wet.outputs[0].default_value = 0.0
    ctl_wet.location = (-160, -280)

    r_biome = N('ShaderNodeMapRange')
    r_biome.location = (60, -180)
    r_biome.inputs['From Min'].default_value = 0.0
    r_biome.inputs['From Max'].default_value = 1.0
    r_biome.inputs['To Min'].default_value = float(pal0['roughness'])
    r_biome.inputs['To Max'].default_value = float(pal1['roughness'])
    r_biome.clamp = True
    L(add_sw.outputs[0], r_biome.inputs['Value'])

    wet_sub = N('ShaderNodeMath')
    wet_sub.operation = 'MULTIPLY_ADD'
    wet_sub.use_clamp = True
    wet_sub.location = (280, -220)
    L(ctl_wet.outputs[0], wet_sub.inputs[0])
    wet_sub.inputs[1].default_value = -0.55
    L(r_biome.outputs['Result'], wet_sub.inputs[2])
    L(wet_sub.outputs[0], bsdf.inputs['Roughness'])

    # Subtle bump for crisp stylized terrain grain
    bump = N('ShaderNodeBump')
    bump.location = (280, -400)
    bump.inputs['Strength'].default_value = 0.14
    bump.inputs['Distance'].default_value = 0.18
    L(nz.outputs['Fac'], bump.inputs['Height'])
    L(bump.outputs['Normal'], bsdf.inputs['Normal'])

    return mat

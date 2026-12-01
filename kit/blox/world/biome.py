"""Same-World Multi-Biome PBR Material System & Dynamic Snow/Thaw/Wetness/Caustic Controls (R3.A4 / HF1.A6).

Builds ONE persistent Blender shader material per terrain mesh reading the named point attribute
`biome_winter` (`0.0` region 0 -> `1.0` region 1) plus dynamic Value nodes (`ctl_snow_shift`,
`ctl_thaw_progress`, `ctl_wetness`, `ctl_caustic_strength`) keyframed deterministically from `world_events.py`.
HF1.A6 Fix: `effective_winter = clamp((biome_winter + ctl_snow_shift) * (1.0 - ctl_thaw_progress))`,
allowing `bloom_wave` / `snow_melt` to genuinely melt the entire winter bank to lush sunlit meadow
and persist cleanly through the final frame!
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
        'ground_a': '#4ea334',
        'ground_b': '#78c244',
        'cliff': '#8a7a63',
        'roughness': 0.84,
        'accent': '#f2c94c',
    },
    'winter_snow': {
        'ground_a': '#eef6ff',
        'ground_b': '#cbe0f6',
        'cliff': '#6b7e96',
        'roughness': 0.56,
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
    'coral_reef': {
        'ground_a': '#36a8ad',
        'ground_b': '#67c8c2',
        'cliff': '#b8685c',
        'roughness': 0.72,
        'accent': '#ff7f6e',
    },
    'reef_interior_dry': {
        'ground_a': '#e7dcc8',
        'ground_b': '#d3c5ad',
        'cliff': '#9c9589',
        'roughness': 0.62,
        'accent': '#5ec8e8',
    },
    'urban_cobble': {
        'ground_a': '#6c7078',
        'ground_b': '#888c94',
        'cliff': '#52565e',
        'roughness': 0.68,
        'accent': '#e0a958',
    },
    'market_plaza': {
        'ground_a': '#c8aa84',
        'ground_b': '#dec6a3',
        'cliff': '#8a725a',
        'roughness': 0.74,
        'accent': '#d9534f',
    },
    'coastal_cliff': {
        'ground_a': '#d8c59e',
        'ground_b': '#88ab6a',
        'cliff': '#6c747e',
        'roughness': 0.82,
        'accent': '#48b8d0',
    },
    'alpine_stone': {
        'ground_a': '#7a9e52',
        'ground_b': '#a2ad8e',
        'cliff': '#6e7682',
        'roughness': 0.80,
        'accent': '#e8f1fa',
    },
}


def build_multi_biome_terrain_material(
    world_spec: Dict[str, Any],
    name: str = 'RBX_WorldMultiBiomeMat',
) -> Any:
    """Create a Blender ShaderNodeTree blending Region 0 and Region 1 via `biome_winter` + dynamic thaw/event controls."""
    import bpy

    regions = world_spec.get('regions') or []
    b0 = str(regions[0].get('biome', 'summer_meadow')) if regions else 'summer_meadow'
    b1 = str(regions[1].get('biome', 'winter_snow')) if len(regions) > 1 else b0
    pal0 = BIOME_PALETTES.get(b0, BIOME_PALETTES['summer_meadow'])
    pal1 = BIOME_PALETTES.get(b1, BIOME_PALETTES['winter_snow'])
    layout = str(world_spec.get('layout', 'two_biome_valley'))

    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    N, L = nt.nodes.new, nt.links.new

    out = N('ShaderNodeOutputMaterial')
    out.location = (1080, 0)
    bsdf = N('ShaderNodeBsdfPrincipled')
    bsdf.location = (800, 0)
    L(bsdf.outputs['BSDF'], out.inputs['Surface'])

    # Multi-scale world-coordinate noise
    tc = N('ShaderNodeTexCoord')
    tc.location = (-1160, 120)
    nz = N('ShaderNodeTexNoise')
    nz.location = (-900, 180)
    nz.inputs['Scale'].default_value = 0.14 if layout != 'urban_street_block' else 0.35
    nz.inputs['Detail'].default_value = 6.0
    nz.inputs['Roughness'].default_value = 0.56
    L(tc.outputs['Object'], nz.inputs['Vector'])

    nz_micro = N('ShaderNodeTexNoise')
    nz_micro.location = (-900, -40)
    nz_micro.inputs['Scale'].default_value = 1.65
    nz_micro.inputs['Detail'].default_value = 5.0
    nz_micro.inputs['Roughness'].default_value = 0.62
    L(tc.outputs['Object'], nz_micro.inputs['Vector'])

    # Region 0 color
    m0 = N('ShaderNodeMix')
    m0.data_type = 'RGBA'
    m0.location = (-560, 260)
    m0.inputs['A'].default_value = hex_rgba(pal0['ground_a'])
    m0.inputs['B'].default_value = hex_rgba(pal0['ground_b'])
    L(nz.outputs['Fac'], m0.inputs['Factor'])

    # Region 1 color
    m1 = N('ShaderNodeMix')
    m1.data_type = 'RGBA'
    m1.location = (-560, 40)
    m1.inputs['A'].default_value = hex_rgba(pal1['ground_a'])
    m1.inputs['B'].default_value = hex_rgba(pal1['ground_b'])
    L(nz.outputs['Fac'], m1.inputs['Factor'])

    # Named attribute `biome_winter` + `ctl_snow_shift` + `ctl_thaw_progress` (HF1.A6 full-thaw coupling!)
    attr_bw = N('ShaderNodeAttribute')
    attr_bw.attribute_name = 'biome_winter'
    attr_bw.location = (-920, -240)

    ctl_snow = N('ShaderNodeValue')
    ctl_snow.name = 'ctl_snow_shift'
    ctl_snow.label = 'ctl_snow_shift'
    ctl_snow.outputs[0].default_value = 0.0
    ctl_snow.location = (-920, -370)

    ctl_thaw = N('ShaderNodeValue')
    ctl_thaw.name = 'ctl_thaw_progress'
    ctl_thaw.label = 'ctl_thaw_progress'
    ctl_thaw.outputs[0].default_value = 0.0
    ctl_thaw.location = (-920, -490)

    add_sw = N('ShaderNodeMath')
    add_sw.operation = 'ADD'
    add_sw.use_clamp = True
    add_sw.location = (-660, -240)
    L(attr_bw.outputs['Fac'], add_sw.inputs[0])
    L(ctl_snow.outputs[0], add_sw.inputs[1])

    inv_thaw = N('ShaderNodeMath')
    inv_thaw.operation = 'SUBTRACT'
    inv_thaw.use_clamp = True
    inv_thaw.inputs[0].default_value = 1.0
    inv_thaw.location = (-660, -420)
    L(ctl_thaw.outputs[0], inv_thaw.inputs[1])

    eff_winter = N('ShaderNodeMath')
    eff_winter.operation = 'MULTIPLY'
    eff_winter.use_clamp = True
    eff_winter.location = (-420, -260)
    L(add_sw.outputs[0], eff_winter.inputs[0])
    L(inv_thaw.outputs[0], eff_winter.inputs[1])

    # Blend Region 0 and Region 1 cleanly using `eff_winter`
    m_biomes = N('ShaderNodeMix')
    m_biomes.data_type = 'RGBA'
    m_biomes.location = (-120, 140)
    L(eff_winter.outputs[0], m_biomes.inputs['Factor'])
    L(m0.outputs['Result'], m_biomes.inputs['A'])
    L(m1.outputs['Result'], m_biomes.inputs['B'])

    # Cliff / steep slope rock reveal
    geom = N('ShaderNodeNewGeometry')
    geom.location = (-780, -640)
    sep_n = N('ShaderNodeSeparateXYZ')
    sep_n.location = (-560, -640)
    L(geom.outputs['Normal'], sep_n.inputs['Vector'])
    mr_slope = N('ShaderNodeMapRange')
    mr_slope.location = (-320, -640)
    mr_slope.inputs['From Min'].default_value = 0.70
    mr_slope.inputs['From Max'].default_value = 0.89
    mr_slope.inputs['To Min'].default_value = 1.0
    mr_slope.inputs['To Max'].default_value = 0.0
    mr_slope.clamp = True
    L(sep_n.outputs['Z'], mr_slope.inputs['Value'])

    m_cliff_col = N('ShaderNodeMix')
    m_cliff_col.data_type = 'RGBA'
    m_cliff_col.location = (-120, -520)
    m_cliff_col.inputs['A'].default_value = hex_rgba(pal0['cliff'])
    m_cliff_col.inputs['B'].default_value = hex_rgba(pal1['cliff'])
    L(eff_winter.outputs[0], m_cliff_col.inputs['Factor'])

    m_rock = N('ShaderNodeMix')
    m_rock.data_type = 'RGBA'
    m_rock.location = (180, 140)
    L(mr_slope.outputs['Result'], m_rock.inputs['Factor'])
    L(m_biomes.outputs['Result'], m_rock.inputs['A'])
    L(m_cliff_col.outputs['Result'], m_rock.inputs['B'])

    # Dynamic underwater caustic shimmer
    ctl_caust = N('ShaderNodeValue')
    ctl_caust.name = 'ctl_caustic_strength'
    ctl_caust.label = 'ctl_caustic_strength'
    ctl_caust.outputs[0].default_value = 0.55 if layout == 'underwater_habitat' else 0.0
    ctl_caust.location = (-220, 420)

    vor = N('ShaderNodeTexVoronoi')
    vor.feature = 'DISTANCE_TO_EDGE'
    vor.inputs['Scale'].default_value = 0.45
    vor.location = (-440, 460)
    L(tc.outputs['Object'], vor.inputs['Vector'])

    cr = N('ShaderNodeMapRange')
    cr.location = (-200, 560)
    cr.inputs['From Min'].default_value = 0.0
    cr.inputs['From Max'].default_value = 0.14
    cr.inputs['To Min'].default_value = 1.0
    cr.inputs['To Max'].default_value = 0.0
    cr.clamp = True
    L(vor.outputs['Distance'], cr.inputs['Value'])

    caust_mul = N('ShaderNodeMath')
    caust_mul.operation = 'MULTIPLY'
    caust_mul.use_clamp = True
    caust_mul.location = (60, 440)
    L(cr.outputs['Result'], caust_mul.inputs[0])
    L(ctl_caust.outputs[0], caust_mul.inputs[1])

    m_caust = N('ShaderNodeMix')
    m_caust.data_type = 'RGBA'
    m_caust.location = (440, 180)
    m_caust.inputs['B'].default_value = hex_rgba('#b2f8ff')
    L(caust_mul.outputs[0], m_caust.inputs['Factor'])
    L(m_rock.outputs['Result'], m_caust.inputs['A'])
    L(m_caust.outputs['Result'], bsdf.inputs['Base Color'])

    if 'Emission Color' in bsdf.inputs and 'Emission Strength' in bsdf.inputs:
        bsdf.inputs['Emission Color'].default_value = hex_rgba('#7cf0ff')
        caust_emit = N('ShaderNodeMath')
        caust_emit.operation = 'MULTIPLY'
        caust_emit.location = (440, 380)
        L(caust_mul.outputs[0], caust_emit.inputs[0])
        caust_emit.inputs[1].default_value = 0.45
        L(caust_emit.outputs[0], bsdf.inputs['Emission Strength'])

    # Dynamic roughness modulated by effective biome + `ctl_wetness`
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
    L(eff_winter.outputs[0], r_biome.inputs['Value'])

    wet_sub = N('ShaderNodeMath')
    wet_sub.operation = 'MULTIPLY_ADD'
    wet_sub.use_clamp = True
    wet_sub.location = (340, -220)
    L(ctl_wet.outputs[0], wet_sub.inputs[0])
    wet_sub.inputs[1].default_value = -0.55
    L(r_biome.outputs['Result'], wet_sub.inputs[2])
    L(wet_sub.outputs[0], bsdf.inputs['Roughness'])

    # Crisp dual-scale bump
    mix_b = N('ShaderNodeMath')
    mix_b.operation = 'MULTIPLY_ADD'
    mix_b.location = (120, -400)
    L(nz_micro.outputs['Fac'], mix_b.inputs[0])
    mix_b.inputs[1].default_value = 0.45
    L(nz.outputs['Fac'], mix_b.inputs[2])

    bump = N('ShaderNodeBump')
    bump.location = (380, -400)
    bump.inputs['Strength'].default_value = 0.16
    bump.inputs['Distance'].default_value = 0.18
    L(mix_b.outputs[0], bump.inputs['Height'])
    L(bump.outputs['Normal'], bsdf.inputs['Normal'])

    return mat

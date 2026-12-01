"""Deterministic Region-Scoped Weather Particles, Ambient Life & Material/Light Driver (R3.A6 / R3.R1 / HF1.A6).

Builds region-bounded analytic particle pools (`snow`, `rain`, `fireflies`, `bubbles`) positioned
strictly from absolute time `t = f / fps` — ZERO frame-order simulation drift across workers!
HF1.A6 Upgrades:
  - Drives `ctl_thaw_progress` on terrain, `ctl_snowcap_thaw` on winter pine snowcaps, and
    `ctl_roof_snow` (multiplicative melt) on winter chalet roofs so `bloom_wave` / `snow_melt`
    genuinely melts the entire winter bank and persists cleanly through the final frame!
  - Animates deterministic ambient marine fish orbits (`WorldFish_*`) and drifting sky clouds
    (`WorldSkyCloud_*`) purely from absolute time `t`.
"""
from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Optional, Tuple

from .biome import hex_rgba
from .world_events import evaluate_world_events_at_time

OFF_Z = -1800.0


def _particle_mat(name: str, hex_col: str, emit: float = 0.8, alpha: float = 0.88) -> Any:
    import bpy
    m = bpy.data.materials.get(name)
    if m is not None:
        return m
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = m.node_tree.nodes.get('Principled BSDF')
    if bsdf:
        bsdf.inputs['Base Color'].default_value = hex_rgba(hex_col)
        bsdf.inputs['Roughness'].default_value = 0.28
        bsdf.inputs['Emission Color'].default_value = hex_rgba(hex_col)
        bsdf.inputs['Emission Strength'].default_value = emit
        if alpha < 1.0:
            bsdf.inputs['Alpha'].default_value = alpha
            try:
                m.surface_render_method = 'BLENDED'
            except Exception:
                pass
    return m


class WorldWeatherRig:
    """Manages deterministic region-scoped weather particles, ambient life & dynamic shader/light keyframes."""

    def __init__(
        self,
        world_spec: Dict[str, Any],
        collection: Any,
        origin: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        terrain_mat: Any = None,
        water_info: Optional[Dict[str, Any]] = None,
        lantern_light_names: Optional[List[str]] = None,
        ambient_actors: Optional[List[Dict[str, Any]]] = None,
    ):
        import bmesh
        import bpy

        self.spec = world_spec
        self.origin = origin
        self.terrain_mat = terrain_mat
        self.water_info = water_info
        self.lantern_light_names = list(lantern_light_names or [])
        self.ambient_actors = list(ambient_actors or [])
        self.base_light_energies: Dict[str, float] = {}
        for lnm in self.lantern_light_names:
            lo = bpy.data.objects.get(lnm)
            if lo is not None and lo.type == 'LIGHT':
                self.base_light_energies[lnm] = float(lo.data.energy)

        sun_o = bpy.data.objects.get('WorldSun')
        self.base_sun_rot = tuple(sun_o.rotation_euler) if sun_o is not None else (0.72, 0.14, 0.65)

        self.zones: List[Dict[str, Any]] = []
        reg_by_id = {str(r['id']): r for r in (world_spec.get('regions') or []) if isinstance(r, dict) and r.get('id')}
        seed = int(world_spec.get('seed', 42))

        for zi, wz in enumerate((world_spec.get('weather') or {}).get('zones') or []):
            kind = str(wz.get('kind') or 'none')
            if kind in ('none', 'wind_gust'):
                continue
            reg = reg_by_id.get(str(wz.get('region_id') or '')) or {}
            xr = wz.get('x_range') or reg.get('x_range') or [-40.0, 40.0]
            yr = wz.get('y_range') or reg.get('y_range') or [-40.0, 40.0]
            z_lo = float(wz.get('z_min', 0.5))
            z_hi = float(wz.get('z_max', 24.0))
            count = min(90, max(12, int(wz.get('count', 56))))

            if kind == 'snow':
                mat = _particle_mat('RBX_WeatherSnow', '#f2f8ff', emit=1.1, alpha=0.92)
                bm = bmesh.new()
                bmesh.ops.create_icosphere(bm, subdivisions=1, radius=0.14)
            elif kind == 'fireflies':
                mat = _particle_mat('RBX_WeatherFirefly', '#ffcf5c', emit=6.0, alpha=0.95)
                bm = bmesh.new()
                bmesh.ops.create_icosphere(bm, subdivisions=1, radius=0.13)
            elif kind == 'bubbles':
                mat = _particle_mat('RBX_WeatherBubble', '#bdf8ff', emit=2.6, alpha=0.72)
                bm = bmesh.new()
                bmesh.ops.create_icosphere(bm, subdivisions=2, radius=0.18)
            else:
                mat = _particle_mat('RBX_WeatherRain', '#c9e6ff', emit=0.7, alpha=0.65)
                bm = bmesh.new()
                from mathutils import Matrix
                bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Diagonal((0.04, 0.04, 1.35, 1.0)))

            shared_me = bpy.data.meshes.new(f'WeatherParticleMesh_{zi}_{kind}')
            bm.to_mesh(shared_me)
            bm.free()
            shared_me.materials.append(mat)

            rnd = random.Random(seed * 31 + zi * 17 + 7)
            objs = []
            seeds_data = []
            for pi in range(count):
                ob = bpy.data.objects.new(f'WeatherP_{zi}_{pi}', shared_me)
                ob['rbx_semantic_class'] = 'weather'
                ob.location = (0.0, 0.0, OFF_Z)
                collection.objects.link(ob)
                objs.append(ob)
                seeds_data.append((
                    rnd.uniform(float(xr[0]), float(xr[1])),
                    rnd.uniform(float(yr[0]), float(yr[1])),
                    rnd.uniform(0.0, 1.0),
                    rnd.uniform(0.0, 2.0 * math.pi),
                    rnd.uniform(0.8, 1.35),
                ))
            self.zones.append({
                'kind': kind,
                'xr': (float(xr[0]), float(xr[1])),
                'yr': (float(yr[0]), float(yr[1])),
                'z_lo': z_lo,
                'z_hi': z_hi,
                'density': float(wz.get('density', 1.0)),
                'objs': objs,
                'seeds': seeds_data,
            })

    def apply_state_now(self, t: float, *, disable_event_ids: Optional[List[str]] = None) -> Dict[str, Any]:
        """Apply exact environmental state immediately without inserting keyframes (for causal event probes)."""
        return self._apply_state(t=t, frame=None, disable_event_ids=disable_event_ids)

    def key_frame(self, f: int, t: float) -> Dict[str, Any]:
        """Analytically key all weather particles, ambient life & dynamic shader/light nodes at frame `f`."""
        return self._apply_state(t=t, frame=f, disable_event_ids=None)

    def _apply_state(
        self,
        *,
        t: float,
        frame: Optional[int],
        disable_event_ids: Optional[List[str]],
    ) -> Dict[str, Any]:
        import bpy

        ox, oy, oz = self.origin
        st = evaluate_world_events_at_time(self.spec, t, disable_event_ids=disable_event_ids)
        w_int = float(st['weather_intensity'])
        wind = float(st['wind_strength'])
        thaw = float(st.get('thaw_progress', 0.0))
        layout = str(self.spec.get('layout', 'two_biome_valley'))

        # 1. Position region-scoped weather particles strictly from absolute `t`
        for z in self.zones:
            kind = z['kind']
            span_z = max(1.0, z['z_hi'] - z['z_lo'])
            # Snow particles melt away completely as thaw approaches 1.0!
            eff_mult = (w_int * max(0.0, 1.0 - thaw * 1.15)) if kind == 'snow' else w_int
            active_n = min(len(z['objs']), int(round(len(z['objs']) * min(1.0, z['density'] * eff_mult))))
            x0, x1 = z['xr']
            for idx, (ob, (bx, by, ph, ang, spd)) in enumerate(zip(z['objs'], z['seeds'])):
                if idx >= active_n:
                    ob.location = (0.0, 0.0, OFF_Z)
                elif kind == 'snow':
                    fall_v = 3.2 * spd
                    pz = z['z_hi'] - ((t * fall_v + ph * span_z) % span_z)
                    drift_x = math.sin(t * 1.4 + ang) * (0.9 + wind * 2.2)
                    drift_y = math.cos(t * 1.1 + ang) * (0.6 + wind * 1.4)
                    px = max(x0, min(x1, bx + drift_x))
                    ob.location = (ox + px, oy + by + drift_y, oz + pz)
                elif kind == 'bubbles':
                    rise_v = 2.6 * spd
                    pz = z['z_lo'] + ((t * rise_v + ph * span_z) % span_z)
                    px = max(x0, min(x1, bx + 0.65 * math.sin(t * 2.1 + ang)))
                    py = by + 0.65 * math.cos(t * 1.8 + ang)
                    ob.location = (ox + px, oy + py, oz + pz)
                elif kind == 'fireflies':
                    pz = z['z_lo'] + 1.5 + (ph * 6.5) + 0.9 * math.sin(t * 1.8 * spd + ang)
                    px = bx + 1.4 * math.cos(t * 0.9 + ang)
                    py = by + 1.4 * math.sin(t * 1.1 + ang)
                    ob.location = (ox + px, oy + py, oz + pz)
                else:
                    fall_v = 18.0 * spd
                    pz = z['z_hi'] - ((t * fall_v + ph * span_z) % span_z)
                    ob.location = (ox + bx - (z['z_hi'] - pz) * (0.08 + wind * 0.12), oy + by, oz + pz)
                if frame is not None:
                    ob.keyframe_insert('location', frame=frame)

        # 1b. Deterministic ambient world life (underwater swimming fish, drifting sky clouds)
        for amb in self.ambient_actors:
            ob = bpy.data.objects.get(str(amb.get('name') or ''))
            if ob is None:
                continue
            kind = str(amb.get('kind') or '')
            if kind == 'orbit_fish':
                cx, cy, cz = amb['center']
                rad = float(amb.get('radius', 16.0))
                spd = float(amb.get('speed', 0.32))
                ph = float(amb.get('phase', 0.0))
                ang = ph + t * spd
                fx = cx + math.cos(ang) * rad
                fy = cy + math.sin(ang) * (rad * 0.72)
                fz = cz + math.sin(t * 1.2 + ph) * 1.1
                ob.location = (ox + fx, oy + fy, oz + fz)
                # Tangent heading (+X nose)
                vx = -math.sin(ang) * rad
                vy = math.cos(ang) * (rad * 0.72)
                ob.rotation_euler = (0.0, 0.0, math.atan2(vy, vx))
                if frame is not None:
                    ob.keyframe_insert('location', frame=frame)
                    ob.keyframe_insert('rotation_euler', frame=frame)
            elif kind == 'drift_cloud':
                bx, by, bz = amb['base']
                spd = float(amb.get('speed', 0.35))
                ob.location = (ox + bx + math.sin(t * 0.12 + bz) * 3.5 + t * spd * 0.25, oy + by, oz + bz + math.cos(t * 0.25 + bx) * 0.35)
                if frame is not None:
                    ob.keyframe_insert('location', frame=frame)

        # 2. Terrain snow shift, thaw progress, wetness, & caustic strength
        if self.terrain_mat is not None and getattr(self.terrain_mat, 'node_tree', None):
            nt = self.terrain_mat.node_tree
            for nname, val in (
                ('ctl_snow_shift', float(st['snow_cover_shift'])),
                ('ctl_thaw_progress', thaw),
                ('ctl_wetness', float(st['wetness'])),
                ('ctl_caustic_strength', float(st['caustic_strength'])),
            ):
                nd = nt.nodes.get(nname)
                if nd is not None:
                    nd.outputs[0].default_value = val
                    if frame is not None:
                        nd.outputs[0].keyframe_insert('default_value', frame=frame)

        # 2b. Architectural winter roof snow (`ctl_roof_snow`) + pine tree snowcaps (`ctl_snowcap_thaw`)
        roof_snow = float(st.get('roof_snow_cover', 0.0))
        for mat in bpy.data.materials:
            if mat.name.startswith('RBX_Arch_') and getattr(mat, 'node_tree', None):
                nd_rs = mat.node_tree.nodes.get('ctl_roof_snow')
                if nd_rs is not None:
                    nd_rs.outputs[0].default_value = roof_snow
                    if frame is not None:
                        nd_rs.outputs[0].keyframe_insert('default_value', frame=frame)
        m_cap = bpy.data.materials.get('RBX_Veg_SnowCap')
        if m_cap is not None and getattr(m_cap, 'node_tree', None):
            nd_ct = m_cap.node_tree.nodes.get('ctl_snowcap_thaw')
            if nd_ct is not None:
                nd_ct.outputs[0].default_value = thaw
                if frame is not None:
                    nd_ct.outputs[0].keyframe_insert('default_value', frame=frame)

        # 3. Lantern glow shader + real lantern light energies
        lm = bpy.data.materials.get('RBX_WorldLanternEmit')
        if lm is not None and getattr(lm, 'node_tree', None):
            nl = lm.node_tree.nodes.get('ctl_lantern_glow')
            if nl is not None:
                nl.outputs[0].default_value = float(st['lantern_glow'])
                if frame is not None:
                    nl.outputs[0].keyframe_insert('default_value', frame=frame)
        for lnm, base_e in self.base_light_energies.items():
            lo = bpy.data.objects.get(lnm)
            if lo is not None and lo.type == 'LIGHT':
                lo.data.energy = base_e * float(st['lantern_light_mult'])
                if frame is not None:
                    lo.data.keyframe_insert('energy', frame=frame)

        # 3b. WorldSun & WorldFill modulation
        warmth = float(st.get('sky_warmth', 0.0))
        az_shift = float(st.get('sun_azimuth_shift', 0.0))
        sun_o = bpy.data.objects.get('WorldSun')
        if sun_o is not None and sun_o.type == 'LIGHT':
            if layout == 'eternal_night_city':
                w01 = max(0.0, min(1.0, warmth))
                sun_o.data.energy = 1.85 + 2.85 * w01
                sun_o.data.color = (0.58 + 0.42 * w01, 0.74 + 0.16 * w01, 1.0 - 0.36 * w01)
            elif layout == 'underwater_habitat':
                c_boost = max(0.0, float(st.get('caustic_strength', 0.55)))
                sun_o.data.energy = 2.4 + 2.2 * c_boost
                sun_o.data.color = (0.42 + 0.30 * min(1.0, c_boost * 0.6), 0.90, 1.0)
            elif layout == 'urban_street_block':
                w01 = max(0.0, min(1.0, warmth))
                sun_o.data.energy = 1.65 + 4.8 * w01
                sun_o.data.color = (0.68 + 0.32 * w01, 0.80 + 0.08 * w01, 1.0 - 0.50 * w01)
            else:
                sun_o.data.energy = max(1.6, 3.8 + warmth * 2.15)
                r_c = max(0.68, min(1.0, 0.94 + warmth * 0.16))
                g_c = max(0.76, min(1.0, 0.92 + warmth * 0.02))
                b_c = max(0.52, min(1.0, 0.88 - warmth * 0.34))
                sun_o.data.color = (r_c, g_c, b_c)
            sun_o.rotation_euler = (
                self.base_sun_rot[0] - 0.28 * az_shift,
                self.base_sun_rot[1],
                self.base_sun_rot[2] + az_shift,
            )
            if frame is not None:
                sun_o.data.keyframe_insert('energy', frame=frame)
                sun_o.data.keyframe_insert('color', frame=frame)
                sun_o.keyframe_insert('rotation_euler', frame=frame)

        fill_o = bpy.data.objects.get('WorldFill')
        if fill_o is not None and fill_o.type == 'LIGHT':
            base_f = 6800.0 if layout == 'eternal_night_city' else (5200.0 if layout == 'underwater_habitat' else 3200.0)
            fill_o.data.energy = max(1400.0, base_f + warmth * 3400.0 + float(st.get('caustic_strength', 0.0)) * 2200.0)
            if layout == 'urban_street_block':
                fill_o.data.color = (
                    min(1.0, 0.78 + warmth * 0.22),
                    min(1.0, 0.88 + warmth * 0.04),
                    max(0.55, 1.0 - warmth * 0.36),
                )
            elif layout == 'eternal_night_city':
                w01 = max(0.0, min(1.0, warmth))
                fill_o.data.color = (0.48 + 0.50 * w01, 0.64 + 0.24 * w01, 0.96 - 0.36 * w01)
            if frame is not None:
                fill_o.data.keyframe_insert('energy', frame=frame)
                fill_o.data.keyframe_insert('color', frame=frame)

        # 4. Analytic river/underwater flow & caustic shader
        if self.water_info is not None:
            wm = bpy.data.materials.get(self.water_info['material_name'])
            if wm is not None and getattr(wm, 'node_tree', None):
                nf = wm.node_tree.nodes.get('ctl_water_flow')
                if nf is not None:
                    nf.outputs[0].default_value = -float(t) * float(self.water_info.get('flow_speed', 1.2))
                    if frame is not None:
                        nf.outputs[0].keyframe_insert('default_value', frame=frame)
                nc = wm.node_tree.nodes.get('ctl_caustic_strength')
                if nc is not None:
                    nc.outputs[0].default_value = float(st.get('caustic_strength', 0.55))
                    if frame is not None:
                        nc.outputs[0].keyframe_insert('default_value', frame=frame)

        return st

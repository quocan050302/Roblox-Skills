"""Plan -> Build Settlement, Bridge, Path, Stair & Interior Adapter (R3.A3 + R3.R1).

Implements Sketch3D's plan->build discipline cleanly in MIT Python/bmesh (zero cv2/shapely bloat,
zero mainfile/factory resets!):
  - Buildings sit on exact terrain Z with buried foundation plinths (ZERO floating houses)
  - Distinct stylized silhouettes per biome (summer cottage, winter snow-capped chalet, sky tower,
    eternal-night lantern hall with open doorway & furnished interior anchor)
  - Walkable bridges connecting BOTH riverbanks / floating islands with deck arch, bank abutments,
    stone piers, timber/stone deck, and guardrails — returning exact WalkableSurface elevation!
  - Paved paths & stone stairs following terrain elevation cleanly
  - Street lanterns with dynamic emission control (`ctl_lantern_glow`) driven by `world_events.py`!
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

from .biome import hex_rgba
from .terrain_adapter import TerrainField


class WalkableSurface:
    """Analytic walkable elevation override for bridges, stairs, and interior floors."""

    def __init__(
        self,
        surface_id: str,
        kind: str,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        width: float,
        z_start: float,
        z_end: float,
        arch_height: float = 0.0,
    ):
        self.surface_id = surface_id
        self.kind = kind
        self.x0, self.y0 = float(x0), float(y0)
        self.x1, self.y1 = float(x1), float(y1)
        self.width = float(width)
        self.z_start = float(z_start)
        self.z_end = float(z_end)
        self.arch_height = float(arch_height)
        self.dx = self.x1 - self.x0
        self.dy = self.y1 - self.y0
        self.length = max(math.hypot(self.dx, self.dy), 1e-6)
        self.ux, self.uy = self.dx / self.length, self.dy / self.length
        self.nx, self.ny = -self.uy, self.ux

    def sample_if_on(self, x: float, y: float, margin: float = 0.35) -> Optional[float]:
        rx, ry = float(x) - self.x0, float(y) - self.y0
        along = rx * self.ux + ry * self.uy
        across = abs(rx * self.nx + ry * self.ny)
        if -margin <= along <= self.length + margin and across <= self.width * 0.5 + margin:
            u = max(0.0, min(1.0, along / self.length))
            z_lin = self.z_start + (self.z_end - self.z_start) * u
            z_arch = self.arch_height * math.sin(math.pi * u)
            return z_lin + z_arch
        return None


def compute_walkable_surfaces(world_spec: Dict[str, Any], field: TerrainField) -> List[WalkableSurface]:
    """Pure-Python walkable surface solver (usable both outside Blender in preflight/tests and inside compile)."""
    surfaces: List[WalkableSurface] = []
    terr = world_spec.get('terrain') or {}
    water_z = float((world_spec.get('water') or {}).get('water_z', terr.get('water_z', -0.9)))

    for i, br in enumerate(world_spec.get('bridges') or []):
        bid = str(br.get('id') or f'bridge_{i}')
        s0 = br.get('start', [-8.0, 0.0])
        s1 = br.get('end', [8.0, 0.0])
        bw = float(br.get('width', 4.4))
        z0 = field.sample_z(float(s0[0]), float(s0[1]))
        z1 = field.sample_z(float(s1[0]), float(s1[1]))
        # Ensure deck sits cleanly above water surface with explicit bridge clearance (>= 1.2 studs)
        min_deck = water_z + float(br.get('min_water_clearance', 1.4)) if terr.get('river_enabled') else min(z0, z1)
        z0_d = max(z0 + 0.15, min_deck)
        z1_d = max(z1 + 0.15, min_deck)
        arch = float(br.get('arch_height', 0.9))
        surfaces.append(WalkableSurface(bid, 'bridge', s0[0], s0[1], s1[0], s1[1], bw, z0_d, z1_d, arch))

    interior_centers: List[Tuple[float, float]] = []
    for i, inter in enumerate(world_spec.get('interiors') or []):
        iid = str(inter.get('id') or f'interior_{i}')
        at = inter.get('at', [0.0, 0.0])
        sz = inter.get('size', [12.0, 12.0, 8.0])
        fz = float(inter.get('floor_z', field.sample_z(float(at[0]), float(at[1])) + 0.12))
        interior_centers.append((float(at[0]), float(at[1])))
        surfaces.append(WalkableSurface(
            iid, 'interior_floor',
            float(at[0]) - float(sz[0]) * 0.5, float(at[1]),
            float(at[0]) + float(sz[0]) * 0.5, float(at[1]),
            float(sz[1]), fz, fz, 0.0,
        ))

    # Auto-register walkable interior floor for open_front / open_front_interior buildings not already covered!
    for i, bld in enumerate(world_spec.get('buildings') or []):
        if not (bld.get('open_front') or bld.get('open_front_interior') or bld.get('open_door')):
            continue
        at = bld.get('at', [0.0, 0.0])
        bx, by = float(at[0]), float(at[1])
        if any(math.hypot(bx - ix, by - iy) < 2.5 for ix, iy in interior_centers):
            continue
        bid = str(bld.get('id') or f'bldg_{i}')
        sz = bld.get('size', [10.0, 9.0, 8.0])
        fz = float(bld.get('floor_z', field.sample_z(bx, by) + 0.16))
        interior_centers.append((bx, by))
        surfaces.append(WalkableSurface(
            f'{bid}_floor', 'interior_floor',
            bx - float(sz[0]) * 0.48, by,
            bx + float(sz[0]) * 0.48, by,
            float(sz[1]) * 0.94, fz, fz, 0.0,
        ))

    for i, st in enumerate(world_spec.get('stairs') or []):
        sid = str(st.get('id') or f'stair_{i}')
        s0 = st.get('start', [0.0, 0.0])
        s1 = st.get('end', [0.0, 4.0])
        sw = float(st.get('width', 3.4))
        z0 = float(st.get('z_start', field.sample_z(float(s0[0]), float(s0[1]))))
        z1 = float(st.get('z_end', field.sample_z(float(s1[0]), float(s1[1]))))
        surfaces.append(WalkableSurface(sid, 'stairs', s0[0], s0[1], s1[0], s1[1], sw, z0, z1, 0.0))
    return surfaces


def sample_walkable_z(x: float, y: float, field: TerrainField, surfaces: List[WalkableSurface]) -> float:
    """Return authoritative walkable Z at `(x, y)` considering bridges/stairs/interiors over terrain."""
    z_best = field.sample_z(x, y)
    for surf in surfaces:
        zs = surf.sample_if_on(x, y)
        if zs is not None:
            z_best = max(z_best, zs) if surf.kind == 'bridge' else zs
    return z_best


def _make_mat(name: str, hex_col: str, rough: float = 0.65, metal: float = 0.0, emit: float = 0.0, emit_col: Optional[str] = None) -> Any:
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
        bsdf.inputs['Metallic'].default_value = metal
        if emit > 0.0 or emit_col:
            bsdf.inputs['Emission Color'].default_value = hex_rgba(emit_col or hex_col)
            bsdf.inputs['Emission Strength'].default_value = emit
    return m


def _make_dynamic_lantern_mat(name: str = 'RBX_WorldLanternEmit', hex_col: str = '#ffbd59', base_emit: float = 4.0) -> Any:
    import bpy
    m = bpy.data.materials.get(name)
    if m is not None:
        return m
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes.get('Principled BSDF')
    bsdf.inputs['Base Color'].default_value = hex_rgba(hex_col)
    bsdf.inputs['Roughness'].default_value = 0.25
    bsdf.inputs['Emission Color'].default_value = hex_rgba(hex_col)
    val = nt.nodes.new('ShaderNodeValue')
    val.name = 'ctl_lantern_glow'
    val.label = 'ctl_lantern_glow'
    val.outputs[0].default_value = float(base_emit)
    nt.links.new(val.outputs[0], bsdf.inputs['Emission Strength'])
    return m


def _box_mesh(bm: Any, center: Tuple[float, float, float], size: Tuple[float, float, float], rot_z: float = 0.0) -> None:
    import bmesh
    from mathutils import Matrix
    mat = Matrix.Translation(center) @ Matrix.Rotation(rot_z, 4, 'Z') @ Matrix.Diagonal((size[0], size[1], size[2], 1.0))
    bmesh.ops.create_cube(bm, size=1.0, matrix=mat)


def _new_obj_from_bm(bm: Any, name: str, collection: Any, mat: Any, bevel: float = 0.0) -> Any:
    import bpy
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    if mat is not None:
        me.materials.append(mat)
    ob = bpy.data.objects.new(name, me)
    collection.objects.link(ob)
    if bevel > 0.0:
        md = ob.modifiers.new('Bevel', 'BEVEL')
        md.width = bevel
        md.segments = 1
        md.limit_method = 'ANGLE'
    return ob


def build_settlement_blender(
    world_spec: Dict[str, Any],
    field: TerrainField,
    surfaces: List[WalkableSurface],
    collection: Any,
    origin: Tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> Dict[str, Any]:
    """Construct settlement via R3.R1 MIT Sketch3D modular architecture (default) or explicit `legacy_simple` mode."""
    arch_mode = str(world_spec.get('architecture_mode') or 'modular_sketch3d')
    if arch_mode == 'modular_sketch3d':
        from .architecture_adapter import build_modular_settlement_blender
        return build_modular_settlement_blender(world_spec, field, surfaces, collection, origin=origin)
    if arch_mode != 'legacy_simple':
        raise RuntimeError(f'Unsupported architecture_mode: {arch_mode!r}')

    import bmesh
    import bpy

    ox, oy, oz = origin
    m_wood = _make_mat('RBX_W_Wood', '#8a5d3b', rough=0.72)
    m_wood_dark = _make_mat('RBX_W_WoodDark', '#5c3c24', rough=0.78)
    m_stone = _make_mat('RBX_W_Stone', '#7f848c', rough=0.84)
    m_path_sum = _make_mat('RBX_W_PathWarm', '#b59d78', rough=0.88)
    m_path_win = _make_mat('RBX_W_PathFrost', '#bcc8d6', rough=0.76)
    m_snow_cap = _make_mat('RBX_W_SnowRoof', '#f2f7ff', rough=0.52)
    m_roof_sum = _make_mat('RBX_W_RoofTerra', '#b84b36', rough=0.70)
    m_roof_win = _make_mat('RBX_W_RoofSlate', '#3c4d63', rough=0.68)
    m_roof_night = _make_mat('RBX_W_RoofNight', '#252a38', rough=0.55)
    m_wall_sum = _make_mat('RBX_W_WallCream', '#efe4ce', rough=0.76)
    m_wall_win = _make_mat('RBX_W_WallPine', '#cdd9e6', rough=0.72)
    m_wall_night = _make_mat('RBX_W_WallBasalt', '#343b4d', rough=0.60)
    m_metal = _make_mat('RBX_W_Iron', '#2d3138', rough=0.45, metal=0.75)
    m_lantern = _make_dynamic_lantern_mat(
        base_emit=7.0 if world_spec.get('layout') == 'eternal_night_city' else 3.0
    )

    built_report: Dict[str, Any] = {
        'architecture_mode': 'legacy_simple',
        'bridges_built': [],
        'buildings_built': [],
        'paths_built': [],
        'stairs_built': [],
        'lantern_lights': [],
        'doors': [],
        'contact_anchors': [],
    }

    # 1. Bridges
    surf_by_id = {s.surface_id: s for s in surfaces if s.kind == 'bridge'}
    for i, br in enumerate(world_spec.get('bridges') or []):
        bid = str(br.get('id') or f'bridge_{i}')
        surf = surf_by_id.get(bid)
        if surf is None:
            continue
        ang = math.atan2(surf.dy, surf.dx)
        n_planks = max(8, int(round(surf.length / 0.85)))
        bm_deck = bmesh.new()
        bm_rail = bmesh.new()
        bm_pier = bmesh.new()

        for k in range(n_planks):
            u = (k + 0.5) / n_planks
            px = surf.x0 + surf.dx * u
            py = surf.y0 + surf.dy * u
            pz = surf.z_start + (surf.z_end - surf.z_start) * u + surf.arch_height * math.sin(math.pi * u)
            plank_len = (surf.length / n_planks) * 0.94
            _box_mesh(bm_deck, (ox + px, oy + py, oz + pz - 0.18), (plank_len, surf.width, 0.36), rot_z=ang)
            if k % 3 == 0 or k == n_planks - 1:
                for side in (-1.0, 1.0):
                    rx = px + surf.nx * side * (surf.width * 0.5 - 0.18)
                    ry = py + surf.ny * side * (surf.width * 0.5 - 0.18)
                    _box_mesh(bm_rail, (ox + rx, oy + ry, oz + pz + 0.85), (0.28, 0.28, 1.75), rot_z=ang)
        n_segs = 10
        for k in range(n_segs):
            u0, u1 = k / n_segs, (k + 1) / n_segs
            um = 0.5 * (u0 + u1)
            px = surf.x0 + surf.dx * um
            py = surf.y0 + surf.dy * um
            pz = surf.z_start + (surf.z_end - surf.z_start) * um + surf.arch_height * math.sin(math.pi * um)
            seg_l = surf.length / n_segs + 0.12
            for side in (-1.0, 1.0):
                rx = px + surf.nx * side * (surf.width * 0.5 - 0.18)
                ry = py + surf.ny * side * (surf.width * 0.5 - 0.18)
                _box_mesh(bm_rail, (ox + rx, oy + ry, oz + pz + 1.62), (seg_l, 0.22, 0.22), rot_z=ang)
                _box_mesh(bm_rail, (ox + rx, oy + ry, oz + pz + 0.92), (seg_l, 0.16, 0.16), rot_z=ang)

        for u_pier in (0.04, 0.33, 0.67, 0.96):
            px = surf.x0 + surf.dx * u_pier
            py = surf.y0 + surf.dy * u_pier
            pz_top = surf.z_start + (surf.z_end - surf.z_start) * u_pier + surf.arch_height * math.sin(math.pi * u_pier) - 0.32
            gz = field.sample_z(px, py)
            pz_bot = min(gz - 2.0, pz_top - 4.0)
            h_p = max(1.0, pz_top - pz_bot)
            _box_mesh(bm_pier, (ox + px, oy + py, oz + pz_bot + h_p * 0.5), (1.4, surf.width + 0.5, h_p), rot_z=ang)

        _new_obj_from_bm(bm_deck, f'BridgeDeck_{bid}', collection, m_wood, bevel=0.03)
        _new_obj_from_bm(bm_rail, f'BridgeRail_{bid}', collection, m_wood_dark, bevel=0.02)
        _new_obj_from_bm(bm_pier, f'BridgePier_{bid}', collection, m_stone, bevel=0.04)
        built_report['bridges_built'].append({
            'id': bid, 'start': [surf.x0, surf.y0, round(surf.z_start, 3)],
            'end': [surf.x1, surf.y1, round(surf.z_end, 3)],
            'length': round(surf.length, 2), 'width': surf.width,
        })

    # 2. Walkable Paths
    for i, pth in enumerate(world_spec.get('paths') or []):
        pid = str(pth.get('id') or f'path_{i}')
        pts = pth.get('points') or []
        pw = float(pth.get('width', 3.2))
        bm_warm = bmesh.new()
        bm_cold = bmesh.new()
        step_count = 0
        for a, b in zip(pts[:-1], pts[1:]):
            ax, ay, bx, by = float(a[0]), float(a[1]), float(b[0]), float(b[1])
            seg_len = math.hypot(bx - ax, by - ay)
            if seg_len < 0.2:
                continue
            ang = math.atan2(by - ay, bx - ax)
            n_sub = max(2, int(round(seg_len / 1.4)))
            for k in range(n_sub):
                u = (k + 0.5) / n_sub
                px, py = ax + (bx - ax) * u, ay + (by - ay) * u
                if any(s.sample_if_on(px, py, margin=-0.3) is not None for s in surf_by_id.values()):
                    continue
                pz = field.sample_z(px, py)
                bw = field.sample_biome_winter(px, py)
                target_bm = bm_cold if bw >= 0.5 else bm_warm
                _box_mesh(target_bm, (ox + px, oy + py, oz + pz - 0.11), (seg_len / n_sub + 0.12, pw, 0.24), rot_z=ang)
                step_count += 1
        if len(bm_warm.verts):
            _new_obj_from_bm(bm_warm, f'PathWarm_{pid}', collection, m_path_sum)
        else:
            bm_warm.free()
        if len(bm_cold.verts):
            _new_obj_from_bm(bm_cold, f'PathFrost_{pid}', collection, m_path_win)
        else:
            bm_cold.free()
        built_report['paths_built'].append({'id': pid, 'segments': step_count})

    # 3. Buildings
    for i, bld in enumerate(world_spec.get('buildings') or []):
        bid = str(bld.get('id') or f'bldg_{i}')
        bx, by = float(bld['at'][0]), float(bld['at'][1])
        sx, sy, sz_h = [float(v) for v in bld.get('size', [8.0, 7.5, 6.8])]
        yaw_rad = math.radians(float(bld.get('yaw', 0.0)))
        gz = field.sample_z(bx, by)
        bw = field.sample_biome_winter(bx, by)
        bstyle_raw = str(bld.get('style') or ('night' if world_spec.get('layout') == 'eternal_night_city' else ('winter' if bw >= 0.5 else 'summer'))).lower()
        is_night = 'night' in bstyle_raw
        is_winter = 'winter' in bstyle_raw
        bstyle = 'night' if is_night else ('winter' if is_winter else 'summer')

        wall_m = m_wall_night if is_night else (m_wall_win if is_winter else m_wall_sum)
        roof_m = m_roof_night if is_night else (m_roof_win if is_winter else m_roof_sum)
        if bld.get('wall_color'):
            wall_m = _make_mat(f'RBX_W_Wall_{bid}', str(bld['wall_color']), rough=0.74)
        if bld.get('roof_color'):
            roof_m = _make_mat(f'RBX_W_Roof_{bid}', str(bld['roof_color']), rough=0.66)

        bm_found = bmesh.new()
        bm_wall = bmesh.new()
        bm_roof = bmesh.new()
        bm_trim = bmesh.new()
        bm_win = bmesh.new()
        bm_snow = bmesh.new()

        c_rot, s_rot = math.cos(yaw_rad), math.sin(yaw_rad)
        def _wpt(lx: float, ly: float, lz: float) -> Tuple[float, float, float]:
            return (ox + bx + lx * c_rot - ly * s_rot, oy + by + lx * s_rot + ly * c_rot, oz + gz + lz)

        _box_mesh(bm_found, (ox + bx, oy + by, oz + gz - 1.2), (sx + 0.6, sy + 0.6, 3.0), rot_z=yaw_rad)
        is_open = bool(bld.get('open_front') or bld.get('open_front_interior'))
        if is_open:
            wt = 0.65
            _box_mesh(bm_wall, _wpt(0.0, sy * 0.5 - wt * 0.5, 0.3 + sz_h * 0.5), (sx, wt, sz_h), rot_z=yaw_rad)
            _box_mesh(bm_wall, _wpt(-sx * 0.5 + wt * 0.5, 0.0, 0.3 + sz_h * 0.5), (wt, sy, sz_h), rot_z=yaw_rad)
            _box_mesh(bm_wall, _wpt(sx * 0.5 - wt * 0.5, 0.0, 0.3 + sz_h * 0.5), (wt, sy, sz_h), rot_z=yaw_rad)
            lintel_h = max(1.2, sz_h - 6.2)
            _box_mesh(bm_wall, _wpt(0.0, -sy * 0.5 + wt * 0.5, 0.3 + 6.2 + lintel_h * 0.5), (sx, wt, lintel_h), rot_z=yaw_rad)
            _box_mesh(bm_win, _wpt(0.0, sy * 0.30, 2.2), (2.2, 1.4, 2.4), rot_z=yaw_rad)
        else:
            _box_mesh(bm_wall, (ox + bx, oy + by, oz + gz + 0.3 + sz_h * 0.5), (sx, sy, sz_h), rot_z=yaw_rad)

        for cx_s in (-1.0, 1.0):
            for cy_s in (-1.0, 1.0):
                _box_mesh(bm_trim, _wpt(cx_s * sx * 0.5, cy_s * sy * 0.5, 0.3 + sz_h * 0.5), (0.55, 0.55, sz_h + 0.1), rot_z=yaw_rad)

        if not is_open:
            _box_mesh(bm_trim, _wpt(0.0, -sy * 0.5 - 0.08, 2.2), (2.4, 0.35, 3.8), rot_z=yaw_rad)
        door_world = _wpt(0.0, -sy * 0.5 - 0.6, 0.3)
        built_report['doors'].append({'building_id': bid, 'pos': [round(door_world[0] - ox, 2), round(door_world[1] - oy, 2), round(gz, 2)]})

        for wx_s in (-1.0, 1.0):
            if not is_open:
                _box_mesh(bm_win, _wpt(wx_s * sx * 0.28, -sy * 0.5 - 0.06, 0.3 + sz_h * 0.62), (1.45, 0.18, 1.45), rot_z=yaw_rad)
            _box_mesh(bm_win, _wpt(wx_s * sx * 0.28, sy * 0.5 + 0.06, 0.3 + sz_h * 0.62), (1.45, 0.18, 1.45), rot_z=yaw_rad)
        for sx_s in (-1.0, 1.0):
            _box_mesh(bm_win, _wpt(sx_s * (sx * 0.5 + 0.06), 0.0, 0.3 + sz_h * 0.55), (0.18, 1.6, 1.5), rot_z=yaw_rad)

        roof_base_z = 0.3 + sz_h
        tiers = 5
        for t in range(tiers):
            frac = t / float(tiers)
            tw = (sx + 1.4) * (1.0 - frac * 0.82)
            td = sy + 1.2
            tz = roof_base_z + t * 0.62 + 0.32
            _box_mesh(bm_roof, _wpt(0.0, 0.0, tz), (tw, td, 0.68), rot_z=yaw_rad)
            if bstyle == 'winter':
                _box_mesh(bm_snow, _wpt(0.0, 0.0, tz + 0.36), (tw + 0.16, td + 0.14, 0.26), rot_z=yaw_rad)
        _box_mesh(bm_found, _wpt(sx * 0.28, sy * 0.18, roof_base_z + 2.4), (1.1, 1.1, 3.2), rot_z=yaw_rad)

        _new_obj_from_bm(bm_found, f'BldgFound_{bid}', collection, m_stone, bevel=0.04)
        _new_obj_from_bm(bm_wall, f'BldgWall_{bid}', collection, wall_m, bevel=0.04)
        _new_obj_from_bm(bm_roof, f'BldgRoof_{bid}', collection, roof_m, bevel=0.03)
        _new_obj_from_bm(bm_trim, f'BldgTrim_{bid}', collection, m_wood_dark, bevel=0.02)
        _new_obj_from_bm(bm_win, f'BldgWin_{bid}', collection, m_lantern)
        if len(bm_snow.verts):
            _new_obj_from_bm(bm_snow, f'BldgSnow_{bid}', collection, m_snow_cap, bevel=0.04)
        else:
            bm_snow.free()

        built_report['buildings_built'].append({
            'id': bid, 'at': [bx, by, round(gz, 3)], 'size': [sx, sy, sz_h], 'style': bstyle,
        })

    # 4. Walkable Open-Front Interior Rooms
    for i, inter in enumerate(world_spec.get('interiors') or []):
        iid = str(inter.get('id') or f'interior_{i}')
        ix, iy = float(inter['at'][0]), float(inter['at'][1])
        sx, sy, sz_h = [float(v) for v in inter.get('size', [12.0, 10.0, 7.5])]
        fz = float(inter.get('floor_z', field.sample_z(ix, iy) + 0.12))
        bm_i = bmesh.new()
        bm_iw = bmesh.new()
        _box_mesh(bm_i, (ox + ix, oy + iy, oz + fz - 0.25), (sx, sy, 0.5))
        _box_mesh(bm_iw, (ox + ix, oy + iy + sy * 0.5, oz + fz + sz_h * 0.5), (sx, 0.6, sz_h))
        _box_mesh(bm_iw, (ox + ix - sx * 0.5, oy + iy, oz + fz + sz_h * 0.5), (0.6, sy, sz_h))
        _box_mesh(bm_iw, (ox + ix + sx * 0.5, oy + iy, oz + fz + sz_h * 0.5), (0.6, sy, sz_h))
        _box_mesh(bm_i, (ox + ix, oy + iy, oz + fz + sz_h), (sx + 0.6, sy + 0.6, 0.6))
        _new_obj_from_bm(bm_i, f'InteriorFloor_{iid}', collection, m_wood)
        _new_obj_from_bm(bm_iw, f'InteriorWalls_{iid}', collection, m_wall_night)
        ld = bpy.data.lights.new(f'InteriorLight_{iid}', 'POINT')
        ld.color = (1.0, 0.80, 0.50)
        ld.energy = 3200.0
        ld.shadow_soft_size = 1.4
        lo = bpy.data.objects.new(f'InteriorLight_{iid}', ld)
        lo.location = (ox + ix, oy + iy - 0.8, oz + fz + sz_h - 1.4)
        collection.objects.link(lo)
        built_report['lantern_lights'].append(lo.name)

    # 5. Street Lanterns
    lantern_spots = list(world_spec.get('lanterns') or [])
    if not lantern_spots:
        for br in world_spec.get('bridges') or []:
            s0, s1 = br.get('start', [-8, 0]), br.get('end', [8, 0])
            lantern_spots.append([float(s0[0]) - 1.2, float(s0[1]) + 2.8])
            lantern_spots.append([float(s1[0]) + 1.2, float(s1[1]) + 2.8])
    for li, lpt in enumerate(lantern_spots[:12]):
        lx, ly = float(lpt[0]), float(lpt[1])
        lz = field.sample_z(lx, ly)
        bm_p = bmesh.new()
        bm_g = bmesh.new()
        _box_mesh(bm_p, (ox + lx, oy + ly, oz + lz + 2.6), (0.28, 0.28, 5.2))
        _box_mesh(bm_p, (ox + lx, oy + ly, oz + lz + 5.4), (0.95, 0.95, 0.25))
        _box_mesh(bm_g, (ox + lx, oy + ly, oz + lz + 4.9), (0.62, 0.62, 0.78))
        _new_obj_from_bm(bm_p, f'LanternPost_{li}', collection, m_metal)
        _new_obj_from_bm(bm_g, f'LanternBulb_{li}', collection, m_lantern)
        if li < 6:
            ld = bpy.data.lights.new(f'WorldLanternLight_{li}', 'POINT')
            ld.color = (1.0, 0.76, 0.42)
            ld.energy = 1600.0 if world_spec.get('layout') == 'eternal_night_city' else 350.0
            ld.shadow_soft_size = 0.6
            lo = bpy.data.objects.new(f'WorldLanternLight_{li}', ld)
            lo.location = (ox + lx, oy + ly, oz + lz + 4.8)
            collection.objects.link(lo)
            built_report['lantern_lights'].append(lo.name)

    return built_report

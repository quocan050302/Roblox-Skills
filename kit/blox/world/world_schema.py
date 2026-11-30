"""Typed World Contract, Strict Validator & Immutable World Manifest Exporter (R3 + R3.R1).

Backwards-compatible across:
  - `schema_version == '1.0'` (original R3 specs — 100% preserved)
  - `schema_version == '1.1'` (R3.R1 universal world specification: arbitrary region polygons/mediums,
    modular Sketch3D architecture families, stairs, interactive contact anchors, navigation graphs,
    continuity ledgers, scene budgets, and required semantic QA evidence targets).

Units convention:
  - 1 Blender world unit = 1 Roblox stud (logical scale: 1 stud = 0.28 m; adult actor height ~5.5 studs)
  - Z-up right-handed coordinate frame, consistent with kit/blox/sets.py & chars.py.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

WORLD_SCHEMA_VERSION = '1.1'
SUPPORTED_WORLD_SCHEMA_VERSIONS = {'1.0', '1.1'}
STUDS_PER_METER = 1.0 / 0.28

VALID_LAYOUTS = {
    'two_biome_valley',
    'floating_islands',
    'eternal_night_city',
    'terrain_generator_patch',
    'flat_custom',
    # R3.R1 generalized multi-purpose world layouts
    'underwater_habitat',
    'urban_street_block',
    'dense_hill_town',
    'custom_universal',
}

VALID_BIOMES = {
    'summer_meadow',
    'winter_snow',
    'autumn_woods',
    'sky_emerald',
    'sky_crystal',
    'night_basalt',
    'night_lantern',
    'desert_dunes',
    'temperate_park',
    # R3.R1 universal biomes & mediums
    'coral_reef',
    'reef_interior_dry',
    'urban_cobble',
    'market_plaza',
    'coastal_cliff',
    'alpine_stone',
}

VALID_MEDIUMS = {'air', 'underwater', 'sky', 'indoor'}
VALID_ARCH_MODES = {'modular_sketch3d', 'legacy_simple'}
VALID_BUILDING_FAMILIES = {
    'storybook_cottage',
    'winter_chalet',
    'market_shopfront',
    'night_sanctum',
    'reef_dome_hall',
    'sky_observatory',
    'school_hall',
    'civic_hall',
    # Legacy aliases kept valid for 1.0 specs
    'summer_cottage',
    'night_tower',
    'summer',
    'winter',
    'night',
}
VALID_ROOF_KINDS = {'gable', 'hip', 'pitch', 'flat', 'dome', 'cone'}
VALID_INTERACT_KINDS = {'rail', 'door_handle', 'crate', 'pedestal', 'desk', 'lantern', 'sign', 'prop'}

VALID_WEATHER_KINDS = {'none', 'snow', 'rain', 'drizzle', 'wind_gust', 'fireflies', 'mist', 'lantern_glow', 'bubbles'}
VALID_EVENT_ACTIONS = {
    'set_snow_cover',
    'set_wetness',
    'set_weather',
    'set_time_of_day',
    'set_lantern_glow',
    'bloom_wave',
    'frost_advance',
    'clear_sky',
    'water_caustic_pulse',
    'sunlight_shift',
    'snow_melt',
    'door_open',
}


def _is_finite_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _check_vec(v: Any, dim: int, label: str, errs: List[str]) -> Optional[List[float]]:
    if not isinstance(v, (list, tuple)) or len(v) != dim:
        errs.append(f'{label} must be a {dim}-element numeric list')
        return None
    out = []
    for i, x in enumerate(v):
        if not _is_finite_num(x):
            errs.append(f'{label}[{i}] is non-finite or non-numeric: {x!r}')
            return None
        out.append(float(x))
    return out


def _polygon_area_2d(pts: List[Tuple[float, float]]) -> float:
    area = 0.0
    n = len(pts)
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        area += x0 * y1 - x1 * y0
    return 0.5 * abs(area)


def _point_to_seg_dist2d(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    dx, dy = bx - ax, by - ay
    l2 = dx * dx + dy * dy
    if l2 <= 1e-12:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / l2))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def _seg_intersects_aabb_2d(
    a: Tuple[float, float], b: Tuple[float, float],
    x0: float, x1: float, y0: float, y1: float,
) -> bool:
    """Liang-Barsky 2D segment vs AABB intersection test."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    t0, t1 = 0.0, 1.0
    for p, q in ((-dx, a[0] - x0), (dx, x1 - a[0]), (-dy, a[1] - y0), (dy, y1 - a[1])):
        if abs(p) <= 1e-12:
            if q < 0.0:
                return False
        else:
            r = q / p
            if p < 0.0:
                if r > t1:
                    return False
                t0 = max(t0, r)
            else:
                if r < t0:
                    return False
                t1 = min(t1, r)
    return t0 <= t1


def normalize_world_spec(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Return a normalized copy of `spec['world']` preserving 1.0 specs and filling 1.1 defaults."""
    if not isinstance(raw, dict):
        raise ValueError('world spec must be a JSON object')
    w = json.loads(json.dumps(raw))
    sv = str(w.get('schema_version') or WORLD_SCHEMA_VERSION)
    w['schema_version'] = sv
    w.setdefault('world_id', 'world_default')
    w.setdefault('seed', 42)
    w.setdefault('units', 'roblox_stud')
    w.setdefault('up_axis', 'Z')
    w.setdefault('actor_scale', 1.0)
    w.setdefault('layout', 'two_biome_valley')
    w.setdefault('architecture_mode', 'modular_sketch3d' if sv >= '1.1' else 'modular_sketch3d')
    w.setdefault('bounds', {'x': [-60.0, 60.0], 'y': [-60.0, 60.0], 'z': [-12.0, 48.0]})

    terrain = dict(w.get('terrain') or {})
    terrain.setdefault('source', 'hybrid_terrain_generator')
    terrain.setdefault('grid_w', 72)
    terrain.setdefault('grid_h', 72)
    terrain.setdefault('relief_amp', 6.0)
    terrain.setdefault('use_upstream_terrain_gen', True)
    terrain.setdefault('require_upstream', False)
    terrain.setdefault('river_enabled', w['layout'] == 'two_biome_valley')
    terrain.setdefault('river_x_center', 0.0)
    terrain.setdefault('river_half_width', 6.5)
    terrain.setdefault('river_bed_z', -3.2)
    terrain.setdefault('water_z', -0.9)
    terrain.setdefault('flat', w['layout'] in ('flat_custom', 'urban_street_block'))
    w['terrain'] = terrain

    w.setdefault('regions', [])
    w.setdefault('biome_override', None)
    w.setdefault('paths', [])
    w.setdefault('bridges', [])
    w.setdefault('stairs', [])
    w.setdefault('buildings', [])
    w.setdefault('interiors', [])
    w.setdefault('props', [])
    w.setdefault('contact_anchors', {})
    w.setdefault('navigation_graph', {'nodes': {}, 'edges': []})
    w.setdefault('anchors', {})
    w.setdefault('walkable_surfaces', [])
    w.setdefault('vegetation', {
        'enabled': True, 'density': 1.0, 'lod_far_dist': 75.0,
        'road_clearance': 3.2, 'water_clearance': 2.5, 'door_clearance': 4.5, 'max_slope_deg': 32.0,
    })
    w.setdefault('water', {
        'enabled': bool(terrain.get('river_enabled') or w['layout'] == 'underwater_habitat'),
        'water_z': float(terrain.get('water_z', -0.9)),
        'flow_speed': 1.2,
        'shore_foam': True,
        'optics_preset': 'coastal' if w['layout'] == 'underwater_habitat' else 'mountain_lake',
    })
    w.setdefault('weather', {'zones': [], 'wind_strength': 0.35, 'time_of_day': 'day'})
    w.setdefault('world_events', [])
    w.setdefault('camera_plan', {})
    w.setdefault('required_semantic_evidence', {'region_ids': [], 'event_ids': []})
    w.setdefault('continuity_ledger', {'persistent_world_id': w['world_id'], 'cast_ids': [], 'prop_ids': []})
    w.setdefault('lod', {'near_dist': 28.0, 'far_dist': 75.0, 'max_instances': 2500})
    w.setdefault('resource_limits', {'max_terrain_verts': 20000, 'max_instances': 3500, 'max_buildings': 40, 'max_triangles': 250000})
    return w


def validate_world_spec(raw: Dict[str, Any]) -> Tuple[bool, List[str], List[str], Dict[str, Any]]:
    """Strictly validate a v1.0 or v1.1 world spec. Fails closed on NaN, bad units, overlaps, broken routes, or invalid IDs."""
    errs: List[str] = []
    warns: List[str] = []
    try:
        w = normalize_world_spec(raw)
    except Exception as exc:
        return False, [str(exc)], [], {}

    if str(w.get('schema_version')) not in SUPPORTED_WORLD_SCHEMA_VERSIONS:
        errs.append(f'Unsupported world schema_version: {w.get("schema_version")!r} (supported: {sorted(SUPPORTED_WORLD_SCHEMA_VERSIONS)})')
    wid = str(w.get('world_id') or '').strip()
    if not wid or any(c in wid for c in '/\\:*?"<>|'):
        errs.append(f'Invalid world_id: {wid!r}')
    if not isinstance(w.get('seed'), int) or isinstance(w.get('seed'), bool):
        errs.append(f'world.seed must be an integer, got {w.get("seed")!r}')
    if w.get('units') not in ('roblox_stud', 'meter'):
        errs.append(f'Incompatible world.units: {w.get("units")!r} (must be "roblox_stud" or "meter")')
    if w.get('up_axis') != 'Z':
        errs.append(f'Incompatible world.up_axis: {w.get("up_axis")!r} (Blender Z-up required)')
    if not _is_finite_num(w.get('actor_scale')) or float(w['actor_scale']) <= 0.1 or float(w['actor_scale']) > 5.0:
        errs.append(f'Invalid actor_scale: {w.get("actor_scale")!r}')
    if w.get('layout') not in VALID_LAYOUTS:
        errs.append(f'Invalid world.layout: {w.get("layout")!r}; valid: {sorted(VALID_LAYOUTS)}')
    if w.get('architecture_mode') not in VALID_ARCH_MODES:
        errs.append(f'Invalid architecture_mode: {w.get("architecture_mode")!r}; valid: {sorted(VALID_ARCH_MODES)}')

    # Bounds validation
    bounds = w.get('bounds') or {}
    for axis in ('x', 'y', 'z'):
        pair = _check_vec(bounds.get(axis), 2, f'world.bounds.{axis}', errs)
        if pair and pair[0] >= pair[1]:
            errs.append(f'world.bounds.{axis} min ({pair[0]}) must be < max ({pair[1]})')

    # Terrain validation
    terr = w.get('terrain') or {}
    gw, gh = terr.get('grid_w', 0), terr.get('grid_h', 0)
    if not isinstance(gw, int) or not isinstance(gh, int) or gw < 8 or gh < 8:
        errs.append(f'terrain grid_w/grid_h must be ints >= 8, got ({gw}, {gh})')
    elif gw * gh > int((w.get('resource_limits') or {}).get('max_terrain_verts', 20000)):
        errs.append(f'terrain vertex count {gw * gh} exceeds resource_limits.max_terrain_verts')
    for k in ('relief_amp', 'river_x_center', 'river_half_width', 'river_bed_z', 'water_z'):
        if k in terr and not _is_finite_num(terr[k]):
            errs.append(f'terrain.{k} must be finite numeric, got {terr[k]!r}')

    # Regions validation (supports x_range/y_range AND general 2D polygon masks!)
    regions = w.get('regions') or []
    if not isinstance(regions, list) or not regions:
        errs.append('world.regions must contain at least one region definition')
    seen_reg_ids = set()
    for i, reg in enumerate(regions):
        if not isinstance(reg, dict):
            errs.append(f'world.regions[{i}] must be a dict')
            continue
        rid = str(reg.get('id') or '').strip()
        if not rid or rid in seen_reg_ids:
            errs.append(f'world.regions[{i}] missing or duplicate id: {rid!r}')
        seen_reg_ids.add(rid)
        bid = str(reg.get('biome') or '')
        if bid not in VALID_BIOMES:
            errs.append(f'world.regions[{i}] invalid biome {bid!r}; valid: {sorted(VALID_BIOMES)}')
        med = str(reg.get('medium') or 'air')
        if med not in VALID_MEDIUMS:
            errs.append(f'world.regions[{i}] invalid medium {med!r}; valid: {sorted(VALID_MEDIUMS)}')
        if reg.get('polygon') is not None:
            poly_raw = reg['polygon']
            if not isinstance(poly_raw, list) or len(poly_raw) < 3:
                errs.append(f'world.regions[{i}].polygon must have >= 3 2D vertices')
            else:
                pts = []
                for j, pt in enumerate(poly_raw):
                    v = _check_vec(pt, 2, f'world.regions[{i}].polygon[{j}]', errs)
                    if v:
                        pts.append((v[0], v[1]))
                if len(pts) >= 3 and _polygon_area_2d(pts) < 1.0:
                    errs.append(f'world.regions[{i}].polygon has degenerate area < 1.0 sq stud')
        else:
            bx = _check_vec(reg.get('x_range'), 2, f'world.regions[{i}].x_range', errs)
            by = _check_vec(reg.get('y_range'), 2, f'world.regions[{i}].y_range', errs)
            if bx and bx[0] >= bx[1]:
                errs.append(f'world.regions[{i}].x_range invalid: {bx}')
            if by and by[0] >= by[1]:
                errs.append(f'world.regions[{i}].y_range invalid: {by}')

    # Paths validation
    paths = w.get('paths') or []
    path_segs: List[Tuple[str, Tuple[float, float], Tuple[float, float], float]] = []
    seen_path_ids = set()
    for i, pth in enumerate(paths):
        pid = str(pth.get('id') or f'path_{i}')
        if pid in seen_path_ids:
            errs.append(f'Duplicate path id: {pid!r}')
        seen_path_ids.add(pid)
        pts = pth.get('points') or []
        if len(pts) < 2:
            errs.append(f'world.paths[{i}] ({pid}) needs >= 2 points')
            continue
        pw = float(pth.get('width', 3.2))
        if not _is_finite_num(pw) or pw <= 0.2:
            errs.append(f'world.paths[{i}].width invalid: {pw!r}')
        clean_pts = []
        for j, pt in enumerate(pts):
            v = _check_vec(pt, 2, f'world.paths[{i}].points[{j}]', errs)
            if v:
                clean_pts.append((v[0], v[1]))
        for a, b in zip(clean_pts[:-1], clean_pts[1:]):
            if math.hypot(b[0] - a[0], b[1] - a[1]) < 1e-4:
                errs.append(f'world.paths[{i}] has zero-length segment')
            else:
                path_segs.append((pid, a, b, pw))

    # Bridges validation
    bridges = w.get('bridges') or []
    seen_br_ids = set()
    for i, br in enumerate(bridges):
        bid = str(br.get('id') or f'bridge_{i}')
        if bid in seen_br_ids:
            errs.append(f'Duplicate bridge id: {bid!r}')
        seen_br_ids.add(bid)
        p0 = _check_vec(br.get('start'), 2, f'world.bridges[{i}].start', errs)
        p1 = _check_vec(br.get('end'), 2, f'world.bridges[{i}].end', errs)
        bw = br.get('width', 4.4)
        if not _is_finite_num(bw) or float(bw) < 1.5:
            errs.append(f'world.bridges[{i}].width must be >= 1.5, got {bw!r}')
        if p0 and p1:
            span = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
            if span < 2.0:
                errs.append(f'world.bridges[{i}] ({bid}) span too short ({span:.2f} < 2.0)')
            if terr.get('river_enabled') and not br.get('skip_river_span_check'):
                rx = float(terr.get('river_x_center', 0.0))
                rhw = float(terr.get('river_half_width', 6.5))
                if not ((min(p0[0], p1[0]) <= rx - rhw + 0.5) and (max(p0[0], p1[0]) >= rx + rhw - 0.5)):
                    errs.append(
                        f'world.bridges[{i}] ({bid}) does not connect both riverbanks '
                        f'(x span [{min(p0[0], p1[0])}, {max(p0[0], p1[0])}] vs river [{rx - rhw}, {rx + rhw}])'
                    )

    # Stairs validation
    seen_st_ids = set()
    for i, st in enumerate(w.get('stairs') or []):
        sid = str(st.get('id') or f'stair_{i}')
        if sid in seen_st_ids:
            errs.append(f'Duplicate stair id: {sid!r}')
        seen_st_ids.add(sid)
        p0 = _check_vec(st.get('start'), 2, f'world.stairs[{i}].start', errs)
        p1 = _check_vec(st.get('end'), 2, f'world.stairs[{i}].end', errs)
        sw = st.get('width', 3.4)
        if not _is_finite_num(sw) or float(sw) < 1.2:
            errs.append(f'world.stairs[{i}].width must be >= 1.2, got {sw!r}')
        if p0 and p1 and math.hypot(p1[0] - p0[0], p1[1] - p0[1]) < 1.0:
            errs.append(f'world.stairs[{i}] ({sid}) span too short')

    # Buildings validation
    buildings = w.get('buildings') or []
    if len(buildings) > int((w.get('resource_limits') or {}).get('max_buildings', 40)):
        errs.append(f'Building count {len(buildings)} exceeds resource_limits.max_buildings')
    b_rects: List[Tuple[str, float, float, float, float, bool]] = []
    seen_bids = set()
    for i, bld in enumerate(buildings):
        bid = str(bld.get('id') or f'bldg_{i}')
        if bid in seen_bids:
            errs.append(f'Duplicate building id: {bid!r}')
        seen_bids.add(bid)
        fam = str(bld.get('family') or bld.get('style') or 'storybook_cottage')
        if fam not in VALID_BUILDING_FAMILIES:
            errs.append(f'world.buildings[{i}] ({bid}) unsupported family/style {fam!r}')
        if bld.get('roof_kind') and str(bld['roof_kind']) not in VALID_ROOF_KINDS:
            errs.append(f'world.buildings[{i}] ({bid}) invalid roof_kind {bld["roof_kind"]!r}')
        at = _check_vec(bld.get('at'), 2, f'world.buildings[{i}].at', errs)
        sz = _check_vec(bld.get('size', [8.0, 8.0, 7.0]), 3, f'world.buildings[{i}].size', errs)
        if not at or not sz:
            continue
        if any(s <= 0.5 for s in sz):
            errs.append(f'world.buildings[{i}] ({bid}) has invalid size {sz}')
            continue
        hx, hy = sz[0] * 0.5, sz[1] * 0.5
        x0, x1, y0, y1 = at[0] - hx, at[0] + hx, at[1] - hy, at[1] + hy
        for obid, ox0, ox1, oy0, oy1, _ in b_rects:
            if (x0 < ox1 - 0.2 and x1 > ox0 + 0.2) and (y0 < oy1 - 0.2 and y1 > oy0 + 0.2):
                errs.append(f'Building footprint overlap: {bid} intersects {obid}')
        is_open = bool(bld.get('open_front') or bld.get('open_front_interior') or bld.get('open_door'))
        b_rects.append((bid, x0, x1, y0, y1, is_open))
        if terr.get('river_enabled'):
            rx = float(terr.get('river_x_center', 0.0))
            rhw = float(terr.get('river_half_width', 6.5))
            if x0 < rx + rhw and x1 > rx - rhw:
                errs.append(f'Building {bid} at x=[{x0:.1f},{x1:.1f}] intersects river channel [{rx - rhw:.1f},{rx + rhw:.1f}]')
        for pid, a, b, pw in path_segs:
            if is_open:
                continue  # approach lane may enter open_front/open_door building doorway cleanly
            dist = _point_to_seg_dist2d(at[0], at[1], a[0], a[1], b[0], b[1])
            min_r = min(hx, hy) + pw * 0.35
            if dist < min_r - 0.15:
                errs.append(f'Path {pid} cuts through building {bid} (center dist {dist:.2f} < {min_r:.2f})')

    # Props & contact anchors validation
    seen_pids = set()
    for i, pr in enumerate(w.get('props') or []):
        pid = str(pr.get('id') or f'prop_{i}')
        if pid in seen_pids:
            errs.append(f'Duplicate prop id: {pid!r}')
        seen_pids.add(pid)
        _check_vec(pr.get('at'), 2, f'world.props[{i}].at', errs)
        if 'z_offset' in pr and not _is_finite_num(pr['z_offset']):
            errs.append(f'world.props[{i}].z_offset must be finite')
    for aid, anc in (w.get('contact_anchors') or {}).items():
        if not isinstance(anc, dict):
            errs.append(f'world.contact_anchors.{aid} must be an object')
            continue
        _check_vec(anc.get('at'), 3, f'world.contact_anchors.{aid}.at', errs)
        ik = str(anc.get('kind') or 'prop')
        if ik not in VALID_INTERACT_KINDS:
            errs.append(f'world.contact_anchors.{aid} invalid kind {ik!r}')

    # Navigation graph validation (supports both dict and list forms; edges NEVER pierce solid closed buildings!)
    ng = w.get('navigation_graph') or {}
    ng_nodes_raw = ng.get('nodes') or {}
    ng_nodes: Dict[str, List[float]] = {}
    if isinstance(ng_nodes_raw, dict):
        for nid, npt in ng_nodes_raw.items():
            v = _check_vec(npt, 2, f'world.navigation_graph.nodes.{nid}', errs)
            if v:
                ng_nodes[str(nid)] = v
    elif isinstance(ng_nodes_raw, list):
        for ni, item in enumerate(ng_nodes_raw):
            if not isinstance(item, dict) or not item.get('id'):
                errs.append(f'world.navigation_graph.nodes[{ni}] must be dict with id and at')
                continue
            v = _check_vec(item.get('at'), 2, f'world.navigation_graph.nodes[{ni}].at', errs)
            if v:
                ng_nodes[str(item['id'])] = v
    else:
        errs.append('world.navigation_graph.nodes must be a dict or list')

    for ei, ed in enumerate(ng.get('edges') or []):
        if isinstance(ed, dict):
            na, nb = str(ed.get('from') or ''), str(ed.get('to') or '')
        elif isinstance(ed, (list, tuple)) and len(ed) == 2:
            na, nb = str(ed[0]), str(ed[1])
        else:
            errs.append(f'world.navigation_graph.edges[{ei}] must be [node_a, node_b] or {{from, to}}')
            continue
        if na not in ng_nodes or nb not in ng_nodes:
            errs.append(f'world.navigation_graph.edges[{ei}] references unknown node ({na!r}, {nb!r})')
            continue
        pa, pb = (float(ng_nodes[na][0]), float(ng_nodes[na][1])), (float(ng_nodes[nb][0]), float(ng_nodes[nb][1]))
        for bid, x0, x1, y0, y1, is_open in b_rects:
            if not is_open and _seg_intersects_aabb_2d(pa, pb, x0 + 0.2, x1 - 0.2, y0 + 0.2, y1 - 0.2):
                errs.append(f'Navigation edge {na}->{nb} pierces solid building {bid}')

    # Weather & world events validation
    for i, wz in enumerate((w.get('weather') or {}).get('zones') or []):
        kind = str(wz.get('kind') or 'none')
        if kind not in VALID_WEATHER_KINDS:
            errs.append(f'world.weather.zones[{i}] invalid kind {kind!r}')
        rid = wz.get('region_id')
        if rid and rid not in seen_reg_ids:
            errs.append(f'world.weather.zones[{i}] references unknown region_id {rid!r}')

    seen_ev_ids = set()
    for i, ev in enumerate(w.get('world_events') or []):
        eid = str(ev.get('id') or f'wev_{i}')
        if eid in seen_ev_ids:
            errs.append(f'Duplicate world_event id: {eid!r}')
        seen_ev_ids.add(eid)
        act = str(ev.get('action') or '')
        if act not in VALID_EVENT_ACTIONS:
            errs.append(f'world.world_events[{i}] invalid action {act!r}')
        t0 = ev.get('t0', ev.get('t'))
        t1 = ev.get('t1', t0)
        if not _is_finite_num(t0) or not _is_finite_num(t1) or float(t1) < float(t0):
            errs.append(f'world.world_events[{i}] ({eid}) invalid time span [{t0}, {t1}]')

    # Required semantic evidence validation
    rse = w.get('required_semantic_evidence') or {}
    for rid in rse.get('region_ids') or []:
        if rid not in seen_reg_ids:
            errs.append(f'required_semantic_evidence references unknown region_id {rid!r}')
    for eid in rse.get('event_ids') or []:
        if eid not in seen_ev_ids:
            errs.append(f'required_semantic_evidence references unknown event_id {eid!r}')

    return len(errs) == 0, errs, warns, w


_NON_CANONICAL_PLAN_KEYS = frozenset({
    'created_utc',
    'world_plan_sha256',
    'project_dir',
    'terrain_summary',
    'event_trace_preview',
    'walkable_surface_count',
    'walkable_surfaces',
    'preflight_warnings',
    'world_preflight_version',
    'asset_manifest_sha256',
    'validated_ok',
    'warnings',
})


def compute_world_plan_hash(world_plan: Dict[str, Any]) -> str:
    """Deterministic SHA-256 of canonical normalized world spec (identical before & after preflight summary injection)."""
    raw_world = world_plan.get('world') if isinstance(world_plan.get('world'), dict) else world_plan
    stripped = {
        k: v for k, v in raw_world.items()
        if k not in _NON_CANONICAL_PLAN_KEYS
    }
    try:
        canonical = normalize_world_spec(stripped)
    except Exception:
        canonical = stripped
    blob = json.dumps(canonical, sort_keys=True, separators=(',', ':')).encode('utf8')
    return hashlib.sha256(blob).hexdigest()


def write_world_plan_artifacts(
    project_dir: Path,
    world_plan: Dict[str, Any],
    asset_manifest: Dict[str, Any],
) -> Dict[str, Any]:
    """Atomically write immutable WORLD_PLAN.json & WORLD_ASSET_MANIFEST.json before compile."""
    d = Path(project_dir).resolve()
    d.mkdir(parents=True, exist_ok=True)
    plan_doc = dict(world_plan)
    plan_doc['created_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    plan_doc['world_plan_sha256'] = compute_world_plan_hash(plan_doc)

    plan_p = d / 'WORLD_PLAN.json'
    man_p = d / 'WORLD_ASSET_MANIFEST.json'
    for p, obj in ((plan_p, plan_doc), (man_p, asset_manifest)):
        tmp = p.with_suffix(p.suffix + f'.tmp.{os.getpid()}')
        tmp.write_text(json.dumps(obj, indent=2, sort_keys=True), encoding='utf8')
        os.replace(tmp, p)
    return {
        'world_plan_path': str(plan_p),
        'world_asset_manifest_path': str(man_p),
        'world_plan_sha256': plan_doc['world_plan_sha256'],
    }

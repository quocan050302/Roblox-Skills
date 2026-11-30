"""Typed World Contract, Strict Validator & Immutable World Manifest Exporter (R3.A3).

Defines the authoritative world coordinate system and schema shared across:
  - terrain_adapter (MIT terrain-generator + controlled story layouts)
  - settlement_adapter (plan->build villages, roads, bridges, stairs, doors, interiors)
  - biome (multi-biome persistent same-world regions & deliberate biome_override masks)
  - vegetation / water (MIT video-to-blender Geometry Nodes instanced scatter & analytic water)
  - weather / world_events (absolute-frame-clock region-scoped weather & environmental transitions)
  - world_camera (MIT/CC0 Sketch3D camera math + BVH clearance)
  - compile.py & world_preflight.py & run_manifest.py (cache invalidation)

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

WORLD_SCHEMA_VERSION = '1.0'
STUDS_PER_METER = 1.0 / 0.28  # ~3.5714 studs/m; adult 5.5 studs ~= 1.54m-1.8m stylized Roblox scale

VALID_LAYOUTS = {
    'two_biome_valley',
    'floating_islands',
    'eternal_night_city',
    'terrain_generator_patch',
    'flat_custom',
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
}

VALID_WEATHER_KINDS = {'none', 'snow', 'rain', 'drizzle', 'wind_gust', 'fireflies', 'mist', 'lantern_glow'}
VALID_EVENT_ACTIONS = {
    'set_snow_cover',
    'set_wetness',
    'set_weather',
    'set_time_of_day',
    'set_lantern_glow',
    'bloom_wave',
    'frost_advance',
    'clear_sky',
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


def _segments_intersect_2d(a: Tuple[float, float], b: Tuple[float, float], c: Tuple[float, float], d: Tuple[float, float]) -> bool:
    def ccw(p1, p2, p3):
        return (p3[1] - p1[1]) * (p2[0] - p1[0]) > (p2[1] - p1[1]) * (p3[0] - p1[0])
    return (ccw(a, c, d) != ccw(b, c, d)) and (ccw(a, b, c) != ccw(a, b, d))


def _point_to_seg_dist2d(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    dx, dy = bx - ax, by - ay
    l2 = dx * dx + dy * dy
    if l2 <= 1e-12:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / l2))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def normalize_world_spec(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Return a normalized copy of `spec['world']` with explicit defaults for all contract fields."""
    if not isinstance(raw, dict):
        raise ValueError('world spec must be a JSON object')
    w = json.loads(json.dumps(raw))
    w.setdefault('schema_version', WORLD_SCHEMA_VERSION)
    w.setdefault('world_id', 'world_default')
    w.setdefault('seed', 42)
    w.setdefault('units', 'roblox_stud')
    w.setdefault('up_axis', 'Z')
    w.setdefault('actor_scale', 1.0)
    w.setdefault('layout', 'two_biome_valley')
    w.setdefault('bounds', {'x': [-60.0, 60.0], 'y': [-60.0, 60.0], 'z': [-12.0, 48.0]})

    terrain = dict(w.get('terrain') or {})
    terrain.setdefault('source', 'hybrid_terrain_generator')
    terrain.setdefault('grid_w', 72)
    terrain.setdefault('grid_h', 72)
    terrain.setdefault('relief_amp', 6.0)
    terrain.setdefault('use_upstream_terrain_gen', True)
    terrain.setdefault('river_enabled', w['layout'] == 'two_biome_valley')
    terrain.setdefault('river_x_center', 0.0)
    terrain.setdefault('river_half_width', 6.5)
    terrain.setdefault('river_bed_z', -3.2)
    terrain.setdefault('water_z', -0.9)
    terrain.setdefault('flat', w['layout'] == 'flat_custom')
    w['terrain'] = terrain

    w.setdefault('regions', [])
    w.setdefault('biome_override', None)
    w.setdefault('paths', [])
    w.setdefault('bridges', [])
    w.setdefault('buildings', [])
    w.setdefault('interiors', [])
    w.setdefault('anchors', {})
    w.setdefault('walkable_surfaces', [])
    w.setdefault('vegetation', {'enabled': True, 'density': 1.0, 'lod_far_dist': 75.0, 'road_clearance': 3.2, 'water_clearance': 2.5, 'door_clearance': 4.5, 'max_slope_deg': 32.0})
    w.setdefault('water', {'enabled': bool(terrain.get('river_enabled')), 'water_z': float(terrain.get('water_z', -0.9)), 'flow_speed': 1.2, 'shore_foam': True})
    w.setdefault('weather', {'zones': [], 'wind_strength': 0.35, 'time_of_day': 'day'})
    w.setdefault('world_events', [])
    w.setdefault('camera_plan', {})
    w.setdefault('lod', {'near_dist': 28.0, 'far_dist': 75.0, 'max_instances': 2500})
    w.setdefault('resource_limits', {'max_terrain_verts': 20000, 'max_instances': 3500, 'max_buildings': 40})
    return w


def validate_world_spec(raw: Dict[str, Any]) -> Tuple[bool, List[str], List[str], Dict[str, Any]]:
    """Strictly validate a world spec. Fails closed on NaN, bad units, missing regions, overlaps, or broken routes."""
    errs: List[str] = []
    warns: List[str] = []
    try:
        w = normalize_world_spec(raw)
    except Exception as exc:
        return False, [str(exc)], [], {}

    if str(w.get('schema_version')) != WORLD_SCHEMA_VERSION:
        errs.append(f'Unsupported world schema_version: {w.get("schema_version")!r} (expected {WORLD_SCHEMA_VERSION!r})')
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

    # Regions validation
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

    # Bridges validation (must span valid finite banks and have positive width/length)
    bridges = w.get('bridges') or []
    for i, br in enumerate(bridges):
        bid = str(br.get('id') or f'bridge_{i}')
        p0 = _check_vec(br.get('start'), 2, f'world.bridges[{i}].start', errs)
        p1 = _check_vec(br.get('end'), 2, f'world.bridges[{i}].end', errs)
        bw = br.get('width', 4.4)
        if not _is_finite_num(bw) or float(bw) < 1.5:
            errs.append(f'world.bridges[{i}].width must be >= 1.5, got {bw!r}')
        if p0 and p1:
            span = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
            if span < 2.0:
                errs.append(f'world.bridges[{i}] ({bid}) span too short ({span:.2f} < 2.0)')
            if terr.get('river_enabled'):
                rx = float(terr.get('river_x_center', 0.0))
                rhw = float(terr.get('river_half_width', 6.5))
                if not ((min(p0[0], p1[0]) <= rx - rhw + 0.5) and (max(p0[0], p1[0]) >= rx + rhw - 0.5)):
                    errs.append(
                        f'world.bridges[{i}] ({bid}) does not connect both riverbanks '
                        f'(x span [{min(p0[0], p1[0])}, {max(p0[0], p1[0])}] vs river [{rx - rhw}, {rx + rhw}])'
                    )

    # Buildings validation: finite coords, non-overlapping footprints, roads do NOT cut buildings!
    buildings = w.get('buildings') or []
    if len(buildings) > int((w.get('resource_limits') or {}).get('max_buildings', 40)):
        errs.append(f'Building count {len(buildings)} exceeds resource_limits.max_buildings')
    b_rects: List[Tuple[str, float, float, float, float]] = []
    seen_bids = set()
    for i, bld in enumerate(buildings):
        bid = str(bld.get('id') or f'bldg_{i}')
        if bid in seen_bids:
            errs.append(f'Duplicate building id: {bid!r}')
        seen_bids.add(bid)
        at = _check_vec(bld.get('at'), 2, f'world.buildings[{i}].at', errs)
        sz = _check_vec(bld.get('size', [8.0, 8.0, 7.0]), 3, f'world.buildings[{i}].size', errs)
        if not at or not sz:
            continue
        if any(s <= 0.5 for s in sz):
            errs.append(f'world.buildings[{i}] ({bid}) has invalid size {sz}')
            continue
        hx, hy = sz[0] * 0.5, sz[1] * 0.5
        x0, x1, y0, y1 = at[0] - hx, at[0] + hx, at[1] - hy, at[1] + hy
        # Check building-vs-building overlap
        for obid, ox0, ox1, oy0, oy1 in b_rects:
            if (x0 < ox1 - 0.2 and x1 > ox0 + 0.2) and (y0 < oy1 - 0.2 and y1 > oy0 + 0.2):
                errs.append(f'Building footprint overlap: {bid} intersects {obid}')
        b_rects.append((bid, x0, x1, y0, y1))
        # Check river clearance (no building inside river channel)
        if terr.get('river_enabled'):
            rx = float(terr.get('river_x_center', 0.0))
            rhw = float(terr.get('river_half_width', 6.5))
            if x0 < rx + rhw and x1 > rx - rhw:
                errs.append(f'Building {bid} at x=[{x0:.1f},{x1:.1f}] intersects river channel [{rx - rhw:.1f},{rx + rhw:.1f}]')
        # Check road/path clearance (roads must not cut through building footprints!)
        for pid, a, b, pw in path_segs:
            dist = _point_to_seg_dist2d(at[0], at[1], a[0], a[1], b[0], b[1])
            min_r = min(hx, hy) + pw * 0.35
            if dist < min_r - 0.15:
                errs.append(f'Path {pid} cuts through building {bid} (center dist {dist:.2f} < {min_r:.2f})')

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

    return len(errs) == 0, errs, warns, w


def compute_world_plan_hash(world_plan: Dict[str, Any]) -> str:
    """Deterministic SHA-256 of canonical world plan payload (excluding timestamps/paths)."""
    stripped = {
        k: v for k, v in world_plan.items()
        if k not in ('created_utc', 'world_plan_sha256', 'project_dir')
    }
    blob = json.dumps(stripped, sort_keys=True, separators=(',', ':')).encode('utf8')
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
    plan_doc['schema_version'] = WORLD_SCHEMA_VERSION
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

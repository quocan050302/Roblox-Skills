"""Terrain Generator Adapter & Exact Walkable Elevation Field (R3.A3).

Integrates vendored MIT `Guy-Shalev/terrain-generator` (`kit/vendor/terrain_generator/terrain/`)
purely headlessly (ZERO Pygame dependency!) with controlled story-scale terrain layouts,
deliberate `biome_override` masks, river channel carving, floating islands, and exact
bilinear height sampling (`sample_z`, `slope_deg`) in Roblox stud units (Z-up).
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def run_upstream_terrain_generator(
    seed: int = 42,
    width: int = 96,
    height: int = 96,
    export_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run vendored MIT `terrain-generator` headlessly (NumPy/SciPy only, zero Pygame)."""
    from kit.vendor.terrain_generator.terrain import export as tg_export
    from kit.vendor.terrain_generator.terrain.world import Config, generate

    cfg = Config(width=int(width), height=int(height), seed=int(seed))
    w = generate(cfg, verbose=False)
    h_arr = np.asarray(w.height, dtype=np.float32)
    h_min, h_max = float(h_arr.min()), float(h_arr.max())
    norm = (h_arr - h_min) / max(h_max - h_min, 1e-6)
    bundle_info = None
    if export_dir is not None:
        edir = Path(export_dir)
        edir.mkdir(parents=True, exist_ok=True)
        out_d = tg_export.bundle(w, d=edir)
        bundle_info = {
            'bundle_dir': str(out_d),
            'files': sorted(p.name for p in out_d.iterdir() if p.is_file()),
        }
    h_sha = hashlib.sha256(np.round(norm, 5).tobytes()).hexdigest()
    return {
        'seed': int(seed),
        'width': int(width),
        'height': int(height),
        'height_norm': norm,
        'biome_idx': np.asarray(w.biome, dtype=np.uint8),
        'land_fraction': round(float(w.land.mean()), 4),
        'river_count': int(len(w.water.polylines)),
        'lake_count': int(w.water.lake_id.max()),
        'height_sha256': h_sha,
        'bundle': bundle_info,
    }


def _smoothstep(e0: Any, e1: Any, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / np.maximum(np.asarray(e1) - np.asarray(e0), 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _point_seg_dist_grid(gx: np.ndarray, gy: np.ndarray, ax: float, ay: float, bx: float, by: float) -> np.ndarray:
    dx, dy = bx - ax, by - ay
    l2 = dx * dx + dy * dy
    if l2 <= 1e-12:
        return np.hypot(gx - ax, gy - ay)
    t = np.clip(((gx - ax) * dx + (gy - ay) * dy) / l2, 0.0, 1.0)
    return np.hypot(gx - (ax + t * dx), gy - (ay + t * dy))


class TerrainField:
    """Deterministic heightfield, biome mask, and scatter-clearance evaluator in world stud coords."""

    def __init__(
        self,
        world_spec: Dict[str, Any],
        xs: np.ndarray,
        ys: np.ndarray,
        zz: np.ndarray,
        biome_winter: np.ndarray,
        scatter_clear: np.ndarray,
        upstream_meta: Dict[str, Any],
        island_mask: Optional[np.ndarray] = None,
    ):
        self.spec = world_spec
        self.xs = np.asarray(xs, dtype=np.float64)
        self.ys = np.asarray(ys, dtype=np.float64)
        self.zz = np.asarray(zz, dtype=np.float64)  # shape (ny, nx)
        self.biome_winter = np.asarray(biome_winter, dtype=np.float64)  # 0..1
        self.scatter_clear = np.asarray(scatter_clear, dtype=np.float64)  # 0..1
        self.island_mask = island_mask  # 1.0 on floating islands, 0.0 in chasm (None if continuous)
        self.upstream_meta = upstream_meta
        self.x0, self.x1 = float(self.xs[0]), float(self.xs[-1])
        self.y0, self.y1 = float(self.ys[0]), float(self.ys[-1])
        self.dx = (self.x1 - self.x0) / max(len(self.xs) - 1, 1)
        self.dy = (self.y1 - self.y0) / max(len(self.ys) - 1, 1)

    def _bilinear(self, grid: np.ndarray, x: float, y: float) -> float:
        fx = max(0.0, min(len(self.xs) - 1.0001, (float(x) - self.x0) / max(self.dx, 1e-9)))
        fy = max(0.0, min(len(self.ys) - 1.0001, (float(y) - self.y0) / max(self.dy, 1e-9)))
        ix, iy = int(fx), int(fy)
        tx, ty = fx - ix, fy - iy
        z00 = grid[iy, ix]
        z10 = grid[iy, ix + 1]
        z01 = grid[iy + 1, ix]
        z11 = grid[iy + 1, ix + 1]
        return float((1 - ty) * ((1 - tx) * z00 + tx * z10) + ty * ((1 - tx) * z01 + tx * z11))

    def sample_z(self, x: float, y: float) -> float:
        return self._bilinear(self.zz, x, y)

    def sample_z_array(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        xa = np.asarray(xs, dtype=np.float64)
        ya = np.asarray(ys, dtype=np.float64)
        out = np.empty_like(xa, dtype=np.float64)
        it = np.nditer([xa, ya, out], op_flags=[['readonly'], ['readonly'], ['writeonly']])
        for x_, y_, o_ in it:
            o_[...] = self.sample_z(float(x_), float(y_))
        return out

    def sample_biome_winter(self, x: float, y: float) -> float:
        return self._bilinear(self.biome_winter, x, y)

    def slope_deg(self, x: float, y: float, eps: float = 0.8) -> float:
        zx = (self.sample_z(x + eps, y) - self.sample_z(x - eps, y)) / (2.0 * eps)
        zy = (self.sample_z(x, y + eps) - self.sample_z(x, y - eps)) / (2.0 * eps)
        return math.degrees(math.atan(math.hypot(zx, zy)))

    def river_center_x(self, y: float) -> float:
        terr = self.spec.get('terrain') or {}
        cx = float(terr.get('river_x_center', 0.0))
        meander = float(terr.get('river_meander', 2.4))
        return cx + meander * math.sin(float(y) * 0.065)

    def terrain_hash(self) -> str:
        h = hashlib.sha256()
        h.update(np.round(self.zz, 4).tobytes())
        h.update(np.round(self.biome_winter, 4).tobytes())
        return h.hexdigest()


def _numpy_fbm_relief(seed: int, nx: int, ny: int) -> np.ndarray:
    """Pure-NumPy deterministic spectral relief fallback if scipy is absent inside Blender without preflight cache."""
    rng = np.random.default_rng(int(seed))
    white = rng.standard_normal((ny, nx))
    fy = np.fft.fftfreq(ny)[:, None]
    fx = np.fft.rfftfreq(nx)[None, :]
    freq = np.hypot(fx, fy)
    filt = 1.0 / np.maximum(freq, 1.0 / max(nx, ny)) ** 1.35
    filt[0, 0] = 0.0
    field = np.fft.irfft2(np.fft.rfft2(white) * filt, s=(ny, nx))
    lo, hi = float(field.min()), float(field.max())
    return (field - lo) / max(hi - lo, 1e-6) - 0.5


def build_terrain_field(
    world_spec: Dict[str, Any],
    export_bundle_dir: Optional[Path] = None,
    cache_dir: Optional[Path] = None,
) -> TerrainField:
    """Build deterministic TerrainField combining MIT `terrain-generator` detail with controlled story layout."""
    seed = int(world_spec.get('seed', 42))
    layout = str(world_spec.get('layout', 'two_biome_valley'))
    bounds = world_spec.get('bounds') or {'x': [-60.0, 60.0], 'y': [-60.0, 60.0], 'z': [-12.0, 48.0]}
    terr = world_spec.get('terrain') or {}
    nx = int(terr.get('grid_w', 72))
    ny = int(terr.get('grid_h', 72))

    xs = np.linspace(float(bounds['x'][0]), float(bounds['x'][1]), nx)
    ys = np.linspace(float(bounds['y'][0]), float(bounds['y'][1]), ny)
    gx, gy = np.meshgrid(xs, ys)

    # 1. Generate or load frozen MIT terrain-generator micro-relief (pure NumPy inside Blender via preflight cache!)
    upstream_meta: Dict[str, Any] = {'used': False}
    cache_npz = (Path(cache_dir) / 'world_terrain_cache.npz') if cache_dir is not None else None
    cache_meta_p = (Path(cache_dir) / 'world_terrain_cache.json') if cache_dir is not None else None
    raw_rel: Optional[np.ndarray] = None

    if terr.get('use_upstream_terrain_gen', True) and not terr.get('flat', False):
        if cache_npz is not None and cache_npz.is_file() and cache_meta_p is not None and cache_meta_p.is_file():
            try:
                cm = json.loads(cache_meta_p.read_text(encoding='utf8'))
                if int(cm.get('seed', -1)) == seed and cm.get('shape') == [ny, nx]:
                    with np.load(cache_npz) as npz:
                        raw_rel = np.asarray(npz['height_norm'], dtype=np.float64) - 0.5
                    upstream_meta = cm
                    upstream_meta['loaded_from_cache'] = True
            except Exception:
                raw_rel = None

        if raw_rel is None:
            try:
                up = run_upstream_terrain_generator(seed=seed, width=nx, height=ny, export_dir=export_bundle_dir)
                raw_rel = up['height_norm'].astype(np.float64) - 0.5  # centered [-0.5, 0.5]
                upstream_meta = {
                    'used': True,
                    'seed': seed,
                    'shape': [ny, nx],
                    'height_sha256': up['height_sha256'],
                    'land_fraction': up['land_fraction'],
                    'river_count': up['river_count'],
                    'lake_count': up['lake_count'],
                    'bundle': up['bundle'],
                }
                if cache_npz is not None and cache_meta_p is not None:
                    Path(cache_dir).mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(cache_npz, height_norm=up['height_norm'], biome_idx=up['biome_idx'])
                    cache_meta_p.write_text(json.dumps(upstream_meta, indent=2), encoding='utf8')
            except ModuleNotFoundError as exc:
                raw_rel = _numpy_fbm_relief(seed, nx, ny)
                upstream_meta = {'used': False, 'fallback': f'numpy_fbm_missing_{exc.name}'}
    else:
        raw_rel = np.zeros((ny, nx), dtype=np.float64) if terr.get('flat', False) else _numpy_fbm_relief(seed, nx, ny)

    amp = float(terr.get('relief_amp', 6.0))
    island_mask = None

    if terr.get('flat', False) or layout == 'flat_custom':
        zz = np.zeros((ny, nx), dtype=np.float64)
    elif layout == 'two_biome_valley':
        # Scenic valley: flat walkable village banks near |x| in [8..34], rising hills in the background
        cx = float(terr.get('river_x_center', 0.0))
        meander = float(terr.get('river_meander', 2.4))
        rhw = float(terr.get('river_half_width', 6.5))
        bed_z = float(terr.get('river_bed_z', -3.2))

        river_x = cx + meander * np.sin(gy * 0.065)
        dist_river = np.abs(gx - river_x)

        # Background hills framing the valley (higher at far +Y and far ±X so aerial/wide shots have depth!)
        hill_y = _smoothstep(18.0, 56.0, gy) * (amp * 1.45) + _smoothstep(-22.0, -56.0, gy) * (amp * 0.65)
        hill_x = _smoothstep(26.0, 58.0, np.abs(gx)) * (amp * 1.15)
        village_flatness = _smoothstep(22.0, 44.0, np.hypot(gx * 0.8, gy))
        detail = raw_rel * (0.45 + 0.85 * village_flatness) * (amp * 0.65)
        base_h = np.maximum(0.0, hill_y + hill_x + detail)

        # Keep bridge & riverbank approach corridor near y in [-14..14], |x| in [7..24] cleanly graded around z=0.2..0.8
        corridor = (1.0 - _smoothstep(14.0, 28.0, np.abs(gy))) * (1.0 - _smoothstep(22.0, 36.0, np.abs(gx)))
        base_h = base_h * (1.0 - 0.85 * corridor) + 0.35 * corridor

        # Carve river channel smoothly below water_z
        bank_blend = _smoothstep(rhw - 1.8, rhw + 2.4, dist_river)
        zz = bed_z * (1.0 - bank_blend) + base_h * bank_blend
    elif layout == 'floating_islands':
        # Distinct sky islands with flat walkable tops and chasm drops between them
        islands = terr.get('islands') or [
            {'id': 'main_island', 'center': [-15.0, 0.0], 'rx': 14.0, 'ry': 14.0, 'top_z': 6.0},
            {'id': 'crystal_island', 'center': [17.0, 2.0], 'rx': 13.0, 'ry': 13.0, 'top_z': 7.5},
            {'id': 'spire_island', 'center': [2.0, 24.0], 'rx': 10.5, 'ry': 9.5, 'top_z': 11.5},
        ]
        zz = np.full((ny, nx), -18.0, dtype=np.float64)
        island_mask = np.zeros((ny, nx), dtype=np.float64)
        for isl in islands:
            icx, icy = float(isl['center'][0]), float(isl['center'][1])
            rx, ry = float(isl['rx']), float(isl['ry'])
            tz = float(isl['top_z'])
            r_norm = np.hypot((gx - icx) / max(rx, 1.0), (gy - icy) / max(ry, 1.0))
            m = 1.0 - _smoothstep(0.76, 1.02, r_norm)
            top_h = tz + raw_rel * 0.9 * (1.0 - _smoothstep(0.0, 0.8, r_norm))
            cand = -18.0 * (1.0 - m) + top_h * m
            better = m > island_mask
            zz = np.where(better, cand, zz)
            island_mask = np.maximum(island_mask, m)
    elif layout == 'eternal_night_city':
        # Terraced urban plaza + central sunken canal/court + elevated perimeter boulevard
        zz = np.zeros((ny, nx), dtype=np.float64) + raw_rel * 0.25
        # Subtle raised rear terrace for cathedral/clocktower silhouette
        rear = _smoothstep(14.0, 22.0, gy) * 2.2
        zz = zz + rear
        if terr.get('river_enabled', False):
            cx = float(terr.get('river_x_center', 0.0))
            rhw = float(terr.get('river_half_width', 4.5))
            bed_z = float(terr.get('river_bed_z', -2.4))
            bank_b = _smoothstep(rhw - 0.8, rhw + 1.2, np.abs(gx - cx))
            zz = bed_z * (1.0 - bank_b) + zz * bank_b
    else:
        # terrain_generator_patch
        zz = raw_rel * amp * 2.5

    # Level pads beneath every declared building footprint so houses NEVER float or sink unevenly!
    for bld in world_spec.get('buildings') or []:
        at = bld.get('at') or [0.0, 0.0]
        sz = bld.get('size') or [8.0, 8.0, 7.0]
        bx, by = float(at[0]), float(at[1])
        pad_r = max(float(sz[0]), float(sz[1])) * 0.62
        ix = int(np.clip(round((bx - xs[0]) / max(xs[1] - xs[0], 1e-6)), 0, nx - 1))
        iy = int(np.clip(round((by - ys[0]) / max(ys[1] - ys[0], 1e-6)), 0, ny - 1))
        pad_z = float(bld.get('pad_z', zz[iy, ix]))
        dist = np.hypot(gx - bx, gy - by)
        w_pad = 1.0 - _smoothstep(pad_r, pad_r + 4.5, dist)
        zz = zz * (1.0 - w_pad) + pad_z * w_pad

    # 2. Deliberate biome_override mask (0.0 = warm/summer/region0, 1.0 = winter/snow/region1)
    bov = world_spec.get('biome_override') or {}
    if bov.get('mode') == 'split_x':
        split_x = float(bov.get('split_x', terr.get('river_x_center', 0.0)))
        meander = float(bov.get('meander', terr.get('river_meander', 2.4)))
        trans = max(0.5, float(bov.get('transition_width', 4.0)))
        div_x = split_x + meander * np.sin(gy * 0.065)
        if bov.get('winter_side', 'positive_x') == 'negative_x':
            biome_winter = 1.0 - _smoothstep(div_x - trans * 0.5, div_x + trans * 0.5, gx)
        else:
            biome_winter = _smoothstep(div_x - trans * 0.5, div_x + trans * 0.5, gx)
    elif bov.get('mode') == 'uniform':
        biome_winter = np.full((ny, nx), float(bov.get('winter_weight', 0.0)), dtype=np.float64)
    else:
        # Derive from regions containing 'winter' / 'crystal' / 'night_lantern'
        biome_winter = np.zeros((ny, nx), dtype=np.float64)
        for reg in world_spec.get('regions') or []:
            bid = str(reg.get('biome', ''))
            if any(k in bid for k in ('winter', 'snow', 'crystal', 'night_lantern')):
                xr = reg.get('x_range', [0, 60])
                yr = reg.get('y_range', [-60, 60])
                mx = _smoothstep(float(xr[0]) - 2.0, float(xr[0]) + 2.0, gx) * (1.0 - _smoothstep(float(xr[1]) - 2.0, float(xr[1]) + 2.0, gx))
                my = _smoothstep(float(yr[0]) - 2.0, float(yr[0]) + 2.0, gy) * (1.0 - _smoothstep(float(yr[1]) - 2.0, float(yr[1]) + 2.0, gy))
                biome_winter = np.maximum(biome_winter, mx * my)

    # 3. Scatter clearance mask (1.0 = vegetation allowed, 0.0 = cleared for roads/river/buildings/doors/chasm)
    veg = world_spec.get('vegetation') or {}
    road_cl = float(veg.get('road_clearance', 3.4))
    water_cl = float(veg.get('water_clearance', 2.5))
    door_cl = float(veg.get('door_clearance', 4.5))
    scatter_clear = np.ones((ny, nx), dtype=np.float64)

    if island_mask is not None:
        scatter_clear *= _smoothstep(0.65, 0.85, island_mask)

    if terr.get('river_enabled', False):
        cx = float(terr.get('river_x_center', 0.0))
        meander = float(terr.get('river_meander', 2.4))
        rhw = float(terr.get('river_half_width', 6.5))
        river_x = cx + meander * np.sin(gy * 0.065)
        scatter_clear *= _smoothstep(rhw + water_cl * 0.4, rhw + water_cl + 1.5, np.abs(gx - river_x))

    for pth in world_spec.get('paths') or []:
        pts = pth.get('points') or []
        pw = float(pth.get('width', 3.2)) * 0.5 + road_cl
        for a, b in zip(pts[:-1], pts[1:]):
            dseg = _point_seg_dist_grid(gx, gy, float(a[0]), float(a[1]), float(b[0]), float(b[1]))
            scatter_clear *= _smoothstep(pw, pw + 1.5, dseg)

    for br in world_spec.get('bridges') or []:
        s0, s1 = br.get('start', [-8, 0]), br.get('end', [8, 0])
        bw = float(br.get('width', 4.4)) * 0.5 + road_cl
        dseg = _point_seg_dist_grid(gx, gy, float(s0[0]), float(s0[1]), float(s1[0]), float(s1[1]))
        scatter_clear *= _smoothstep(bw, bw + 1.5, dseg)

    for bld in world_spec.get('buildings') or []:
        at = bld.get('at') or [0.0, 0.0]
        sz = bld.get('size') or [8.0, 8.0, 7.0]
        r_clear = math.hypot(float(sz[0]) * 0.5, float(sz[1]) * 0.5) + door_cl * 0.65
        dist = np.hypot(gx - float(at[0]), gy - float(at[1]))
        scatter_clear *= _smoothstep(r_clear, r_clear + 2.0, dist)

    # Keep central actor action corridor clean near named anchors
    for _anm, apt in (world_spec.get('anchors') or {}).items():
        if isinstance(apt, (list, tuple)) and len(apt) >= 2:
            dist = np.hypot(gx - float(apt[0]), gy - float(apt[1]))
            scatter_clear *= _smoothstep(3.2, 4.8, dist)

    return TerrainField(
        world_spec=world_spec,
        xs=xs,
        ys=ys,
        zz=zz,
        biome_winter=biome_winter,
        scatter_clear=scatter_clear,
        upstream_meta=upstream_meta,
        island_mask=island_mask,
    )


def build_terrain_mesh_blender(
    field: TerrainField,
    collection: Any,
    origin: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    material: Any = None,
    name: str = 'WorldTerrain',
) -> Any:
    """Create the Blender terrain mesh with named attributes for same-world biome shading & Geometry Nodes scatter."""
    import bmesh
    import bpy

    ny, nx = field.zz.shape
    ox, oy, oz = origin
    bm = bmesh.new()
    verts = [[None] * nx for _ in range(ny)]
    for iy in range(ny):
        y = float(field.ys[iy])
        for ix in range(nx):
            x = float(field.xs[ix])
            z = float(field.zz[iy, ix])
            verts[iy][ix] = bm.verts.new((ox + x, oy + y, oz + z))
    bm.verts.ensure_lookup_table()
    for iy in range(ny - 1):
        for ix in range(nx - 1):
            # For floating islands, skip chasm quads so sky shows cleanly between islands!
            if field.island_mask is not None:
                m_avg = 0.25 * (
                    field.island_mask[iy, ix] + field.island_mask[iy, ix + 1]
                    + field.island_mask[iy + 1, ix + 1] + field.island_mask[iy + 1, ix]
                )
                if m_avg < 0.20:
                    continue
            bm.faces.new((verts[iy][ix], verts[iy][ix + 1], verts[iy + 1][ix + 1], verts[iy + 1][ix]))

    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True

    # Attach deterministic per-vertex float attributes for Shader Nodes & MIT NK Scatter On Surface!
    n_verts = len(me.vertices)
    bw_vals = np.zeros(n_verts, dtype=np.float32)
    ms_vals = np.zeros(n_verts, dtype=np.float32)
    mw_vals = np.zeros(n_verts, dtype=np.float32)
    sc_vals = np.zeros(n_verts, dtype=np.float32)
    for i, v in enumerate(me.vertices):
        lx, ly = float(v.co.x - ox), float(v.co.y - oy)
        bw = float(field.sample_biome_winter(lx, ly))
        cl = float(field._bilinear(field.scatter_clear, lx, ly))
        bw_vals[i] = bw
        sc_vals[i] = cl
        ms_vals[i] = cl * max(0.0, 1.0 - bw * 1.15)
        mw_vals[i] = cl * max(0.0, (bw - 0.15) * 1.18)

    for attr_name, arr in (
        ('biome_winter', bw_vals),
        ('scatter_clear', sc_vals),
        ('mask_summer', ms_vals),
        ('mask_winter', mw_vals),
    ):
        attr = me.attributes.new(name=attr_name, type='FLOAT', domain='POINT')
        attr.data.foreach_set('value', arr)

    if material is not None:
        me.materials.append(material)

    ob = bpy.data.objects.new(name, me)
    collection.objects.link(ob)

    # For floating islands, build sculpted tapered floating-rock undersides below each island
    if field.island_mask is not None:
        terr = field.spec.get('terrain') or {}
        islands = terr.get('islands') or [
            {'id': 'main_island', 'center': [-15.0, 0.0], 'rx': 14.0, 'ry': 14.0, 'top_z': 6.0},
            {'id': 'crystal_island', 'center': [17.0, 2.0], 'rx': 13.0, 'ry': 13.0, 'top_z': 7.5},
            {'id': 'spire_island', 'center': [2.0, 24.0], 'rx': 10.5, 'ry': 9.5, 'top_z': 11.5},
        ]
        m_rock = bpy.data.materials.get('RBX_FloatingRock') or bpy.data.materials.new('RBX_FloatingRock')
        m_rock.use_nodes = True
        bsdf = m_rock.node_tree.nodes.get('Principled BSDF')
        if bsdf:
            bsdf.inputs['Base Color'].default_value = (0.20, 0.19, 0.22, 1.0)
            bsdf.inputs['Roughness'].default_value = 0.88
        for idx, isl in enumerate(islands):
            icx, icy = float(isl['center'][0]), float(isl['center'][1])
            rx, ry = float(isl['rx']) * 0.92, float(isl['ry']) * 0.92
            tz = float(isl['top_z'])
            depth = float(isl.get('depth', max(rx, ry) * 1.15))
            bm_u = bmesh.new()
            ring_top = []
            ring_mid = []
            segs = 18
            for s in range(segs):
                ang = (2.0 * math.pi * s) / segs
                j = 0.92 + 0.14 * math.sin(ang * 3.0 + idx)
                ring_top.append(bm_u.verts.new((ox + icx + math.cos(ang) * rx * j, oy + icy + math.sin(ang) * ry * j, oz + tz - 0.3)))
                ring_mid.append(bm_u.verts.new((ox + icx + math.cos(ang) * rx * 0.56 * j, oy + icy + math.sin(ang) * ry * 0.56 * j, oz + tz - depth * 0.55)))
            v_tip = bm_u.verts.new((ox + icx, oy + icy, oz + tz - depth))
            for s in range(segs):
                sn = (s + 1) % segs
                bm_u.faces.new((ring_top[s], ring_mid[s], ring_mid[sn], ring_top[sn]))
                bm_u.faces.new((ring_mid[s], v_tip, ring_mid[sn]))
            me_u = bpy.data.meshes.new(f'{name}_Underside_{idx}')
            bm_u.to_mesh(me_u)
            bm_u.free()
            me_u.materials.append(m_rock)
            ob_u = bpy.data.objects.new(f'{name}_Underside_{idx}', me_u)
            collection.objects.link(ob_u)

    return ob

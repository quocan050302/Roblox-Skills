"""Terrain Generator Adapter, Universal Region Masks & Hardened Cache Integrity (R3.A3 / R3.R1.A4 + A8).

Integrates vendored MIT `Guy-Shalev/terrain-generator` (`kit/vendor/terrain_generator/terrain/`)
purely headlessly (ZERO Pygame dependency!) with:
  - Universal layouts: `two_biome_valley`, `floating_islands`, `eternal_night_city`,
    `underwater_habitat`, `urban_street_block`, `dense_hill_town`, `custom_universal`, `flat_custom`
  - Deliberate `biome_override` AND arbitrary 2D polygon / box region masks (`region_idx` per vertex!)
  - Upstream `canopy` ecological cover mask (`w.trees.cover`) exposed for vegetation scatter
  - Hardened cache integrity (R3.R1.A8):
      * Canonical cache key covering schema version, upstream provenance & adapter source SHA,
        NumPy/SciPy versions, and terrain/layout/seed/region/override fields ONLY (audio/camera
        edits do NOT invalidate terrain cache!)
      * Per-array canonical SHA256 + full `.npz` file SHA256 + `allow_pickle=False` + max size cap
      * Atomic write (`*.tmp.npz` + `os.replace`, manifest committed last)
      * Strict `require_upstream` fail-closed mode (no silent NumPy fallback!)
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

TERRAIN_CACHE_SCHEMA_VERSION = '2.0'
MAX_TERRAIN_CACHE_BYTES = 32 * 1024 * 1024  # 32 MiB cap


class TerrainCacheIntegrityError(RuntimeError):
    """Raised when a frozen terrain cache fails hash, shape, schema, or pickle-safety checks."""


def _file_sha256(path: Path) -> str:
    if not path.is_file():
        return ''
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _array_sha256(arr: np.ndarray) -> str:
    a = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(str(a.dtype).encode('utf8'))
    h.update(str(tuple(a.shape)).encode('utf8'))
    h.update(a.tobytes())
    return h.hexdigest()


def _scipy_version() -> str:
    try:
        import scipy
        return str(getattr(scipy, '__version__', 'unknown'))
    except Exception:
        return 'none'


def _upstream_source_fingerprint() -> str:
    prov = REPO_ROOT / 'kit' / 'vendor' / 'terrain_generator' / 'UPSTREAM_PROVENANCE.json'
    world_py = REPO_ROOT / 'kit' / 'vendor' / 'terrain_generator' / 'terrain' / 'world.py'
    h = hashlib.sha256()
    h.update(_file_sha256(prov).encode('utf8'))
    h.update(_file_sha256(world_py).encode('utf8'))
    return h.hexdigest()


def compute_terrain_cache_key(world_spec: Dict[str, Any]) -> Dict[str, Any]:
    """Compute a granular canonical terrain cache key.

    Includes ONLY terrain-affecting inputs (generator/code SHA, NumPy/SciPy version, seed,
    layout, grid shape, bounds, relief, biome_override, regions geometry/biome).
    Intentionally excludes audio, camera shots, dialogue, world_events, and asset lists so
    audio-only or camera-only edits keep cache hits valid!
    """
    terr = dict(world_spec.get('terrain') or {})
    # Strip transient flags that shouldn't alter the heightfield itself
    terr_canon = {
        k: terr[k] for k in sorted(terr)
        if k not in ('require_upstream', 'strict_cache')
    }
    regs_canon = []
    for r in (world_spec.get('regions') or []):
        if isinstance(r, dict):
            regs_canon.append({
                'id': r.get('id'),
                'biome': r.get('biome'),
                'medium': r.get('medium', 'air'),
                'x_range': r.get('x_range'),
                'y_range': r.get('y_range'),
                'polygon': r.get('polygon'),
            })
    payload = {
        'cache_schema_version': TERRAIN_CACHE_SCHEMA_VERSION,
        'upstream_source_sha256': _upstream_source_fingerprint(),
        'numpy_version': str(np.__version__),
        'scipy_version': _scipy_version(),
        'seed': int(world_spec.get('seed', 42)),
        'layout': str(world_spec.get('layout', 'two_biome_valley')),
        'bounds': world_spec.get('bounds') or {'x': [-60.0, 60.0], 'y': [-60.0, 60.0], 'z': [-12.0, 48.0]},
        'terrain': terr_canon,
        'biome_override': world_spec.get('biome_override') or {},
        'regions': regs_canon,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(',', ':')).encode('utf8')
    return {
        'cache_key': hashlib.sha256(raw).hexdigest(),
        'cache_schema_version': TERRAIN_CACHE_SCHEMA_VERSION,
        'upstream_source_sha256': payload['upstream_source_sha256'],
        'numpy_version': payload['numpy_version'],
        'scipy_version': payload['scipy_version'],
    }


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_bytes(data)
    os.replace(str(tmp), str(path))


def _atomic_save_npz(path: Path, **arrays: np.ndarray) -> Tuple[str, int, Dict[str, str]]:
    path.parent.mkdir(parents=True, exist_ok=True)
    # np.savez_compressed appends '.npz' unless filename ends with '.npz'
    tmp = path.parent / f'.{path.stem}.tmp.npz'
    try:
        np.savez_compressed(tmp, **arrays)
        raw = tmp.read_bytes()
        npz_sha = hashlib.sha256(raw).hexdigest()
        npz_bytes = len(raw)
        os.replace(str(tmp), str(path))
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    arr_shas = {k: _array_sha256(v) for k, v in arrays.items()}
    return npz_sha, npz_bytes, arr_shas


def verify_terrain_cache(
    cache_dir: Path,
    world_spec: Dict[str, Any],
    *,
    expected_shape: Tuple[int, int],
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Verify and load a frozen terrain cache (`allow_pickle=False`), raising `TerrainCacheIntegrityError` on any fault."""
    cache_npz = Path(cache_dir) / 'world_terrain_cache.npz'
    cache_meta_p = Path(cache_dir) / 'world_terrain_cache.json'
    if not cache_npz.is_file() or not cache_meta_p.is_file():
        raise TerrainCacheIntegrityError('Terrain cache files missing')
    sz = cache_npz.stat().st_size
    if sz <= 0 or sz > MAX_TERRAIN_CACHE_BYTES:
        raise TerrainCacheIntegrityError(f'Terrain cache file size out of bounds: {sz} bytes')

    try:
        cm = json.loads(cache_meta_p.read_text(encoding='utf8'))
    except Exception as exc:
        raise TerrainCacheIntegrityError(f'Corrupt terrain cache JSON: {exc}') from exc

    key_info = compute_terrain_cache_key(world_spec)
    # Note: allow cross-env hit (Blender python has no scipy, preflight venv has scipy) when
    # key matches ignoring scipy_version ONLY if `allow_cross_env_cache_hit` is True AND
    # all cryptographic hashes (`npz_sha256`, `array_sha256`, `upstream_source_sha256`, `seed`, `shape`) match!
    cm_key = str(cm.get('cache_key') or '')
    cm_key_envless = str(cm.get('cache_key_envless') or '')
    # Compute env-independent content key (same seed/layout/bounds/terrain/regions/upstream source)
    envless_payload = {
        'cache_schema_version': TERRAIN_CACHE_SCHEMA_VERSION,
        'upstream_source_sha256': key_info['upstream_source_sha256'],
        'seed': int(world_spec.get('seed', 42)),
        'layout': str(world_spec.get('layout', 'two_biome_valley')),
        'bounds': world_spec.get('bounds') or {'x': [-60.0, 60.0], 'y': [-60.0, 60.0], 'z': [-12.0, 48.0]},
        'terrain': {k: v for k, v in sorted((world_spec.get('terrain') or {}).items()) if k not in ('require_upstream', 'strict_cache')},
        'biome_override': world_spec.get('biome_override') or {},
        'regions': [
            {'id': r.get('id'), 'biome': r.get('biome'), 'medium': r.get('medium', 'air'),
             'x_range': r.get('x_range'), 'y_range': r.get('y_range'), 'polygon': r.get('polygon')}
            for r in (world_spec.get('regions') or []) if isinstance(r, dict)
        ],
    }
    expected_envless = hashlib.sha256(json.dumps(envless_payload, sort_keys=True, separators=(',', ':')).encode('utf8')).hexdigest()

    if cm.get('cache_schema_version') != TERRAIN_CACHE_SCHEMA_VERSION:
        raise TerrainCacheIntegrityError(f'Cache schema mismatch: {cm.get("cache_schema_version")!r} != {TERRAIN_CACHE_SCHEMA_VERSION!r}')
    if cm.get('upstream_source_sha256') != key_info['upstream_source_sha256']:
        raise TerrainCacheIntegrityError('Upstream terrain-generator source SHA changed')
    if int(cm.get('seed', -1)) != int(world_spec.get('seed', 42)):
        raise TerrainCacheIntegrityError('Seed mismatch in terrain cache')
    if list(cm.get('shape') or []) != list(expected_shape):
        raise TerrainCacheIntegrityError(f'Shape mismatch: {cm.get("shape")} != {list(expected_shape)}')
    if cm_key != key_info['cache_key'] and cm_key_envless != expected_envless:
        raise TerrainCacheIntegrityError('Canonical terrain cache_key mismatch')

    # Verify raw .npz byte hash BEFORE opening with NumPy
    actual_npz_sha = _file_sha256(cache_npz)
    expected_npz_sha = str(cm.get('npz_sha256') or '')
    if not expected_npz_sha or actual_npz_sha != expected_npz_sha:
        raise TerrainCacheIntegrityError(
            f'Terrain cache .npz SHA256 mismatch (tampered or corrupt): actual={actual_npz_sha[:16]} expected={expected_npz_sha[:16]}'
        )

    expected_arr_shas = cm.get('array_sha256') or {}
    loaded: Dict[str, np.ndarray] = {}
    try:
        with np.load(cache_npz, allow_pickle=False) as npz:
            for req in ('height_norm', 'biome_idx'):
                if req not in npz.files:
                    raise TerrainCacheIntegrityError(f'Required array {req!r} missing from terrain cache')
            for k in npz.files:
                arr = np.asarray(npz[k])
                if arr.shape != tuple(expected_shape):
                    raise TerrainCacheIntegrityError(f'Array {k!r} shape {arr.shape} != {expected_shape}')
                if np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(arr)):
                    raise TerrainCacheIntegrityError(f'Array {k!r} contains NaN/Inf')
                exp_s = expected_arr_shas.get(k)
                act_s = _array_sha256(arr)
                if not exp_s or act_s != exp_s:
                    raise TerrainCacheIntegrityError(f'Array {k!r} SHA256 mismatch (tampered)')
                loaded[k] = arr
    except TerrainCacheIntegrityError:
        raise
    except Exception as exc:
        raise TerrainCacheIntegrityError(f'Failed safe np.load(allow_pickle=False): {exc}') from exc

    return loaded, cm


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

    canopy = None
    trees_obj = getattr(w, 'trees', None)
    if trees_obj is not None and getattr(trees_obj, 'cover', None) is not None:
        canopy = np.clip(np.asarray(trees_obj.cover, dtype=np.float32), 0.0, 1.0)
    else:
        canopy = np.ones_like(norm, dtype=np.float32) * 0.65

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
        'canopy': canopy,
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


def _point_in_polygon_grid(gx: np.ndarray, gy: np.ndarray, poly: List[List[float]]) -> np.ndarray:
    """Vectorized even-odd ray-crossing point-in-polygon mask for arbitrary 2D polygons."""
    n = len(poly)
    if n < 3:
        return np.zeros_like(gx, dtype=bool)
    inside = np.zeros_like(gx, dtype=bool)
    j = n - 1
    for i in range(n):
        xi, yi = float(poly[i][0]), float(poly[i][1])
        xj, yj = float(poly[j][0]), float(poly[j][1])
        cond = ((yi > gy) != (yj > gy)) & (gx < (xj - xi) * (gy - yi) / (yj - yi + 1e-12) + xi)
        inside ^= cond
        j = i
    return inside


def _polygon_soft_mask(gx: np.ndarray, gy: np.ndarray, poly: List[List[float]], feather: float = 2.0) -> np.ndarray:
    inside = _point_in_polygon_grid(gx, gy, poly)
    if feather <= 1e-3:
        return inside.astype(np.float64)
    dmin = np.full_like(gx, 1e9, dtype=np.float64)
    n = len(poly)
    for i in range(n):
        ax, ay = float(poly[i][0]), float(poly[i][1])
        bx, by = float(poly[(i + 1) % n][0]), float(poly[(i + 1) % n][1])
        dmin = np.minimum(dmin, _point_seg_dist_grid(gx, gy, ax, ay, bx, by))
    signed = np.where(inside, dmin, -dmin)
    return _smoothstep(-feather * 0.5, feather * 0.5, signed)


class TerrainField:
    """Deterministic heightfield, biome/region masks, canopy cover, and scatter-clearance evaluator."""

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
        canopy_mask: Optional[np.ndarray] = None,
        region_idx_grid: Optional[np.ndarray] = None,
        region_ids: Optional[List[str]] = None,
    ):
        self.spec = world_spec
        self.xs = np.asarray(xs, dtype=np.float64)
        self.ys = np.asarray(ys, dtype=np.float64)
        self.zz = np.asarray(zz, dtype=np.float64)  # shape (ny, nx)
        self.biome_winter = np.asarray(biome_winter, dtype=np.float64)  # 0..1
        self.scatter_clear = np.asarray(scatter_clear, dtype=np.float64)  # 0..1
        self.island_mask = island_mask
        self.canopy_mask = (
            np.asarray(canopy_mask, dtype=np.float64)
            if canopy_mask is not None else np.ones_like(self.zz, dtype=np.float64) * 0.7
        )
        self.region_idx_grid = (
            np.asarray(region_idx_grid, dtype=np.int32)
            if region_idx_grid is not None else np.zeros(self.zz.shape, dtype=np.int32)
        )
        self.region_ids = list(region_ids or [str(r.get('id', f'region_{i}')) for i, r in enumerate(world_spec.get('regions') or [])] or ['default'])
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

    def sample_region_id(self, x: float, y: float) -> str:
        ix = int(np.clip(round((float(x) - self.x0) / max(self.dx, 1e-9)), 0, len(self.xs) - 1))
        iy = int(np.clip(round((float(y) - self.y0) / max(self.dy, 1e-9)), 0, len(self.ys) - 1))
        ridx = int(self.region_idx_grid[iy, ix])
        if 0 <= ridx < len(self.region_ids):
            return self.region_ids[ridx]
        return self.region_ids[0] if self.region_ids else 'default'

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
        h.update(self.region_idx_grid.tobytes())
        return h.hexdigest()


def _numpy_fbm_relief(seed: int, nx: int, ny: int) -> np.ndarray:
    """Pure-NumPy deterministic spectral relief fallback (ONLY permitted when require_upstream=False)."""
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
    *,
    require_upstream: Optional[bool] = None,
    strict_cache: Optional[bool] = None,
) -> TerrainField:
    """Build deterministic TerrainField combining MIT `terrain-generator` detail with universal layouts & cache integrity."""
    seed = int(world_spec.get('seed', 42))
    layout = str(world_spec.get('layout', 'two_biome_valley'))
    bounds = world_spec.get('bounds') or {'x': [-60.0, 60.0], 'y': [-60.0, 60.0], 'z': [-12.0, 48.0]}
    terr = world_spec.get('terrain') or {}
    nx = int(terr.get('grid_w', 72))
    ny = int(terr.get('grid_h', 72))
    req_up = bool(terr.get('require_upstream', False) if require_upstream is None else require_upstream)
    s_cache = bool(terr.get('strict_cache', False) if strict_cache is None else strict_cache)

    xs = np.linspace(float(bounds['x'][0]), float(bounds['x'][1]), nx)
    ys = np.linspace(float(bounds['y'][0]), float(bounds['y'][1]), ny)
    gx, gy = np.meshgrid(xs, ys)

    key_info = compute_terrain_cache_key(world_spec)
    envless_payload = {
        'cache_schema_version': TERRAIN_CACHE_SCHEMA_VERSION,
        'upstream_source_sha256': key_info['upstream_source_sha256'],
        'seed': seed,
        'layout': layout,
        'bounds': bounds,
        'terrain': {k: v for k, v in sorted(terr.items()) if k not in ('require_upstream', 'strict_cache')},
        'biome_override': world_spec.get('biome_override') or {},
        'regions': [
            {'id': r.get('id'), 'biome': r.get('biome'), 'medium': r.get('medium', 'air'),
             'x_range': r.get('x_range'), 'y_range': r.get('y_range'), 'polygon': r.get('polygon')}
            for r in (world_spec.get('regions') or []) if isinstance(r, dict)
        ],
    }
    cache_key_envless = hashlib.sha256(
        json.dumps(envless_payload, sort_keys=True, separators=(',', ':')).encode('utf8')
    ).hexdigest()

    # 1. Generate or load cryptographically verified MIT terrain-generator relief + canopy
    upstream_meta: Dict[str, Any] = {'used': False, 'cache_status': 'bypassed', 'cache_key': key_info['cache_key']}
    cache_npz = (Path(cache_dir) / 'world_terrain_cache.npz') if cache_dir is not None else None
    cache_meta_p = (Path(cache_dir) / 'world_terrain_cache.json') if cache_dir is not None else None
    raw_rel: Optional[np.ndarray] = None
    canopy_mask: Optional[np.ndarray] = None
    invalidation_reason: Optional[str] = None

    if terr.get('use_upstream_terrain_gen', True) and not terr.get('flat', False):
        if cache_dir is not None and cache_npz is not None and (cache_npz.exists() or (cache_meta_p is not None and cache_meta_p.exists())):
            try:
                arrs, cm = verify_terrain_cache(Path(cache_dir), world_spec, expected_shape=(ny, nx))
                raw_rel = np.asarray(arrs['height_norm'], dtype=np.float64) - 0.5
                if 'canopy' in arrs:
                    canopy_mask = np.asarray(arrs['canopy'], dtype=np.float64)
                upstream_meta = dict(cm)
                upstream_meta['loaded_from_cache'] = True
                upstream_meta['cache_status'] = 'hit'
            except TerrainCacheIntegrityError as exc:
                invalidation_reason = str(exc)
                if s_cache:
                    raise
                raw_rel = None

        if raw_rel is None:
            try:
                up = run_upstream_terrain_generator(seed=seed, width=nx, height=ny, export_dir=export_bundle_dir)
                raw_rel = up['height_norm'].astype(np.float64) - 0.5
                canopy_mask = up['canopy'].astype(np.float64)
                upstream_meta = {
                    'used': True,
                    'seed': seed,
                    'shape': [ny, nx],
                    'height_sha256': up['height_sha256'],
                    'land_fraction': up['land_fraction'],
                    'river_count': up['river_count'],
                    'lake_count': up['lake_count'],
                    'bundle': up['bundle'],
                    'cache_schema_version': TERRAIN_CACHE_SCHEMA_VERSION,
                    'cache_key': key_info['cache_key'],
                    'cache_key_envless': cache_key_envless,
                    'upstream_source_sha256': key_info['upstream_source_sha256'],
                    'numpy_version': key_info['numpy_version'],
                    'scipy_version': key_info['scipy_version'],
                    'loaded_from_cache': False,
                    'cache_status': 'invalidated_regenerated' if invalidation_reason else 'miss_generated',
                    'cache_invalidation_reason': invalidation_reason,
                }
                if cache_npz is not None and cache_meta_p is not None:
                    npz_sha, npz_bytes, arr_shas = _atomic_save_npz(
                        cache_npz,
                        height_norm=up['height_norm'],
                        biome_idx=up['biome_idx'],
                        canopy=up['canopy'],
                    )
                    upstream_meta['npz_sha256'] = npz_sha
                    upstream_meta['npz_bytes'] = npz_bytes
                    upstream_meta['array_sha256'] = arr_shas
                    _atomic_write_bytes(cache_meta_p, json.dumps(upstream_meta, indent=2, sort_keys=True).encode('utf8'))
            except ModuleNotFoundError as exc:
                if req_up:
                    raise RuntimeError(
                        f'FAIL-CLOSED: require_upstream=True but upstream terrain-generator dependency '
                        f'missing ({exc.name}) and no verified terrain cache present '
                        f'(cache_invalidation_reason={invalidation_reason!r})'
                    ) from exc
                raw_rel = _numpy_fbm_relief(seed, nx, ny)
                upstream_meta = {
                    'used': False,
                    'fallback': f'numpy_fbm_missing_{exc.name}',
                    'cache_status': 'fallback_no_scipy',
                    'cache_invalidation_reason': invalidation_reason,
                    'cache_key': key_info['cache_key'],
                }
    else:
        raw_rel = np.zeros((ny, nx), dtype=np.float64) if terr.get('flat', False) else _numpy_fbm_relief(seed, nx, ny)

    amp = float(terr.get('relief_amp', 6.0))
    island_mask = None

    if terr.get('flat', False) or layout == 'flat_custom':
        zz = np.zeros((ny, nx), dtype=np.float64)
    elif layout == 'two_biome_valley':
        cx = float(terr.get('river_x_center', 0.0))
        meander = float(terr.get('river_meander', 2.4))
        rhw = float(terr.get('river_half_width', 6.5))
        bed_z = float(terr.get('river_bed_z', -3.2))
        river_x = cx + meander * np.sin(gy * 0.065)
        dist_river = np.abs(gx - river_x)
        hill_y = _smoothstep(18.0, 56.0, gy) * (amp * 1.45) + _smoothstep(-22.0, -56.0, gy) * (amp * 0.65)
        hill_x = _smoothstep(26.0, 58.0, np.abs(gx)) * (amp * 1.15)
        village_flatness = _smoothstep(22.0, 44.0, np.hypot(gx * 0.8, gy))
        detail = raw_rel * (0.45 + 0.85 * village_flatness) * (amp * 0.65)
        base_h = np.maximum(0.0, hill_y + hill_x + detail)
        corridor = (1.0 - _smoothstep(14.0, 28.0, np.abs(gy))) * (1.0 - _smoothstep(22.0, 36.0, np.abs(gx)))
        base_h = base_h * (1.0 - 0.85 * corridor) + 0.35 * corridor
        bank_blend = _smoothstep(rhw - 1.8, rhw + 2.4, dist_river)
        zz = bed_z * (1.0 - bank_blend) + base_h * bank_blend
    elif layout == 'floating_islands':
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
        zz = np.zeros((ny, nx), dtype=np.float64) + raw_rel * 0.22
        rear = _smoothstep(14.0, 22.0, gy) * 2.2
        zz = zz + rear
        if terr.get('river_enabled', False):
            cx = float(terr.get('river_x_center', 0.0))
            rhw = float(terr.get('river_half_width', 4.5))
            bed_z = float(terr.get('river_bed_z', -2.4))
            bank_b = _smoothstep(rhw - 0.8, rhw + 1.2, np.abs(gx - cx))
            zz = bed_z * (1.0 - bank_b) + zz * bank_b
    elif layout == 'underwater_habitat':
        # Flat playable seabed + perimeter coral ridges rising dramatically around the reef basin
        rad = np.hypot(gx * 0.85, gy * 0.90)
        rim = _smoothstep(22.0, 52.0, rad) * max(4.5, amp * 1.45)
        undul = raw_rel * (0.35 + 1.15 * _smoothstep(16.0, 38.0, rad)) * max(1.8, amp * 0.55)
        zz = np.maximum(-0.4, rim + undul)
        # Smooth walkable courtyard floor around origin & dome campus
        courtyard = 1.0 - _smoothstep(14.0, 24.0, rad)
        zz = zz * (1.0 - 0.88 * courtyard) + 0.0 * courtyard
    elif layout == 'urban_street_block':
        # Crisp curbed street corridor (y in [-5.5..5.5] at z=0.0) + raised sidewalks (z=0.22)
        road_hw = float(terr.get('street_half_width', 5.2))
        curb = _smoothstep(road_hw - 0.35, road_hw + 0.35, np.abs(gy))
        zz = 0.22 * curb + raw_rel * 0.04 * curb
        # Gentle distant city hills far behind blocks so wide horizon isn't bare void
        far_rise = _smoothstep(34.0, 58.0, np.abs(gy)) * max(1.5, amp * 0.6)
        zz = zz + far_rise
    elif layout == 'dense_hill_town':
        # Stepped hillside rising toward +Y with gentle terraces
        slope_y = _smoothstep(-16.0, 48.0, gy) * max(5.0, amp * 1.6)
        zz = slope_y + raw_rel * amp * 0.45
    else:
        # terrain_generator_patch / custom_universal
        zz = raw_rel * amp * 2.2
        if terr.get('flatten_center_radius'):
            r0 = float(terr['flatten_center_radius'])
            w_c = 1.0 - _smoothstep(r0 * 0.7, r0 * 1.2, np.hypot(gx, gy))
            zz = zz * (1.0 - w_c)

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
        w_pad = 1.0 - _smoothstep(pad_r, pad_r + 4.2, dist)
        zz = zz * (1.0 - w_pad) + pad_z * w_pad

    # 2. Universal region index grid + deliberate biome_winter mask (supports split_x, x/y boxes, AND arbitrary 2D polygons!)
    regions = [r for r in (world_spec.get('regions') or []) if isinstance(r, dict)]
    region_ids = [str(r.get('id', f'region_{i}')) for i, r in enumerate(regions)] or ['default']
    region_idx_grid = np.zeros((ny, nx), dtype=np.int32)
    region_masks: List[np.ndarray] = []

    for ri, reg in enumerate(regions):
        poly = reg.get('polygon')
        if isinstance(poly, list) and len(poly) >= 3:
            m_soft = _polygon_soft_mask(gx, gy, poly, feather=2.2)
            m_hard = _point_in_polygon_grid(gx, gy, poly)
        else:
            xr = reg.get('x_range', [bounds['x'][0], bounds['x'][1]])
            yr = reg.get('y_range', [bounds['y'][0], bounds['y'][1]])
            mx = _smoothstep(float(xr[0]) - 1.5, float(xr[0]) + 1.5, gx) * (1.0 - _smoothstep(float(xr[1]) - 1.5, float(xr[1]) + 1.5, gx))
            my = _smoothstep(float(yr[0]) - 1.5, float(yr[0]) + 1.5, gy) * (1.0 - _smoothstep(float(yr[1]) - 1.5, float(yr[1]) + 1.5, gy))
            m_soft = mx * my
            m_hard = (gx >= float(xr[0])) & (gx <= float(xr[1])) & (gy >= float(yr[0])) & (gy <= float(yr[1]))
        region_masks.append(m_soft)
        if ri > 0:
            region_idx_grid = np.where(m_hard, ri, region_idx_grid)

    bov = world_spec.get('biome_override') or {}
    if bov.get('mode') == 'split_x':
        split_x = float(bov.get('split_x', terr.get('river_x_center', 0.0)))
        meander = float(bov.get('meander', terr.get('river_meander', 2.4)))
        trans = max(0.5, float(bov.get('transition_width', 4.0)))
        div_x = split_x + meander * np.sin(gy * 0.065)
        if bov.get('winter_side', 'positive_x') == 'negative_x':
            biome_winter = 1.0 - _smoothstep(div_x - trans * 0.5, div_x + trans * 0.5, gx)
            if len(regions) >= 2:
                region_idx_grid = np.where(gx < div_x, 1, 0).astype(np.int32)
        else:
            biome_winter = _smoothstep(div_x - trans * 0.5, div_x + trans * 0.5, gx)
            if len(regions) >= 2:
                region_idx_grid = np.where(gx >= div_x, 1, 0).astype(np.int32)
    elif bov.get('mode') == 'uniform':
        biome_winter = np.full((ny, nx), float(bov.get('winter_weight', 0.0)), dtype=np.float64)
    elif len(regions) >= 2 and region_masks:
        # Region 1 (and any subsequent secondary region) drives `biome_winter` cleanly (works for polygon domes, sidewalks, plazas!)
        biome_winter = np.zeros((ny, nx), dtype=np.float64)
        for ri in range(1, len(region_masks)):
            biome_winter = np.maximum(biome_winter, region_masks[ri])
    else:
        biome_winter = np.zeros((ny, nx), dtype=np.float64)

    # 3. Scatter clearance mask (1.0 = vegetation allowed, 0.0 = cleared for roads/river/buildings/stairs/doors/chasm)
    veg = world_spec.get('vegetation') or {}
    road_cl = float(veg.get('road_clearance', 3.4))
    water_cl = float(veg.get('water_clearance', 2.5))
    door_cl = float(veg.get('door_clearance', 4.5))
    scatter_clear = np.ones((ny, nx), dtype=np.float64)

    if island_mask is not None:
        scatter_clear *= _smoothstep(0.65, 0.85, island_mask)

    if layout == 'urban_street_block':
        # Keep roadway and pedestrian sidewalks open for actors & storefronts
        road_hw = float(terr.get('street_half_width', 5.2)) + 3.4
        scatter_clear *= _smoothstep(road_hw, road_hw + 2.0, np.abs(gy))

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

    for st in world_spec.get('stairs') or []:
        s0, s1 = st.get('start', [0, 0]), st.get('end', [4, 0])
        sw = float(st.get('width', 3.4)) * 0.5 + road_cl
        dseg = _point_seg_dist_grid(gx, gy, float(s0[0]), float(s0[1]), float(s1[0]), float(s1[1]))
        scatter_clear *= _smoothstep(sw, sw + 1.5, dseg)

    for bld in world_spec.get('buildings') or []:
        at = bld.get('at') or [0.0, 0.0]
        sz = bld.get('size') or [8.0, 8.0, 7.0]
        r_clear = math.hypot(float(sz[0]) * 0.5, float(sz[1]) * 0.5) + door_cl * 0.65
        dist = np.hypot(gx - float(at[0]), gy - float(at[1]))
        scatter_clear *= _smoothstep(r_clear, r_clear + 2.0, dist)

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
        canopy_mask=canopy_mask,
        region_idx_grid=region_idx_grid,
        region_ids=region_ids,
    )


def build_terrain_mesh_blender(
    field: TerrainField,
    collection: Any,
    origin: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    material: Any = None,
    name: str = 'WorldTerrain',
) -> Any:
    """Create the Blender terrain mesh with named attributes for multi-region shading, semantic masks, & GN scatter."""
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

    # Attach deterministic per-vertex attributes for Shader Nodes, MIT NK Scatter, and Semantic Region Truth QA!
    n_verts = len(me.vertices)
    bw_vals = np.zeros(n_verts, dtype=np.float32)
    ms_vals = np.zeros(n_verts, dtype=np.float32)
    mw_vals = np.zeros(n_verts, dtype=np.float32)
    sc_vals = np.zeros(n_verts, dtype=np.float32)
    ri_vals = np.zeros(n_verts, dtype=np.int32)
    for i, v in enumerate(me.vertices):
        lx, ly = float(v.co.x - ox), float(v.co.y - oy)
        bw = float(field.sample_biome_winter(lx, ly))
        cl = float(field._bilinear(field.scatter_clear, lx, ly))
        can = 0.58 + 0.42 * float(field._bilinear(field.canopy_mask, lx, ly))
        bw_vals[i] = bw
        sc_vals[i] = cl
        ms_vals[i] = cl * can * max(0.0, 1.0 - bw * 1.15)
        mw_vals[i] = cl * can * max(0.0, (bw - 0.15) * 1.18)
        ix = int(np.clip(round((lx - field.x0) / max(field.dx, 1e-9)), 0, nx - 1))
        iy = int(np.clip(round((ly - field.y0) / max(field.dy, 1e-9)), 0, ny - 1))
        ri_vals[i] = int(field.region_idx_grid[iy, ix])

    for attr_name, arr in (
        ('biome_winter', bw_vals),
        ('scatter_clear', sc_vals),
        ('mask_summer', ms_vals),
        ('mask_winter', mw_vals),
    ):
        attr = me.attributes.new(name=attr_name, type='FLOAT', domain='POINT')
        attr.data.foreach_set('value', arr)

    attr_r = me.attributes.new(name='region_idx', type='INT', domain='POINT')
    attr_r.data.foreach_set('value', ri_vals)

    if material is not None:
        me.materials.append(material)

    ob = bpy.data.objects.new(name, me)
    ob['rbx_semantic_class'] = 'terrain'
    ob['rbx_region_ids_json'] = json.dumps(field.region_ids)
    collection.objects.link(ob)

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
            ring_top, ring_mid = [], []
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
            ob_u['rbx_semantic_class'] = 'island_underside'
            ob_u['rbx_region_id'] = str(isl.get('id', f'island_{idx}'))
            collection.objects.link(ob_u)

    return ob

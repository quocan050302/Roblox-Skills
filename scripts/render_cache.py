#!/usr/bin/env python3
"""Versioned Shot-Level Artifact Dependency Graph & Content-Addressed Immutable Render Cache (R3.R2.A6/A7).

Provides conservative, fail-closed shot-level incremental rendering and content-addressed reuse:
  - Explicit dependency graph (`ArtifactDependencyGraph`) linking terrain, global 3D scene prefix,
    individual shot intervals `[frame_start, frame_end)`, audio mix, composite/captions, and encode.
  - Content-addressed immutable shot store (`<cache_root>/shots/<shot_key>/`) with per-key file lock,
    atomic manifest + frame publication, SHA-256 verification on EVERY frame before reuse, and
    quarantine of corrupt/tampered entries (`<cache_root>/quarantine/`).
  - Cross-host safety: `host_platform` + `blender_version` + `expected_dims` are embedded in `shot_key`
    and verified on read; unverified cross-host reuse is OFF by default.
  - Symlink/junction and path-traversal rejection via `runtime_paths.ensure_within` & `is_reparse_point`.
  - Safe hardlink materialization (with copy fallback) ONLY for verified immutable cached JPEGs.
  - Reference pins + bounded LRU pruning (`prune_cache(..., dry_run=True)`) scoped strictly to owned
    `<cache_root>/shots/`.
"""
from __future__ import annotations

import json
import os
import platform
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import run_manifest  # noqa: E402
import runtime_paths  # noqa: E402

CACHE_SCHEMA_VERSION = 'r3r2_shot_cache_1.0'


def resolve_default_cache_root(cache_dir: Optional[str | Path] = None) -> Path:
    if cache_dir:
        p = Path(cache_dir).resolve()
    elif os.environ.get('BLOX_RENDER_CACHE_DIR'):
        p = Path(os.environ['BLOX_RENDER_CACHE_DIR']).resolve()
    else:
        p = runtime_paths.resolve_runtime_root() / 'cache' / 'render_shots'
    p.mkdir(parents=True, exist_ok=True)
    return p


def _safe_entry_dir(cache_root: Path, shot_key: str) -> Path:
    if not shot_key or not all(c in '0123456789abcdef' for c in shot_key.lower()) or len(shot_key) < 16:
        raise ValueError(f'Invalid shot_key: {shot_key!r}')
    shots_dir = (cache_root / 'shots').resolve()
    shots_dir.mkdir(parents=True, exist_ok=True)
    target = (shots_dir / shot_key.lower()).resolve()
    runtime_paths.ensure_within(target, shots_dir)
    if runtime_paths.is_reparse_point(target):
        raise ValueError(f'Refusing symlink/junction cache entry: {target}')
    return target


def _link_or_copy_immutable(src: Path, dst: Path) -> str:
    """Materialize an immutable verified file via hardlink (fast, zero disk duplication) or copy fallback."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f'.cache_mat_{dst.name}.{os.getpid()}.tmp'
    if tmp.exists():
        try:
            tmp.unlink()
        except OSError:
            pass
    try:
        os.link(src, tmp)
        mode = 'hardlink'
    except OSError:
        shutil.copy2(src, tmp)
        mode = 'copy'
    runtime_paths.atomic_replace(tmp, dst)
    return mode


class ArtifactDependencyGraph:
    """Explicit layered dependency graph for a Roblox-Skills episode (R3.R2.A6)."""

    def __init__(
        self,
        project_dir: Path | str,
        engine_sha256: str,
        settings: Optional[Dict[str, Any]] = None,
        blender_bin: Optional[str] = None,
    ):
        self.project_dir = Path(project_dir).resolve()
        self.engine_sha256 = str(engine_sha256)
        self.settings = dict(settings or {})
        self.blender_bin = blender_bin
        self.stage_keys = run_manifest.compute_stage_cache_keys(
            self.project_dir, self.engine_sha256, settings=self.settings, blender_bin=self.blender_bin,
        )
        self.global_render_key, self.global_render_payload, self.shot_entries = run_manifest.compute_shot_render_keys(
            self.project_dir, settings=self.settings, blender_bin=self.blender_bin,
        )

    def to_matrix_dict(self) -> Dict[str, Any]:
        return {
            'schema_version': CACHE_SCHEMA_VERSION,
            'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            'project_dir': str(self.project_dir),
            'host_platform': f'{platform.system()}-{platform.machine()}',
            'stage_keys': {
                'terrain_cache_key': self.stage_keys.get('terrain_cache_key'),
                'whole_scene_render_key': self.stage_keys.get('render_key'),
                'global_render_key': self.global_render_key,
                'audio_key': self.stage_keys.get('audio_key'),
                'composite_key': self.stage_keys.get('composite_key'),
            },
            'global_render_dependencies': self.global_render_payload,
            'shots': self.shot_entries,
            'invalidation_rules': {
                'music_only_change': 'invalidates audio_key only; 0 3D frames invalidated',
                'caption_only_change': 'invalidates composite_key only; 0 3D frames & 0 audio mix invalidated',
                'isolated_camera_shot_edit': 'invalidates edited shot_key only (when cut_frames & global_render_key unchanged)',
                'global_light_outfit_world_edit': 'invalidates global_render_key -> all shots invalidated (fail-closed)',
                'narration_duration_shift': 'invalidates cut_frames in global_render_key + affected shot timing/words',
                'unknown_dependency_or_corruption': 'quarantines cache entry and falls back to clean 3D render',
            },
        }

    def export_matrix(self, out_path: Optional[Path | str] = None) -> Path:
        p = Path(out_path) if out_path else (self.project_dir / 'CACHE_DEPENDENCY_MATRIX.json')
        runtime_paths.write_atomic_json(p, self.to_matrix_dict(), indent=2, sort_keys=True)
        return p


def _quarantine_corrupt_entry(cache_root: Path, entry_dir: Path, reason: str) -> Path:
    q_dir = cache_root / 'quarantine'
    q_dir.mkdir(parents=True, exist_ok=True)
    dst = q_dir / f'{entry_dir.name}_{int(time.time())}_{os.getpid()}'
    try:
        shutil.move(str(entry_dir), str(dst))
    except Exception:
        pass
    try:
        (dst / 'QUARANTINE_REASON.txt').write_text(str(reason), encoding='utf8')
    except Exception:
        pass
    return dst


def validate_cache_entry(
    cache_root: Path,
    shot_meta: Dict[str, Any],
    expected_dims: Optional[Tuple[int, int]] = None,
    *,
    quarantine_on_error: bool = True,
    full_decode: bool = False,
) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
    """Cryptographically validate a cached shot directory before ANY reuse (never trusts mtime or size alone)."""
    shot_key = str(shot_meta.get('shot_key') or '')
    try:
        entry_dir = _safe_entry_dir(cache_root, shot_key)
    except Exception as exc:
        return False, f'unsafe_entry_path:{exc}', None

    if not entry_dir.is_dir():
        return False, 'miss', None

    mf_path = entry_dir / 'shot_manifest.json'
    if not mf_path.is_file() or runtime_paths.is_reparse_point(mf_path):
        if quarantine_on_error:
            _quarantine_corrupt_entry(cache_root, entry_dir, 'missing_or_symlink_manifest')
        return False, 'corrupt_missing_manifest', None

    try:
        mf = json.loads(mf_path.read_text(encoding='utf8'))
    except Exception as exc:
        if quarantine_on_error:
            _quarantine_corrupt_entry(cache_root, entry_dir, f'invalid_manifest_json:{exc}')
        return False, f'corrupt_manifest_json:{exc}', None

    if mf.get('schema_version') != CACHE_SCHEMA_VERSION:
        return False, f'schema_mismatch:{mf.get("schema_version")}', None
    if mf.get('shot_key') != shot_key:
        if quarantine_on_error:
            _quarantine_corrupt_entry(cache_root, entry_dir, 'shot_key_mismatch')
        return False, 'corrupt_shot_key_mismatch', None
    if mf.get('host_platform') != f'{platform.system()}-{platform.machine()}':
        return False, f'cross_host_blocked:{mf.get("host_platform")}', None
    if expected_dims is not None and tuple(mf.get('expected_dims') or ()) != tuple(expected_dims):
        return False, f'dims_mismatch:{mf.get("expected_dims")}!={list(expected_dims)}', None

    f0 = int(shot_meta['frame_start'])
    f1 = int(shot_meta['frame_end'])
    if int(mf.get('frame_start', -1)) != f0 or int(mf.get('frame_end', -1)) != f1:
        return False, 'frame_interval_mismatch', None

    frames_meta = mf.get('frames') or {}
    for f in range(f0, f1):
        rec = frames_meta.get(str(f))
        if not isinstance(rec, dict):
            if quarantine_on_error:
                _quarantine_corrupt_entry(cache_root, entry_dir, f'missing_frame_meta:{f}')
            return False, f'corrupt_missing_frame_meta:{f}', None
        fp = entry_dir / f'{f:05d}.jpg'
        try:
            runtime_paths.ensure_within(fp, entry_dir)
        except Exception as exc:
            if quarantine_on_error:
                _quarantine_corrupt_entry(cache_root, entry_dir, f'symlink_escape:{exc}')
            return False, f'corrupt_symlink_escape:{f}', None
        if not fp.is_file() or runtime_paths.is_reparse_point(fp):
            if quarantine_on_error:
                _quarantine_corrupt_entry(cache_root, entry_dir, f'missing_or_symlink_frame:{f}')
            return False, f'corrupt_missing_frame:{f}', None
        if fp.stat().st_size != int(rec.get('bytes', -1)):
            if quarantine_on_error:
                _quarantine_corrupt_entry(cache_root, entry_dir, f'size_mismatch:{f}')
            return False, f'corrupt_size_mismatch:{f}', None
        if run_manifest.sha256_file(fp) != rec.get('sha256'):
            if quarantine_on_error:
                _quarantine_corrupt_entry(cache_root, entry_dir, f'sha256_mismatch:{f}')
            return False, f'corrupt_sha256_mismatch:{f}', None
        if full_decode:
            ok_j, info_j = run_manifest.validate_jpeg_file(fp, expected_dims=expected_dims)
            if not ok_j:
                if quarantine_on_error:
                    _quarantine_corrupt_entry(cache_root, entry_dir, f'jpeg_decode_failed:{f}:{info_j}')
                return False, f'corrupt_jpeg_decode:{f}:{info_j}', None

    return True, 'OK', mf


def plan_invalidation(
    project_dir: Path | str,
    cache_root: Path | str,
    engine_sha256: str,
    settings: Optional[Dict[str, Any]] = None,
    blender_bin: Optional[str] = None,
    expected_dims: Optional[Tuple[int, int]] = None,
    *,
    full_decode_verify: bool = False,
) -> Dict[str, Any]:
    """Inspect dependency graph & cache store; return exact hit/miss shot plan & frames to render."""
    croot = resolve_default_cache_root(cache_root)
    graph = ArtifactDependencyGraph(project_dir, engine_sha256, settings=settings, blender_bin=blender_bin)

    hits: List[Dict[str, Any]] = []
    misses: List[Dict[str, Any]] = []
    quarantined: List[Dict[str, Any]] = []
    reusable_frames: List[int] = []
    render_frames: List[int] = []

    for sm in graph.shot_entries:
        ok, reason, mf = validate_cache_entry(
            croot, sm, expected_dims=expected_dims, quarantine_on_error=True, full_decode=full_decode_verify,
        )
        f_range = list(range(int(sm['frame_start']), int(sm['frame_end'])))
        if ok and mf is not None:
            hits.append({'shot_id': sm['shot_id'], 'shot_idx': sm['shot_idx'], 'shot_key': sm['shot_key'],
                         'frame_start': sm['frame_start'], 'frame_end': sm['frame_end'], 'frame_count': len(f_range),
                         'manifest': mf})
            reusable_frames.extend(f_range)
        else:
            entry_rec = {'shot_id': sm['shot_id'], 'shot_idx': sm['shot_idx'], 'shot_key': sm['shot_key'],
                         'frame_start': sm['frame_start'], 'frame_end': sm['frame_end'], 'frame_count': len(f_range),
                         'reason': reason}
            misses.append(entry_rec)
            if reason.startswith('corrupt_'):
                quarantined.append(entry_rec)
            render_frames.extend(f_range)

    return {
        'schema_version': CACHE_SCHEMA_VERSION,
        'cache_root': str(croot),
        'global_render_key': graph.global_render_key,
        'stage_keys': graph.stage_keys,
        'total_shots': len(graph.shot_entries),
        'hit_shots': len(hits),
        'miss_shots': len(misses),
        'quarantined_shots': len(quarantined),
        'reusable_frames_count': len(reusable_frames),
        'render_frames_count': len(render_frames),
        'hits': hits,
        'misses': misses,
        'quarantined': quarantined,
        'reusable_frames': sorted(reusable_frames),
        'render_frames': sorted(render_frames),
        'shot_entries': graph.shot_entries,
        'graph': graph,
    }


def materialize_verified_frame_set(
    plan: Dict[str, Any],
    out_dir: Path | str,
    ep_dir: Path | str,
    render_key: str,
    out_subdir: str = 'frames',
) -> Dict[str, Any]:
    """Atomically materialize all SHA-verified cache-hit frames into `out_dir` and record ledger provenance."""
    croot = resolve_default_cache_root(plan['cache_root'])
    od = Path(out_dir).resolve()
    od.mkdir(parents=True, exist_ok=True)
    ep = Path(ep_dir).resolve()
    ledger_path = ep / 'FRAME_LEDGER.jsonl'

    materialized = 0
    hardlinks = 0
    copies = 0
    bytes_reused = 0
    ledger_records: List[Dict[str, Any]] = []

    for h in plan.get('hits') or []:
        shot_key = h['shot_key']
        entry_dir = _safe_entry_dir(croot, shot_key)
        mf = h['manifest']
        frames_meta = mf.get('frames') or {}
        for f in range(int(h['frame_start']), int(h['frame_end'])):
            src = entry_dir / f'{f:05d}.jpg'
            dst = od / f'{f:05d}.jpg'
            mode = _link_or_copy_immutable(src, dst)
            if mode == 'hardlink':
                hardlinks += 1
            else:
                copies += 1
            frec = frames_meta[str(f)]
            bytes_reused += int(frec['bytes'])
            materialized += 1
            ledger_records.append({
                'status': 'PROMOTED',
                'source': 'shot_cache',
                'frame': int(f),
                'dims': list(mf.get('expected_dims') or []),
                'bytes': int(frec['bytes']),
                'sha256': str(frec['sha256']),
                'render_key': str(render_key or ''),
                'global_render_key': str(plan.get('global_render_key') or ''),
                'shot_key': shot_key,
                'out_subdir': str(out_subdir),
                'epoch': 0,
                'attempt': 0,
                'worker_id': -1,
                'elapsed_s': 0.0,
                'ts_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            })
        # Touch last_used_utc marker via atomic index update
        try:
            _touch_lru_index(croot, shot_key, int(h['frame_count']), sum(int(frames_meta[str(f)]['bytes']) for f in range(int(h['frame_start']), int(h['frame_end']))))
        except Exception:
            pass

    if ledger_records:
        with ledger_path.open('a', encoding='utf8') as fh:
            for rec in ledger_records:
                fh.write(json.dumps(rec, separators=(',', ':')) + '\n')

    return {
        'materialized_frames': materialized,
        'hardlinks': hardlinks,
        'copies': copies,
        'bytes_reused': bytes_reused,
    }


def _touch_lru_index(cache_root: Path, shot_key: str, frame_count: int, total_bytes: int, pin: bool = False) -> None:
    idx_p = cache_root / 'cache_index.json'
    lock_p = cache_root / '.cache_index.lock'
    with runtime_paths.file_lock(lock_p, timeout_s=15.0):
        idx = {}
        if idx_p.is_file():
            try:
                idx = json.loads(idx_p.read_text(encoding='utf8'))
            except Exception:
                idx = {}
        entries = idx.setdefault('entries', {})
        prev = entries.get(shot_key) or {}
        entries[shot_key] = {
            'shot_key': shot_key,
            'frame_count': int(frame_count),
            'total_bytes': int(total_bytes),
            'pinned': bool(pin or prev.get('pinned', False)),
            'last_used_epoch': time.time(),
            'last_used_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        }
        idx['schema_version'] = CACHE_SCHEMA_VERSION
        runtime_paths.write_atomic_json(idx_p, idx, indent=2, sort_keys=True)


def publish_shot_cache_entry(
    cache_root: Path | str,
    shot_meta: Dict[str, Any],
    frames_dir: Path | str,
    expected_dims: Optional[Tuple[int, int]] = None,
    *,
    pin: bool = False,
) -> Dict[str, Any]:
    """Validate and atomically publish a completed shot's frames into the immutable content-addressed cache."""
    croot = resolve_default_cache_root(cache_root)
    shot_key = str(shot_meta['shot_key'])
    entry_dir = _safe_entry_dir(croot, shot_key)
    lock_p = croot / 'locks' / f'{shot_key}.lock'
    f_dir = Path(frames_dir).resolve()
    f0, f1 = int(shot_meta['frame_start']), int(shot_meta['frame_end'])

    with runtime_paths.file_lock(lock_p, timeout_s=30.0):
        ok_ex, _, _ = validate_cache_entry(croot, shot_meta, expected_dims=expected_dims, quarantine_on_error=False)
        if ok_ex:
            return {'published': False, 'already_cached': True, 'shot_key': shot_key, 'frames': f1 - f0}

        stage_dir = croot / 'shots' / f'.stage_{shot_key}.{os.getpid()}'
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)
        stage_dir.mkdir(parents=True, exist_ok=True)

        frames_meta: Dict[str, Dict[str, Any]] = {}
        total_bytes = 0
        try:
            for f in range(f0, f1):
                src = f_dir / f'{f:05d}.jpg'
                ok_j, info_j = run_manifest.validate_jpeg_file(src, expected_dims=expected_dims)
                if not ok_j:
                    raise ValueError(f'Refusing to cache invalid frame {f}: {info_j}')
                sha = run_manifest.sha256_file(src)
                sz = src.stat().st_size
                dst = stage_dir / f'{f:05d}.jpg'
                shutil.copy2(src, dst)
                frames_meta[str(f)] = {'bytes': int(sz), 'sha256': sha, 'dims': list(info_j)}
                total_bytes += int(sz)

            mf = {
                'schema_version': CACHE_SCHEMA_VERSION,
                'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                'host_platform': f'{platform.system()}-{platform.machine()}',
                'shot_id': shot_meta['shot_id'],
                'shot_idx': int(shot_meta['shot_idx']),
                'shot_key': shot_key,
                'global_render_key': shot_meta.get('global_render_key'),
                'frame_start': f0,
                'frame_end': f1,
                'expected_dims': list(expected_dims) if expected_dims else (list(frames_meta[str(f0)]['dims']) if str(f0) in frames_meta else None),
                'total_bytes': total_bytes,
                'frames': frames_meta,
            }
            runtime_paths.write_atomic_json(stage_dir / 'shot_manifest.json', mf, indent=2, sort_keys=True)
            if entry_dir.exists():
                shutil.rmtree(entry_dir, ignore_errors=True)
            os.replace(stage_dir, entry_dir)
        except Exception:
            shutil.rmtree(stage_dir, ignore_errors=True)
            raise

    _touch_lru_index(croot, shot_key, f1 - f0, total_bytes, pin=pin)
    return {'published': True, 'already_cached': False, 'shot_key': shot_key, 'frames': f1 - f0, 'bytes': total_bytes}


def prune_cache(
    cache_root: Path | str,
    max_bytes: int = 4 * (1024 ** 3),
    *,
    dry_run: bool = True,
) -> Dict[str, Any]:
    """Bounded LRU cache eviction strictly scoped to owned `<cache_root>/shots/` (respects pinned entries)."""
    croot = resolve_default_cache_root(cache_root)
    shots_dir = (croot / 'shots').resolve()
    if not shots_dir.is_dir():
        return {'dry_run': dry_run, 'total_bytes': 0, 'evicted': [], 'bytes_freed': 0}

    idx_p = croot / 'cache_index.json'
    idx = json.loads(idx_p.read_text(encoding='utf8')) if idx_p.is_file() else {'entries': {}}
    entries_meta = idx.get('entries') or {}

    items = []
    total = 0
    for d in shots_dir.iterdir():
        if not d.is_dir() or d.name.startswith('.') or runtime_paths.is_reparse_point(d):
            continue
        sz = sum(f.stat().st_size for f in d.rglob('*') if f.is_file())
        total += sz
        meta = entries_meta.get(d.name) or {}
        items.append({
            'shot_key': d.name,
            'path': d,
            'bytes': sz,
            'pinned': bool(meta.get('pinned', False)),
            'last_used': float(meta.get('last_used_epoch', d.stat().st_mtime)),
        })

    items.sort(key=lambda x: x['last_used'])  # oldest first
    evicted = []
    freed = 0
    rem = total
    for it in items:
        if rem <= max_bytes:
            break
        if it['pinned']:
            continue
        runtime_paths.ensure_within(it['path'], shots_dir)
        evicted.append({'shot_key': it['shot_key'], 'bytes': it['bytes']})
        freed += it['bytes']
        rem -= it['bytes']
        if not dry_run:
            shutil.rmtree(it['path'], ignore_errors=True)
            entries_meta.pop(it['shot_key'], None)

    if not dry_run and evicted:
        idx['entries'] = entries_meta
        runtime_paths.write_atomic_json(idx_p, idx, indent=2, sort_keys=True)

    return {
        'dry_run': dry_run,
        'max_bytes': int(max_bytes),
        'total_bytes_before': total,
        'total_bytes_after': rem,
        'bytes_freed': freed,
        'evicted': evicted,
    }

#!/usr/bin/env python3
"""WORLD_PREFLIGHT Stage — Deterministic World Validation, MIT Terrain Generation & Manifest Freezing (R3.A3 / R3.R1.A2+A8).

Runs automatically inside `scripts/run.py` BEFORE Blender `compile` whenever `timed.json` declares `spec['world']`.
Legacy R2 projects without `spec['world']` bypass this stage completely.

Outputs written atomically to `<project_dir>/`:
  - `WORLD_PLAN.json` (normalized validated contract + terrain stats + walkable surfaces + `world_plan_sha256` + cache key)
  - `WORLD_ASSET_MANIFEST.json` (SPDX/upstream provenance ledger for all world assets & procedural nodes)
  - `WORLD_INTENT.json`, `WORLD_SPEC.json`, `WORLD_REQUIREMENT_COVERAGE.csv`, `WORLD_CONTINUITY.json` (R3.R1 universal intent audit)
  - `world_terrain_cache.npz` + `world_terrain_cache.json` (cryptographically hashed terrain cache)
  - `world_terrain_bundle/` (optional exported MIT `terrain-generator` headless bundle for auditability)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from kit.blox.world.asset_registry import build_world_asset_manifest
from kit.blox.world.settlement_adapter import compute_walkable_surfaces
from kit.blox.world.terrain_adapter import build_terrain_field
from kit.blox.world.world_events import sample_world_event_trace
from kit.blox.world.world_schema import (
    validate_world_spec,
    write_world_plan_artifacts,
)
from scripts.world_director import export_world_intent_artifacts


def run_world_preflight(
    project_dir: Path,
    spec: Optional[Dict[str, Any]] = None,
    export_terrain_bundle: bool = True,
    require_upstream: Optional[bool] = None,
) -> Dict[str, Any]:
    """Validate `spec['world']`, build deterministic terrain/walkables, and freeze immutable manifests."""
    proj = Path(project_dir).resolve()
    if spec is None:
        tp = proj / 'timed.json'
        if not tp.is_file():
            raise FileNotFoundError(f'timed.json not found in {proj}')
        spec = json.loads(tp.read_text(encoding='utf8'))

    raw_world = spec.get('world')
    if not raw_world:
        return {'enabled': False, 'reason': 'no_world_spec'}

    ok, errs, warns, wspec = validate_world_spec(raw_world)
    if not ok:
        raise RuntimeError('WORLD_PREFLIGHT validation failed:\n  ' + '\n  '.join(errs))

    bundle_dir = (proj / 'world_terrain_bundle') if export_terrain_bundle else None
    field = build_terrain_field(
        wspec,
        export_bundle_dir=bundle_dir,
        cache_dir=proj,
        require_upstream=require_upstream,
    )
    surfaces = compute_walkable_surfaces(wspec, field)

    dur = float(spec.get('dur', 15.0))
    fps = int(spec.get('fps', 30))
    plan_payload = dict(wspec)
    plan_payload['preflight_warnings'] = warns
    plan_payload['terrain_summary'] = {
        'terrain_hash': field.terrain_hash(),
        'shape': [int(field.zz.shape[0]), int(field.zz.shape[1])],
        'z_min': round(float(field.zz.min()), 3),
        'z_max': round(float(field.zz.max()), 3),
        'biome_winter_min': round(float(field.biome_winter.min()), 4),
        'biome_winter_max': round(float(field.biome_winter.max()), 4),
        'region_ids': field.region_ids,
        'upstream_terrain_generator': field.upstream_meta,
    }
    plan_payload['walkable_surfaces'] = [
        {
            'id': s.surface_id,
            'kind': s.kind,
            'start': [round(s.x0, 3), round(s.y0, 3)],
            'end': [round(s.x1, 3), round(s.y1, 3)],
            'width': round(s.width, 3),
            'z_start': round(s.z_start, 3),
            'z_end': round(s.z_end, 3),
            'arch_height': round(s.arch_height, 3),
        }
        for s in surfaces
    ]
    plan_payload['event_trace_preview'] = sample_world_event_trace(wspec, dur_s=dur, fps=fps)

    asset_manifest = build_world_asset_manifest(wspec)
    written = write_world_plan_artifacts(proj, plan_payload, asset_manifest)

    # R3.R1.A2: Export WORLD_INTENT.json, WORLD_SPEC.json, WORLD_REQUIREMENT_COVERAGE.csv, WORLD_CONTINUITY.json
    intent_written = export_world_intent_artifacts(proj, spec)

    return {
        'enabled': True,
        'world_id': wspec['world_id'],
        'layout': wspec['layout'],
        'architecture_mode': wspec.get('architecture_mode'),
        'seed': wspec['seed'],
        'world_plan_sha256': written['world_plan_sha256'],
        'terrain_hash': field.terrain_hash(),
        'cache_status': field.upstream_meta.get('cache_status'),
        'cache_key': field.upstream_meta.get('cache_key'),
        'walkable_surfaces_count': len(surfaces),
        'world_plan_path': written['world_plan_path'],
        'world_asset_manifest_path': written['world_asset_manifest_path'],
        'intent_artifacts': intent_written,
        'warnings': warns,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description='Run R3 / R3.R1 WORLD_PREFLIGHT stage on a project directory')
    ap.add_argument('project_dir', help='Project directory containing timed.json')
    ap.add_argument('--no-bundle', action='store_true', help='Skip exporting world_terrain_bundle/')
    ap.add_argument('--require-upstream', action='store_true', help='Fail closed if upstream terrain-generator cannot run and no verified cache exists')
    args = ap.parse_args(argv)
    res = run_world_preflight(
        Path(args.project_dir),
        export_terrain_bundle=not args.no_bundle,
        require_upstream=True if args.require_upstream else None,
    )
    print(json.dumps(res, indent=2))


if __name__ == '__main__':
    main()

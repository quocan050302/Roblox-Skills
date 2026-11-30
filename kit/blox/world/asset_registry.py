"""Licensed World Asset Registry & Provenance Manifest (R3.A5 / R3.R1.A1).

Tracks every procedural geometry group, material, texture, and upstream code library
used to assemble a world so WORLD_ASSET_MANIFEST.json carries verifiable SPDX terms,
exact pinned upstream SHAs, scale, category, LOD tier, and allowed commercial/UGC use.
"""
from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[3]


def _file_sha(path: Path) -> str:
    if not path.is_file():
        return ''
    return hashlib.sha256(path.read_bytes()).hexdigest()


def default_world_assets() -> List[Dict[str, Any]]:
    """Return built-in licensed MIT/Apache-2.0/CC0 world assets & vendored upstream libraries."""
    tex_dir = REPO_ROOT / 'kit' / 'assets' / 'textures'
    assets: List[Dict[str, Any]] = [
        {
            'asset_id': 'VENDOR-PROCEDURAL-NODES',
            'category': 'geometry_nodes_and_pbr_materials_library',
            'source_url': 'https://github.com/gokayfem/video-to-blender',
            'spdx': 'MIT',
            'version': 'bfeca3ff77d1468f3f9c6a801342cb6286e3f6b1',
            'tree_sha': '41d1956fa7a3985a4dda860d4d6f3d96bc965658',
            'scale': 1.0,
            'lod': 'procedural_instanced',
            'allowed_use': 'commercial_and_ugc',
            'local_rel_path': 'kit/vendor/procedural_nodes',
            'sha256': _file_sha(REPO_ROOT / 'kit' / 'vendor' / 'procedural_nodes' / 'UPSTREAM_PROVENANCE.json'),
        },
        {
            'asset_id': 'VENDOR-TERRAIN-GENERATOR',
            'category': 'terrain_hydrology_canopy_library',
            'source_url': 'https://github.com/Guy-Shalev/terrain-generator',
            'spdx': 'MIT',
            'version': '24a5b17024f9e93bec22dfb4671231c769b5b37b',
            'tree_sha': '05ff020179fb1b383014ed8c3a8a9947c82e037d',
            'scale': 1.0,
            'lod': 'heightfield_grid',
            'allowed_use': 'commercial_and_ugc',
            'local_rel_path': 'kit/vendor/terrain_generator',
            'sha256': _file_sha(REPO_ROOT / 'kit' / 'vendor' / 'terrain_generator' / 'UPSTREAM_PROVENANCE.json'),
        },
        {
            'asset_id': 'VENDOR-CAMERA-RIG',
            'category': 'camera_cinematography_library',
            'source_url': 'https://github.com/alexderbin/sketch3d-blender',
            'spdx': 'MIT-AND-CC0-1.0',
            'version': '099dbe58eaf53951011fe8cd0966d2021b12ac66',
            'tree_sha': 'b6bac126dd02303cf6db0f807b790b95e1453eb0',
            'scale': 1.0,
            'lod': 'analytic_rig',
            'allowed_use': 'commercial_and_ugc',
            'local_rel_path': 'kit/vendor/camera_rig',
            'sha256': _file_sha(REPO_ROOT / 'kit' / 'vendor' / 'camera_rig' / 'UPSTREAM_PROVENANCE.json'),
        },
        {
            'asset_id': 'VENDOR-SKETCH3D-ARCH',
            'category': 'procedural_architecture_bridges_stairs_optics',
            'source_url': 'https://github.com/alexderbin/sketch3d-blender',
            'spdx': 'MIT',
            'version': '099dbe58eaf53951011fe8cd0966d2021b12ac66',
            'tree_sha': 'b6bac126dd02303cf6db0f807b790b95e1453eb0',
            'scale': 1.0,
            'lod': 'modular_mesh_hero',
            'allowed_use': 'commercial_and_ugc',
            'local_rel_path': 'kit/vendor/sketch3d_arch',
            'sha256': _file_sha(REPO_ROOT / 'kit' / 'vendor' / 'sketch3d_arch' / 'UPSTREAM_PROVENANCE.json'),
        },
        {
            'asset_id': 'VENDOR-NOCODEHACK-MATH',
            'category': 'contact_and_camera_truth_algorithms',
            'source_url': 'https://github.com/nocodehack/nocodehack-roblox-engine',
            'spdx': 'Apache-2.0',
            'version': 'eb053344781fdfb97284d41c5232dba9d19a8a85',
            'tree_sha': 'ca9596b6cc9d4f7b13946a49d980c2e6f5b93a73',
            'scale': 1.0,
            'lod': 'analytic_solver',
            'allowed_use': 'commercial_and_ugc',
            'local_rel_path': 'kit/vendor/nocodehack_attribution',
            'sha256': _file_sha(REPO_ROOT / 'kit' / 'vendor' / 'nocodehack_attribution' / 'UPSTREAM_PROVENANCE.json'),
        },
        {
            'asset_id': 'MAT-POLYHAVEN-CC0-PACK',
            'category': 'pbr_textures',
            'source_url': 'https://polyhaven.com/textures',
            'spdx': 'CC0-1.0',
            'version': 'bundled-kit-assets',
            'scale': 1.0,
            'lod': '1k_pbr',
            'allowed_use': 'commercial_and_ugc',
            'local_rel_path': 'kit/assets/textures',
            'present_dirs': sorted(p.name for p in tex_dir.iterdir() if p.is_dir()) if tex_dir.is_dir() else [],
        },
        {
            'asset_id': 'PROC-ROBLOX-MODULAR-ARCHITECTURE',
            'category': 'settlement_buildings_interiors_bridges_stairs',
            'source_url': 'internal://kit/blox/world/architecture_adapter.py',
            'spdx': 'MIT',
            'version': 'r3.r1.a3',
            'scale': 1.0,
            'lod': 'modular_hero',
            'allowed_use': 'commercial_and_ugc',
            'local_rel_path': 'kit/blox/world/architecture_adapter.py',
            'sha256': _file_sha(REPO_ROOT / 'kit' / 'blox' / 'world' / 'architecture_adapter.py'),
        },
    ]
    return assets


def build_world_asset_manifest(world_spec: Dict[str, Any], extra_assets: List[Dict[str, Any]] | None = None) -> Dict[str, Any]:
    assets = default_world_assets() + list(extra_assets or [])
    return {
        'schema_version': '1.1',
        'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'world_id': str(world_spec.get('world_id', 'world')),
        'seed': int(world_spec.get('seed', 42)),
        'all_rights_cleared': all(
            a.get('spdx') in ('MIT', 'CC0-1.0', 'MIT-AND-CC0-1.0', 'BSD-3-Clause', 'Apache-2.0')
            for a in assets
        ),
        'asset_count': len(assets),
        'assets': assets,
    }

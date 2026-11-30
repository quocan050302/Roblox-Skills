# Third-Party Notices & Open-Source Provenance

`Roblox-Skills` is a local-first open-source storytelling engine whose core is MIT-licensed, incorporating selective MIT, CC0-1.0, and Apache-2.0 upstream algorithms with strict per-module provenance and license separation. **Mixed-license notice:** Core repository code and MIT vendored subpackages remain MIT; algorithms adapted from `nocodehack-roblox-engine` carry Apache License 2.0 terms and NOTICE obligations as documented below. No GPL code is vendored into this repository.

---

## 1. Beta Version Blox Studio (Upstream Engine Foundation)
- **Repository:** `https://github.com/BetaVersionHQ/beta-version-blox-studio`
- **License:** MIT License
- **Usage:** Original Roblox-style character rig, animation kit, set/lighting foundation, and rendering pipeline (`kit/blox/`).

## 2. `gokayfem/video-to-blender` — Procedural Geometry Nodes & Shader Library
- **Repository:** `https://github.com/gokayfem/video-to-blender`
- **Pinned Commit:** `bfeca3ff77d1468f3f9c6a801342cb6286e3f6b1` (Tree: `41d1956fa7a3985a4dda860d4d6f3d96bc965658`)
- **License:** MIT License (`kit/vendor/procedural_nodes/LICENSE`, `kit/vendor/procedural_nodes/CREDITS.md`)
- **Vendored Path:** `kit/vendor/procedural_nodes/` (`nodekit/*`, `library/{curve,shapes,scatter,motion,materials,post}.py`)
- **Integration:** `kit/blox/world/geometry_library.py`, `kit/blox/world/architecture_adapter.py`, `kit/blox/world/vegetation.py`
- **Exclusions:** Standalone demo scripts calling `bpy.ops.wm.read_factory_settings()` are excluded.

## 3. `alexderbin/sketch3d-blender` — Camera Rig & Modular Architecture Subset
- **Repository:** `https://github.com/alexderbin/sketch3d-blender`
- **Pinned Commit:** `099dbe58eaf53951011fe8cd0966d2021b12ac66` (Tree: `b6bac126dd02303cf6db0f807b790b95e1453eb0`)
- **License:** MIT License (code); CC0-1.0 (`kit/vendor/camera_rig/data/shake.json`)
- **Vendored Paths:**
  - `kit/vendor/camera_rig/` (`frame.py`, `rig.py`, `api_math.py`, CC0 `data/shake.json`, `LICENSE`, `UPSTREAM_PROVENANCE.json`)
  - `kit/vendor/sketch3d_arch/` (`arch_core.py`, `arch_elems.py`, `house_geom.py`, `house_build.py`, `bridges_stairs.py`, `water_optics.py`, `houses_presets.json`, `LICENSE`, `UPSTREAM_PROVENANCE.json`)
- **Integration:** `kit/blox/world/world_camera.py`, `kit/blox/world/architecture_adapter.py`, `kit/blox/world/water.py`
- **Exclusions:** `core/ext/terrain_materials` (BSD-3 Infinigen / Apache gin-config), `core/ext/bl_helpers`, `core/ext/warm_host`, `components/plants/{bl_plant,bl_tree,leaf_optics,bl_boulder}` (GPL external `m_tree`/`prosail`/`antlandscape`), `components/site/bl_terrain` (GPL `antlandscape`), `blenderkit.py`, and all CLI `main()`/`demo()` factory-reset entrypoints are strictly excluded.

## 4. `Guy-Shalev/terrain-generator` — Headless Procedural Terrain Generator
- **Repository:** `https://github.com/Guy-Shalev/terrain-generator`
- **Pinned Commit:** `24a5b17024f9e93bec22dfb4671231c769b5b37b` (Tree: `05ff020179fb1b383014ed8c3a8a9947c82e037d`)
- **License:** MIT License (`kit/vendor/terrain_generator/LICENSE`)
- **Vendored Path:** `kit/vendor/terrain_generator/terrain/` (headless NumPy/SciPy modules only)
- **Integration:** `kit/blox/world/terrain_adapter.py`, `scripts/world_preflight.py`
- **Exclusions:** Pygame interactive viewer (`terrain/render.py`, `main.py`) is strictly excluded.

## 5. `nocodehack/nocodehack-roblox-engine` — Selective Contact & Camera QA Math (Apache-2.0)
- **Repository:** `https://github.com/nocodehack/nocodehack-roblox-engine`
- **Pinned Commit:** `eb053344781fdfb97284d41c5232dba9d19a8a85` (Tree: `ca9596b6f7d9f27ab8f41baa7345222e75049d96`)
- **License:** Apache License 2.0 (`kit/vendor/nocodehack_attribution/LICENSE`, `kit/vendor/nocodehack_attribution/NOTICE`, `UPSTREAM_PROVENANCE.json`)
- **Adapted Scope:** General non-combat algorithms adapted with modification headers in `kit/blox/world/contact_solver.py` and `kit/blox/world/camera_truth.py` (`face_vis` 3×3 raycast, `eyes_vis` own-hair check, `fg_void` screen ray grid, Euler `_compat` continuity, `cut_report`, filleted `Path`, `unwrap_yaw`, `foot_slide` drag/drift QA, `_standoff`, vectorized NumPy `obb_depth`).
- **Exclusions:** All combat/fight/beam/aura modules, R6 empty rig replacement, DBZ/franchise content, Roblox Studio fetchers, ElevenLabs, Blotato, and restricted audio (`creator_punch.ogg`, `battle.mp3`) are strictly excluded.

## 6. Local Runtime Audio & TTS Models (Stored Outside Git)
- **Kokoro-82M** (`hexgrad/Kokoro-82M`, Apache-2.0): downloaded privately to `BLOX_RUNTIME_ROOT/hf_home`.
- **SFX Packs** (`wyzowl_sfx_kit` CC0, `foleykit_cc0` CC0, `pepperonas_sfx` MIT): synced privately to `BLOX_RUNTIME_ROOT/sfx_packs`.
- **NCS Music Library** (NoCopyrightSounds UGC attribution required): cached privately in `BLOX_RUNTIME_ROOT/music_packs`.
- **Poly Haven CC0 Textures** (bundled small textures in `kit/assets/textures`): CC0-1.0.

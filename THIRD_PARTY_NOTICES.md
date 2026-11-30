# Third-Party Open-Source Notices (`Roblox-Skills` R3 World Building Engine)

All third-party code vendored into this repository is verified to be permissively licensed (MIT or CC0) and compatible with the root MIT repository license. No GPL/LGPL/AGPL code is vendored into this repository.

---

## 1. `kit/vendor/procedural_nodes/` — `gokayfem/video-to-blender`

- **Source**: https://github.com/gokayfem/video-to-blender
- **Pinned Commit SHA**: `bfeca3ff77d1468f3f9c6a801342cb6286e3f6b1`
- **Pinned Tree SHA**: `41d1956fa7a3985a4dda860d4d6f3d96bc965658`
- **License**: MIT License (`Copyright (c) 2026 gokayfem`)
- **Vendored Subtree**: `skills/procedural-blender-nodes/nodekit/` and `skills/procedural-blender-nodes/library/`
- **Excluded**: Worked demo scripts (`prompts/*`) and scene factory-reset helpers.
- **Local Modifications**: None (imported through isolated package bridge `kit/blox/world/geometry_library.py`).
- **Full License**: See `kit/vendor/procedural_nodes/LICENSE` and `kit/vendor/procedural_nodes/CREDITS.md`.

---

## 2. `kit/vendor/terrain_generator/` — `Guy-Shalev/terrain-generator`

- **Source**: https://github.com/Guy-Shalev/terrain-generator
- **Pinned Commit SHA**: `24a5b17024f9e93bec22dfb4671231c769b5b37b`
- **Pinned Tree SHA**: `05ff020179fb1b383014ed8c3a8a9947c82e037d`
- **License**: MIT License (`Copyright (c) 2026 Guy Shalev`)
- **Vendored Subtree**: `terrain/{__init__,world,tectonics,elevation,hydrology,climate,rivers,trees,noise,grid,export}.py`
- **Excluded**: `terrain/render.py` and `main.py` (Pygame GUI viewer; not required in headless production).
- **Local Modifications**: None.
- **Full License**: See `kit/vendor/terrain_generator/LICENSE`.

---

## 3. `kit/vendor/camera_rig/` — `alexderbin/sketch3d-blender`

- **Source**: https://github.com/alexderbin/sketch3d-blender
- **Pinned Commit SHA**: `099dbe58eaf53951011fe8cd0966d2021b12ac66`
- **Pinned Tree SHA**: `b6bac126dd02303cf6db0f807b790b95e1453eb0`
- **License**: MIT License (`Copyright (c) 2026 sketch3d contributors`); `data/shake.json` CC0 handheld camera motion capture.
- **Vendored Files**: `components/camera/move/frame.py`, `components/camera/move/rig.py`, `components/camera/data/shake.json`, and pure-NumPy `look_at` extracted to `api_math.py`.
- **Excluded**: `core/ext/*`, `core/blender/run.py` (scene mainfile/factory reset), and OpenCV/Shapely ensemble scripts.
- **Local Modifications**: Rewrote internal module import paths to package-relative imports (`.frame`, `.api_math`, local `data/shake.json`) to avoid namespace collisions.
- **Full License**: See `kit/vendor/camera_rig/LICENSE`.

---

## 4. Existing Asset & Runtime Notices

- `kit/assets/textures`: Poly Haven (CC0 1.0 Universal).
- `kit/assets/brand/fonts/LilitaOne-Regular.ttf`: SIL Open Font License 1.1 (`references/licenses/LilitaOne-OFL.txt`).
- Runtime voice & audio dependencies (installed outside Git): Blender (`references/licenses/Blender-copyright.txt`), Kokoro-82M (`references/licenses/Kokoro-Apache-2.0.txt`), eSpeak-NG (`references/licenses/eSpeak-NG-GPL.txt`), espeakng-loader (`references/licenses/espeakng-loader-LICENSE.txt`).

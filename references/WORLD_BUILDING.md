# World Building Engine (`R3` Open-Source Integration)

Opt-in persistent multi-biome 3D world construction built directly into the unified `roblox-animation` engine, preserving 100% of legacy R2 sets (`Street`, `Park`, `Bedroom`, etc.), acting, Kokoro voices, external music/SFX, and `world_rules.py` countdowns.

## Vendored MIT / CC0 Upstream Libraries (`kit/vendor/`)

- **`kit/vendor/procedural_nodes/`** — MIT `gokayfem/video-to-blender` (`nodekit/` + `library/{curve,shapes,scatter,motion,materials,post}`): reusable, editable, non-realized Geometry Nodes (`NK Scatter On Surface`, `NK Wind Gust`, `NK Blossom`, `NK Chamfer Box`, etc.) with zero demo factory resets.
- **`kit/vendor/terrain_generator/`** — MIT `Guy-Shalev/terrain-generator` (`terrain/` headless NumPy/SciPy only, zero Pygame): seed-deterministic tectonic/hydrology relief fields & 16-bit height/biome bundle export.
- **`kit/vendor/camera_rig/`** — MIT/CC0 `alexderbin/sketch3d-blender` (`frame.py`, `rig.py`, `api_math.py`, CC0 `data/shake.json`): toric framing, drone/crane/dolly rig projection, and CC0 handheld camera motion.

Full attribution and pinned upstream SHAs live in `THIRD_PARTY_NOTICES.md`, `NOTICE.md`, and each vendor's `UPSTREAM_PROVENANCE.json`.

## Core Pipeline Flow (Opt-In via `spec['world']`)

```text
shots -> voice -> AUDIO_PREFLIGHT -> [WORLD_PREFLIGHT] -> compile -> stills -> render -> post -> verify (+ environment_qa)
```

1. **Author or Generate `spec['world']`** via `scripts/world_director.py`:
   - `build_summer_winter_valley_world(seed=...)` — two-biome valley split by meandering river + arched timber/stone bridge + regional snowfall + `frost_advance`/`bloom_wave` events.
   - `build_floating_islands_world(seed=...)` — vertical floating emerald & crystal sky islands connected by sky bridges.
   - `build_eternal_night_city_world(seed=...)` — basalt lantern city with canal bridge, walk-in open-front furnished interior, fireflies/drizzle, and `set_lantern_glow`/`set_time_of_day` transitions.
   - `resolve_world_from_intent(prompt_or_dict, seed=...)` — routes story intent deterministically (zero paid LLMs, zero MCP dependency).
2. **`WORLD_PREFLIGHT` (`scripts/world_preflight.py`)** runs automatically before `compile` when `spec.get('world')` is present:
   - Strictly validates `spec['world']` (`world_schema.py` — fails closed on NaN, bad units, building overlaps, roads cutting buildings, or disconnected bridges).
   - Runs headless MIT `terrain-generator`, caches `world_terrain_cache.npz` for bit-exact pure-NumPy loading inside Blender, exports `world_terrain_bundle/`, computes `walkable_surfaces`, and atomically writes `WORLD_PLAN.json` & `WORLD_ASSET_MANIFEST.json`.
   - `scripts/run_manifest.py` hashes `WORLD_PLAN.json` & `WORLD_ASSET_MANIFEST.json` into `render_key` so any terrain/seed/biome/event change cleanly invalidates stale frame caches while keeping legacy R2 render keys untouched.
3. **Compilation (`kit/blox/compile.py` + `kit/blox/world/builder.py`)**:
   - Builds one persistent Z-up world (`1 unit = 1 Roblox stud`) with multi-biome ShaderNodeTree (`biome_winter` + dynamic `ctl_snow_shift`, `ctl_wetness`), grounded foundations, arched walkable bridges, instanced MIT Geometry Nodes vegetation, analytic flowing water, and region-scoped weather particles driven strictly by absolute time `t = f / fps`.
   - Snaps hero & crowd actor Z to `WORLD_RT.walkable_z(x, y)` (zero floating/sinking across slopes, bridges, and interior floors).
   - Solves `shot['world_cam']` (`aerial_establish`, `fly_through`, `crane_descend`, `bridge_track`, `reverse_angle`, `world_mcu`/`world_cu`) with MIT/CC0 Sketch3D camera math + terrain clearance + Blender BVH ray-cast obstacle avoidance.
   - Writes `WORLD_BUILD_REPORT.json` & `WORLD_CAMERA_TRACE.json` and logs evaluated actor `foot_contact_error_z` inside `scene_metrics.json`.
4. **Automated Technical World Critic (`scripts/environment_qa.py`)**:
   - Audits Geometry Nodes lint (`node_lint_issues == []`), non-realized instancing, evaluated foot-to-walkable contact (`<= 0.18` studs), clash count, camera BVH trace, **same-frame multi-biome pixel separation**, and **rendered pixel delta across `world_events`**; writes `environment_qa.json` & `WORLD_QA_SHEET.jpg`.
   - Keeps automated `technical_ok` strictly separate from `human_visual_review: "PENDING_HUMAN_REVIEW"`.

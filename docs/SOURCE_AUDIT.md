# Source Repository Audit (`BetaVersionHQ/beta-version-blox-studio`)

## 1. Upstream Repository Identity

- **Source URL**: `https://github.com/BetaVersionHQ/beta-version-blox-studio`
- **Recorded Commit SHA**: `7142ea3a5b8daee3df8248a491de429b4decbf12`
- **Commit Author / Date**: `ezpeezee <157541278+ezpeezee@users.noreply.github.com>`, `2026-11-12 23:53:00 -0500`
- **Commit Message**: `README: known limits, star for updates, request and bug forms`
- **License**: MIT License (`Copyright (c) 2026 Beta Version`) — see `LICENSE_REPORT.md` for full third-party asset and trademark analysis.
- **Repository Footprint**: 151 MB total (`kit/`: 33 MB including 1K CC0 Poly Haven textures; `docs/`: 10 MB; `.git`: shallow clone).

## 2. Architecture & Pipeline Map

```text
beta-version-blox-studio/
├── skill/SKILL.md                  # Claude Code-oriented skill instructions
├── kit/
│   ├── run.py                      # Pipeline orchestrator: shots -> voice -> compile -> stills -> render -> post
│   ├── API.md                      # Shot list JSON schema reference
│   ├── requirements.txt            # numpy, scipy, pillow
│   ├── requirements-voice.txt      # kokoro>=0.9.4, soundfile
│   ├── projects/test10/shots.py    # 10s reference short ("Sam never gets angry")
│   ├── assets/
│   │   ├── brand/                  # Beta Version wordmarks + LilitaOne-Regular.ttf (SIL OFL 1.1)
│   │   └── textures/               # 15 Poly Haven 1K PBR sets (CC0) + brand_posters_atlas.png
│   └── blox/
│       ├── chars.py (980 LOC)      # Procedural 15-bone blocky armature, beveled meshes, 12 face shape-key expressions, 4 visemes, 17 anims, 9 hairs, 6 extras
│       ├── sets.py (1209 LOC)      # Street & Kitchen sets, world sky/clouds/fog drivers, 3 moods (sunny/storm/night), EEVEE + AgX render setup
│       ├── places.py (804 LOC)     # Custom room/outdoor builder, 10 presets, 45+ furniture props, static blocky `things`
│       ├── places_built.py (262)   # Hand-built sets: Gym, MusicRow, TownPool
│       ├── props.py (878 LOC)      # Code-built street/kitchen props + brand decals
│       ├── compile.py (424 LOC)    # Keyframes cast/FX/lights/camera per frame into scene.blend + BVHTree actor clash gate
│       ├── render_par.py (27 LOC)  # Multi-process Blender frame renderer
│       ├── voice.py (101 LOC)      # Local Kokoro-82M TTS + word timestamps + shot re-timing
│       └── post.py (717 LOC)       # NumPy/SciPy procedural music bed & 23 SFX, BS.1770-4 loudness mastering, PIL word captions/brand, FFmpeg H.264/AAC
└── SETUP.md / README.md / LICENSE.md / NOTICE.md
```

## 3. Verified Upstream Strengths (`[ORIGINAL]`)

1. **100% Procedural, Zero-Asset-Rip 3D Engine**: Builds expressive Roblox-style characters, beveled rooms, PBR textures, and props purely from Blender Python (`bmesh`) without copyrighted models.
2. **Blender 5.3.0 EEVEE Compatibility**: Verified live on macOS Apple Silicon (`Blender 5.3.0`, hash `02f0899d78e3`) — EEVEE raytracing, Fast GI, AgX Medium High Contrast, compositor glare bloom, and Blender 5 layered actions (`action.layers -> strips -> channelbags`) work out of the box (with only benign Blender 6.0 deprecation warnings on `use_nodes`).
3. **Self-Contained Local Audio**: Built-in Apache-2.0 Kokoro-82M TTS with native word timestamps plus 100% NumPy/SciPy procedural music and SFX with BS.1770-4 `-14 LUFS` / `-1 dBTP` mastering.
4. **Look-First Preview Workflow**: `stills_sheet.jpg` + `clash.txt` (BVHTree overlap gate) catches framing and blocking problems before committing to full renders.

## 4. Audited Upstream Weaknesses, Bugs & Gaps (Verified by Code Inspection & Live Execution)

| # | Area | Exact Upstream File / Line | Verified Finding | Resolution in `roblox-animation` |
| :--- | :--- | :--- | :--- | :--- |
| 1 | **Claude Code coupling** | `skill/SKILL.md`, `SETUP.md` | Hardcodes `~/.claude/skills/`, `/beta-version-blox-studio`, Windows `winget`/`.venv\Scripts\`, and in-repo `kit/projects/<name>`. | Adapted to Antigravity global skill (`~/.gemini/config/skills/roblox-animation/`), workspace-external projects, cross-platform `install.sh` + `scripts/run.py`. |
| 2 | **Static `things` only** | `places.py:540-581`, `README.md:200` | Custom `things` are built once and never keyframed; physics/science demos (falling magnet, cutaway pipe, swirling eddy rings) are frozen statues. | Added modular `kit/blox/anim_fx.py` (`anim_props`, `anim_state`) with animated cutaway copper pipe, gravity bolt drop + bounce, slow-motion N/S magnet, counter-rotating glowing cyan eddy rings, orbiting charge sparks, amber upward braking arrows, and bounce point-light. |
| 3 | **Missing `pose_mix` & 9 `ONE_SHOT` anims** | `compile.py:261,296`, `chars.py:15` | `compile.py` checks `hasattr(chars, 'pose_mix')` (absent in `chars.py`), causing 1-frame pose snaps; 9 animations listed in `ONE_SHOT` (`nod`, `headshake`, `flinch`, `slump`, `jump_joy`, `surrender`, `head_tilt`, `what`, `clap`) do not exist in `chars.py`. | Implemented `chars.pose_mix` (quaternion slerp + root lerp) and all 9 missing gestures plus `lean_in`. |
| 4 | **9:16 hardcoded only** | `sets.py:1164`, `compile.py:189-190`, `post.py:647` | Hardcodes `1080x1920`, `fh = fw * 16 / 9`, and `s = W / 1080`; 16:9 widescreen is unsupported. | Added `--aspect 9:16|16:9`, aspect-aware vertical-sensor camera math in `compile.py`, and aspect-aware overlay scaling in `post.py`. |
| 5 | **Captions & branding forced on** | `post.py:636-674`, `chars.py:694-702` | Always burns giant word captions, Beta Version watermarks, chest/cap stickers, and 0.6s navy end card. Also `pocket` extra clips through chest print (`chars.py:695`). | Made captions OFF by default (`--captions` opt-in), branding OFF by default (`--branding` opt-in, honoring `NOTICE.md` trademark terms), and fixed `pocket` print exclusion. |
| 6 | **Light rotation keyframing bug** | `compile.py:369` | Calls `lo.data.keyframe_insert('rotation_euler', frame=f)` — fails silently because `rotation_euler` is on `Object` (`lo`), not `Light` (`lo.data`). | Fixed to `lo.keyframe_insert('rotation_euler', frame=f)`. |
| 7 | **Unchecked worker failures & no resume** | `render_par.py:25-26`, `run.py:137` | Ignores nonzero Blender worker exit codes, drops logs to `DEVNULL`, and `run.py` deletes `frames/` before every render (no checkpoint/resume). | Rewrote `render_par.py` with per-worker logs, strict nonzero exit failure, missing/corrupt frame checks, and `--resume` default caching. |
| 8 | **Windows-only RAM check & unbounded post pool** | `run.py:44-50`, `post.py:706` | `free_gb()` calls `ctypes.windll.kernel32` (hardcodes 8.0 GB on macOS/Linux); `post.py` uses `Pool(os.cpu_count())`. | Implemented cross-platform `vm_stat`/`sysctl` (macOS), `/proc/meminfo` (Linux), `GlobalMemoryStatusEx` (Windows) in `scripts/doctor.py` and bounded workers. |
| 9 | **Runtime TTS environment bugs** | `kit/requirements-voice.txt`, `voice.py:36` | (a) `misaki[en]` triggers runtime `spacy download en_core_web_sm` which fails under `uv` venvs; (b) `hf_xet` can stall indefinitely downloading 523 KB voice files on macOS; (c) upstream `voice.py` adds 0.33s padding/shot and peak-normalizes speakers together instead of per-line leveling; (d) `post.py` `holes_plan` auto-injects 0.4s hard silences on mood shifts. | Pinned `en_core_web_sm` wheel in `requirements-voice.txt`, forced `HF_HUB_DISABLE_XET=1`, added per-line loudness leveling + silence trim + tighter pacing in `scripts/voice_adapters.py`, added procedural physics SFX + subtle `-42 LUFS` room tone, and disabled unrequested auto-silence holes. |
| 10 | **Camera framing limits** | `compile.py:176,217-225` | `focus` only worked for `cam='ins'` (ignored on `ecu`/`cu`); no `orbit`, `track_down`, `pull_out`, or `whip_push` camera moves. | Extended `focus` to `ins`/`ecu`/`cu` including live moving prop targets (`magnet_core`, `eddy_core`) and added `orbit`, `track_down`, `pull_out`, and `whip_push`. |

## 5. Voice Model Research Summary

Full details are documented in `~/.gemini/config/skills/roblox-animation/references/VOICE_MODELS.md` and `LICENSE_REPORT.md`:
- **`hexgrad/kokoro` (Baseline, Apache-2.0)**: Retained and enhanced as primary default (82M / ~327 MB cached, <1 GB RAM, native word timestamps for lip-sync, zero dependency conflicts).
- **`resemble-ai/chatterbox` (MIT)**: Evaluated from live `pyproject.toml` (`v0.1.7`). Hard-pins conflicting `torch==2.6.0`, `transformers==5.2.0`, `diffusers==0.29.0`, `numpy<2.0`, `gradio==6.8.0`, plus `resemble-perth` git dependency; requires 6–10 GB unified memory, ~1.5–2.5 GB weights, and lacks native word timestamps. Exposed only as an optional external-venv adapter (`--voice-backend external`), not bundled.
- **`QwenLM/Qwen3-TTS` (Apache-2.0)**: Evaluated from live `pyproject.toml` (`v0.1.1`). Hard-pins `transformers==4.57.3`, `accelerate==1.12.0`, requires system `sox` (not installed), 2.5–4.6 GB weights (risking host disk exhaustion), and lacks native word timestamps. Exposed only as an optional external-venv adapter, not bundled.

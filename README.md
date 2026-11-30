# `roblox-animation` — Unified Local Roblox 3D Animation Engine (Antigravity + Codex)

Reusable, 100% local Roblox-style blocky 3D animation engine supporting both **Google Antigravity** and **Codex** from a single Git repository (Single Source of Truth) via symlinked agent adapters. Adapted from [BetaVersionHQ/beta-version-blox-studio](https://github.com/BetaVersionHQ/beta-version-blox-studio) (MIT License).

## Unified Symlink Architecture (Antigravity + Codex)

Both AI agents execute the **exact same engine revision** (`kit/`, `scripts/`, `references/`, `examples/`) while keeping agent-specific manifests, entry points, defaults, and local Python runtimes isolated:

```text
Roblox-Skills/ (Single Source of Truth Git Repo)
├── kit/                       # Unified Blender + Kokoro + FFmpeg engine
├── scripts/                   # Unified runner, doctor, engine_info, smoke, inspect_scene, verify
├── references/                # API, workflow, voice audit, Codex guides, OSS licenses
├── examples/                  # Clean starter examples (park-wave)
└── adapters/
    ├── antigravity/           # Symlink target for ~/.gemini/config/skills/roblox-animation
    │   ├── SKILL.md           # Antigravity manifest (captions OFF, branding OFF defaults)
    │   ├── kit|scripts|...    # Relative symlinks -> ../../...
    │   └── .venv              # Local gitignored symlink -> ~/.local/share/roblox-animation-runtime/antigravity-venv
    └── codex/                 # Symlink target for ~/.agents/skills/roblox-animation
        ├── SKILL.md           # Codex manifest
        ├── agents/openai.yaml # Codex UI discovery metadata
        ├── scripts/run.sh     # Codex wrapper -> delegates to canonical scripts/run.py (unified clean defaults: captions/branding OFF)
        ├── assets/studio/kit  # Relative symlink -> ../../../../kit
        └── runtime            # Local gitignored symlink -> ~/.local/share/roblox-animation-runtime/codex-runtime
```

Check engine identity and link status at any time:

```bash
./scripts/link_agents.sh status
python3 ./scripts/engine_info.py
```

## Installation

### Native Windows (Antigravity + Codex — Shared Engine & Runtime)

No WSL, Administrator elevation, or Developer Mode is required (uses native NTFS Directory Junctions and isolated `uv`/venv Python environments under `%LOCALAPPDATA%\roblox-animation-runtime`).

```powershell
# 1. Clone or pull the unified repository
git clone https://github.com/quocan050302/Roblox-Skills.git D:\Project_github\Roblox-Skills
cd D:\Project_github\Roblox-Skills
git checkout feat/r1-a1-a2-unified-engine

# 2. Preview bootstrap plan without mutations
.\scripts\bootstrap_windows.ps1 -Command plan -Agent both

# 3. Provision isolated Python 3.12 runtimes and install both Antigravity & Codex global skills
.\scripts\bootstrap_windows.ps1 -Command install -Agent both

# 4. Sync verified official NCS music (50 tracks + beatmaps) and CC0/MIT SFX packs (1,471 assets)
.\scripts\bootstrap_windows.ps1 -Command install -Agent both -WithAudioSync

# 5. (Optional, one-time per machine) Import user-supplied private meme ZIP (stays strictly outside Git)
.\scripts\bootstrap_windows.ps1 -Command install -Agent both -MemeZip "C:\path\to\roblox_viral_meme_sounds.zip"

# 6. Verify environment, both adapters, and offline audio audit
& "$env:USERPROFILE\.gemini\config\skills\roblox-animation\.venv\Scripts\python.exe" `
  "$env:USERPROFILE\.gemini\config\skills\roblox-animation\scripts\doctor.py"
& "$env:USERPROFILE\.codex\skills\roblox-animation\scripts\run.cmd" --help
.\scripts\bootstrap_windows.ps1 -Command audit -Agent both

# 7. Export / compare portable cross-host runtime manifest (Windows <-> macOS)
python scripts\bootstrap_runtime.py export-manifest --manifest C:\path\to\portable_runtime_manifest.json
python scripts\bootstrap_runtime.py import-manifest --manifest C:\path\to\mac_runtime_manifest.json

# 8. Repair / refresh after git pull, or uninstall owned skill entrypoints only
.\scripts\bootstrap_windows.ps1 -Command repair -Agent both
python scripts\install_skill.py uninstall --agent both
```

### macOS / Linux (Antigravity + Codex)

Install directly into Antigravity's official global skill directory (`~/.gemini/config/skills/roblox-animation`):

```bash
git clone https://github.com/quocan050302/Roblox-Skills.git ~/.gemini/config/skills/roblox-animation
cd ~/.gemini/config/skills/roblox-animation
chmod +x install.sh scripts/*.py
./install.sh
./scripts/link_agents.sh link
```

Or install from a release ZIP archive:

```bash
unzip roblox-animation.zip -d ~/.gemini/config/skills/
cd ~/.gemini/config/skills/roblox-animation
chmod +x install.sh scripts/*.py
./install.sh
```

> **Private Media Note:** Git tracks only code, schemas, and lightweight public catalogs — never raw MP3/WAV/MP4/ZIP packs or Kokoro model weights. Supply private ZIPs once per new machine; the shared runtime (`%LOCALAPPDATA%\roblox-animation-runtime` on Windows, `~/.local/share/roblox-animation-runtime` on macOS) is reused across both Antigravity and Codex on subsequent runs.

Prerequisites:
- **Blender 5.2 / 5.3+** on `PATH` (or `BLENDER=/path/to/blender`)
- **FFmpeg & FFprobe** on `PATH`
- **Python 3.11–3.13** (`uv` recommended for fast, space-efficient virtualenv provisioning)

## Original vs. Enhanced Capabilities

### Preserved Original Features (`[ORIGINAL]`)
- Procedural Roblox-inspired blocky characters (`chars.py`): 15-bone armature, 17 core animations, 12 facial expressions, 4 lip-sync visemes, eye gaze/darts, 9 hair styles, 6 outfit accessories.
- Procedural 3D environments (`sets.py`, `places.py`, `places_built.py`, `props.py`): 5 built-in sets (`Street`, `Kitchen`, `Gym`, `MusicRow`, `TownPool`), 10 room/outdoor presets, 50+ code-built props, CC0 Poly Haven PBR textures, custom `things`, and 3 lighting moods (`sunny`, `storm`, `night`).
- Local Kokoro-82M TTS (`voice.py`, Apache-2.0) with native word-level timestamps and bring-your-own `vo.wav` + `words.json` support.
- Blender EEVEE rendering with AgX tone mapping, motion blur, volumetric fog, DOF, and compositor bloom.
- Procedural NumPy/SciPy music bed & SFX synthesis + BS.1770-4 `-14 LUFS` / `-1 dBTP` FFmpeg H.264/AAC mastering (`post.py`).

### Newly Implemented Enhancements (`[ENHANCED]`)
- **Antigravity-native global skill**: adapted from Claude Code to Antigravity progressive-disclosure format (`SKILL.md` + `references/` + `scripts/`), zero MCP or paid API dependencies.
- **9:16 & 16:9 support**: aspect-aware camera framing (`1080x1920` vertical and `1920x1080` widescreen).
- **Animated procedural props & VFX (`kit/blox/anim_fx.py`)**: breaks upstream's static-`things` barrier with keyframed falling/sliding physics rigs, front-cutaway copper pipe, N/S neodymium magnets, counter-rotating glowing eddy-current torus rings, orbiting charge sparks, and pulsing upward force arrows.
- **Smooth acting transitions & expanded gestures**: implemented `chars.pose_mix` (quaternion slerp + root lerp) and 10 expressive gestures (`nod`, `headshake`, `flinch`, `slump`, `jump_joy`, `surrender`, `head_tilt`, `what`, `clap`, `lean_in`), plus fixed pocket/print clipping and light `rotation_euler` keyframing.
- **Dynamic camera choreography**: added `orbit`, `track_down`, `pull_out`, `whip_push`, and prop-focused `ecu`/`cu` framing.
- **Clean output & captions OFF by default**: captions (`--captions`) and Beta Version branding (`--branding`) are opt-in, respecting third-party trademarks and clean visual storytelling.
- **Upgraded local voice pipeline (`scripts/voice_adapters.py`)**: per-line loudness leveling across multi-character dialogue, leading/trailing silence trimming, tighter shot pacing, `HF_HUB_DISABLE_XET=1` stall protection, `en_core_web_sm` pinned in requirements, and pluggable external adapter hooks.
- **Physics/lab procedural SFX & subtle room tone**: added `metal_clank`, `mag_hum`, `eddy_whir`, `spark_zap`, `whoosh_soft`, subtle `-42 LUFS` room tone, and disabled unrequested auto-silence holes.
- **Production hardening (A0–A2)**: manifest-bound checkpoint & resume (`scripts/run_manifest.py`), atomic frame/blend/MP4 writes, strict full-decode verification (`scripts/verify.py`), unified clean defaults across Antigravity and Codex, bounded concurrency, and comprehensive negative-control tests.
- **Visible World Rules & Generic Animation Engine (A3)**: declarative `world_rules` state machine (`kit/blox/world_rules.py`, `kit/blox/anim_tracks.py`, `kit/blox/attachments.py`) supporting continuous real-time countdowns, counters, symbols, golden dissolve particles, strict `absence != zero`, bone-evaluated 3D attachments, seeded crowd with badges, and strict schema validation (`scripts/spec_validation.py`).
- **Character Acting & Cinematic Camera/Lighting (A4–A5)**: contact-aware sitting/emotional poses (`sit_bench`, `sit_scared`, `comfort_sit`, `reach_shoulder`, `look_up`, `walk_isolated`, `hesitate`, `warm_smile_stand`), 5 new emotion faces, `look_at` eye-line solver, `park_bench_wide` & `school_locker_row`, diegetic-rule mobile headroom guard, rainy (`weather: 'rain'`) & `warm_relief`/`golden` moods, and native 9:16 + 16:9 recomposition.
- **Youthful Voice Studio (A6)**: 40 auditioned offline profiles (`28` unique Apache-2.0 Kokoro-82M English speakers + `12` neural 256-dim speaker-embedding tensor blends) in `kit/audio/voices/catalog.json`, deterministic `scripts/voice_director.py`, CLI + offline HTML audition board (`scripts/voice_preview.py`), speaker-attributed `voice_timing.json`, and speaker-only mouth lip-sync.
- **Cinematic SFX Studio & 5-Stem Sound Director (A7)**: license-verified, decoded & deduplicated SFX registry (`scripts/sfx_registry.py`, `kit/audio/procedural/generators.py`, `kit/audio/sfx/catalog.json`) supporting external CC0/MIT packs in `${BLOX_RUNTIME_ROOT}/sfx_packs/`, non-phonk cinematic motifs (`mystery_piano`, `rain_melancholy`, `emotional_warm`, `wonder_reveal`), 5 sample-aligned 48 kHz stems (`VOICE_MASTER`, `MUSIC_STEM`, `SFX_STEM`, `AMBIENCE_STEM`, `MIX_MASTER`), and onset-sync verification (`scripts/audio_qa.py`).
- **Story Director & Visual Critic (A8–A9)**: shared progressive-disclosure directing guides (`references/`), executable story planning suite (`scripts/story_director.py`), and evidence-based objective visual QA & bounded repair planner (`scripts/visual_qa.py`, `scripts/repair_plan.py`).

## Quick Usage

```bash
PY=~/.gemini/config/skills/roblox-animation/.venv/bin/python
RUN=~/.gemini/config/skills/roblox-animation/scripts/run.py

# 1. Preflight check
"$PY" ~/.gemini/config/skills/roblox-animation/scripts/doctor.py

# 2. Preview stills first (9:16, captions OFF)
"$PY" "$RUN" /path/to/my_project --aspect 9:16 shots voice compile stills

# 3. Full render, post-production, and verification (with checkpoint/resume)
"$PY" "$RUN" /path/to/my_project --aspect 9:16 render post verify

# 4. Widescreen 16:9 render with opt-in captions
"$PY" "$RUN" /path/to/my_project --aspect 16:9 --captions all
```

## License & Attribution

Code is MIT-licensed (adapted from Copyright (c) 2026 Beta Version). See `LICENSE.md` and `NOTICE.md` for third-party CC0 Poly Haven textures, SIL OFL 1.1 font, Apache-2.0 Kokoro-82M weights, and trademark notices.

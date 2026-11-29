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
        ├── scripts/run.sh     # Codex wrapper (BLOX_PROCS=1, BLOX_POST_PROCS=2, captions/branding ON defaults)
        ├── assets/studio/kit  # Relative symlink -> ../../../../kit
        └── runtime            # Local gitignored symlink -> ~/.local/share/roblox-animation-runtime/codex-runtime
```

Check engine identity and link status at any time:

```bash
./scripts/link_agents.sh status
python3 ./scripts/engine_info.py
```

## Installation

Install directly into Antigravity's official global skill directory (`~/.gemini/config/skills/roblox-animation`):

```bash
git clone https://github.com/quocan050302/Roblox-Skills.git ~/.gemini/config/skills/roblox-animation
cd ~/.gemini/config/skills/roblox-animation
chmod +x install.sh scripts/*.py
./install.sh
```

Or install from a release ZIP archive:

```bash
unzip roblox-animation.zip -d ~/.gemini/config/skills/
cd ~/.gemini/config/skills/roblox-animation
chmod +x install.sh scripts/*.py
./install.sh
```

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
- **Production hardening**: checkpoint & resume rendering (`--resume` default), strict Blender worker exit-code checking & per-worker logs, accurate macOS/Linux/Windows RAM detection (`scripts/doctor.py`), bounded concurrency, and truthful post-render verification (`scripts/verify.py`).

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

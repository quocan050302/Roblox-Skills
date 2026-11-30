---
name: roblox-animation
description: >-
  Create Roblox-inspired blocky 3D animated videos locally in Blender from a topic or script,
  including Visible World Rules / Impossible World storytelling, science explainers, comedy,
  drama, and mystery, with procedural characters and environments, multi-character dialogue,
  40-profile local Kokoro Voice Studio, 1,400+ license-cleared SFX + non-phonk cinematic music
  stems, smooth acting, dynamic 9:16/16:9 cameras, visual QA, and FFmpeg post-production.
---

# Roblox Animation (`roblox-animation`)

Reusable local-first 3D storytelling engine evolved from **Beta Version Blox Studio** (`BetaVersionHQ/beta-version-blox-studio`), uniting Antigravity and Codex on a single deterministic Python + Blender + Kokoro + FFmpeg engine. The AI agent acts as the semantic director; Python/Blender executes deterministically with zero paid APIs.

Resolve this skill directory (`<SKILL>`) from the path of this `SKILL.md` (typically `~/.gemini/config/skills/roblox-animation`). Keep all user projects in the user's active workspace—never write project files inside `<SKILL>` and never modify unrelated skills or MCP configs.

## Reference Guides (Progressive Disclosure)

- [Story Director](./references/STORY_DIRECTOR.md) — 12-step Impossible World & narrative directing workflow (`STORY_BIBLE`, `BEAT_MAP`, `SHOT_PLAN`, `COVERAGE_LEDGER`, `CASTING`, `AUDIO_PLAN`).
- [Visible World Rules](./references/VISIBLE_WORLD_RULES.md) — declarative `world_rules` state machine (countdowns, counters, symbols, dissolve particles, absence != zero, seeded crowd).
- [Visual & Camera Direction](./references/VISUAL_DIRECTION.md) — 9:16 & 16:9 native framing, mobile rule headroom safe-area, camera recipes, rainy & warm-relief lighting, clean output policy.
- [Character Acting Direction](./references/ACTING_DIRECTION.md) — layered poses, 6-frame `pose_mix`, `look_at` eye-line solver, speaker-only lip-sync, bench/contact tolerances.
- [Voice Casting & Auditions](./references/VOICE_CASTING.md) — 40-profile offline Kokoro Voice Studio (`28` pretrained speakers + `12` neural tensor blends), speaker-attributed `voice_timing.json`, CLI auditions.
- [Sound Direction & SFX](./references/SOUND_DIRECTION.md) — license-verified CC0/MIT SFX registry, procedural DSP bank, non-phonk cinematic motifs, 5 separate stems, cue sheet sync.
- [Quality Gates](./references/QUALITY_GATES.md) — strict media verification (`verify.py`), audio QA (`audio_qa.py`), visual critic & bounded repair (`visual_qa.py`, `repair_plan.py`).
- [World Building Engine](./references/WORLD_BUILDING.md) — opt-in R3 persistent multi-biome worlds (`world_director.py`, `world_preflight.py`, `environment_qa.py`), MIT/CC0 vendored terrain, instanced Geometry Nodes scatter, walkable bridges/interiors, regional weather & world cameras.
- [Production Workflow](./references/WORKFLOW.md) & [Shot API Reference](./references/API.md) — legacy & v2 schema reference, checkpoint/resume, and resource safety.

## Quick Preflight

```bash
"<SKILL>/.venv/bin/python" "<SKILL>/scripts/doctor.py"
"<SKILL>/.venv/bin/python" "<SKILL>/scripts/engine_info.py"
"<SKILL>/.venv/bin/python" "<SKILL>/scripts/smoke.py"
"<SKILL>/.venv/bin/python" "<SKILL>/scripts/voice_preview.py" --list --locale en-US
```

If `.venv` does not exist yet on a fresh machine, run `"<SKILL>/install.sh"`.

## Production Pipeline

1. **Story Direction & Exact Script Preservation**:
   - For **Visible World Rules / story shorts**, aim for a naturally paced `50–65 s` arc (`0–3 s` visual rule hook -> proof -> exception -> escalation -> choice -> twist -> payoff); keep `20–45 s` for tight science/comedy explainers.
   - If the user provides an approved script, preserve every spoken word verbatim.
   - Author structured planning artifacts via `scripts/story_director.py` (`STORY_BIBLE.json`, `BEAT_MAP.json`, `SHOT_PLAN.json`, `COVERAGE_LEDGER.json`, `CAMERA_PLAN.json`, `CASTING.json`, `AUDIO_PLAN.json`).
2. **Author `shots.py` (v2 or Legacy Schema)**:
   - Define `cast`, `places`, optional `crowd`, `world_rules` / `anim_props`, `audio_cues`, non-phonk or rhythmic `music` sections, and back-to-back `shots` with distinct `voice` (`RBX-*` or direct Kokoro ID) and `speaker` fields.
3. **Preview Pass (`shots -> voice -> compile -> stills`)**:
   ```bash
   "<SKILL>/.venv/bin/python" "<SKILL>/scripts/run.py" "<abs-project-dir>" \
     --aspect 9:16 shots voice compile stills
   ```
   - Inspect `stills_sheet.jpg`, `clash.txt`, `compile.log`, `voice_manifest.json`, and `scene_metrics.json`. Fix framing, headroom, or blocking defects before full rendering.
4. **Full Render & Post-Production (`render -> post`)**:
   ```bash
   "<SKILL>/.venv/bin/python" "<SKILL>/scripts/run.py" "<abs-project-dir>" \
     --aspect 9:16 render post
   ```
   - **Defaults**: `1080×1920` (9:16), `30 fps`, **captions OFF**, **branding OFF**, **manifest-bound `--resume` ON**, bounded `BLOX_PROCS=1` (safe on 16 GiB RAM), `HF_HUB_DISABLE_XET=1`.
   - Pass `--aspect 16:9` for native `1920×1080` widescreen recomposition, `--captions` or `--branding` to opt in.
5. **Mandatory Verification & Visual/Audio Critic (Never Report Fake PASS)**:
   ```bash
   "<SKILL>/.venv/bin/python" "<SKILL>/scripts/verify.py" "<abs-project-dir>" \
     --width 1080 --height 1920 --fps 30 --contact-sheet "<abs-project-dir>/CONTACT_SHEET.jpg"
   "<SKILL>/.venv/bin/python" "<SKILL>/scripts/audio_qa.py" "<abs-project-dir>"
   "<SKILL>/.venv/bin/python" "<SKILL>/scripts/visual_qa.py" "<abs-project-dir>"
   ```
   - Visually inspect `CONTACT_SHEET.jpg` and `EVENT_FRAMES/`. Keep automated technical `PASS` strictly separate from human visual/audio sign-off (`PENDING_HUMAN_REVIEW`).

## Engine Boundaries & Integrity

- 100% local execution with **zero paid APIs** (no ElevenLabs, no mandatory cloud TTS/SFX).
- Built-in local TTS is **Kokoro-82M** (Apache-2.0) running 100% offline once cached; custom `vo.wav` + `words.json` and isolated external venv hooks (`--voice-backend external`) are supported cleanly.
- External CC0/MIT-royalty-free SFX packs live in `${BLOX_RUNTIME_ROOT:-~/.local/share/roblox-animation-runtime}/sfx_packs/` (never committed as large binaries to Git).
- Keep `roblox-animation` independent from unrelated projects, skills, and MCP configs.

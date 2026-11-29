---
name: roblox-animation
description: >-
  Create Roblox-inspired blocky 3D animated videos locally in Blender from a topic or script,
  including Visible World Rules / Impossible World storytelling, science explainers, comedy,
  drama, and mystery, with procedural characters and environments, multi-character dialogue,
  40-profile local Kokoro Voice Studio, 1,400+ license-cleared SFX + non-phonk cinematic music
  stems, smooth acting, dynamic 9:16/16:9 cameras, visual QA, and FFmpeg post-production.
---

# Roblox Animation (`roblox-animation` — Antigravity Adapter)

Thin Antigravity adapter symlinked directly to the shared Git Single Source of Truth engine (`kit/`, `scripts/`, `references/`, `examples/`). Resolve `<SKILL>` from this file's directory (`~/.gemini/config/skills/roblox-animation`). Keep user projects in the active workspace outside `<SKILL>`.

## Reference Guides

- [Story Director](./references/STORY_DIRECTOR.md) — 12-step Impossible World directing workflow and structured planning artifacts.
- [Visible World Rules](./references/VISIBLE_WORLD_RULES.md) — declarative `world_rules` (countdowns, counters, symbols, dissolve particles, absence != zero, crowd).
- [Visual & Camera Direction](./references/VISUAL_DIRECTION.md) — 9:16 & 16:9 native framing, rule headroom guard, rainy & warm-relief lighting.
- [Character Acting Direction](./references/ACTING_DIRECTION.md) — layered poses, 6-frame `pose_mix`, `look_at`, speaker-only lip-sync.
- [Voice Casting & Auditions](./references/VOICE_CASTING.md) — 40-profile offline Kokoro Voice Studio + CLI audition tools.
- [Sound Direction & SFX](./references/SOUND_DIRECTION.md) — 1,400+ CC0/MIT SFX registry, non-phonk motifs, 5 separate stems, `audio_qa.py`.
- [Quality Gates](./references/QUALITY_GATES.md) — `verify.py`, `audio_qa.py`, `visual_qa.py`, `repair_plan.py`.
- [Production Workflow](./references/WORKFLOW.md) & [Shot API Reference](./references/API.md).

## Preflight & Production Commands

```bash
"<SKILL>/.venv/bin/python" "<SKILL>/scripts/doctor.py"
"<SKILL>/.venv/bin/python" "<SKILL>/scripts/engine_info.py"
"<SKILL>/.venv/bin/python" "<SKILL>/scripts/smoke.py"
"<SKILL>/.venv/bin/python" "<SKILL>/scripts/voice_preview.py" --list --locale en-US

# Stage 1: preview stills & metrics
"<SKILL>/.venv/bin/python" "<SKILL>/scripts/run.py" "<abs-project-dir>" \
  --aspect 9:16 shots voice compile stills

# Stage 2: full render, stems & encode (clean defaults: captions=OFF, branding=OFF, resume=ON)
"<SKILL>/.venv/bin/python" "<SKILL>/scripts/run.py" "<abs-project-dir>" \
  --aspect 9:16 render post

# Stage 3: strict media, audio & visual QA
"<SKILL>/.venv/bin/python" "<SKILL>/scripts/verify.py" "<abs-project-dir>" \
  --width 1080 --height 1920 --fps 30 --contact-sheet "<abs-project-dir>/CONTACT_SHEET.jpg"
"<SKILL>/.venv/bin/python" "<SKILL>/scripts/audio_qa.py" "<abs-project-dir>"
"<SKILL>/.venv/bin/python" "<SKILL>/scripts/visual_qa.py" "<abs-project-dir>"
```

- Default output: `1080×1920` (9:16), `30 fps`, H.264/yuv420p, AAC 48 kHz stereo, `-14.0 ± 1.5 LUFS`, `<= -1.0 dBTP`, captions OFF, branding OFF.
- Preserve supplied user scripts verbatim; use `50–65 s` naturally paced arcs for Visible World Rules stories and `20–45 s` for short science/comedy explainers.
- Never report fake PASS; separate automated technical checks from `PENDING_HUMAN_REVIEW`.

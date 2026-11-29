---
name: roblox-animation
description: >-
  Create Roblox-inspired blocky 3D animated videos locally in Blender from a topic or script,
  with procedural characters and environments, multi-character dialogue, facial expressions,
  smooth acting, dynamic cinematic cameras, animated props and VFX, local Kokoro TTS voice
  with word-timed lip-sync, procedural SFX and music, FFmpeg post-production, and 9:16 or 16:9
  output. Use whenever the user asks for a Roblox-style or blocky 3D animated video, explainer,
  dialogue short, or Blox Studio production.
---

# Roblox Animation (`roblox-animation` — Antigravity Adapter)

Global Antigravity skill backed by the **Unified Blox Studio Engine** (Single Source of Truth Git repository shared via symlinks with Codex). Preserves the full original Blender + Kokoro + FFmpeg animation engine while providing Antigravity-native workflows, 9:16 & 16:9 output, smooth pose blending, animated props & VFX, enhanced dialogue pacing/leveling, clean no-captions/no-branding defaults, checkpoint/resume, scene inspection, smoke tests, and strict end-to-end verification.

Resolve this skill directory (`<SKILL>`) from the path of this `SKILL.md` (typically `~/.gemini/config/skills/roblox-animation`). Keep all user projects in the user's active workspace—never write project files inside `<SKILL>` and never modify unrelated skills or MCP configs.

## Reference Guides (Progressive Disclosure)

- [Production Workflow](./references/WORKFLOW.md) — staging rules, camera variety, pacing, checkpoint/resume, and resource safety.
- [Shot API Reference](./references/API.md) — complete `shots.py` / `timed.json` specification clearly distinguishing `[ORIGINAL]` vs `[ENHANCED]` features.
- [Voice Engine Evaluation](./references/VOICE_MODELS.md) — Kokoro-82M baseline vs Chatterbox and Qwen3-TTS analysis and optional external adapter hooks.

## Quick Preflight & Engine Revision Check

Before starting a production, verify Blender, FFmpeg, Python runtime, cached Kokoro weights, RAM, disk space, and the active unified engine revision:

```bash
"<SKILL>/.venv/bin/python" "<SKILL>/scripts/doctor.py"
"<SKILL>/.venv/bin/python" "<SKILL>/scripts/engine_info.py"
```

To run the 8-check failure-propagation & regression suite:

```bash
"<SKILL>/.venv/bin/python" "<SKILL>/scripts/smoke.py"
```

If `.venv` does not exist yet on a fresh machine, run `"<SKILL>/install.sh"` (uses `uv` if available, falls back to `python3 -m venv`; zero paid APIs).

## Production Pipeline

1. **Story & Script**:
   - From a topic/idea, write a tight 20–40 second script (~65–110 words) with a strong visual hook in the first 3 seconds, varied dialogue beats, and a punchy ending.
   - If the user provides a script, preserve it word for word.
   - Create a dedicated project folder in the user's workspace (e.g., `<workspace>/<project_name>/`).
2. **Author `shots.py`**:
   - Define `cast` (distinct looks + distinct US/UK Kokoro voices), `places`, `things`, optional `anim_props` / `vfx`, and back-to-back `shots` (`S(...)`).
   - Keep actors at least `2.5` studs apart (`3.5–5.0` studs around a central prop) and give every speaking actor `talk=[0, 99]`.
   - Consult [references/API.md](./references/API.md) for all original and enhanced keys.
3. **Preview Pass (`shots -> voice -> compile -> stills`)**:
   ```bash
   "<SKILL>/.venv/bin/python" "<SKILL>/scripts/run.py" "<abs-project-dir>" \
     --aspect 9:16 shots voice compile stills
   ```
   - Inspect `<project>/stills_sheet.jpg`, `voice.log`, `compile.log`, and `clash.txt`.
   - Optionally inspect `<project>/scene.blend` inside Blender with `scripts/inspect_scene.py` to confirm procedural rigs, animated mouth shape keys, camera motion, and changing skeleton poses.
4. **Full Render & Post-Production (`render -> post`)**:
   ```bash
   "<SKILL>/.venv/bin/python" "<SKILL>/scripts/run.py" "<abs-project-dir>" \
     --aspect 9:16 render post
   ```
   - **Defaults**: `1080x1920` (9:16), `30` FPS, **captions OFF**, clean branding OFF, **checkpoint/resume ON**, strict Blender `--python-exit-code 1`, bounded concurrency from `doctor.py`, and `HF_HUB_DISABLE_XET=1`.
   - **Options**: `--aspect 16:9`, `--captions`, `--branding`, `--res-percent 50` (for labeled draft preview), `--procs N`, `--clean-frames`.
   - Output video: `<project>/out/<project_name>.mp4`.
5. **Mandatory Verification (Never Report Fake PASS)**:
   ```bash
   "<SKILL>/.venv/bin/python" "<SKILL>/scripts/verify.py" "<abs-project-dir>" \
     --width 1080 --height 1920 --fps 30 \
     --contact-sheet "<abs-project-dir>/CONTACT_SHEET.jpg"
   ```
   - Inspect `<project>/CONTACT_SHEET.jpg` visually and report real measured metrics (resolution, FPS, encoded frame count, duration, FFmpeg decode status, LUFS, true peak, silence ratio, clash frames, motion delta, and unified engine SHA).
   - Any nonzero Blender worker exit code, missing frame, decode error, audio failure, or failed probe is a `FAIL` (or `BLOCKED` if an external blocker cannot be resolved).

## Engine Boundaries & Integrity

- Runs 100% locally with **zero paid APIs** (no ElevenLabs, no cloud TTS).
- Built-in local TTS is **Kokoro-82M** (Apache-2.0) with native word timestamps; bring-your-own `vo.wav` + `words.json` supports any language, and optional external-venv hooks (`--voice-backend external`) remain available without bundling conflicting dependencies.
- Keep `roblox-animation` completely self-contained and independent from other animation projects or skills.

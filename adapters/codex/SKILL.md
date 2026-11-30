---
name: roblox-animation
description: Create Roblox-style blocky 3D animated videos locally in Blender from an idea or script — including Visible World Rules stories, science explainers, comedy, and drama — with ROBLOX_CLASSIC_STORY_R2 characters/acting, curated youthful US Kokoro Voice Studio, licensed instrumental phonk + beat analysis, intelligent SFX stems, 9:16/16:9 cameras, and strict QA.
---

# Roblox Animation (`roblox-animation` — Codex Adapter)

Thin Codex adapter symlinked directly to the shared Git Single Source of Truth engine (`assets/studio/kit`, `scripts/`, `references/`) shared with Antigravity. Resolve this skill directory before running commands. Runs 100% locally with zero paid APIs or MCP mutations.

## Reference Guides

Read [Story Director](references/STORY_DIRECTOR.md), [Visible World Rules](references/VISIBLE_WORLD_RULES.md), [World Building Engine](references/WORLD_BUILDING.md), [Visual Direction](references/VISUAL_DIRECTION.md), [Acting Direction](references/ACTING_DIRECTION.md), [Voice Casting](references/VOICE_CASTING.md), [Music Direction](references/MUSIC_DIRECTION.md), [Sound Direction](references/SOUND_DIRECTION.md), [Quality Gates](references/QUALITY_GATES.md), [Production Workflow](references/production.md), [Shot API](references/API.md), and [Runtime](references/runtime.md).

## Preflight & Engine Identity

Use `"<skill>/runtime/venv/Scripts/python.exe"` (and `"<skill>/scripts/run.cmd"` / `"<skill>/scripts/run.ps1"`) on native Windows, or `"<skill>/runtime/venv/bin/python"` (and `"<skill>/scripts/run.sh"`) on macOS/Linux.

```bash
"<PY>" "<skill>/scripts/doctor.py"
"<PY>" "<skill>/scripts/engine_info.py"
"<PY>" "<skill>/scripts/smoke.py"
"<PY>" "<skill>/scripts/voice_preview.py" --list --locale en-US
```

## Produce a Video

1. From a topic, author a structured story plan (`scripts/story_director.py`: `STORY_BIBLE.json`, `BEAT_MAP.json`, `SHOT_PLAN.json`, `COVERAGE_LEDGER.json`, `CASTING.json`, `AUDIO_PLAN.json`). Preserve supplied user scripts word for word. Put projects in the user's workspace outside `<skill>`.
2. Author `shots.py` writing `timed.json` with `cast`, `places`, optional `crowd`, declarative `world_rules` / `anim_props`, `audio_cues`, `speaker` + `voice` (`RBX-*` or direct Kokoro ID), and varied camera recipes.
3. Run `"<skill>/scripts/run.cmd" "<absolute-project>"` (Windows) or `"<skill>/scripts/run.sh" "<absolute-project>"` (macOS/Linux) for `shots -> voice -> compile -> stills`. Voice uses local offline Kokoro-82M (`voice_timing.json` + `words.json`); user-supplied `vo.wav` + `words.json` is preserved automatically. Before `compile`, the shared runner automatically executes `AUDIO_PREFLIGHT` against the canonical runtime root (`%LOCALAPPDATA%/roblox-animation-runtime` on Windows, `~/.local/share/roblox-animation-runtime` on macOS, or `BLOX_RUNTIME_ROOT`), validating rights/hashes, caching beatmaps, filtering rights-cleared SFX/user memes, and freezing `AUDIO_PLAN.json`. Pass `--require-external-music`, `--allow-music-download`, `--offline`, `--music-id <ID>`, `--no-music`, or `--meme-policy auto|off` when overriding project policy.
4. Inspect `stills_sheet.jpg`, `compile.log`, `clash.txt`, `voice_manifest.json`, `AUDIO_PLAN.json`, and `scene_metrics.json`. Fix framing, headroom, or clipping before full render.
5. Run `"<skill>/scripts/run.cmd" "<absolute-project>" render post` (or `run.sh` on macOS/Linux). Delegates to canonical `scripts/run.py` with unified clean defaults (**captions OFF, branding OFF**; opt in per project via `--captions --caption-style rbx_dynamic_story`, `BLOX_CAPTIONS=1`, or project `timed.json` `captions=True`; `BLOX_BRANDING=1` for branding), integer-frame `world_rules` evaluation (`RULE_EVENT_TRACE.csv`, `WORLD_RULES_QA.json`), atomic chunked rendering bound to `render_manifest.json`, separate 48 kHz stems (`VOICE_MASTER`, `MUSIC_STEM`, `SFX_STEM`, `AMBIENCE_STEM`, `MIX_MASTER`), and exact frame-counted H.264/AAC encoding (`9:16` or `BLOX_ASPECT=16:9`, `30 fps`).
6. Verify with:
   ```bash
   "<PY>" "<skill>/scripts/verify.py" "<project>"
   "<PY>" "<skill>/scripts/audio_qa.py" "<project>"
   "<PY>" "<skill>/scripts/visual_qa.py" "<project>"
   ```
   Report real measured metrics and keep subjective human visual/audio sign-off marked `PENDING_HUMAN_REVIEW`.

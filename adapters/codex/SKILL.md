---
name: roblox-animation
description: Create Roblox-style blocky 3D animated videos locally in Blender from an idea or script, with procedural characters and environments, acting, cinematic cameras, voice, word-timed lip-sync, captions, music and SFX. Use for blocky animation, Blox Studio shorts, or script-to-video requests with this engine.
---

# Roblox Animation

Use the unified Beta Version Blox Studio engine symlinked at `assets/studio/kit` relative to this `SKILL.md` (backed by the local Git Single Source of Truth repository shared with Antigravity). Resolve this installation directory before running anything. It works outside the original repository and uses no MCP server or paid API. Keep existing skills and MCP configuration untouched.

Read [the production workflow](references/production.md) when making a short and [the shot API](references/API.md) when authoring `shots.py`. Read [runtime and compatibility](references/runtime.md) for setup, resource limits, or failures; see `references/licenses/` for third-party license texts.

## Preflight & Engine Identity

```bash
"<skill>/runtime/venv/bin/python" "<skill>/scripts/doctor.py"
"<skill>/runtime/venv/bin/python" "<skill>/scripts/engine_info.py"
"<skill>/runtime/venv/bin/python" "<skill>/scripts/smoke.py"
```

## Produce a short

1. From an idea, draft a concise story; preserve a supplied script word for word. Continue unless the user requested script approval. Put a new project in the user's workspace, outside the skill installation. Copy `assets/studio/kit/projects/test10/shots.py` or `assets/examples/park-wave/shots.py` as a structural example and rewrite its cast, places, things, and shots for the story; remove unrelated example effects.
2. Create `shots.py` writing `timed.json` beside itself. Use the API's cast, places, things, optional animated props/VFX, cameras, and acting controls. Every named location and important object should be visible. Keep actors at least 2.5 studs apart. A speaking actor needs `talk=[0,99]`.
3. Run `"<skill>/scripts/run.sh" "<absolute-project>"` for shots → local Kokoro voice → compile → stills. Voice uses local Kokoro-82M weights (free, Apache-2.0). For a supplied recording, use `vo.wav` plus `words.json` with `[word,start_seconds,end_seconds]` entries; the engine preserves them. Do not label placeholder timings as aligned voice.
4. Inspect `stills_sheet.jpg`, `compile.log`, `clash.txt`, and `voice.log`. Fix framing, blocking, furniture intersections, and missing animation names (`MISSING anims []`) before a full render. Optionally run Blender with `scripts/inspect_scene.py` on `scene.blend` to verify procedural rigs, mouth visemes, camera motion, and skeleton pose changes.
5. Run `"<skill>/scripts/run.sh" "<absolute-project>" render post`. Delegates to the canonical `scripts/run.py` runner, renders JPEG frames atomically via the Blender 5.3-safe chunked worker bound to `render_manifest.json`, verifies every expected frame, composites optional captions/branding (**default clean OFF across both Antigravity and Codex**; set `BLOX_CAPTIONS=1 BLOX_BRANDING=1` or pass `--captions --branding` to opt in), synthesizes music/SFX, mixes voice, and encodes H.264/AAC atomically with exact frame-duration audio padding. Output: `<project>/out/<project-name>.mp4`, 9:16 (or `BLOX_ASPECT=16:9`), 30 fps.
6. Verify with `"<skill>/runtime/venv/bin/python" "<skill>/scripts/verify.py" "<project>"`. Inspect start/middle/end frames and listen to the produced audio. Report actual resolution, encoded frames, duration, voice backend, engine revision SHA, and any failed or untested check. A nonzero worker return, missing frame, decode error, missing requested voice, or bad stream is a failure; never infer PASS from a file merely existing.

Default production output is 1080×1920. For an explicitly labeled preview, set `BLOX_RES_PERCENT=50` (540×960) before compile. The wrapper defaults to `BLOX_PROCS=1`, `BLOX_POST_PROCS=2`, and `HF_HUB_DISABLE_XET=1`. Increase `BLOX_PROCS` only after checking available memory (about 4 GB per worker; up to 3 supported). No account, API key, subscription, or paid media is required. Do not silently substitute a paid service on failure.

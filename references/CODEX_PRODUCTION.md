# Production Workflow (Codex Adapter — Unified Blox Studio Engine)

Turn an idea or a script into a finished 9:16 (or 16:9 via `BLOX_ASPECT=16:9`) blocky 3D animated short: procedural characters acting in a code-built 3D environment, word-timed lip-sync, optional captions, procedural music bed, and synthesized SFX. Blender renders the 3D scene; the unified `kit/run.py` engine orchestrates every stage.

## Engine Location
The unified engine is symlinked at `../assets/studio/kit` relative to this reference (backed by the repository Single Source of Truth). Always keep user projects in the user's workspace, outside the skill installation.

## Production Steps
1. **Script**: From a one-line idea, write a tight 15–40 second script (4–10 short lines, one clear beat per line, strong opening hook, and punchline/turn). If the user supplied a script, preserve it word for word.
2. **Voice**: By default, `voice` reads each shot's `text` aloud with local **Kokoro-82M** (Apache-2.0, zero paid APIs) and retimes shots to fit the speech. Choose distinct voices via `voice=` in `timed.json` or per shot (e.g. `af_heart`, `am_michael`, `am_puck`, `bm_george`). Give speaking characters `talk=[0, 99]`. For a supplied user recording, save `<project>/vo.wav` + `<project>/words.json` (`[[word, start_s, end_s], ...]`); the engine preserves them untouched.
3. **World**: Give every named/implied location its own place (`places`) and build story objects as `things` (or animated `anim_props` / `vfx` supported by the unified engine). Keep furniture out of the actors' clear zone.
4. **Shots**: Copy `assets/studio/kit/projects/test10/shots.py` or `assets/examples/park-wave/shots.py` into `<workspace>/<name>/shots.py` and rewrite from scratch for the story. Keep characters at least 2.5 studs apart, vary camera framings (`ews`, `ws`, `mls`, `mcu`, `cu`, `two`, `ins`) and moves (`creep`, `push`, `drift`, `orbit`, `pull_out`, `track_down`), and act reactions with `faceAt`/`animAt`.
5. **Look First**: Run `"<skill>/scripts/run.sh" "<absolute-project>"` (`shots -> voice -> compile -> stills`). Inspect `stills_sheet.jpg`, `compile.log`, `clash.txt`, and `voice.log`. Fix blocking, framing, or missing animation names (`MISSING anims []` must be empty) before rendering.
6. **Render & Post**: Run `"<skill>/scripts/run.sh" "<absolute-project>" render post` -> `<project>/out/<name>.mp4`.
   - Codex defaults preserve captions ON (`BLOX_CAPTIONS=1`) and Beta Version branding + 0.6s end card ON (`BLOX_BRANDING=1`). Set `BLOX_CAPTIONS=0 BLOX_BRANDING=0` for clean unbranded output.
7. **Verify**: Run `"<skill>/runtime/venv/bin/python" "<skill>/scripts/verify.py" "<absolute-project>"` (and optionally Blender `inspect_scene.py` on `scene.blend`). Report real measured metrics and never claim PASS on failed or untested gates.

## Speed & Safety
- `scripts/run.sh` defaults to `BLOX_PROCS=1`, `BLOX_POST_PROCS=2`, and `HF_HUB_DISABLE_XET=1`.
- For an explicitly labeled draft preview, set `BLOX_RES_PERCENT=50` (540×960) before `compile`.
- Never edit `kit/blox/` for a single story; keep story choices inside `<project>/shots.py`.

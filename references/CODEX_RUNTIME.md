# Runtime & Compatibility (Codex Adapter — Unified Engine)

The Codex adapter expects its isolated Python runtime at `../runtime/venv` (symlinked from a machine-local directory outside the Git repository so absolute venv shebangs remain intact without tracking binaries in Git) and resolves the unified engine at `../assets/studio/kit`.

## Runner Wrapper (`scripts/run.sh`)
Invoke from any working directory with an absolute project path:

```bash
"<skill>/scripts/run.sh" "<absolute-project>"                 # shots -> voice -> compile -> stills
"<skill>/scripts/run.sh" "<absolute-project>" render post     # render -> post
"<skill>/scripts/run.sh" "<absolute-project>" all             # full pipeline
```

Environment defaults enforced by `scripts/run.sh`:
- `VIRTUAL_ENV="$SKILL_ROOT/runtime/venv"` and `PATH="$VIRTUAL_ENV/bin:$PATH"`
- `HF_HOME="${HF_HOME:-$SKILL_ROOT/runtime/huggingface}"`
- `HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"` (prevents HuggingFace Xet network stalls)
- `BLOX_PROCS="${BLOX_PROCS:-1}"` (bounded 1..3; safe for 16 GB Apple Silicon unified memory)
- `BLOX_POST_PROCS="${BLOX_POST_PROCS:-2}"`
- `BLOX_CAPTIONS="${BLOX_CAPTIONS:-0}"`, `BLOX_BRANDING="${BLOX_BRANDING:-0}"` (clean production defaults shared with Antigravity; opt-in via `1` or `--captions`/`--branding`)
- `BLOX_RES_PERCENT=50` before `compile` for a labeled 540×960 preview; `100` (1080×1920) for production.
- `BLOX_ASPECT=16:9` for 1920×1080 widescreen output.

## System Prerequisites
- **Blender 5.x** on `PATH` or `BLENDER=/path/to/blender` (uses Metal-safe `render_worker.py` with `--factory-startup --python-exit-code 1` and 90-frame chunks for Blender 5.3 compatibility on macOS).
- **FFmpeg & FFprobe** on `PATH` or `FFMPEG=/path/to/ffmpeg` (uses `libx264` when NVENC is absent; exact frame-duration audio padding `-af apad -t <dur>` prevents fractional-speech frame truncation).
- **Zero MCP servers & zero paid APIs**: Does not touch any MCP configuration or unrelated global skills.

## Diagnostics, Smoke Tests & Recovery
- Environment + engine identity + license inventory:
  ```bash
  "<skill>/runtime/venv/bin/python" "<skill>/scripts/doctor.py"
  "<skill>/runtime/venv/bin/python" "<skill>/scripts/engine_info.py"
  ```
- Regression smoke suite (8 checks):
  ```bash
  "<skill>/runtime/venv/bin/python" "<skill>/scripts/smoke.py"
  ```
- Scene-level Blender rig/mouth/camera/pose inspection:
  ```bash
  blender -b --factory-startup "<project>/scene.blend" --python-exit-code 1 \
    -P "<skill>/scripts/inspect_scene.py" -- "<project>/scene_inspect.json"
  ```
- Recreate runtime on a fresh host: `scripts/bootstrap.sh` (requires `en_core_web_sm==3.8.0` alongside `kokoro>=0.9.4` and `soundfile`).

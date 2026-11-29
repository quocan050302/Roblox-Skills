# Verification & Test Report (`ROBLOX-SKILL-01`)

All tests below were executed live on this machine (`macOS 14.4.1`, `arm64` Apple M1 Pro, 8 CPU cores, 16 GiB RAM, `Blender 5.3.0`, `FFmpeg 6.0`, `Python 3.12.14` in isolated `uv` `.venv`). Zero results were fabricated or inferred; every failure encountered during execution was investigated, repaired, and re-verified.

## 1. Real Bugs Caught & Repaired During Execution

| # | Failure Observed | Root Cause Diagnosed | Concrete Repair Applied | Re-Test Result |
| :--- | :--- | :--- | :--- | :--- |
| 1 | `voice.py` exited `rc=2` on first `smoke_test10` run (`uv` venv) | `misaki[en]` triggers runtime `spacy.cli.download('en_core_web_sm')`, which fails inside `uv` venvs lacking `VIRTUAL_ENV` | Pinned `en-core-web-sm==3.8.0` wheel directly in `requirements-voice.txt` and installed into `.venv` | **PASS** (`en_core_web_sm 3.8.0` verified in `doctor.py` & all voice runs) |
| 2 | Upstream `voice.py` hung at 0% CPU downloading `voices/am_michael.pt` (523 KB) | Diagnosed via `lsof -p`: HuggingFace `hf_xet` Rust downloader stalled on CloudFront HTTPS socket | Forced `HF_HUB_DISABLE_XET=1` by default in `scripts/run.py` and `scripts/voice_adapters.py` | **PASS** (11 lines synthesized cleanly in 10–25 s; cached re-runs in ~1 s) |
| 3 | Blender 5.3.0 CLI `-f` / `-a` aborted with `Sent an internal break event` (`rc=2` / `rc=130`) during animation render | Reproduced on both EEVEE and Cycles CPU when invoking Blender 5.3 CLI `-f`/`-a`; upstream `render_par.py` silently ignored `rc=2` at frame 213/1,161 and froze frame 212 in `post.py` | Replaced CLI `-f`/`-a` with `kit/blox/render_worker.py` (`blender -b --factory-startup --python-exit-code 1 -P render_worker.py`) using `bpy.ops.render.render(write_still=True)` + 90-frame Metal-safe chunks + strict worker exit checks | **PASS** (957/957 candidate, 1,161/1,161 baseline, 79/79 16:9 frames, 0 errors, 0 missing frames) |
| 4 | Initial `baseline_magnet` stills showed workbench blocking close-ups (`Shots 1, 2, 4, 8, 9`) and `ots` showing actor back | Bench at `y=-1.45` crossed inward camera rays; upstream `focus` ignored `cam='ecu'` | Aligned bench at `[0.0, 0.35]` between actors `[-2.7, -0.15]` / `[2.7, -0.15]`, used outer camera sides, and extended `focus` to `ecu`/`cu` in enhanced `compile.py` | **PASS** (all 11/11 baseline & candidate shots unobstructed on `stills_sheet.jpg` & `CONTACT_SHEET.jpg`) |
| 5 | First `candidate_magnet` tightened timing was `28.63 s` (1.37 s below 30–40 s target) | Trimming TTS padding + `voice_speed=1.12` sped delivery under 30 s | Set natural `voice_speed=0.98`, `pad_in=0.05`, `pad_out=0.14`, `min_dur=3.0` on Shot 3 drop race | **PASS** (`31.894 s`, squarely inside 30–40 s target with `0.0 s` dead silence) |

## 2. Executed Test Matrix

### T1 — Environment & Resource Preflight (`doctor.py`)
- **Command**:
  ```bash
  ~/.gemini/config/skills/roblox-animation/.venv/bin/python \
    ~/.gemini/config/skills/roblox-animation/scripts/doctor.py
  ```
- **Observed Result**: **`PASS`** — `Blender 5.3.0`, `FFmpeg 6.0`, `FFprobe: True`, `Kokoro cached: True`, `MPS: True`, all 8 Python packages verified (`numpy 2.5.5`, `scipy 1.18.1`, `PIL 13.0.0`, `kokoro 0.9.4`, `soundfile 0.14.0`, `torch 2.15.0`, `spacy 3.8.18`, `en_core_web_sm 3.8.0`), accurate macOS `vm_stat`/`sysctl` RAM reporting.

### T2 — Upstream Smoke Test (`test10`) on Blender 5.3.0
- **Command**:
  ```bash
  HF_HUB_DISABLE_XET=1 ~/.gemini/config/skills/roblox-animation/.venv/bin/python \
    "ROBLOX-SKILL-01/source/beta-version-blox-studio/kit/run.py" \
    "ROBLOX-SKILL-01/runs/smoke_test10" shots voice compile stills
  ```
- **Observed Result**: **`PASS`** — `18 words`, `12.32 s`, `370` compiled frames, `0` clash frames, `MISSING anims []`, `5/5` stills rendered in `15.2 s`, `stills_sheet.jpg` visually inspected clean.

### T3 — Live Antigravity Global Skill Discovery Test
- **Method**: Spawned fresh Antigravity `research` subagent (`conversationId: 958b2028-72cf-4d67-956c-f349073b5ad4`) to inspect its freshly loaded `<skills>` registry and validate `SKILL.md` links.
- **Observed Result**: **`PASS`** — Antigravity discovered `/Users/macbook/.gemini/config/skills/roblox-animation/SKILL.md` with zero duplicate entries, overriding the unrelated `~/.agents/skills/roblox-animation` Codex skill without touching it.

### T4 — Baseline Production Benchmark (`BASELINE_9x16.mp4`, Unmodified Upstream Engine)
- **Commands**:
  - `kit/run.py ROBLOX-SKILL-01/runs/baseline_magnet shots voice compile stills`
  - Unmodified `scene.blend` rendered to full `1,161/1,161` frames + unmodified upstream `kit/blox/post.py`
  - `verify.py ROBLOX-SKILL-01/runs/baseline_magnet --mp4 ROBLOX-SKILL-01/BASELINE_9x16.mp4 --width 1080 --height 1920 --fps 30`
- **Observed Result**: **`PASS`** (technical container/frame check; demonstrates expected upstream creative/audio weaknesses):
  - `1080x1920`, `30.0 FPS`, `h264`/`yuv420p`, `39.275 s` (`1,161` frames + `18` end-card frames), `15.58 MB`, `3328.2 kbps`, `0` clashes
  - Audio: `aac` `48 kHz` `2ch`, `-14.05 LUFS`, `-2.16 dBTP`, `max_silence_s: 0.50 s`, `silence_ratio_pct: 2.04%`, speaker imbalance `4.33 dB` (`af_heart: -19.62 dB`, `am_puck: -15.29 dB`)
  - Motion: overall mean `17.172`, median `8.069`, physics Shots 3/6/7 mean `3.441` (static frozen props).

### T5 — Candidate Production Benchmark (`ROBLOX_SKILL_01_FINAL_9x16.mp4`, Global `roblox-animation` Skill)
- **Commands**:
  ```bash
  ~/.gemini/config/skills/roblox-animation/.venv/bin/python \
    ~/.gemini/config/skills/roblox-animation/scripts/run.py \
    "ROBLOX-SKILL-01/runs/candidate_magnet" --aspect 9:16 --procs 1 all
  ```
- **Observed Result**: **`PASS`**:
  - `1080x1920`, `30.0 FPS`, `h264`/`yuv420p`, `31.894 s`, `957/957` frames (`0` missing/corrupt), `18.01 MB`, `4738.0 kbps`, `0` clashes, captions OFF, clean branding OFF
  - Audio: `aac` `48 kHz` `2ch`, `-14.05 LUFS`, `-1.99 dBTP`, **`max_silence_s: 0.0 s`**, **`silence_ratio_pct: 0.0%`**, speaker imbalance **`0.02 dB`** (`af_heart: -16.25 dB`, `am_puck: -16.23 dB`)
  - Motion: overall mean **`22.722`** (+32.3%), median **`17.193`** (+113.1%), physics Shots 3/6/7 mean **`11.321`** (**+229.0%** over baseline!), `frozen_pairs: 0`
  - Visual check: all 11 shots on `CONTACT_SHEET.jpg` visually verified clean, unobstructed, expressive, with animated cutaway copper pipe, N/S magnet, glowing cyan eddy coils, orbiting sparks, and pulsing amber Lenz's-law brake arrows.

### T6 — Integration Test: 16:9 Widescreen (`1920x1080`) + Opt-In Captions + Real Checkpoint/Resume
- **Commands**:
  1. `run.py ROBLOX-SKILL-01/runs/test_16x9_resume --aspect 16:9 --captions --procs 2 shots voice compile stills`
  2. `render_par.py ROBLOX-SKILL-01/runs/test_16x9_resume 2 --frames 0..44 --out frames` (partial 45-frame checkpoint)
  3. `run.py ROBLOX-SKILL-01/runs/test_16x9_resume --aspect 16:9 --captions --procs 2 render post verify`
- **Observed Result**: **`PASS`**:
  - Checkpoint resume confirmed in `render.log`: `resume: 45/79 valid frames cached, rendering remaining 34 frames`
  - Final output verified: `1920x1080`, `30.0 FPS`, `2.621 s`, `79/79` frames, `0` clashes, `-14.06 LUFS`, `-2.39 dBTP`, `0.0 s` silence, `mean_frame_diff: 37.372`, opt-in landscape captions visually confirmed on `test_16x9_resume/CONTACT_SHEET.jpg`.

### T7 — Regression, Isolation & ZIP Integrity Tests
- **Untouched MCP config**: `~/.gemini/config/mcp_config.json` SHA-256 unchanged (`c5e5698d7cb03a6d2b2ba1740a2d276465ee2083ac115a43ca360ffca5ffd058`).
- **Untouched existing global skill**: `~/.agents/skills/roblox-animation/SKILL.md` SHA-256 unchanged (`d16c5934692020e78ca730de3e2f98bfe048ef2e20a4cfa02508129597268263`).
- **Untouched upstream clone**: `ROBLOX-SKILL-01/source/beta-version-blox-studio` `git status --short` clean at exact commit `7142ea3a5b8daee3df8248a491de429b4decbf12`.
- **ZIP archive integrity**: `unzip -tq ROBLOX-SKILL-01/roblox-animation.zip` -> `No errors detected` (`32 MB`, `116` files, excludes `.venv/`, caches, credentials, and large model weights).
- **Syntax check**: `python -m py_compile` passed with 0 errors across all skill scripts.

# Quality Gates & Verification Protocol (`roblox-animation`)

## Never Report Fake PASS
Every milestone and release candidate must pass independent automated verification AND truthfully distinguish automated technical `PASS` from human subjective review (`PENDING_HUMAN_REVIEW`).

## Verification Tools
1. **Media & Frame Integrity (`scripts/verify.py`)**:
   - Mandatory artifacts in full-production mode (`timed.json`, `words.json`, `vo.wav`, `compile.log`, `clash.txt`, `frames/`, `render_manifest.json`, `audio_manifest.json`).
   - Decodes every expected JPEG (count, dimensions, Pillow decode), runs full `ffmpeg -xerror` decode, counts actual decoded MP4 frames via `ffprobe -count_frames`, enforces `H.264 / yuv420p / 30 fps / AAC / 48 kHz stereo`, loudness `-14.0 ± 1.5 LUFS` + `<= -1.0 dBTP` (cross-checked with FFmpeg `ebur128`), and separate voice-only speech energy.
2. **Audio, Provenance & Stem Sync (`scripts/audio_qa.py`)**:
   - Validates all 5 stems (`VOICE_MASTER`, `MUSIC_STEM`, `SFX_STEM`, `AMBIENCE_STEM`, `MIX_MASTER`) plus optional `MIX_MUSIC_FREE.wav` for 48 kHz stereo duration parity, voice-only speech presence, codec-aware MP4-vs-mix correlation, frozen `AUDIO_PLAN.json` provenance match, strict external music contribution (no silent fallback), music-free leakage check, and hard-event onset alignment within `1` video frame (`<= 34 ms`).
3. **Visual Critic & Defect Ledger (`scripts/visual_qa.py`, `scripts/repair_plan.py`)**:
   - Audits `scene_metrics.json` + rendered frames for actor/rule visibility, mobile safe-area headroom, luminance/extreme bloom clipping around glowing digits, clash count, and shot-level motion ROI.
   - Exports annotated contact sheets + dense event-boundary frame dumps (`EVENT_FRAMES/`) and a structured defect/repair plan (bounded max 2 repair iterations).

## Status Vocabulary
- `PASS`: All automated objective gates succeeded with recorded evidence.
- `FAIL`: One or more objective gates failed (never mask with averages).
- `BLOCKED`: External constraint (missing asset/cache, budget floor, unavailable runtime) prevents completion.
- `PENDING_HUMAN_REVIEW`: Automated gates passed; human visual/audio inspection is still required for subjective release sign-off.

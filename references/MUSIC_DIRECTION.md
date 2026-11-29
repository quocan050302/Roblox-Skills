# Music Direction & Beat Intelligence (`R2.A4.R1 / A7`)

- **Shared Runtime & Canonical Catalog**:
  - Portable metadata lives in `kit/audio/music/catalog.json` (never raw audio in public Git). Actual verified files and beatmaps live in `${BLOX_RUNTIME_ROOT:-~/.local/share/roblox-animation-runtime}/music_packs/` and `beatmaps/`, shared across Antigravity and Codex.
  - Only official rights-verified tracks (e.g. official NCS Phonk/electronic releases under the NCS Usage Policy for creator UGC, cached outside Git) are eligible for `require_external_music: true`. Procedural beds (`ORIGINAL_PROCEDURAL`, MIT) are explicit offline/optional arcs (`PROC-WARM-PAYOFF`, etc.) and never silently replace required external phonk.
- **Automatic Preflight & Frozen `AUDIO_PLAN.json`**:
  - `scripts/run.py` automatically runs `AUDIO_PREFLIGHT` after `voice` and before `compile`, calling `select_music_for_story(...)`, verifying file hashes + rights (`validate_local_track`, `verify_track_rights`), analyzing/loading hash-keyed beatmaps, and freezing `AUDIO_PLAN.json`.
  - `render` and `post` never perform network access; `sound_director.py` consumes the exact frozen plan, verifies source-to-stem correlation, writes `stems/AUDIO_PROVENANCE.json`, `MUSIC_CREDITS.txt`, and `ATTRIBUTION.txt`, and exports `*_music_free.mp4` when `export_music_free: true`.
- **Real Beat Analysis (`scripts/beat_analyzer.py`) & Audition (`scripts/audio_preview.py`)**:
  - Analyzes real decoded audio with strict `ffmpeg -v error -xerror` decoding, spectral-flux onset detection, phase-locked beat tracking, confidence gating, and `project_beats_to_timeline` (honoring `src_offset_s`).
  - Protects spoken dialogue, `frame_locked_shots`, and world-rule countdowns; only eligible soft accents snap within `±2 frames` (`30 fps`), logged in `BEAT_ALIGNMENT_REPORT.csv` and `EDIT_MARKERS.csv`.
  - Generate offline static audition pages (`MUSIC_PREVIEW.html`) via `scripts/music_registry.py audit --preview` (zero CDN/tracking, local playback only).

# Music Direction & Beat Intelligence (`R2.A4 / A7`)

- **Licensed Phonk + Emotional Arc**:
  - Use **vocal-free instrumental licensed phonk** (e.g. official NCS Phonk releases cached strictly outside public Git under `${BLOX_RUNTIME_ROOT}/music_packs/ncs/`) for hook & social escalation beats, then drop energy into sparse suspense/rain pulse for vulnerability/countdown, insert a deliberate brief silence breath at `00:00` dissolve, and swell into a warm non-phonk emotional payoff (`PROC-WARM-PAYOFF`).
  - Never rip YouTube/TikTok audio, never commit raw third-party audio to public Git, and always validate rights via `scripts/music_registry.py` (`validate_music_rights`) before mixing.
  - Export `MUSIC_CREDITS.txt`, `ATTRIBUTION.txt`, `EDIT_MARKERS.csv`, and an optional `MUSIC_FREE` MP4 (`export_music_free: true` in `timed.json`) for effortless YouTube Shorts/TikTok compliance.
- **Real Beat Analysis (`scripts/beat_analyzer.py`)**:
  - Analyze actual decoded audio via spectral-flux onset detection and phase-locked beat tracking (`analyze_track`, `export_markers_csv`, `snap_accent_with_constraints`).
  - Protect spoken dialogue and real countdown clock transitions; align selected visual cuts/accents softly within `±2 frames` (`30 fps`) where feasible and record exact measured offsets in `BEAT_ALIGNMENT_REPORT.csv`.

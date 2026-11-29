# Sound Direction & Cinematic SFX Guide (`roblox-animation`)

## Principles
- **Dialogue First**: Voiceover and character dialogue sit clearly at `-16 LUFS` while music ducks cleanly underneath and SFX yield via priority stacking (max 3 simultaneous one-shots).
- **Non-Phonk Emotional Range**: In addition to legacy high-energy beds (`playful`, `triumph`, `dark`, `hit`), `kit/blox/post.py` provides cinematic emotional motifs (`mystery_piano`, `rain_melancholy`, `emotional_warm`, `wonder_reveal`) for Visible World Rules / Human Consequences storytelling.
- **Restraint & Contrast**: Do NOT fire whooshes on every cut or repeat meme stings every sentence. Use room tone/rain continuity, deliberate silence pauses before major reveals, and crisp frame-accurate ticks/dissolves only on high-significance story beats.
- **Zero Unlicensed Assets**: Every external SFX pack must be license-cleared (`CC0-1.0` verified on actual audio files or `MIT` pure-Python synth, separated honestly), SHA-256 hashed, strict `-xerror` decoded, and deduplicated before entering `sfx_registry`. Large packs live in `${BLOX_RUNTIME_ROOT:-~/.local/share/roblox-animation-runtime}/sfx_packs/` (never committed to public Git).
- **User-Supplied Meme SFX Intake (`scripts/sfx_meme_pack.py`)**: User ZIPs are quarantined into `${BLOX_RUNTIME_ROOT}/user_imports/` with strict zip-safety checks (traversal, symlink, expansion cap), metadata-hash reconciliation, strict `ffmpeg -v error -xerror` decode, and separate rights/content triage (`RIGHTS_UNVERIFIED` / `RIGHTS_BLOCKED` stay in private audition only via `MEME_SFX_PREVIEW.html` and NEVER enter production mixes unless explicitly cleared & promoted). Music-like meme clips are excluded from `MIX_MUSIC_FREE.wav`.
- **Audition Pages**: Generate offline paged static `SFX_PREVIEW.html` and `MEME_SFX_PREVIEW.html` via `scripts/sfx_registry.py audit --preview` and `preview-user-pack`.

## Separate Stems & Cue Sheet
`scripts/sound_director.py` exports 5 sample-aligned 48 kHz stereo stems (plus optional `MIX_MUSIC_FREE.wav`), `AUDIO_PROVENANCE.json`, `MEME_SELECTION_REPORT.csv`, `MEME_CUE_QA.json`, and `SOUND_CUE_SHEET.csv`:
- `VOICE_MASTER.wav`
- `MUSIC_STEM.wav`
- `SFX_STEM.wav`
- `AMBIENCE_STEM.wav`
- `MIX_MASTER.wav`
- `MIX_MUSIC_FREE.wav` (when `export_music_free: true`)

## Verification (`scripts/audio_qa.py`)
- Enforces `-14.0 ± 1.5 LUFS` integrated loudness and `<= -1.0 dBTP` true peak after AAC encoding (cross-checked via FFmpeg `ebur128`) and codec-aware MP4-vs-`MIX_MASTER.wav` correlation.
- Checks `VOICE_MASTER.wav` energy independently so ambience/music cannot mask missing speech.
- Verifies frozen `AUDIO_PLAN.json` digest, strict external music contribution & source correlation (no silent fallback), and zero-music parity on `MIX_MUSIC_FREE.wav` / `*_music_free.mp4`.
- Verifies high-priority hard-event onsets align within `1` video frame (`<= 34 ms`) of the authored cue timestamp.
- Separates automated audio `PASS` from subjective emotional review (`PENDING_HUMAN_REVIEW`).

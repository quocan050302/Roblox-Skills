# Sound Direction & Cinematic SFX Guide (`roblox-animation`)

## Principles
- **Dialogue First**: Voiceover and character dialogue sit clearly at `-16 LUFS` while music ducks cleanly underneath and SFX yield via priority stacking (max 3 simultaneous one-shots).
- **Non-Phonk Emotional Range**: In addition to legacy high-energy beds (`playful`, `triumph`, `dark`, `hit`), `kit/blox/post.py` provides cinematic emotional motifs (`mystery_piano`, `rain_melancholy`, `emotional_warm`, `wonder_reveal`) for Visible World Rules / Human Consequences storytelling.
- **Restraint & Contrast**: Do NOT fire whooshes on every cut or repeat meme stings every sentence. Use room tone/rain continuity, deliberate silence pauses before major reveals, and crisp frame-accurate ticks/dissolves only on high-significance story beats.
- **Zero Unlicensed Assets**: Every external SFX pack must be license-cleared (`CC0-1.0` verified on actual audio files, not just code license), SHA-256 hashed, decoded, and deduplicated before entering `sfx_registry`. Large WAV packs live in `~/.local/share/roblox-animation-runtime/sfx_packs/` (never committed to public Git).

## Separate Stems & Cue Sheet
`scripts/sound_director.py` exports 5 sample-aligned 48 kHz stereo stems plus `SOUND_CUE_SHEET.csv`:
- `VOICE_MASTER.wav`
- `MUSIC_STEM.wav`
- `SFX_STEM.wav`
- `AMBIENCE_STEM.wav`
- `MIX_MASTER.wav`

## Verification (`scripts/audio_qa.py`)
- Enforces `-14.0 ± 1.5 LUFS` integrated loudness and `<= -1.0 dBTP` true peak after AAC encoding (cross-checked via FFmpeg `ebur128`).
- Checks `VOICE_MASTER.wav` energy independently so ambience/music cannot mask missing speech.
- Verifies high-priority hard-event onsets align within `1` video frame (`<= 34 ms`) of the authored cue timestamp.
- Separates automated audio `PASS` from subjective emotional review (`PENDING_HUMAN_REVIEW`).

# Voice Casting & Audition Guide (`roblox-animation`)

## Architecture & Ethics
- **Default local engine**: Apache-2.0 **Kokoro-82M** (`hexgrad/Kokoro-82M`, pinned snapshot `f3ff3571791e39611d31c381e3a41a3af07b4987`), running 100% locally and offline once voice tensors are provisioned (~14 MiB total for all 28 English speakers).
- **Catalog transparency**: `kit/audio/voices/catalog.json` defines **40 structured profiles**:
  - **28 unique pretrained Kokoro speakers** (`20` `en-US`, `8` `en-GB`), tagged `source_kind: "kokoro_pretrained_speaker"`.
  - **12 distinct 256-dim neural speaker-embedding tensor blends**, tagged `source_kind: "kokoro_tensor_blend"` (genuine neural embedding interpolation, not trivial pitch/speed duplicates).
- **No unconsented cloning**: Never clone real minors, celebrities, or identifiable speakers without documented rights/consent. Role titles (`youthful_male`, `innocent`, `scared_boy`, etc.) describe intended storytelling tone rather than verified biological ages.
- **Optional external backends**: Isolated external venvs (e.g., Qwen3-TTS, Chatterbox, or MLX-Audio) can be connected via `--voice-backend external --external-cmd ...` without modifying the core Kokoro virtualenv or requiring cloud APIs.

## Quick CLI Commands

List available US English profiles and local cache status:
```bash
python scripts/voice_preview.py --list --locale en-US
```

Audition a single profile on all 7 standard acting lines:
```bash
python scripts/voice_preview.py --profile RBX-YM-02 --out /tmp/voice_audition --html
```

Audition all ready profiles and generate an offline HTML listening board:
```bash
python scripts/voice_preview.py --all-ready --out /tmp/voice_audition --html
```

## Speaker-Attributed Timing & Casting Rules
- Assign each distinct speaking character a **distinct profile ID** via `scripts/voice_director.py` (persisted to `CASTING.json`) or directly on each shot (`voice: "RBX-YM-02"`, `speaker: "Noah"`).
- Legacy direct Kokoro IDs (`af_heart`, `am_puck`, `am_michael`) remain 100% supported.
- `scripts/voice_adapters.py` writes both legacy `words.json` (`[[word, start, end], ...]`) and speaker-attributed `voice_timing.json` (`[{word, start, end, shot_idx, speaker, voice_id, provenance}]`).
- `kit/blox/compile.py` uses `voice_timing.json` so **only the speaking actor** opens their mouth on a line; listeners stay attentive without accidental lip movement during narrator or peer lines.
- After voice retiming, shot-anchored `world_rules`, `anim_props`, and `audio_cues` are automatically remapped to the final audio timeline.

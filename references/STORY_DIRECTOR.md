# Story Director Guide — Impossible World & Human Consequences (`roblox-animation`)

## Role Separation
- **The AI Agent is the Semantic Director**: story ideation, rule logic, emotional arcs, blocking, shot diversity, voice casting, audio spotting, and visual inspection.
- **Python + Blender + FFmpeg is the Deterministic Executor**: schema validation, Kokoro voice synthesis, bone-anchored 3D compilation, atomic rendering, stem mixing, and strict media verification.
- Never claim an autonomous visual/storytelling AI model exists beyond the directing agent + deterministic pipeline.

## Supported Modes
1. **Topic -> Original Script**: Draft a tightly visual story (default `50–65 s` for Visible World Rules stories; `20–45 s` for punchy science/comedy shorts; `90–150 s` only after verified compute budget).
2. **Supplied Script -> Exact Preservation**: Preserve every spoken word verbatim. Never rewrite or pad an approved script unless explicitly asked. Speaker editorial clarifications (e.g. distinguishing `CLASSMATE` from `BOY`) may be tagged without altering spoken text.
3. **Optional Voice Override / Custom Recording**: Respect user profile overrides (`RBX-*`), direct Kokoro IDs, or user-supplied `vo.wav` + `words.json`.

## Semantic Directing Workflow (12 Steps)
1. **Understand Premise & Audience**: Clear general US English storytelling; strong visual hook in seconds `0–3` (show before tell; never open by repeating the video title).
2. **Write `STORY_BIBLE.json`**: Visible world rule, physical appearance/anchor, trigger, consequence, visible exception, false belief vs truth, setup & payoff.
3. **Write `BEAT_MAP.json`**: Adaptive narrative beats (`0–3s` impossible rule hook -> proof -> exception -> escalation -> human choice -> twist/revelation -> payoff). Adapt timings to actual spoken audio; never force rigid artificial cuts.
4. **Cast & Continuity (`CASTING.json`)**: Distinct looks + distinct auditioned voice profiles from `scripts/voice_director.py`. Lock character colors, hair, scale, and voice across every scene.
5. **Author `SHOT_PLAN.json` & `COVERAGE_LEDGER.json`**: Every shot must state *why it exists*, *new visual evidence*, *actor blocking/poses/emotions*, *camera recipe*, *rule state in/out*, and *acceptance check*. Every major story concept must be visualized or explicitly justified.
6. **Validate Schema (`scripts/spec_validation.py`)**: Reject invalid sets/poses/faces/anchors before spending render compute.
7. **Voice Synthesis & Retiming (`scripts/voice_adapters.py`)**: Synthesize offline with Kokoro (`voice_timing.json` + `words.json`); remap shot-anchored rules, tracks, and SFX once to the real audio timeline.
8. **Audio Direction (`scripts/sound_director.py`)**: Anchor ticks, dissolves, foley, ambience, and non-phonk cinematic music motifs to the retimed timeline (`AUDIO_PLAN.json` + `SOUND_CUE_SHEET.csv`).
9. **Compile & Cheap Stills (`scripts/run.py ... compile stills`)**: Inspect `stills_sheet.jpg`, `clash.txt`, and `scene_metrics.json`.
10. **Visual Critic & Targeted Repair (`scripts/visual_qa.py`, `scripts/repair_plan.py`)**: Fix framing, headroom, clipping, or rule visibility defects before full render (bounded max 2 repair loops).
11. **Full Production Render & Post (`1080×1920`, `30 fps`, clean captions/branding OFF by default)** with `--resume` and `render_manifest.json` integrity.
12. **Strict Verification (`scripts/verify.py`, `scripts/audio_qa.py`, `scripts/visual_qa.py`)**: Report measured evidence and keep subjective human visual/audio sign-off cleanly separated as `PENDING_HUMAN_REVIEW`.

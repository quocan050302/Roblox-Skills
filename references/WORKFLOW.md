# Antigravity Production Workflow (`roblox-animation`)

This guide explains how Antigravity produces complete 3D blocky animations locally using the global `roblox-animation` skill without relying on Claude Code, MCP servers, or paid APIs.

## 1. Workflow Overview

```text
Idea or Script -> shots.py -> timed.json
  -> voice (Kokoro-82M local TTS + word timestamps -> vo.wav, words.json)
  -> AUDIO_PREFLIGHT (auto rights/hash/beatmap/SFX/meme check -> frozen AUDIO_PLAN.json)
  -> compile (Blender 5.x headless -> scene.blend + clash.txt)
  -> stills (1 preview frame per shot -> stills_sheet.jpg)
  -> [Visual Inspection & Blocking Fix Loop]
  -> render (bounded parallel Blender EEVEE with checkpoint/resume -> frames/*.jpg)
  -> post (consumes frozen AUDIO_PLAN.json offline, stems + optional music-free MP4 -> out/<name>.mp4)
  -> verify (strict ffprobe + loudness + frame + motion + audio_qa -> verify.json)
```

## 2. Project Setup Rules

1. **Keep projects outside the skill installation directory**: always create projects in the user's active workspace (never write story outputs into `~/.gemini/config/skills/roblox-animation/`).
2. **Preserve supplied scripts**: if the user supplies a script, keep the spoken dialogue verbatim. From a one-line prompt, write a tight 20–40 second script with a clear visual hook in the first 3 seconds, varied camera beats, and a clean payoff.
3. **Run preflight first**:
   ```bash
   ~/.gemini/config/skills/roblox-animation/.venv/bin/python \
     ~/.gemini/config/skills/roblox-animation/scripts/doctor.py
   ```
   Verify `Status: PASS` and check `Safe Blender workers` and `Disk free`.

## 3. Staging & Blocking Best Practices

- **Clear zone**: room back wall is at `y = 8`, side walls at `x = ±14`. Actors stand inside `|x| < 7, -4 < y < 3`. Place furniture along walls unless actors actively interact with a central prop (in which case tag it `{'in_clear': True}`).
- **Actor separation**: keep actors at least `2.5` studs apart (ideally `3.5–5.0` studs for two-shots with a central prop) so `clash.txt` stays at `0`.
- **Natural dialogue acting**:
  - Assign distinct voices per character (e.g., `af_heart` vs `am_puck` or `am_michael`).
  - Set `talk=[0, 99]` on the active speaker so vowel/bilabial lip-sync follows `words.json`.
  - Combine `animAt` and `faceAt` transitions; the enhanced engine smoothly interpolates poses (`pose_mix`) and inserts 3-frame event blinks across expression swaps.
- **Camera variety**: cut every 2–4 seconds and avoid repeating identical framings back to back (`two`, `mcu`, `cu`, `ins`, `ots`, `low`, `ecu`, `ms`, `ws`). Use motivated moves (`push`, `creep`, `crash_in`, `drift`, `orbit`, `track_down`, `pull_out`, `reveal_push`).

## 4. Aspect Ratio & Captions

- **9:16 vertical (default)**: `1080x1920`, 30 FPS (`--aspect 9:16`).
- **16:9 widescreen**: `1920x1080`, 30 FPS (`--aspect 16:9`). Camera framing and optional overlays automatically adapt to landscape geometry.
- **Captions OFF by default**: pass `--captions` (or `"captions": true` in `timed.json`) only when burned-in word captions are explicitly wanted.
- **Branding**: clean output by default (`--branding` enables upstream Beta Version wordmark/end-card look when reproducing upstream branding).

## 5. Checkpoint, Resume & Resource Protection

- **Checkpoint & resume**: by default, `render` scans `<project>/frames/` and skips already-rendered valid frames (unless `--clean-frames` is passed). Interrupted renders resume cleanly without losing completed work.
- **Bounded concurrency**: defaults to `doctor.py`'s safe worker count (typically `1` on 16 GB Apple Silicon unified memory, up to `2–3` on larger workstations). Override explicitly with `--procs N` only after checking free RAM (~4 GB per Blender worker).
- **Mandatory verification**: run `scripts/verify.py` after `post`. Visually inspect `stills_sheet.jpg` before full render and the final `CONTACT_SHEET.jpg` after render. Never claim PASS if any worker returned nonzero, any frame is missing, or audio/motion metrics fail.

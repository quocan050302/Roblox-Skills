# KH-01 Cross-Platform Resume Handoff (Windows -> macOS)

> **Temporary Handoff Directory:** Everything needed to finish the remaining **487 / 2,740 frames (17.8%)** and finalize **KH-01: Your Shadow Knows the Future** on macOS is isolated cleanly inside `kh01_handoff/`. Once macOS finishes and copies the final MP4 into `deliverables/kh01_your_shadow_knows_the_future/`, run `git rm -rf kh01_handoff` so this branch stays clean!

## 1. Exact Status at Handoff
- **Branch:** `feat/r1-a1-a2-unified-engine` (core `kit/` and `scripts/` engine untouched at verified HEAD `f6b385066d7d8d52f412c2c0c762a496e1eaef2a`).
- **Locked Scene (`kh01_handoff/episode/scene.blend`):**
  - 100% procedural Blender 5.x scene (`36` shots, `91.327 s`, `2,740` frames @ `30 fps`, native `1080×1920`, `samples=10`, `captions=False`, `branding=False`).
  - Draft QA already passed: `technical_ok=True`, **`0` issues, `0` warnings, `0` clashes**, `max_foot_err=0.1918`, **8/8** shadow logic & negative-control tests passing.
  - All 10 predictive shadow beats (`Shadow_Leo`, `Shadow_Mia`, `Shadow_SchoolKid`), 6 breakaway bridge planks, 14-segment safety-orange rescue rope, and solar eclipse disc are baked deterministically into `scene.blend`.
- **Narration Audio (`kh01_handoff/episode/vo.wav`):**
  - Synthesized verbatim from the locked Section 03 script using the newly created Apache-2.0 Kokoro-82M reusable profile `the_ocean_pulls_back_010_style_v1` (`STYLE_MATCH_NOT_CLONE`, descriptor committed in `docs/voice-profiles/the_ocean_pulls_back_010_style_v1/`).
  - Exact `91.327 s`, `309` words, `0` clipped samples. (No reference M4A or private audio files are committed.)
- **Pre-Rendered Verified Frames (`kh01_handoff/episode/frames/`):**
  - **`2,253 / 2,740` (`82.2%`)** native `1080×1920` JPEGs validated with full Pillow decode (`0` corrupt).
  - Only **`487` frames remaining** (mostly `2248..2739`).
- **Thumbnail Already Built & Visually Verified:**
  - `deliverables/kh01_your_shadow_knows_the_future/KH01_thumbnail_IT_RAN_FIRST.png` (`1080×1920`, generated directly from fresh `frames/00000.jpg`).

## 2. How to Continue on macOS (1 Command!)

Ensure you are on branch `feat/r1-a1-a2-unified-engine`, have Blender 5.x installed (`/Applications/Blender.app/Contents/MacOS/Blender` or `BLENDER=...`), and have your local `BLOX_RUNTIME_ROOT` audio library available (with `NCS-MYST-50`, `NCS-PHONK-01`, `NCS-MYST-47`):

```bash
git pull origin feat/r1-a1-a2-unified-engine
python3 kh01_handoff/resume_kh01_macos.py --procs 2 --dynamic-chunk 16
```

*(On Apple Silicon with 16–32+ GB unified memory, you can pass `--procs 3` or `--procs 4` if GPU headroom allows!)*

### What `resume_kh01_macos.py` Automatically Does
1. Validates all `2,253` existing Windows frames in `kh01_handoff/episode/frames/` and **never invalidates or re-renders them** (even if macOS uses a different Blender 5.x minor build).
2. Renders **only the `487` missing frames** with persistent Blender workers (`render_par.py --frames ...`).
3. Refreshes `AUDIO_PLAN.json` cleanly against macOS's local `BLOX_RUNTIME_ROOT` (replacing Windows paths automatically).
4. Runs `post.py` (5-stem mix `-14 to -16 LUFS`, `<= -1.0 dBTP`, 3-act NCS soundtrack + 40 synced SFX cues, `1080×1920` `30 fps` H.264 master + bit-exact `-c:v copy` `_music_free.mp4`).
5. Runs `verify.py`, `environment_qa.py --mode release`, and `test_kh01_shadow_logic.py`.
6. Copies the final MP4 (`< 95 MB` GitHub-safe delivery copy if needed) to `deliverables/kh01_your_shadow_knows_the_future/YOUR_SHADOW_KNOWS_THE_FUTURE_KH01_9x16_FINAL.mp4`, runs strict `ffmpeg -v error -xerror` full decode verification, and writes `KH01_FINAL_SUMMARY.json`.

## 3. Clean Up Branch After Completion on macOS
Once macOS finishes and you verify the final MP4 + `CONTACT_SHEET.jpg`:

```bash
git rm -rf kh01_handoff
git add -f deliverables/kh01_your_shadow_knows_the_future/YOUR_SHADOW_KNOWS_THE_FUTURE_KH01_9x16_FINAL.mp4 \
           deliverables/kh01_your_shadow_knows_the_future/KH01_FINAL_SUMMARY.json
git commit -m "KH-01: deliver final 9:16 MP4 + thumbnail and remove temporary handoff frames"
git push origin feat/r1-a1-a2-unified-engine
```

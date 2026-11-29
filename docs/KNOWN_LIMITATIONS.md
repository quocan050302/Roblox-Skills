# Known Limitations & Honest Engineering Boundaries (`ROBLOX-SKILL-01`)

This report documents genuine remaining limitations of the `roblox-animation` global skill and the underlying Beta Version Blox Studio Blender engine without hiding or minimizing them.

## 1. Character & Rigging Limitations
- **Blocky human rigs only**: Characters remain 15-bone procedural R15-style blocky humanoids (`kit/blox/chars.py`). Non-human creatures, quadrupeds, or complex facial rigs are not natively supported as cast actors.
- **Heuristic lip-sync (not phoneme forced-alignment)**: Mouth visemes (`A`, `O`, `E`, `M`) map Kokoro's word timestamps using syllable/vowel and leading-bilabial (`m`/`b`/`p`) heuristics rather than full acoustic phoneme alignment (e.g., Montreal Forced Aligner). This reads cleanly at cartoon pacing, though rapid multi-syllable technical words approximate viseme timing.
- **No hand-prop IK grasping**: While `chars.py` contains an internal `_arm_ik` helper, `shots.py` does not expose dynamic hand-to-prop attachment constraints; characters gesture toward props rather than physically picking up and carrying objects between hands.

## 2. Prop, VFX & Collision Limitations
- **Collision gate covers actor-vs-actor only**: `compile.py`'s `BVHTree` overlap check (`clash.txt`) verifies actor-vs-actor intersections every 2 frames; it does **not** automatically detect actors clipping into furniture or custom `things`. Visual inspection of `stills_sheet.jpg` remains mandatory before full rendering.
- **Procedural animated rigs vs generic `things`**: Standard `things` defined in `timed.json` remain static blocky meshes (preserving upstream semantics). Moving props/VFX use `anim_props` (`kit/blox/anim_fx.py`), which ships the reusable `magnet_pipe_rig` physics assembly and requires authoring or extending rig classes in `anim_fx.py` for new bespoke multi-part mechanical rigs.

## 3. Voice & Language Limitations
- **Built-in TTS is English (US/UK) Kokoro-82M**: Built-in synthesis supports American (`a*`) and British (`b*`) Kokoro voices. Non-English videos require either supplying pre-recorded `vo.wav` + `words.json` (`--voice-backend custom`) or wiring an external TTS backend (`--voice-backend external`).
- **Chatterbox & Qwen3-TTS are not bundled by default**: Both have hard-pinned dependency conflicts with the Kokoro/PyTorch 2.15/Transformers 5.24 environment, require 2–5 GB weight downloads plus 6–10 GB RAM/VRAM, and lack native word-level timestamps (requiring a secondary Whisper alignment pass). They are supported only via external isolated virtualenvs.
- **HuggingFace Xet stalls**: On macOS networks where `hf_xet` stalls during small file downloads, `HF_HUB_DISABLE_XET=1` must remain set (enforced automatically by `scripts/run.py` and `scripts/voice_adapters.py`).
- **First-run weight download**: `roblox-animation.zip` intentionally excludes `.venv/` and HuggingFace model weights (~327 MB `kokoro-v1_0.pth` + ~523 KB per voice `.pt`). First invocation on a fresh machine without cached models requires internet access to HuggingFace Hub.

## 4. Performance & Hardware Tradeoffs
- **Apple Silicon EEVEE render speed**: Full `1080x1920`, `30` FPS EEVEE renders with raytracing (`use_raytracing=True`), Fast GI, volumetric fog, DOF, and `taa_render_samples=20` are Metal GPU-bound on an 8-core 16 GB Apple M1 Pro, averaging **~2.8–3.2 seconds per frame aggregate** across 1–3 workers (~45–60 minutes for a 950–1,160 frame short). Faster preview iteration is available via `--res-percent 50 --samples 8`.
- **Blender 5.3.0 macOS CLI `-f`/`-a` break workaround**: Blender 5.3.0 (`2026-11-10` build) exhibited `SIGINT` / internal break exits (`rc=2`/`130`) when rendering via CLI `-f`/`-a` flags; `kit/blox/render_par.py` mitigates this cleanly by invoking `kit/blox/render_worker.py` (`--factory-startup --python-exit-code 1 -P render_worker.py`) in 90-frame Metal-safe checkpoints.
- **Blender 6.0 deprecation notices**: Blender 5.3.0 prints benign `DeprecationWarning: 'Material.use_nodes' is expected to be removed in Blender 6.0` on upstream set/material code.

## 5. Audio & Subjective QA Scope
- **Procedural DSP music/SFX only**: Music and SFX are synthesized mathematically in NumPy/SciPy (clean, copyright-free, zero external licensing risk), which delivers crisp stylized cartoon/science sound design rather than acoustic live Foley recordings.
- **Automated technical QA vs human watch-through**: `scripts/verify.py` verifies container streams, resolution, FPS, frame integrity, clash count, LUFS/true peak, silence gaps, and frame-to-frame visual motion, and contact sheets are visually inspected by the agent. Subjective human playback/listening review by the end user remains outside automated verification.

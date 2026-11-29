# Voice Engine Evaluation & Architecture (`roblox-animation`)

This document evaluates the baseline local voice engine (`hexgrad/kokoro`) against optional open-source TTS candidates (`resemble-ai/chatterbox` and `QwenLM/Qwen3-TTS`) for local Antigravity animation production.

## 1. Decision Matrix (Verified Against Upstream Manifests & Host Hardware)

| Model / Repository | License | Params / Weight Size | Dependency Compatibility | Native Word Timestamps | RAM / VRAM Footprint | Apple Silicon macOS | Integration Decision |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`hexgrad/kokoro`** (`kokoro>=0.9.4`, **Baseline**) | **Apache-2.0** | 82M (~327 MB `kokoro-v1_0.pth`) | Flexible (`torch`, `transformers`, `numpy`, `misaki[en]>=0.9.4`, `espeakng-loader`). Zero conflicts in Python 3.10–3.13. | **Yes** (`tokens[i].start_ts`, `end_ts`) directly aligned to audio! | <1.0 GB RAM | Fast CPU + MPS fallback; already cached locally | **PRIMARY DEFAULT (Integrated + Enhanced)** |
| **`resemble-ai/chatterbox`** (`chatterbox-tts==0.1.7`) | **MIT** | 350M Turbo / 500M Standard (~1.5–2.5 GB weights) | **Conflicts with Kokoro venv**: hard-pins `torch==2.6.0`, `torchaudio==2.6.0`, `transformers==5.2.0`, `diffusers==0.29.0`, `numpy<2.0` (on Py<3.13), `gradio==6.8.0`, and `resemble-perth` git dependency (adds mandatory perceptual audio watermarking). | **No** (requires secondary ASR aligner such as `faster-whisper` for lip-sync) | 6–10 GB unified memory / VRAM | Works via PyTorch MPS, substantially slower per line | **Optional external-venv adapter only** (not bundled by default) |
| **`QwenLM/Qwen3-TTS`** (`qwen-tts==0.1.1`) | **Apache-2.0** | 0.6B (~2.5 GB w/ tokenizer) or 1.7B (~4.6 GB w/ tokenizer) | **Conflicts with Kokoro venv**: hard-pins `transformers==4.57.3`, `accelerate==1.12.0`, plus pulls `gradio`, `librosa`, `onnxruntime`, and requires system `sox` binary (not installed by default on macOS). | **No** (requires secondary ASR aligner for lip-sync) | 3–8 GB RAM/VRAM (4.6 GB disk download exceeds tight disk budgets) | Works via MPS `float32` or community MLX ports; slower than Kokoro | **Optional external-venv adapter only** (not bundled by default) |

## 2. Why Kokoro-82M Remains the Default Engine

1. **Native word-level timestamps**: Blox Studio's lip-sync (`viseme(t)` in `compile.py`) and optional captions depend on accurate `[word, start_s, end_s]` timings. Kokoro emits word timestamps directly alongside synthesis without running a second Whisper pass.
2. **Resource safety**: On a 16 GB Apple Silicon host running Blender 5.3 EEVEE alongside Python synthesis, Kokoro's <1 GB RAM footprint and ~327 MB cached weights protect both RAM and disk space.
3. **Zero paid APIs & permissive licensing**: Apache-2.0 license, offline-capable once cached, zero ElevenLabs/API keys.
4. **Rich multi-character US/UK voice palette**: Distinct American voices (`af_heart`, `af_bella`, `af_nova`, `af_sarah`, `af_sky`, `am_michael`, `am_puck`, `am_fenrir`, `am_adam`, `am_eric`, `am_liam`) and British voices (`bf_emma`, `bf_isabella`, `bm_george`, `bm_fable`).

## 3. Enhancements Implemented Over Upstream `voice.py`

- **Per-line LUFS loudness leveling**: Each character's voice clip is individually normalized to `-16 LUFS` before assembly so distinct speakers (e.g., `af_heart` and `am_puck`) match cleanly in perceived loudness.
- **Leading/trailing silence trimming**: Trims excess TTS head/tail silence while shifting word timestamps accurately, eliminating sluggish pauses between dialogue lines.
- **Configurable pacing (`pad_in`, `pad_out`, `voice_speed`)**: Tighter dialogue defaults (`pad_in=0.04`, `pad_out=0.10`) eliminate dead air while keeping natural cadence.
- **Explicit `repo_id='hexgrad/Kokoro-82M'` & local cache reuse**: Prevents redundant downloads and silences upstream HuggingFace deprecation warnings.
- **Pluggable adapter interface (`scripts/voice_adapters.py`)**:
  - `kokoro` (default, built-in)
  - `custom` (user-supplied `vo.wav` + `words.json`, preserving any language/recording)
  - `external-cmd` / optional `chatterbox` or `qwen3-tts` external-venv command hooks + optional `faster-whisper` alignment if a user opts into those models on a workstation with sufficient disk/VRAM.

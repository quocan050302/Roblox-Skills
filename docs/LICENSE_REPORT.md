# License, Compliance & Attribution Report (`ROBLOX-SKILL-01`)

## 1. Core Codebase & Skill License

| Component | Source / Author | Commit / Version | License | Commercial Use | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Upstream Engine (`beta-version-blox-studio`)** | BetaVersionHQ (`ezpeezee`) | `7142ea3a5b8daee3df8248a491de429b4decbf12` | **MIT License** | Permitted | Original copyright & MIT notice preserved verbatim in `LICENSE.md`. |
| **Antigravity Skill Adaptations & Enhancements** | `roblox-animation` skill (`scripts/`, `anim_fx.py`, `references/`) | v1.0 (`ROBLOX-SKILL-01`) | **MIT License** | Permitted | Compatible derivative of MIT upstream; `LICENSE.md` and `NOTICE.md` bundled in both installation and ZIP. |

## 2. Bundled Third-Party Assets (`kit/assets/`)

| Asset | Source | License | Restrictions / Attribution |
| :--- | :--- | :--- | :--- |
| **15 PBR Texture Sets** (`kit/assets/textures/*`) | Poly Haven (`polyhaven.com`) | **CC0 1.0 Public Domain** | No attribution required; preserved in `NOTICE.md`. |
| **Caption Font** (`kit/assets/brand/fonts/LilitaOne-Regular.ttf`) | Google Fonts / Juan Montoreano | **SIL Open Font License 1.1** | Free to bundle & use in video; cannot be sold standalone. Preserved in `NOTICE.md`. |
| **Brand Artwork** (`kit/assets/brand/bv-*.png`, `brand_posters_atlas.png`) | Beta Version | **Trademark (not covered by MIT)** | `NOTICE.md` explicitly states: *"The Beta Version name, wordmark and mark are trademarks of Beta Version; the MIT grant covers the code, not the brand."* Consequently, `roblox-animation` sets `branding=False` by default for user videos and exposes `--branding` strictly as opt-in for reproducing upstream demos. |
| **Blocky Character Geometry** (`chars.py`) | Original procedural Blender code | **MIT License** | Not affiliated with or endorsed by Roblox Corporation (`"Roblox"` is a trademark of Roblox Corporation). |
| **Procedural Music & SFX** (`post.py`) | Synthesized mathematically via NumPy/SciPy | **MIT License (Original DSP)** | Zero external copyrighted audio samples or ripped tracks. |

## 3. Runtime & Voice Dependencies

| Dependency | Version / Repo | License | Verification Status |
| :--- | :--- | :--- | :--- |
| **Blender** | 5.3.0 (`blender.org`) | **GPL-3.0-or-later** | Invoked as external CLI subprocess (`blender -b`); not statically linked into MIT scripts. |
| **FFmpeg / FFprobe** | 6.0 (Homebrew) | **LGPL / GPL (external CLI)** | Invoked as external CLI subprocess. |
| **Kokoro TTS (`hexgrad/kokoro`)** | `0.9.4` + `hexgrad/Kokoro-82M` | **Apache-2.0** | Installed in isolated `.venv`; weights reused from `~/.cache/huggingface/hub/`. |
| **Misaki (`misaki[en]`)** | `0.9.4` | **Apache-2.0** | Installed in isolated `.venv`. |
| **espeakng-loader** | `0.2.4` | **MIT** (wraps eSpeak NG **GPL-3.0** dynamic library) | Installed as dependency of `misaki[en]`; dynamically loaded at runtime. |
| **spaCy + `en_core_web_sm`** | `3.8.18` / `3.8.0` | **MIT** | Installed in isolated `.venv` (pinned in `requirements-voice.txt`). |
| **PyTorch** | `2.15.0` | **BSD-3-Clause** | Installed in isolated `.venv`. |
| **NumPy / SciPy / Pillow / SoundFile** | `2.5.5` / `1.18.1` / `13.0.0` / `0.14.0` | **BSD-3-Clause / MIT-CMU** | Installed in isolated `.venv`. |

## 4. Evaluated Optional Voice Candidates (Not Bundled by Default)

| Candidate | Repo / Version | License | Why Not Bundled by Default |
| :--- | :--- | :--- | :--- |
| **Chatterbox TTS** | `resemble-ai/chatterbox` (`0.1.7`) | **MIT** (depends on `resemble-perth` watermarker) | Dependency conflicts with `kokoro`/`torch 2.15`/`transformers 5.24`/`numpy 2.x`; 6–10 GB RAM/VRAM; ~1.5–2.5 GB weights; no native word timestamps. Supported only via user-configured external-venv adapter (`--voice-backend external`). |
| **Qwen3-TTS** | `QwenLM/Qwen3-TTS` (`0.1.1`) | **Apache-2.0** | Conflicts with `transformers 5.24` (pins `4.57.3`); requires missing system `sox` binary; 2.5–4.6 GB weights risk exhausting host disk space; no native word timestamps. Supported only via user-configured external-venv adapter. |

## 5. Prohibited Items Confirmation

- **Paid APIs / ElevenLabs**: None used, none required, none configured.
- **Private Credentials / API Keys**: Zero secrets stored in the skill directory or `roblox-animation.zip`.
- **Large Model Weights in ZIP**: Excluded (`.venv/` and HuggingFace caches are omitted from `roblox-animation.zip`; Kokoro weights are downloaded once on demand from HuggingFace or reused from local cache).

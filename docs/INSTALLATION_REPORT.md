# Global Skill Installation & Discovery Report (`ROBLOX-SKILL-01`)

## 1. Detected Official Antigravity Global Skill Directory

Per Antigravity's built-in customization documentation (`~/.gemini/antigravity/builtin/skills/agy-customizations/SKILL.md` and `docs/skills.md`), the official machine-local global customization root is **`~/.gemini/config/`**, with global skills discovered at:

- **Installed Skill Path**: `/Users/macbook/.gemini/config/skills/roblox-animation`
- **Main Skill Manifest**: `/Users/macbook/.gemini/config/skills/roblox-animation/SKILL.md`
- **Isolated Python Environment**: `/Users/macbook/.gemini/config/skills/roblox-animation/.venv` (CPython 3.12.14 provisioned via `uv`)

### Coexistence & Non-Interference Verification
Before installation, an unrelated third-party/Codex-format skill existed at `/Users/macbook/.agents/skills/roblox-animation` (containing `agents/openai.yaml`). Per project isolation requirements:
- **Existing global skills untouched**: `/Users/macbook/.agents/skills/roblox-animation/SKILL.md` SHA-256 unchanged (`d16c5934692020e78ca730de3e2f98bfe048ef2e20a4cfa02508129597268263`).
- **MCP configuration untouched**: `/Users/macbook/.gemini/config/mcp_config.json` SHA-256 unchanged (`c5e5698d7cb03a6d2b2ba1740a2d276465ee2083ac115a43ca360ffca5ffd058`).
- **Independent from other projects**: No files imported from, linked to, or shared with `Roblox-Cinematic-Studio` or any other animation workspace.

## 2. Live Antigravity Skill Discovery Verification

A fresh Antigravity subagent session (`conversationId: 958b2028-72cf-4d67-956c-f349073b5ad4`) was launched after installation to verify live discovery:
- **Discovered Path in `<skills>`**: `/Users/macbook/.gemini/config/skills/roblox-animation/SKILL.md`
- **Priority / Deduplication**: Antigravity resolved our official `~/.gemini/config/skills/roblox-animation` skill with zero duplicate entries.
- **Manifest Validation**: YAML frontmatter (`name: roblox-animation`, `description`) parsed cleanly; all progressive-disclosure links (`./references/WORKFLOW.md`, `./references/API.md`, `./references/VOICE_MODELS.md`) and scripts (`install.sh`, `scripts/doctor.py`, `scripts/run.py`, `scripts/verify.py`, `scripts/voice_adapters.py`) verified present and executable.

## 3. Installed Directory Layout

```text
/Users/macbook/.gemini/config/skills/roblox-animation/
├── SKILL.md                     # Antigravity skill manifest & runbook
├── README.md                    # Portable install & usage guide
├── LICENSE.md                   # Upstream MIT license
├── NOTICE.md                    # CC0 / SIL OFL / trademark notices
├── install.sh                   # Portable uv/venv installer
├── requirements.txt             # numpy, scipy, pillow
├── requirements-voice.txt       # kokoro>=0.9.4, soundfile, en-core-web-sm==3.8.0
├── references/
│   ├── API.md                   # Complete Shot API ([ORIGINAL] vs [ENHANCED])
│   ├── WORKFLOW.md              # Antigravity staging, pacing, resume & QA guide
│   └── VOICE_MODELS.md          # Kokoro vs Chatterbox vs Qwen3-TTS audit
├── scripts/
│   ├── doctor.py                # Cross-platform environment & RAM/disk preflight
│   ├── run.py                   # Antigravity runner (9:16 & 16:9, resume, no-captions default)
│   ├── verify.py                # Strict ffprobe / LUFS / frame / motion verifier
│   └── voice_adapters.py        # Enhanced Kokoro + custom + external voice hooks
├── kit/                         # Preserved + enhanced Blox Studio Blender engine & CC0 assets
│   └── blox/                    # chars.py, compile.py, anim_fx.py, sets.py, places.py, places_built.py, props.py, render_par.py, voice.py, post.py
└── .venv/                       # Isolated Python 3.12 runtime (excluded from distributable ZIP)
```

## 4. Environment Preflight (`doctor.py` Actual Output)

```text
[doctor] Status: PASS
[doctor] OS: Darwin 23.4.0 (arm64) | Python: 3.12.14 (/Users/macbook/.gemini/config/skills/roblox-animation/.venv/bin/python)
[doctor] Blender: Blender 5.3.0 (/opt/homebrew/bin/blender)
[doctor] FFmpeg: ffmpeg version 6.0 | FFprobe: True
[doctor] Kokoro cached: True (~/.cache/huggingface/hub/models--hexgrad--Kokoro-82M) | MPS: True | CUDA: False
[doctor] Packages: numpy 2.5.5, scipy 1.18.1, PIL 13.0.0, kokoro 0.9.4, soundfile 0.14.0, torch 2.15.0, spacy 3.8.18, en_core_web_sm 3.8.0
```

## 5. Reinstallation from `roblox-animation.zip`

```bash
unzip roblox-animation.zip -d ~/.gemini/config/skills/
cd ~/.gemini/config/skills/roblox-animation
chmod +x install.sh scripts/*.py
./install.sh
```

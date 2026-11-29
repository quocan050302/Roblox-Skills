#!/bin/sh
# Codex Unified Adapter Wrapper — delegates to canonical `scripts/run.py`
# with clean production defaults matching Antigravity (captions OFF, branding OFF;
# opt-in via BLOX_CAPTIONS=1 / BLOX_BRANDING=1 or --captions / --branding).
set -eu
SKILL_ROOT=$(CDPATH= cd -L -- "$(dirname -- "$0")/.." && pwd -L)
export VIRTUAL_ENV="$SKILL_ROOT/runtime/venv"
export PATH="$VIRTUAL_ENV/bin:$PATH"
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"
export BLOX_PROCS="${BLOX_PROCS:-1}"
export BLOX_POST_PROCS="${BLOX_POST_PROCS:-2}"
export BLOX_CAPTIONS="${BLOX_CAPTIONS:-0}"
export BLOX_BRANDING="${BLOX_BRANDING:-0}"
export HF_HOME="${HF_HOME:-$SKILL_ROOT/runtime/huggingface}"

exec "$SKILL_ROOT/runtime/venv/bin/python" "$SKILL_ROOT/scripts/run.py" "$@"

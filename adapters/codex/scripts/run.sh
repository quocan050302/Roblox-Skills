#!/bin/sh
set -eu
SKILL_ROOT=$(CDPATH= cd -L -- "$(dirname -- "$0")/.." && pwd -L)
export VIRTUAL_ENV="$SKILL_ROOT/runtime/venv"
export PATH="$VIRTUAL_ENV/bin:$PATH"
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"
export BLOX_PROCS="${BLOX_PROCS:-1}"
export BLOX_POST_PROCS="${BLOX_POST_PROCS:-2}"
export BLOX_CAPTIONS="${BLOX_CAPTIONS:-1}"
export BLOX_BRANDING="${BLOX_BRANDING:-1}"
export HF_HOME="${HF_HOME:-$SKILL_ROOT/runtime/huggingface}"

"$SKILL_ROOT/runtime/venv/bin/python" "$SKILL_ROOT/scripts/engine_info.py"
exec "$SKILL_ROOT/runtime/venv/bin/python" "$SKILL_ROOT/assets/studio/kit/run.py" "$@"

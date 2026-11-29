#!/bin/sh
# Recreate Python runtime without modifying any MCP or existing skill config.
set -eu
SKILL_ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
if [ ! -x "$SKILL_ROOT/runtime/venv/bin/python" ]; then
    "${BLOX_PYTHON:-python3}" -m venv "$SKILL_ROOT/runtime/venv"
fi
"$SKILL_ROOT/runtime/venv/bin/python" -m ensurepip --upgrade
"$SKILL_ROOT/runtime/venv/bin/python" -m pip install -r "$SKILL_ROOT/runtime/requirements-lock.txt"
exec "$SKILL_ROOT/runtime/venv/bin/python" "$SKILL_ROOT/scripts/doctor.py"

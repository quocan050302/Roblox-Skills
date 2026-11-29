#!/usr/bin/env bash
set -euo pipefail

SKILL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${SKILL_DIR}/.venv"
WITH_VOICE=1

for arg in "$@"; do
  case "$arg" in
    --no-voice) WITH_VOICE=0 ;;
    --help|-h)
      echo "Usage: ./install.sh [--no-voice]"
      echo "Installs isolated Python dependencies for the roblox-animation Antigravity skill."
      exit 0
      ;;
  esac
done

echo "[roblox-animation] Skill directory: ${SKILL_DIR}"

if command -v uv >/dev/null 2>&1; then
  echo "[roblox-animation] Using uv to provision Python 3.12 virtualenv..."
  uv venv --python 3.12 "${VENV_DIR}"
  if [ "${WITH_VOICE}" -eq 1 ]; then
    uv pip install --python "${VENV_DIR}/bin/python" \
      -r "${SKILL_DIR}/requirements.txt" \
      -r "${SKILL_DIR}/requirements-voice.txt"
  else
    uv pip install --python "${VENV_DIR}/bin/python" -r "${SKILL_DIR}/requirements.txt"
  fi
else
  PY="${PYTHON:-python3}"
  echo "[roblox-animation] uv not found; falling back to ${PY} -m venv..."
  "${PY}" -m venv "${VENV_DIR}"
  "${VENV_DIR}/bin/python" -m pip install --upgrade pip
  if [ "${WITH_VOICE}" -eq 1 ]; then
    "${VENV_DIR}/bin/python" -m pip install \
      -r "${SKILL_DIR}/requirements.txt" \
      -r "${SKILL_DIR}/requirements-voice.txt"
  else
    "${VENV_DIR}/bin/python" -m pip install -r "${SKILL_DIR}/requirements.txt"
  fi
fi

echo "[roblox-animation] Running environment preflight (doctor.py)..."
"${VENV_DIR}/bin/python" "${SKILL_DIR}/scripts/doctor.py"

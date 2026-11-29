#!/usr/bin/env bash
# Portable helper to wire or inspect Unified Engine symlinks for Antigravity and Codex.
# Never modifies unrelated skills, MCP configs, or deletes existing backups.
set -euo pipefail

REPO_ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
RUNTIME_ROOT="${BLOX_RUNTIME_ROOT:-$HOME/.local/share/roblox-animation-runtime}"
ANTI_TARGET="$HOME/.gemini/config/skills/roblox-animation"
CODEX_TARGET="$HOME/.agents/skills/roblox-animation"

usage() {
  echo "Usage: $0 [status|link]"
  exit 1
}

cmd="${1:-status}"

show_status() {
  echo "Repo SSOT:      $REPO_ROOT"
  echo "Runtime root:   $RUNTIME_ROOT"
  for p in "$ANTI_TARGET" "$CODEX_TARGET" "$REPO_ROOT/adapters/antigravity/.venv" "$REPO_ROOT/adapters/codex/runtime"; do
    if [ -L "$p" ]; then
      echo "SYMLINK  $p -> $(readlink "$p")"
    elif [ -e "$p" ]; then
      echo "DIR/FILE $p"
    else
      echo "MISSING  $p"
    fi
  done
}

do_link() {
  mkdir -p "$HOME/.gemini/config/skills" "$HOME/.agents/skills" "$RUNTIME_ROOT"

  if [ -d "$RUNTIME_ROOT/antigravity-venv" ]; then
    ln -sfn "$RUNTIME_ROOT/antigravity-venv" "$REPO_ROOT/adapters/antigravity/.venv"
  fi
  if [ -d "$RUNTIME_ROOT/codex-runtime" ]; then
    ln -sfn "$RUNTIME_ROOT/codex-runtime" "$REPO_ROOT/adapters/codex/runtime"
  fi

  if [ -e "$ANTI_TARGET" ] && [ ! -L "$ANTI_TARGET" ]; then
    echo "Refusing to overwrite non-symlink directory: $ANTI_TARGET (back it up first)" >&2
    exit 1
  fi
  if [ -e "$CODEX_TARGET" ] && [ ! -L "$CODEX_TARGET" ]; then
    echo "Refusing to overwrite non-symlink directory: $CODEX_TARGET (back it up first)" >&2
    exit 1
  fi

  ln -sfn "$REPO_ROOT/adapters/antigravity" "$ANTI_TARGET"
  ln -sfn "$REPO_ROOT/adapters/codex" "$CODEX_TARGET"
  show_status
}

case "$cmd" in
  status) show_status ;;
  link)   do_link ;;
  *)      usage ;;
esac

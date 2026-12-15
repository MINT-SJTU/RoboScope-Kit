#!/usr/bin/env bash
set -euo pipefail

# One-command setup for the HexaShell RoboDojo agentic Policy example.
# Installs HexaShell and its Python environment under ~/.roboscope/hexashell-env
# without requiring user-exported environment variables.

ROBOSCOPE_HOME="${ROBOSCOPE_HOME:-$HOME/.roboscope}"
ENV_DIR="${1:-$ROBOSCOPE_HOME/hexashell-env}"
REPO_DIR="$ROBOSCOPE_HOME/HexaShell"
HEXASHELL_REPO="${HEXASHELL_REPO:-https://github.com/HexaFuture/HexaShell.git}"
HEXASHELL_REF="${HEXASHELL_REF:-main}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
KIT_PKG="$(cd "$SCRIPT_DIR/../../packages/roboscope-kit" && pwd)"

mkdir -p "$ROBOSCOPE_HOME"

if [ ! -d "$REPO_DIR/.git" ]; then
  echo "[hexashell] cloning $HEXASHELL_REPO -> $REPO_DIR"
  git clone --depth 1 --branch "$HEXASHELL_REF" "$HEXASHELL_REPO" "$REPO_DIR"
else
  echo "[hexashell] using existing checkout at $REPO_DIR"
fi

if [ ! -x "$ENV_DIR/bin/python" ]; then
  echo "[hexashell] creating Python venv at $ENV_DIR"
  python3 -m venv "$ENV_DIR"
fi

"$ENV_DIR/bin/pip" install -q --upgrade pip
"$ENV_DIR/bin/pip" install -q \
  numpy opencv-python-headless pillow httpx PyYAML msgpack
"$ENV_DIR/bin/pip" install -q -e "$KIT_PKG"

echo "[hexashell] ready:"
echo "  python: $ENV_DIR/bin/python"
echo "  repo:   $REPO_DIR"

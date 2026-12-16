#!/usr/bin/env bash
# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0
#
# Install Fast-RUA (roboterax/Fast-RUA) and its rua_harness environment into ~/.roboscope.
set -euo pipefail

ROBOSCOPE_HOME="${HOME}/.roboscope"
REPO_DIR="${1:-${ROBOSCOPE_HOME}/Fast-RUA}"
ENV_DIR="${2:-${ROBOSCOPE_HOME}/fast-rua-env}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

FAST_RUA_URL="https://github.com/roboterax/Fast-RUA.git"
FAST_RUA_COMMIT="ff50c03655fc18ed111396f810a199d93b56a0b9"

if ! command -v uv >/dev/null 2>&1; then
  echo "uv is required (https://docs.astral.sh/uv/)" >&2
  exit 1
fi

mkdir -p "$(dirname "${REPO_DIR}")" "$(dirname "${ENV_DIR}")"
if [[ ! -d "${REPO_DIR}/.git" ]]; then
  git clone --no-checkout "${FAST_RUA_URL}" "${REPO_DIR}"
fi
if [[ ! -d "${REPO_DIR}/harness/src" ]]; then
  git -C "${REPO_DIR}" checkout --detach "${FAST_RUA_COMMIT}"
fi

if [[ ! -x "${ENV_DIR}/bin/python" ]]; then
  uv venv --python 3.11 --seed "${ENV_DIR}"
fi
PY="${ENV_DIR}/bin/python"

uv pip install --python "${PY}" \
  -e "${REPO_ROOT}/packages/roboscope-kit" \
  "numpy==1.26.4" "opencv-python-headless==4.11.0.86" "pillow>=10" \
  "httpx>=0.28" "PyYAML>=6" "msgpack>=1.0.8,<2"

PYTHONPATH="${REPO_DIR}/harness/src" "${PY}" - <<'PY'
import rua_harness
import rua_harness.runtime.episode
import rua_harness.xpl.session
import roboscope_kit  # noqa: F401
print(f"Fast-RUA rua_harness {getattr(rua_harness, '__version__', 'ok')} ready")
PY
echo "Done. Repo: ${REPO_DIR} | Python: ${PY}"

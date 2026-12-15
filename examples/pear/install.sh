#!/usr/bin/env bash
# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0
#
# Install the lightweight PEAR / TurboRUA Policy client environment into ~/.roboscope/pear-env.
set -euo pipefail

ROBOSCOPE_HOME="${HOME}/.roboscope"
ENV_DIR="${1:-${ROBOSCOPE_HOME}/pear-env}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

if ! command -v uv >/dev/null 2>&1; then
  echo "uv is required (https://docs.astral.sh/uv/)" >&2
  exit 1
fi

mkdir -p "$(dirname "${ENV_DIR}")"
if [[ ! -x "${ENV_DIR}/bin/python" ]]; then
  uv venv --python 3.11 --seed "${ENV_DIR}"
fi
PY="${ENV_DIR}/bin/python"

uv pip install --python "${PY}" \
  -e "${REPO_ROOT}/packages/roboscope-kit" \
  "numpy>=1.26,<3" "pillow>=10" "msgpack>=1.0.8,<2"

"${PY}" - <<'PY'
import numpy
import PIL
import roboscope_kit  # noqa: F401
print(f"PEAR / TurboRUA Kit policy environment ready (numpy {numpy.__version__}, Pillow {PIL.__version__})")
PY
echo "Done. Python: ${PY}"

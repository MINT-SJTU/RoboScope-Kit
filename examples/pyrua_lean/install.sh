#!/usr/bin/env bash
# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0
#
# Install PyRUA-Lean (main 264862317e), SAM3, and sam3.pt into ~/.roboscope.
set -euo pipefail

ROBOSCOPE_HOME="${HOME}/.roboscope"
ENV_DIR="${1:-${ROBOSCOPE_HOME}/pyrua-lean-env}"
MODEL_DIR="${2:-${ROBOSCOPE_HOME}/models/sam3}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

PYRUALEAN_REV="git+https://github.com/DAGroup-PKU/PyRUA-Lean.git@264862317e9957ae2f44c859acb7802142692b89"
SAM3_REV="git+https://github.com/RLinf/sam3.git@c1f6b1e83967c912f675d8975d437ccdc41e17d8"

if ! command -v uv >/dev/null 2>&1; then
  echo "uv is required (https://docs.astral.sh/uv/)" >&2
  exit 1
fi

mkdir -p "$(dirname "${ENV_DIR}")" "${MODEL_DIR}"
if [[ ! -x "${ENV_DIR}/bin/python" ]]; then
  uv venv --python 3.11 --seed "${ENV_DIR}"
fi
PY="${ENV_DIR}/bin/python"

uv pip install --python "${PY}" torch==2.6.0 torchvision==0.21.0 \
  --index-url https://download.pytorch.org/whl/cu124

CONSTRAINTS="$(mktemp)"
trap 'rm -f "${CONSTRAINTS}"' EXIT
cat > "${CONSTRAINTS}" <<'EOF'
torch==2.6.0
torchvision==0.21.0
numpy>=1.26,<2
opencv-python-headless<4.12
EOF

uv pip install --python "${PY}" -c "${CONSTRAINTS}" \
  -e "${REPO_ROOT}/packages/roboscope-kit" \
  "pyrualean @ ${PYRUALEAN_REV}" \
  "numpy>=1.26,<2" "pillow" "pyyaml>=6" "httpx>=0.27" "mcp>=1.8,<2" "uvicorn" \
  "sam3 @ ${SAM3_REV}" \
  "einops" "pycocotools" "psutil" "msgpack>=1.0.8,<2"

if [[ ! -s "${MODEL_DIR}/sam3.pt" ]]; then
  echo "Downloading sam3.pt into ${MODEL_DIR}/sam3.pt ..."
  uv pip install --python "${PY}" -q modelscope
  "${ENV_DIR}/bin/modelscope" download --model facebook/sam3 sam3.pt --local_dir "${MODEL_DIR}"
fi

"${PY}" - <<'PY'
import torch
from sam3.model.sam3_image_processor import Sam3Processor  # noqa: F401
from sam3.model_builder import build_sam3_image_model  # noqa: F401
import pyrualean.robots
import roboscope_kit  # noqa: F401

pyrualean.robots.get_adapter("robodojo_xpl_rgb").host_module()
print(f"PyRUA-Lean + SAM3 ready (torch {torch.__version__}, cuda={torch.cuda.is_available()})")
PY
echo "Done. Checkpoint: ${MODEL_DIR}/sam3.pt"

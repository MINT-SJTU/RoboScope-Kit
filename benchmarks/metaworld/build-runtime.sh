#!/usr/bin/env bash
set -Eeuo pipefail

# Build the MetaWorld MT50 benchmark environment under <install-dir>:
#
#   <install-dir>/
#     benchmark-manifest.json   this directory's manifest; runtime paths are relative to it
#     python/                   the uv-managed CPython 3.12 the environment runs on
#     env/                      venv with exactly runtime-requirements.txt
#     pip-freeze.txt            what env/ actually contains
#
# Usage: build-runtime.sh <install-dir>, with KIT_PYTHON naming a Python that has roboscope-kit
# (default: python3)
# Then:  roboscope eval metaworld <suite> --runtime <install-dir> ...
#
# The build verifies the frozen MT50(seed=42) train-task digest against the
# constant the kit's MetaWorld adapter asserts, so an environment whose task
# goals differ is rejected here rather than at evaluation time. Re-running the
# script on an existing <install-dir> reuses the venv and re-applies the lock.

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
[[ $# -eq 1 ]] || {
  echo "usage: $0 <install-dir>" >&2
  exit 2
}
install -d -m 0755 "$1"
INSTALL_DIR="$(cd -- "$1" && pwd -P)"

MANIFEST="${SCRIPT_DIR}/benchmark-manifest.json"
LOCK="${SCRIPT_DIR}/runtime-requirements.txt"
KIT_PYTHON="${KIT_PYTHON:-python3}"
PYTHON_INSTALL_DIR="${INSTALL_DIR}/python"
VENV="${INSTALL_DIR}/env"
PYTHON="${VENV}/bin/python"
PYTHON_VERSION="3.12"

if [[ "$(uname -s):$(uname -m)" != "Linux:x86_64" ]]; then
  echo "MetaWorld runtime builds require Linux x86_64" >&2
  exit 3
fi
if [[ ! -f "${MANIFEST}" || ! -f "${LOCK}" ]]; then
  echo "MetaWorld manifest or runtime lock is missing" >&2
  exit 3
fi
"${KIT_PYTHON}" -c 'import roboscope_kit' 2>/dev/null || {
  echo "KIT_PYTHON=${KIT_PYTHON} cannot import roboscope_kit; install roboscope-kit into it or set KIT_PYTHON" >&2
  exit 3
}
for pin in "metaworld==3.1.1" "mujoco==3.3.0" "gymnasium==" "numpy=="; do
  grep -q "^${pin}" "${LOCK}" || {
    echo "MetaWorld runtime lock must pin ${pin}" >&2
    exit 3
  }
done
if ! command -v uv >/dev/null 2>&1; then
  echo "uv is required to build the MetaWorld runtime; install it with: python -m pip install uv" >&2
  exit 3
fi
UV_BIN="$(command -v uv)"
FROZEN_DIGEST="$(
  "${KIT_PYTHON}" -c 'from roboscope_kit.runtime.benchmarks.metaworld.instructions import FROZEN_MT50_TASKS_SHA256; print(FROZEN_MT50_TASKS_SHA256)'
)"
if [[ ! "${FROZEN_DIGEST}" =~ ^[0-9a-f]{64}$ ]]; then
  echo "Unable to read the frozen MT50 train-task digest from roboscope_kit in ${KIT_PYTHON}" >&2
  exit 3
fi

# Keep the interpreter inside <install-dir> so the environment does not depend
# on the user's uv cache.
export UV_PYTHON_INSTALL_DIR="${PYTHON_INSTALL_DIR}"
export UV_PYTHON_INSTALL_BIN=0
"${UV_BIN}" python install --managed-python --no-progress "${PYTHON_VERSION}" || {
  echo "uv could not install CPython ${PYTHON_VERSION} (found $("${UV_BIN}" --version)). If it does not know the option or the version above, update it with: uv self update (or: python -m pip install --upgrade uv)" >&2
  exit 3
}
if [[ ! -x "${PYTHON}" ]]; then
  "${UV_BIN}" venv \
    --python "${PYTHON_VERSION}" \
    --managed-python \
    --no-python-downloads \
    --relocatable \
    "${VENV}"
fi
"${UV_BIN}" pip install \
  --python "${PYTHON}" \
  --no-progress \
  --requirements "${LOCK}"
"${UV_BIN}" pip freeze --python "${PYTHON}" > "${INSTALL_DIR}/pip-freeze.txt"

env -u PYTHONPATH PYTHONDONTWRITEBYTECODE=1 "${PYTHON}" -I - "${FROZEN_DIGEST}" <<'PY'
import hashlib
import sys
from collections import defaultdict
from importlib.metadata import version

import metaworld
from metaworld.env_dict import ALL_V3_ENVIRONMENTS

expected = sys.argv[1]
for distribution, locked in (
    ("metaworld", "3.1.1"),
    ("mujoco", "3.3.0"),
    ("gymnasium", "1.1.1"),
    ("numpy", "2.1.3"),
    ("scipy", "1.14.1"),
    ("pillow", "11.0.0"),
):
    actual = version(distribution)
    if actual != locked:
        raise SystemExit(f"MetaWorld runtime {distribution} is {actual}, expected {locked}")

tasks = list(metaworld.MT50(seed=42).train_tasks)
grouped: dict[str, list] = defaultdict(list)
for task in tasks:
    grouped[task.env_name].append(task)
if len(tasks) != 2500 or len(grouped) != 50 or any(len(v) != 50 for v in grouped.values()):
    raise SystemExit("MT50(seed=42) did not generate 50 tasks x 50 training goals")
if set(grouped) != set(ALL_V3_ENVIRONMENTS):
    raise SystemExit("MT50(seed=42) does not cover the Farama task list")

digest = hashlib.sha256()
for task in tasks:
    digest.update(task.env_name.encode("utf-8"))
    digest.update(b"\0")
    digest.update(task.data)
    digest.update(b"\0")
actual_digest = digest.hexdigest()
if actual_digest != expected:
    raise SystemExit(
        f"MT50(seed=42) train-task digest {actual_digest} does not match the committed {expected}"
    )
print(f"MT50(seed=42) train-task digest verified: {actual_digest}")
PY

install -m 0644 "${MANIFEST}" "${INSTALL_DIR}/benchmark-manifest.json"
echo "Built MetaWorld MT50 in ${INSTALL_DIR}"
echo "Frozen MT50 train-task digest: ${FROZEN_DIGEST}"

# The kit runs its own import check against the installed manifest.
rm -rf -- "${INSTALL_DIR}/self-test"
"${KIT_PYTHON}" -m roboscope_kit check metaworld "${INSTALL_DIR}" \
  --output-dir "${INSTALL_DIR}/self-test"

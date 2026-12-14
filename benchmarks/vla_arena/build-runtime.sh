#!/usr/bin/env bash
set -Eeuo pipefail

# Build the VLA-Arena benchmark environment under <install-dir>:
#
#   <install-dir>/
#     benchmark-manifest.json   this directory's manifest; runtime paths are relative to it
#     env/                      conda prefix: CPython 3.11.18 with runtime-requirements.txt
#     VLA-Arena/                PKU-Alignment/VLA-Arena at SOURCE_REF (Apache-2.0)
#     self-test/                output of `roboscope check vla_arena`
#
# Usage: build-runtime.sh <install-dir>
# Then:  roboscope eval vla_arena <suite> --runtime <install-dir> ...
#
# Optional inputs:
#   VLA_ARENA_URL   mirror of PKU-Alignment/VLA-Arena serving SOURCE_REF
#   KIT_PYTHON      Python 3.11+ importing roboscope_kit (default: python3)

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
[[ $# -eq 1 ]] || {
  echo "usage: $0 <install-dir>" >&2
  exit 2
}
install -d -m 0755 "$1"
INSTALL_DIR="$(cd -- "$1" && pwd -P)"

MANIFEST="${SCRIPT_DIR}/benchmark-manifest.json"
CONDA_SPECS="${SCRIPT_DIR}/conda-specs.txt"
LOCK="${SCRIPT_DIR}/runtime-requirements.txt"
ENV_PREFIX="${INSTALL_DIR}/env"
ENV_PYTHON="${ENV_PREFIX}/bin/python"
SOURCE_ROOT="${INSTALL_DIR}/VLA-Arena"
SOURCE_URL="${VLA_ARENA_URL:-https://github.com/PKU-Alignment/VLA-Arena}"
SOURCE_REF="babe582ebffc82b979b77964a7e56417d02f63a4"
TORCH_INDEX_URL="${ROBOSCOPE_PYTORCH_INDEX_BASE:-https://download.pytorch.org/whl}/cpu"
KIT_PYTHON="${KIT_PYTHON:-python3}"

fail() {
  echo "$1" >&2
  exit "${2:-3}"
}

[[ "$(uname -s):$(uname -m)" == "Linux:x86_64" ]] || fail "VLA-Arena runtime builds require Linux x86_64"
for required in "${MANIFEST}" "${CONDA_SPECS}" "${LOCK}"; do
  [[ -f "${required}" ]] || fail "VLA-Arena build input is missing: ${required}"
done
grep -q '^python-3\.11\.18-' "${CONDA_SPECS}" || fail "VLA-Arena conda specs must pin CPython 3.11.18"
for pin in "robosuite==1.5.1" "numpy==1.26.4" "mujoco==" "torch=="; do
  grep -q "^${pin}" "${LOCK}" || fail "VLA-Arena runtime lock must pin ${pin}"
done
"${KIT_PYTHON}" -c 'import roboscope_kit' 2>/dev/null ||
  fail "KIT_PYTHON=${KIT_PYTHON} cannot import roboscope_kit; install roboscope-kit into it or set KIT_PYTHON"
CONDA_BIN="$(command -v conda || command -v micromamba || true)"
[[ -n "${CONDA_BIN}" ]] || fail "conda or micromamba is required to build the VLA-Arena runtime"

export PIP_CONFIG_FILE=/dev/null

STAGING="$(mktemp -d "${INSTALL_DIR}/.build.XXXXXX")"
trap 'rm -rf -- "${STAGING}"' EXIT

if [[ -d "${SOURCE_ROOT}" ]]; then
  ACTUAL_REF="$(git -C "${SOURCE_ROOT}" rev-parse HEAD)"
  [[ "${ACTUAL_REF}" == "${SOURCE_REF}" ]] ||
    fail "${SOURCE_ROOT} is at ${ACTUAL_REF}, expected ${SOURCE_REF}; remove it to rebuild" 4
else
  git init --quiet "${STAGING}/VLA-Arena"
  git -C "${STAGING}/VLA-Arena" fetch --quiet --depth 1 "${SOURCE_URL}" "${SOURCE_REF}"
  git -C "${STAGING}/VLA-Arena" checkout --quiet --detach FETCH_HEAD
  mv -- "${STAGING}/VLA-Arena" "${SOURCE_ROOT}"
fi

for relative in LICENSE pyproject.toml vla_arena/vla_arena/__init__.py \
  vla_arena/vla_arena/benchmark/vla_arena_suite_task_map.py \
  vla_arena/vla_arena/bddl_files vla_arena/vla_arena/init_files; do
  [[ -e "${SOURCE_ROOT}/${relative}" ]] || fail "VLA-Arena source tree is missing ${relative}" 5
done

CONDA_PACKAGES=()
while IFS= read -r line; do
  [[ -z "${line}" || "${line}" == \#* ]] && continue
  [[ "${line}" =~ ^(.*)-([0-9][^-]*)-([^-]+)$ ]] || fail "unparsable conda spec: ${line}"
  CONDA_PACKAGES+=("${BASH_REMATCH[1]}=${BASH_REMATCH[2]}=${BASH_REMATCH[3]}")
done <"${CONDA_SPECS}"
if [[ ! -x "${ENV_PYTHON}" ]]; then
  "${CONDA_BIN}" create --yes --quiet -c conda-forge --override-channels --prefix "${ENV_PREFIX}" \
    "${CONDA_PACKAGES[@]}"
fi

PYTHONNOUSERSITE=1 "${ENV_PYTHON}" -m pip install --no-cache-dir \
  --extra-index-url "${TORCH_INDEX_URL}" --requirement "${LOCK}"
PYTHONNOUSERSITE=1 "${ENV_PYTHON}" -m pip install --no-cache-dir --no-deps "${SOURCE_ROOT}"

env -u PYTHONPATH PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 "${ENV_PYTHON}" -I - <<'PY'
import sys
from importlib.metadata import version

import bddl
import mujoco
import robosuite
import torch

if sys.version_info[:3] != (3, 11, 18):
    raise SystemExit(f"VLA-Arena runtime is Python {sys.version.split()[0]}, expected 3.11.18")
for distribution, expected in (
    ("robosuite", "1.5.1"),
    ("numpy", "1.26.4"),
    ("torch", "2.5.1+cpu"),
):
    actual = version(distribution)
    if actual != expected:
        raise SystemExit(f"VLA-Arena runtime {distribution} is {actual}, expected {expected}")
print("VLA-Arena runtime imports passed")
PY

cp -- "${MANIFEST}" "${INSTALL_DIR}/benchmark-manifest.json"
"${KIT_PYTHON}" -m roboscope_kit check vla_arena "${INSTALL_DIR}" --output-dir "${INSTALL_DIR}/self-test"

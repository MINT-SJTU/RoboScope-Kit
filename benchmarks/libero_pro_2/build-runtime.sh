#!/usr/bin/env bash
set -Eeuo pipefail

# Build the LIBERO-Pro2.0 benchmark environment under <install-dir>:
#
#   <install-dir>/
#     benchmark-manifest.json   this directory's manifest; runtime paths are relative to it
#     env/                      conda prefix: CPython 3.11.18 with exactly runtime-requirements.txt
#     LIBERO-Pro2.0/            LIBERO-Pro-Team/LIBERO-Pro2.0 at SOURCE_REF with its Git LFS assets: the
#                               simulator (simulator-source/), the 1,688 BDDL task definitions and the
#                               task manifest and split (assets/), and the upstream evaluation service
#     config/config.yaml        LIBERO path config written by the kit
#     self-test/                output of the `roboscope check`
#
# Usage: build-runtime.sh <install-dir>
# Then:  roboscope eval libero_pro_2 <suite> --runtime <install-dir> ...
#
# Requires Linux x86_64, conda or micromamba, git, curl, network access, about 4 GB of disk, and
# KIT_PYTHON (default python3): a Python 3.11+ that imports roboscope_kit, used to write and check the
# LIBERO config. Optional inputs:
#   LIBERO_PRO_2_URL      a mirror of the LIBERO-Pro2.0 repository; it must serve SOURCE_REF
#   LIBERO_PRO_2_LFS_URL  a mirror of its Git LFS objects: <url>/<path> must serve every path of
#                         lfs-files.sha256; the checksums still apply
#
# Re-running on an existing <install-dir> keeps the checkout (it must be at SOURCE_REF) and the
# environment, re-checks every LFS object and BDDL file, and re-applies the lock. The conda prefix and
# config.yaml record absolute paths, so do not move <install-dir>.
#
# Pins: SOURCE_REF is the head of upstream LIBERO-Pro2.0 main (2026-12-02). Upstream's reference
# simulator environment is Python 3.8.10 with MuJoCo 3.2.3 and robosuite 1.4.0
# (deploy/customer-conda/requirements-lock.txt); this runtime is CPython 3.11.18, the kit's minimum
# supported interpreter, with the kit's LIBERO-Pro lock: the same MuJoCo, robosuite and bddl, numpy
# 1.24.4 instead of 1.22.4 and torch 2.5.1+cpu, which only loads the initial states. The commit stores 76
# third-party perturbation meshes and textures as Git LFS pointers; they come from GitHub's LFS media
# endpoint for SOURCE_REF, each checked against lfs-files.sha256 (the pointers' own SHA-256 object ids).
# Every BDDL file is checked against the SHA-256 in the upstream task manifest, which the kit pins too.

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
LFS_FILES="${SCRIPT_DIR}/lfs-files.sha256"
ENV_PREFIX="${INSTALL_DIR}/env"
ENV_PYTHON="${ENV_PREFIX}/bin/python"
SOURCE_ROOT="${INSTALL_DIR}/LIBERO-Pro2.0"
SIMULATOR_ROOT="${SOURCE_ROOT}/simulator-source"
CONFIG_PATH="${INSTALL_DIR}/config/config.yaml"
SOURCE_REF="4e77e7649b9b946fe6e1c15603fc2e6b502da259"
GITHUB_BASE="${ROBOSCOPE_GITHUB_MIRROR:-https://github.com}"
GITHUB_BASE="${GITHUB_BASE%/}"
SOURCE_URL="${LIBERO_PRO_2_URL:-${GITHUB_BASE}/LIBERO-Pro-Team/LIBERO-Pro2.0}"
LFS_URL="${LIBERO_PRO_2_LFS_URL:-https://media.githubusercontent.com/media/LIBERO-Pro-Team/LIBERO-Pro2.0/${SOURCE_REF}}"
TASK_MANIFEST_SHA256="989f61c5d178c499ec582281ac69ffa7478edc036f6036e938e46d61982c90bf"
BENCHMARK_SPLIT_SHA256="ea28c26259f92692c51e2f64b62253bbc1a6427aa9bd7357fea9fae77bb62335"
TORCH_INDEX_URL="${ROBOSCOPE_PYTORCH_INDEX_BASE:-https://download.pytorch.org/whl}/cpu"
KIT_PYTHON="${KIT_PYTHON:-python3}"

fail() {
  echo "$1" >&2
  exit "${2:-3}"
}

[[ "$(uname -s):$(uname -m)" == "Linux:x86_64" ]] || fail "LIBERO-Pro2.0 runtime builds require Linux x86_64"
for required in "${MANIFEST}" "${CONDA_SPECS}" "${LOCK}" "${LFS_FILES}"; do
  [[ -f "${required}" ]] || fail "LIBERO-Pro2.0 build input is missing: ${required}"
done
grep -q '^python-3\.11\.18-' "${CONDA_SPECS}" || fail "LIBERO-Pro2.0 conda specs must pin CPython 3.11.18"
for pin in "bddl==1.0.1" "robosuite==1.4.0" "mujoco==3.2.3" "numpy==1.24.4" "torch=="; do
  grep -q "^${pin}" "${LOCK}" || fail "LIBERO-Pro2.0 runtime lock must pin ${pin}"
done
"${KIT_PYTHON}" -c 'import roboscope_kit' 2>/dev/null ||
  fail "KIT_PYTHON=${KIT_PYTHON} cannot import roboscope_kit; install roboscope-kit into it or set KIT_PYTHON"
CONDA_BIN="$(command -v conda || command -v micromamba || true)"
[[ -n "${CONDA_BIN}" ]] || fail "conda or micromamba is required to build the LIBERO-Pro2.0 runtime"

# A host pip configuration (GPU hosts often add an unreachable extra index) must
# not decide what a pinned runtime resolves to.
export PIP_CONFIG_FILE=/dev/null

STAGING="$(mktemp -d "${INSTALL_DIR}/.build.XXXXXX")"
trap 'rm -rf -- "${STAGING}"' EXIT

if [[ -d "${SOURCE_ROOT}" ]]; then
  ACTUAL_REF="$(git -C "${SOURCE_ROOT}" rev-parse HEAD)"
  [[ "${ACTUAL_REF}" == "${SOURCE_REF}" ]] ||
    fail "${SOURCE_ROOT} is at ${ACTUAL_REF}, expected ${SOURCE_REF}; remove it to rebuild" 4
else
  # The repository is about 1 GB with history; fetch only the pinned commit, and leave the LFS
  # pointers in place for the checked download below.
  git init --quiet "${STAGING}/LIBERO-Pro2.0"
  git -C "${STAGING}/LIBERO-Pro2.0" fetch --quiet --depth 1 "${SOURCE_URL}" "${SOURCE_REF}"
  GIT_LFS_SKIP_SMUDGE=1 git -C "${STAGING}/LIBERO-Pro2.0" -c filter.lfs.smudge= -c filter.lfs.process= \
    -c filter.lfs.required=false checkout --quiet --detach FETCH_HEAD
  mv -- "${STAGING}/LIBERO-Pro2.0" "${SOURCE_ROOT}"
fi
for relative in simulator-source/setup.py simulator-source/libero/libero/__init__.py \
  simulator-source/libero/libero/envs/env_wrapper.py simulator-source/libero/libero/init_files \
  assets/task_manifest.json assets/benchmark_split_v1.json; do
  [[ -e "${SOURCE_ROOT}/${relative}" ]] || fail "LIBERO-Pro2.0 source tree is missing ${relative}" 5
done
echo "${TASK_MANIFEST_SHA256}  ${SOURCE_ROOT}/assets/task_manifest.json" | sha256sum --check --quiet --strict ||
  fail "LIBERO-Pro2.0 assets/task_manifest.json does not match the frozen libero-pro-2-v1 manifest" 5
echo "${BENCHMARK_SPLIT_SHA256}  ${SOURCE_ROOT}/assets/benchmark_split_v1.json" | sha256sum --check --quiet --strict ||
  fail "LIBERO-Pro2.0 assets/benchmark_split_v1.json does not match the frozen libero-pro-2-v1 split" 5

# Replace every Git LFS pointer with its object. A file already in place is kept only if it matches
# its checksum; anything else is downloaded again for the pinned commit.
LFS_SUMS="${STAGING}/lfs-files.sha256"
grep -Ev '^(#|$)' "${LFS_FILES}" >"${LFS_SUMS}"
[[ "$(wc -l <"${LFS_SUMS}")" -eq 76 ]] || fail "lfs-files.sha256 must list 76 files"
while read -r digest relative; do
  [[ "${relative}" =~ ^simulator-source/libero/libero/assets/perturbation_assets/vendor/[A-Za-z0-9_./-]+\.(obj|png)$ &&
    "${relative}" != *..* ]] || fail "unexpected path in lfs-files.sha256: ${relative}"
  target="${SOURCE_ROOT}/${relative}"
  if [[ -f "${target}" ]] && [[ "$(sha256sum "${target}" | awk '{print $1}')" == "${digest}" ]]; then
    continue
  fi
  download="${STAGING}/lfs/${relative}"
  mkdir -p -- "${download%/*}"
  curl --fail --location --silent --show-error --retry 5 --retry-delay 5 --output "${download}" "${LFS_URL}/${relative}" ||
    fail "could not download LIBERO-Pro2.0 ${relative} from ${LFS_URL}; rerun to continue" 5
  [[ "$(sha256sum "${download}" | awk '{print $1}')" == "${digest}" ]] ||
    fail "LIBERO-Pro2.0 ${relative} does not match its Git LFS object (SHA-256 ${digest})" 5
  mv -f -- "${download}" "${target}"
done <"${LFS_SUMS}"
(cd -- "${SOURCE_ROOT}" && sha256sum --check --quiet --strict "${LFS_SUMS}") ||
  fail "LIBERO-Pro2.0 LFS objects do not match lfs-files.sha256" 5

# Every BDDL file must match the SHA-256 the pinned task manifest records for it (upstream hashes the
# text with LF line endings).
"${KIT_PYTHON}" - "${SOURCE_ROOT}/assets/task_manifest.json" <<'PY' || fail "LIBERO-Pro2.0 BDDL files do not match assets/task_manifest.json" 5
import hashlib
import json
import sys
from pathlib import Path

manifest = Path(sys.argv[1])
tasks = json.loads(manifest.read_text(encoding="utf-8"))["tasks"]
bad = []
for task in tasks:
    raw = (manifest.parent / task["bddl_path"]).read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    if hashlib.sha256(raw).hexdigest() != task["bddl_sha256"]:
        bad.append(task["bddl_path"])
if len(tasks) != 1688 or bad:
    raise SystemExit(f"{len(tasks)} tasks; mismatched BDDL files: {bad[:5]}")
print(f"LIBERO-Pro2.0 {len(tasks)} BDDL files match the task manifest")
PY

# conda-specs.txt keeps conda-meta's name-version-build spelling. conda accepts
# it but micromamba reads the whole string as a package name, so pass
# name=version=build. The build strings come from conda-forge.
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
# simulator-source/setup.py declares libero 0.1.0, which PyPI never published.
PYTHONNOUSERSITE=1 "${ENV_PYTHON}" -m pip install --no-cache-dir --no-deps "${SIMULATOR_ROOT}"
# --no-deps: the lock is a complete distribution set, so dependency resolution
# could only substitute versions. torch 2.5.1+cpu, which LIBERO uses to load the
# initial states, only exists on the PyTorch CPU index.
PYTHONNOUSERSITE=1 "${ENV_PYTHON}" -m pip install --no-cache-dir --no-deps \
  --extra-index-url "${TORCH_INDEX_URL}" --requirement "${LOCK}"

env -u PYTHONPATH PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 "${ENV_PYTHON}" -I - <<'PY'
import sys
from importlib.metadata import version

if sys.version_info[:3] != (3, 11, 18):
    raise SystemExit(f"LIBERO-Pro2.0 runtime is Python {sys.version.split()[0]}, expected 3.11.18")
for distribution, expected in (
    ("libero", "0.1.0"),
    ("bddl", "1.0.1"),
    ("robosuite", "1.4.0"),
    ("mujoco", "3.2.3"),
    ("numpy", "1.24.4"),
    ("torch", "2.5.1+cpu"),
):
    actual = version(distribution)
    if actual != expected:
        raise SystemExit(f"LIBERO-Pro2.0 runtime {distribution} is {actual}, expected {expected}")
print("LIBERO-Pro2.0 runtime distributions passed")
PY

# Write the LIBERO path config with the kit, then import LIBERO and the kit's worker in the runtime
# interpreter exactly as an evaluation worker does, and check both resolve to this install.
KIT_IMPORT_ROOT="$(
  "${KIT_PYTHON}" - "${CONFIG_PATH}" "${SIMULATOR_ROOT}" <<'PY'
import sys
from pathlib import Path

from roboscope_kit.runtime.benchmark.kit_path import kit_import_root
from roboscope_kit.runtime.benchmarks.libero.adapter import write_libero_config

write_libero_config(Path(sys.argv[1]), Path(sys.argv[2]))
print(kit_import_root())
PY
)"
# Every held-out base task must load its initial states, and the perturbation runtime must expose the
# hooks the kit's worker drives.
env -u PYTHONPATH \
  PYTHONPATH="${SIMULATOR_ROOT}:${KIT_IMPORT_ROOT}" \
  LIBERO_CONFIG_PATH="${CONFIG_PATH%/*}" \
  PYTHONDONTWRITEBYTECODE=1 \
  PYTHONNOUSERSITE=1 \
  "${ENV_PYTHON}" - "${CONFIG_PATH}" "${SIMULATOR_ROOT}" "${KIT_IMPORT_ROOT}" <<'PY'
import contextlib
import io
import sys
from pathlib import Path

from roboscope_kit.runtime.benchmarks.libero.adapter import validate_libero_runtime

validate_libero_runtime(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))

import roboscope_kit.runtime.benchmarks.libero_pro_2.worker  # noqa: F401
from libero.libero import benchmark
from libero.libero.envs.env_wrapper import ControlEnv
from roboscope_kit.runtime.benchmarks.libero_pro_2.protocol import INIT_STATE_ID, TEST_TASKS

for hook in ("set_perturbation_seed", "begin_perturbation_rollout", "get_perturbation_plan"):
    if not callable(getattr(ControlEnv, hook, None)):
        raise SystemExit(f"LIBERO-Pro2.0 simulator has no ControlEnv.{hook}")
suites = benchmark.get_benchmark_dict()
for name, task_ids in TEST_TASKS.items():
    with contextlib.redirect_stdout(io.StringIO()):
        suite = suites[name]()
        counts = [len(suite.get_task_init_states(task_id)) for task_id in task_ids]
    if min(counts) <= INIT_STATE_ID:
        raise SystemExit(f"LIBERO-Pro2.0 {name} tasks {task_ids} have {counts} initial states")
print("LIBERO-Pro2.0 config, kit worker imports, and held-out initial states passed")
PY

install -m 0644 "${MANIFEST}" "${INSTALL_DIR}/benchmark-manifest.json"
rm -rf -- "${INSTALL_DIR}/self-test"
"${KIT_PYTHON}" -m roboscope_kit check libero_pro_2 "${INSTALL_DIR}" \
  --output-dir "${INSTALL_DIR}/self-test"
echo "Built LIBERO-Pro2.0 ${SOURCE_REF} in ${INSTALL_DIR}"

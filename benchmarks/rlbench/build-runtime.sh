#!/usr/bin/env bash
set -Eeuo pipefail

# Build the RLBench runtime of the PerAct 18-task reproduction profile under <install-dir>:
#
#   <install-dir>/
#     benchmark-manifest.json   this directory's manifest; runtime paths are relative to it
#     coppeliasim/              CoppeliaSim Edu 4.1.0 (Ubuntu 20.04 build), from Coppelia Robotics
#     python/                   the uv-managed CPython 3.11 the environment runs on
#     env/                      venv: runtime-requirements.txt, PyRep, RLBench and YARR
#     src/                      PyRep, the PerAct RLBench and YARR forks, and PerAct, at pinned commits
#     peract-test/test/         PerAct's released RLBench test split (18 tasks x 25 episodes)
#     bin/Xvfb                  link to the host or bundled conda-forge Xvfb, used for headless rendering
#     pip-freeze.txt            what env/ actually contains
#     initial-scenes.json       every test episode's single-reset scene against its recorded one
#
# Usage: build-runtime.sh [--accept-licenses] <install-dir>
# Then:  roboscope eval rlbench peract_18 --runtime <install-dir> ...
#
# Licences. CoppeliaSim Edu is free only for educational entities (hobbyists, students,
# teachers, schools and universities) and non-commercial use; RLBench is licensed by Imperial
# College London for non-commercial, internal or academic research only, and the PerAct test
# set was generated with it. Passing --accept-licenses means that you have read both licences
# and accept them; the build records acceptance in <install-dir>/accepted-licenses.json so
# later rebuilds remember it. Without prior acceptance or --accept-licenses the build stops
# before downloading anything.
# Nothing licensed is committed to the repository: everything is downloaded from its
# official source and checked against the SHA-256 or commit pinned here.
#
# Host prerequisites: git, curl, sha256sum, tar with xz, and uv. If Xvfb is not on PATH (or
# set via XVFB), the build installs pinned xorg-xvfb-server and mesalib from conda-forge into
# <install-dir>/tools without root. CoppeliaSim renders the cameras with Mesa's llvmpipe on a
# private Xvfb display per worker (using the host client libGL/Mesa libraries); no GPU is used
# by the simulator.
# Set CONDARC to a mirror configuration when conda-forge is slow: the isolated HOME used for
# micromamba/conda below does not read your ~/.condarc. Explicit CONDARC is preserved.
#
# The test set is about 15 GB of zip files. Set RLBENCH_PERACT_TEST_ZIPS to a directory that
# already holds verified <task>.zip files to skip their download; otherwise they are
# downloaded into <install-dir>/downloads and removed after extraction. Re-running the script
# on an existing <install-dir> reuses what is already verified.

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
usage() {
  echo "usage: $0 [--accept-licenses] <install-dir>" >&2
  exit 2
}
ACCEPT_LICENSES=0
INSTALL_ARG=""
for arg in "$@"; do
  case "${arg}" in
    --accept-licenses) ACCEPT_LICENSES=1 ;;
    -*) usage ;;
    *)
      [[ -z "${INSTALL_ARG}" ]] || usage
      INSTALL_ARG="${arg}"
      ;;
  esac
done
[[ -n "${INSTALL_ARG}" ]] || usage
set -- "${INSTALL_ARG}"

if [[ "$(uname -s):$(uname -m)" != "Linux:x86_64" ]]; then
  echo "RLBench runtime builds require Linux x86_64" >&2
  exit 3
fi

MANIFEST="${SCRIPT_DIR}/benchmark-manifest.json"
LOCK="${SCRIPT_DIR}/runtime-requirements.txt"
TEST_SET_PINS="${SCRIPT_DIR}/peract-test-set.txt"
INITIAL_SCENE_PINS="${SCRIPT_DIR}/peract-initial-scenes.json"
PERACT_PATCH="${SCRIPT_DIR}/patches/peract-python311.patch"
for input in "${MANIFEST}" "${LOCK}" "${TEST_SET_PINS}" "${INITIAL_SCENE_PINS}" "${PERACT_PATCH}"; do
  [[ -f "${input}" ]] || {
    echo "RLBench build input is missing: ${input}" >&2
    exit 3
  }
done
for executable in git curl sha256sum tar xz; do
  command -v "${executable}" >/dev/null 2>&1 || {
    echo "Missing required executable: ${executable}" >&2
    exit 3
  }
done
command -v uv >/dev/null 2>&1 || {
  echo "uv is required to build the RLBench runtime; install it with: python -m pip install uv" >&2
  exit 3
}
UV_BIN="$(command -v uv)"
KIT_PYTHON="$(command -v "${KIT_PYTHON:-python3}" || printf '%s' "${KIT_PYTHON:-python3}")"
KIT_IMPORT_ROOT="$("${KIT_PYTHON}" -c 'from roboscope_kit.runtime.benchmark.kit_path import kit_import_root; print(kit_import_root())' 2>/dev/null || true)"
if [[ -z "${KIT_IMPORT_ROOT}" || ! -d "${KIT_IMPORT_ROOT}/roboscope_kit" ]]; then
  echo "KIT_PYTHON=${KIT_PYTHON} cannot import roboscope_kit; install roboscope-kit into it or set KIT_PYTHON" >&2
  exit 3
fi
if ! "${KIT_PYTHON}" -c 'import roboscope_kit.licenses' >/dev/null 2>&1; then
  echo "KIT_PYTHON=${KIT_PYTHON} has an older roboscope-kit without roboscope_kit.licenses; upgrade roboscope-kit" >&2
  exit 3
fi
if [[ -n "${XVFB:-}" && ! -x "${XVFB}" ]]; then
  echo "XVFB=${XVFB} is not executable" >&2
  exit 3
fi
XVFB_BIN="${XVFB:-$(command -v Xvfb || true)}"

license_args=()
if [[ "${ACCEPT_LICENSES}" == 1 ]]; then
  license_args=(--accept-licenses)
fi
"${KIT_PYTHON}" -m roboscope_kit.licenses rlbench "$1" "${license_args[@]}"

install -d -m 0755 "$1"
INSTALL_DIR="$(cd -- "$1" && pwd -P)"
PYTHON_INSTALL_DIR="${INSTALL_DIR}/python"
VENV="${INSTALL_DIR}/env"
PYTHON="${VENV}/bin/python"
PYTHON_VERSION="3.11.15"
COPPELIASIM_ROOT="${INSTALL_DIR}/coppeliasim"
SOURCE_ROOT="${INSTALL_DIR}/src"
DOWNLOADS="${INSTALL_DIR}/downloads"
TOOLS_ROOT="${INSTALL_DIR}/tools"
TEST_SET="${INSTALL_DIR}/peract-test/test"
MICROMAMBA_URL="https://github.com/mamba-org/micromamba-releases/releases/download/2.10.0-0/micromamba-linux-64"
MICROMAMBA_SHA256="701f39c06f8e6a670a0e186c8479b9e5c0502a2f0cda6cef65d83bdd2875e8bd"

# CoppeliaSim Edu 4.1.0, the version PyRep 4.1 requires, from Coppelia Robotics' archive.
COPPELIASIM_URL="https://downloads.coppeliarobotics.com/V4_1_0/CoppeliaSim_Edu_V4_1_0_Ubuntu20_04.tar.xz"
COPPELIASIM_SHA256="512de3a7347387fcc1b12fa675195a912265753f7901808382865bbf51a2a7f8"
# PyRep 4.1.0.3: the last commit before PyRep added robots PerAct never used (Feb 2022).
PYREP_URL="https://github.com/stepjam/PyRep.git"
PYREP_COMMIT="231a1ac6b0a179cff53c1d403d379260b9f05f2f"
# Head of the 'peract' branches PerAct's README installs.
RLBENCH_URL="https://github.com/MohitShridhar/RLBench.git"
RLBENCH_COMMIT="ad991951bc53e4f3b73b803a75cf4b7d55295cf7"
YARR_URL="https://github.com/MohitShridhar/YARR.git"
YARR_COMMIT="8d0f2e228b97efa207eeccedfc6dac9334342ba3"
# PerAct main; its eval.py is the native entry point the Kit is compared with.
PERACT_URL="https://github.com/peract/peract.git"
PERACT_COMMIT="02fb87681c5a47be9dbf20141bedb836ee2d3ef9"

for pin in "torch==" "numpy==" "msgpack==" "cffi==" "clip @ git+https://github.com/openai/CLIP.git@"; do
  grep -qF "${pin}" "${LOCK}" || {
    echo "RLBench runtime lock must pin ${pin}" >&2
    exit 3
  }
done

CURL_RETRY_FLAGS=(--retry 2)
if curl --help all 2>/dev/null | grep -q -- --retry-all-errors; then
  CURL_RETRY_FLAGS+=(--retry-all-errors)
fi

fetch() {
  # fetch <url> <sha256> <target>: download with resume until the file has the pinned digest.
  local url="$1" sha256="$2" target="$3" attempt
  if [[ -f "${target}" ]] && printf '%s  %s\n' "${sha256}" "${target}" | sha256sum -c - >/dev/null 2>&1; then
    return 0
  fi
  mkdir -p "$(dirname -- "${target}")"
  if [[ -n "${KIT_PYTHON:-}" ]]; then
    "${KIT_PYTHON}" -m roboscope_kit.build_fetch get \
      --url "${url}" --sha256 "${sha256}" --output "${target}" \
      --label "$(basename -- "${target}")" --attempts 8 && return 0
    return 1
  fi
  for ((attempt = 1; attempt <= 8; attempt++)); do
    if [[ -f "${target}.part" ]] && printf '%s  %s\n' "${sha256}" "${target}.part" | sha256sum -c - >/dev/null 2>&1; then
      mv -- "${target}.part" "${target}"
      return 0
    fi
    if curl -fLsS "${CURL_RETRY_FLAGS[@]}" --connect-timeout 30 --speed-limit 1024 --speed-time 120 \
      -C - --output "${target}.part" "${url}"; then
      if ! printf '%s  %s\n' "${sha256}" "${target}.part" | sha256sum -c - >/dev/null 2>&1; then
        # A complete transfer with the wrong digest cannot be resumed into the right one.
        rm -f -- "${target}.part"
      fi
    else
      sleep 10
    fi
  done
  if [[ -f "${target}.part" ]] && printf '%s  %s\n' "${sha256}" "${target}.part" | sha256sum -c - >/dev/null 2>&1; then
    mv -- "${target}.part" "${target}"
    return 0
  fi
  echo "Could not download ${url} with SHA-256 ${sha256}" >&2
  return 1
}

checkout() {
  # checkout <url> <commit> <dir> [allowed-patch]: never reuse modified source.
  local url="$1" commit="$2" dir="$3" allowed_patch="${4:-}" untracked
  if [[ ! -d "${dir}/.git" ]]; then
    git init -q "${dir}"
    git -C "${dir}" remote add origin "${url}"
  fi
  if ! git -C "${dir}" cat-file -e "${commit}^{commit}" 2>/dev/null; then
    git -C "${dir}" fetch -q --depth 1 origin "${commit}"
  fi
  # Rebuilding after running PerAct may leave Python bytecode. Other untracked files could
  # change imports; tracked changes are allowed only when exactly the committed PerAct patch.
  untracked="$(git -C "${dir}" ls-files --others --exclude-standard | while IFS= read -r path; do
    case "${path}" in
      __pycache__/*.pyc | */__pycache__/*.pyc) ;;
      *) printf '%s\n' "${path}" ;;
    esac
  done)"
  if [[ -n "${untracked}" ]]; then
    echo "${dir} contains untracked source files; use a clean install directory" >&2
    return 5
  fi
  if git -C "${dir}" rev-parse --verify HEAD >/dev/null 2>&1 && \
     ! git -C "${dir}" diff --quiet HEAD --; then
    if [[ -z "${allowed_patch}" ]] || \
       ! git -C "${dir}" diff --no-ext-diff --binary HEAD -- | cmp -s - "${allowed_patch}"; then
      echo "${dir} contains local modifications; use a clean install directory" >&2
      return 5
    fi
  fi
  git -C "${dir}" -c advice.detachedHead=false checkout -q --detach "${commit}"
  [[ "$(git -C "${dir}" rev-parse HEAD)" == "${commit}" ]] || {
    echo "${dir} is not at ${commit}" >&2
    exit 5
  }
}

# Xvfb: use host Xvfb when available, otherwise install pinned xorg-xvfb-server and mesalib
# (providing lib/dri/swrast_dri.so for GLX) from conda-forge into <install-dir>/tools without
# root. Conda embeds the install prefix into the Xvfb binary (xkbcomp / share/X11/xkb / lib/dri),
# so install directly at TOOLS_ROOT instead of staging in a temporary path and renaming.
XVFB_CONDA_SPEC=(xorg-xvfb-server=21.1.26 mesalib=26.3.1)
if [[ -z "${XVFB_BIN}" ]]; then
  xvfb_spec_str="${XVFB_CONDA_SPEC[*]}"
  if [[ ! -f "${TOOLS_ROOT}/.xvfb-ready" || "$(cat -- "${TOOLS_ROOT}/.xvfb-ready" 2>/dev/null)" != "${xvfb_spec_str}" || ! -x "${TOOLS_ROOT}/bin/Xvfb" || ! -f "${TOOLS_ROOT}/lib/dri/swrast_dri.so" ]]; then
    if [[ -e "${TOOLS_ROOT}" && ! -d "${TOOLS_ROOT}/conda-meta" && ! -f "${TOOLS_ROOT}/.xvfb-ready" ]]; then
      echo "${TOOLS_ROOT} already exists and is not a RoboScope conda tools directory; remove it or use a clean install directory" >&2
      exit 5
    fi
    mamba_bin="$(command -v micromamba || command -v mamba || command -v conda || true)"
    downloaded_mamba=0
    if [[ -z "${mamba_bin}" ]]; then
      mamba_bin="${DOWNLOADS}/micromamba"
      if [[ -n "${ROBOSCOPE_GITHUB_MIRROR:-}" ]]; then
        fetch "${ROBOSCOPE_GITHUB_MIRROR%/}/${MICROMAMBA_URL}" "${MICROMAMBA_SHA256}" "${mamba_bin}" || \
          fetch "${MICROMAMBA_URL}" "${MICROMAMBA_SHA256}" "${mamba_bin}"
      else
        fetch "${MICROMAMBA_URL}" "${MICROMAMBA_SHA256}" "${mamba_bin}"
      fi
      chmod 0755 "${mamba_bin}"
      downloaded_mamba=1
    fi
    rm -rf -- "${TOOLS_ROOT}" "${INSTALL_DIR}/mamba-root"
    mkdir -p "${INSTALL_DIR}/mamba-root/home"
    if [[ "$(basename -- "${mamba_bin}")" == "micromamba" ]]; then
      HOME="${INSTALL_DIR}/mamba-root/home" MAMBA_ROOT_PREFIX="${INSTALL_DIR}/mamba-root" \
        "${mamba_bin}" create -y -p "${TOOLS_ROOT}" -c conda-forge --override-channels \
        "${XVFB_CONDA_SPEC[@]}"
    else
      HOME="${INSTALL_DIR}/mamba-root/home" CONDA_PKGS_DIRS="${INSTALL_DIR}/mamba-root/pkgs" \
        "${mamba_bin}" create -y -p "${TOOLS_ROOT}" -c conda-forge --override-channels \
        "${XVFB_CONDA_SPEC[@]}"
    fi
    [[ -x "${TOOLS_ROOT}/bin/Xvfb" && -f "${TOOLS_ROOT}/lib/dri/swrast_dri.so" ]] || {
      echo "conda-forge ${xvfb_spec_str} install did not produce Xvfb and lib/dri/swrast_dri.so in ${TOOLS_ROOT}" >&2
      exit 5
    }
    rm -rf -- "${INSTALL_DIR}/mamba-root"
    if [[ "${downloaded_mamba}" == 1 ]]; then
      rm -f -- "${mamba_bin}"
    fi
    printf '%s\n' "${xvfb_spec_str}" > "${TOOLS_ROOT}/.xvfb-ready"
  fi
  XVFB_BIN="${TOOLS_ROOT}/bin/Xvfb"
fi

# CoppeliaSim.
if [[ ! -x "${COPPELIASIM_ROOT}/coppeliaSim" ]]; then
  fetch "${COPPELIASIM_URL}" "${COPPELIASIM_SHA256}" "${DOWNLOADS}/$(basename -- "${COPPELIASIM_URL}")"
  rm -rf -- "${COPPELIASIM_ROOT}.partial"
  mkdir -p "${COPPELIASIM_ROOT}.partial"
  tar -xJf "${DOWNLOADS}/$(basename -- "${COPPELIASIM_URL}")" -C "${COPPELIASIM_ROOT}.partial" --strip-components=1
  mv -- "${COPPELIASIM_ROOT}.partial" "${COPPELIASIM_ROOT}"
  rm -f -- "${DOWNLOADS}/$(basename -- "${COPPELIASIM_URL}")"
fi

# Sources.
checkout "${PYREP_URL}" "${PYREP_COMMIT}" "${SOURCE_ROOT}/PyRep"
checkout "${RLBENCH_URL}" "${RLBENCH_COMMIT}" "${SOURCE_ROOT}/RLBench"
checkout "${YARR_URL}" "${YARR_COMMIT}" "${SOURCE_ROOT}/YARR"
checkout "${PERACT_URL}" "${PERACT_COMMIT}" "${SOURCE_ROOT}/peract" "${PERACT_PATCH}"
# PerAct imports pytorch3d at module level only for training-time augmentation; pytorch3d has
# no Python 3.11 build. The patch defers that import; evaluation code is unchanged.
if git -C "${SOURCE_ROOT}/peract" apply --check "${PERACT_PATCH}" 2>/dev/null; then
  git -C "${SOURCE_ROOT}/peract" apply "${PERACT_PATCH}"
elif ! git -C "${SOURCE_ROOT}/peract" apply --reverse --check "${PERACT_PATCH}" 2>/dev/null; then
  echo "${SOURCE_ROOT}/peract has local changes; remove it and build again" >&2
  exit 5
fi

# Python environment. Keep the interpreter inside <install-dir> so the environment does not
# depend on the user's uv cache.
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
# Every package, including the torch CUDA wheels, comes from PyPI; CLIP from its pinned commit.
"${UV_BIN}" pip install \
  --python "${PYTHON}" \
  --no-progress \
  --index-url "${ROBOSCOPE_PYPI_INDEX_URL:-${UV_DEFAULT_INDEX:-${UV_INDEX_URL:-${PIP_INDEX_URL:-https://pypi.org/simple}}}}" \
  --requirements "${LOCK}"
# PyRep compiles its CFFI bindings against this CoppeliaSim and adds allowOldEduRelease to its
# system/usrset.txt. RLBench and YARR are installed in development mode, as PerAct's README
# does (RLBench's setup.py omits rlbench.action_modes from a regular install).
COPPELIASIM_ROOT="${COPPELIASIM_ROOT}" "${UV_BIN}" pip install \
  --python "${PYTHON}" --no-progress --no-deps --no-build-isolation --reinstall-package pyrep \
  "${SOURCE_ROOT}/PyRep"
"${UV_BIN}" pip install --python "${PYTHON}" --no-progress --no-deps --no-build-isolation \
  --editable "${SOURCE_ROOT}/RLBench" --editable "${SOURCE_ROOT}/YARR"
"${UV_BIN}" pip freeze --python "${PYTHON}" > "${INSTALL_DIR}/pip-freeze.txt"

runtime_env=(
  env -u PYTHONPATH
  COPPELIASIM_ROOT="${COPPELIASIM_ROOT}"
  LD_LIBRARY_PATH="${COPPELIASIM_ROOT}"
  QT_QPA_PLATFORM_PLUGIN_PATH="${COPPELIASIM_ROOT}"
  CUDA_VISIBLE_DEVICES=""
  PYTHONHASHSEED=0
  PYTHONDONTWRITEBYTECODE=1
)
"${runtime_env[@]}" "${PYTHON}" -I - "${SOURCE_ROOT}" "${RLBENCH_COMMIT}" "${YARR_COMMIT}" <<'PY'
import sys
from importlib.metadata import version
from pathlib import Path

source_root = Path(sys.argv[1])
for name, locked in (("numpy", "1.26.4"), ("msgpack", "1.2.4"), ("torch", "2.4.1"),
                     ("pyrep", "4.1.0.3"), ("rlbench", "1.2.0")):
    actual = version(name)
    if actual != locked:
        raise SystemExit(f"RLBench runtime {name} is {actual}, expected {locked}")

import clip  # noqa: F401  (YARR's RLBench environment tokenizes with OpenAI CLIP)
import pyrep
import rlbench
import yarr

for module, checkout in ((rlbench, "RLBench"), (yarr, "YARR")):
    if Path(module.__file__).resolve().parents[1] != (source_root / checkout).resolve():
        raise SystemExit(f"{module.__name__} is not imported from {source_root / checkout}")
if not Path(pyrep.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()):
    raise SystemExit("pyrep is not installed in the runtime environment")
print("RLBench runtime versions verified")
PY

install -d -m 0755 "${INSTALL_DIR}/bin"
ln -sfn "$(readlink -f -- "${XVFB_BIN}")" "${INSTALL_DIR}/bin/Xvfb"

# Verify headless Xvfb + CoppeliaSim GLX rendering before downloading the 15 GB test set.
"${runtime_env[@]}" PYTHONPATH="${KIT_IMPORT_ROOT}" LP_NUM_THREADS=2 \
  "${PYTHON}" - "${INSTALL_DIR}/bin/Xvfb" "${INSTALL_DIR}" <<'PY'
import sys
from pathlib import Path

import numpy as np
from roboscope_kit.runtime.benchmarks.rlbench.tasks import CAMERAS, IMAGE_SIZE
from roboscope_kit.runtime.benchmarks.rlbench.worker import create_environment, start_xvfb, task_class

xvfb, root = Path(sys.argv[1]), Path(sys.argv[2])
start_xvfb(xvfb)
environment = create_environment(root)
try:
    task = environment.get_task(task_class("open_drawer"))
    _, obs = task.reset()
    for camera in CAMERAS:
        rgb = np.asarray(getattr(obs, f"{camera}_rgb"))
        point_cloud = np.asarray(getattr(obs, f"{camera}_point_cloud"))
        if rgb.shape != (*IMAGE_SIZE, 3) or not rgb.any():
            raise SystemExit(f"camera {camera} rendered an empty {rgb.shape} image")
        if point_cloud.shape != (*IMAGE_SIZE, 3) or not np.isfinite(point_cloud).all():
            raise SystemExit(f"camera {camera} returned an invalid point cloud")
finally:
    environment.shutdown()
print("RLBench headless Xvfb/GLX render check passed")
PY

# PerAct test set: download missing pinned zips concurrently with resume, verify, and extract.
HF_PERACT_TEST_BASE="${HF_ENDPOINT:-https://huggingface.co}"
HF_PERACT_TEST_BASE="${HF_PERACT_TEST_BASE%/}/datasets/hqfang/rlbench-18-tasks/resolve/ddb141a10147929b3353881f73057b11931d3466/data/test"
mkdir -p "${TEST_SET}"
zip_dir="${RLBENCH_PERACT_TEST_ZIPS:-${DOWNLOADS}/peract-test}"
mkdir -p "${zip_dir}"
peract_batch="${DOWNLOADS}/peract-test-batch.json"
"${KIT_PYTHON}" - "${TEST_SET_PINS}" "${TEST_SET}" "${zip_dir}" "${HF_PERACT_TEST_BASE}" "${HF_ENDPOINT:-}" "${peract_batch}" <<'PY'
import json
import sys
from pathlib import Path

pins_path, test_set, zip_dir, hf_base, hf_endpoint, out_path = sys.argv[1:7]
jobs = []
for raw in Path(pins_path).read_text(encoding="utf-8").splitlines():
    stripped = raw.strip()
    if not stripped or stripped.startswith("#"):
        continue
    task, drive_id, size_str, digest = stripped.split()
    marker = Path(test_set) / task / ".zip-sha256"
    if marker.is_file() and marker.read_text(encoding="utf-8").strip() == digest:
        continue
    drive_url = f"https://drive.usercontent.google.com/download?id={drive_id}&export=download&confirm=t"
    hf_url = f"{hf_base}/{task}.zip"
    urls = [hf_url, drive_url] if hf_endpoint else [drive_url, hf_url]
    jobs.append({
        "urls": urls,
        "size": int(size_str),
        "sha256": digest,
        "output": str(Path(zip_dir) / f"{task}.zip"),
        "label": f"{task}.zip",
    })
Path(out_path).write_text(json.dumps(jobs), encoding="utf-8")
PY
if [[ -s "${peract_batch}" ]] && grep -q '"urls"' "${peract_batch}"; then
  "${KIT_PYTHON}" -m roboscope_kit.build_fetch stage assets running "Download RLBench PerAct test split (18 tasks)"
  "${KIT_PYTHON}" -m roboscope_kit.build_fetch batch \
    --manifest "${peract_batch}" --label "RLBench PerAct test zips"
fi
rm -f -- "${peract_batch}"
while read -r task drive_id size sha256; do
  [[ -z "${task}" || "${task}" == \#* ]] && continue
  marker="${TEST_SET}/${task}/.zip-sha256"
  if [[ -f "${marker}" && "$(cat -- "${marker}")" == "${sha256}" ]]; then
    continue
  fi
  archive="${zip_dir}/${task}.zip"
  [[ "$(stat -c %s -- "${archive}")" == "${size}" ]] || {
    echo "${archive} is not ${size} bytes" >&2
    exit 5
  }
  rm -rf -- "${TEST_SET:?}/${task}"
  "${PYTHON}" -I - "${archive}" "${TEST_SET}" "${task}" <<'PY'
import sys
import zipfile
from pathlib import Path

archive, root, task = Path(sys.argv[1]), Path(sys.argv[2]).resolve(), sys.argv[3]
with zipfile.ZipFile(archive) as bundle:
    for member in bundle.infolist():
        target = (root / member.filename).resolve()
        if not target.is_relative_to(root / task):
            raise SystemExit(f"{archive} member {member.filename} is outside {task}/")
    bundle.extractall(root)
PY
  printf '%s\n' "${sha256}" > "${marker}"
  if [[ -z "${RLBENCH_PERACT_TEST_ZIPS:-}" ]]; then
    rm -f -- "${archive}"
  fi
done < "${TEST_SET_PINS}"

# Every task's 25 test episodes against the frozen digests, then a headless launch and one
# rendered reset through the kit worker's own code.
"${runtime_env[@]}" PYTHONPATH="${KIT_IMPORT_ROOT}" LP_NUM_THREADS=2 \
  "${PYTHON}" -m roboscope_kit.runtime.benchmarks.rlbench.check \
  --test-set "${TEST_SET}" --xvfb "${INSTALL_DIR}/bin/Xvfb"

# Every one of the 450 test episodes, on a freshly loaded task with one seeded reset, against its
# recorded first frame object by object, compared with the frozen list of episodes that start
# more than 1 cm off (peract-initial-scenes.json). RLBENCH_CHECK_JOBS CoppeliaSim processes
# (default: half the CPUs, at most 6) share the work; initial-scenes.json keeps every episode.
check_jobs="${RLBENCH_CHECK_JOBS:-$(($(nproc) / 2 > 6 ? 6 : $(nproc) / 2))}"
"${runtime_env[@]}" PYTHONPATH="${KIT_IMPORT_ROOT}" LP_NUM_THREADS=2 \
  "${PYTHON}" -m roboscope_kit.runtime.benchmarks.rlbench.initial_scenes \
  --test-set "${TEST_SET}" --xvfb "${INSTALL_DIR}/bin/Xvfb" --pins "${INITIAL_SCENE_PINS}" \
  --jobs "$((check_jobs > 0 ? check_jobs : 1))" --report "${INSTALL_DIR}/initial-scenes.json"

install -m 0644 "${MANIFEST}" "${INSTALL_DIR}/benchmark-manifest.json"
echo "Built RLBench peract_18 in ${INSTALL_DIR}"

rm -rf -- "${INSTALL_DIR}/self-test"
"${KIT_PYTHON}" -m roboscope_kit check rlbench "${INSTALL_DIR}" \
  --output-dir "${INSTALL_DIR}/self-test"

#!/usr/bin/env bash
set -Eeuo pipefail

# Build the pinned RoboDojo simulation runtime with its upstream installer.
# Usage: build-runtime.sh [--accept-licenses] <install-dir>
# Isaac Sim is under the NVIDIA Omniverse License Agreement. --accept-licenses or
# OMNI_KIT_ACCEPT_EULA=YES accepts it; the build records that in
# <install-dir>/accepted-licenses.json, which later builds and evaluations read.
# KIT_PYTHON selects a Python with roboscope-kit installed (default: python3).
BUILDER_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
usage() { echo "usage: $0 [--accept-licenses] <install-dir>" >&2; exit 2; }
license_args=()
if [[ "${1:-}" == "--accept-licenses" ]]; then
  license_args=(--accept-licenses)
  shift
fi
[[ $# -eq 1 && -n "$1" && "$1" != -* ]] || usage
[[ "$(uname -s):$(uname -m)" == "Linux:x86_64" ]] || {
  echo "RoboDojo runtime builds require Linux x86_64" >&2; exit 3;
}
for executable in git curl sha256sum; do
  command -v "${executable}" >/dev/null || { echo "Missing required executable: ${executable}" >&2; exit 3; }
done
# Resolved now: the build puts Miniforge, which has its own python3, first on PATH.
KIT_PYTHON="$(command -v "${KIT_PYTHON:-python3}" || printf '%s' "${KIT_PYTHON:-python3}")"
"${KIT_PYTHON}" -I -c 'import roboscope_kit.licenses' 2>/dev/null || {
  echo "KIT_PYTHON=${KIT_PYTHON} has no roboscope-kit with roboscope_kit.licenses; install or update roboscope-kit in it, or set KIT_PYTHON" >&2
  exit 3
}
# The isaacsim 5.1 wheels are manylinux_2_35: older systems fail only when pip reaches them.
libc="$("${KIT_PYTHON}" -I -c 'import os; print(os.confstr("CS_GNU_LIBC_VERSION") or "")' 2>/dev/null || true)"
if [[ ! "${libc}" =~ ^glibc\ ([0-9]+)\.([0-9]+) ]] \
  || (( BASH_REMATCH[1] < 2 || (BASH_REMATCH[1] == 2 && BASH_REMATCH[2] < 35) )); then
  echo "RoboDojo needs glibc 2.35 or newer for Isaac Sim 5.1 (Ubuntu 22.04 or later); this system has ${libc:-no glibc}" >&2
  exit 3
fi
# Isaac Sim 5.1 crashes in librtx.scenedb.plugin.so on Blackwell (sm_120) with NVIDIA 595.x drivers.
if command -v nvidia-smi >/dev/null; then
  while IFS=, read -r gpu_name compute_cap driver_ver; do
    gpu_name="${gpu_name#"${gpu_name%%[![:space:]]*}"}"
    compute_cap="${compute_cap// /}"
    driver_ver="${driver_ver// /}"
    if [[ "${compute_cap}" =~ ^([0-9]+)\. ]] && (( BASH_REMATCH[1] >= 12 )) \
      && [[ "${driver_ver}" =~ ^([0-9]+)\. ]] && (( BASH_REMATCH[1] >= 595 )); then
      echo "Warning: detected ${gpu_name} (compute capability ${compute_cap}) with NVIDIA driver ${driver_ver}." >&2
      echo "Isaac Sim 5.1 has a known RTX rendering crash (librtx.scenedb.plugin.so) on Blackwell GPUs with 595.x drivers; use driver 580.xx or a non-Blackwell RTX GPU to run evaluations." >&2
      break
    fi
  done < <(nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv,noheader 2>/dev/null || true)
fi
"${KIT_PYTHON}" -I -m roboscope_kit.licenses robodojo "$1" "${license_args[@]}"
mkdir -p "$1"
INSTALL_ROOT="$(cd -- "$1" && pwd -P)"
SOURCE_ROOT="${INSTALL_ROOT}/RoboDojo"
CONDA_ROOT="${INSTALL_ROOT}/miniforge"
ENV_ROOT="${CONDA_ROOT}/envs/RoboDojo"
TOOLS_ROOT="${INSTALL_ROOT}/tools"
BUILD_TOOLS_ROOT="${INSTALL_ROOT}/build-tools"
SOURCE_URL="https://github.com/RoboDojo-Benchmark/RoboDojo.git"
SOURCE_COMMIT="a2bf7a7e640eea2d9df9e8d8b967c809d079ad13"
MINIFORGE_URL="https://github.com/conda-forge/miniforge/releases/download/24.11.3-2/Miniforge3-24.11.3-2-Linux-x86_64.sh"
MINIFORGE_SHA256="65af53dad30b3fcbd1cb1d4ad62fd3a86221464754844544558aae3a28795189"
emit_stage() {
  "${KIT_PYTHON}" -I -m roboscope_kit.build_fetch stage "$@" || true
}

emit_stage source running "Fetch pinned sources"
if [[ ! -d "${SOURCE_ROOT}/.git" ]]; then
  git clone --no-checkout "${SOURCE_URL}" "${SOURCE_ROOT}"
  git -C "${SOURCE_ROOT}" checkout --detach "${SOURCE_COMMIT}"
fi
[[ "$(git -C "${SOURCE_ROOT}" rev-parse HEAD)" == "${SOURCE_COMMIT}" ]] || {
  echo "Existing RoboDojo checkout is not at ${SOURCE_COMMIT}: ${SOURCE_ROOT}" >&2; exit 5;
}

# The upstream script uses `submodule update --remote`. Give it local
# remote-tracking refs at the tested commits so that command remains pinned
# even when the upstream main branches advance. Each submodule fetches only its
# tested commit, without history.
pin_submodule() {
  local path="$1" commit="$2" branch="roboscope-pinned-$2"
  local checkout="${SOURCE_ROOT}/$1"
  git -C "${SOURCE_ROOT}" submodule init "${path}"
  if [[ ! -e "${checkout}/.git" ]]; then
    mkdir -p "${checkout}" "$(dirname -- "${SOURCE_ROOT}/.git/modules/${path}")"
    git init -q --separate-git-dir "${SOURCE_ROOT}/.git/modules/${path}" "${checkout}"
    git -C "${checkout}" remote add origin "$(git -C "${SOURCE_ROOT}" config "submodule.${path}.url")"
  fi
  if ! git -C "${checkout}" cat-file -e "${commit}^{commit}" 2>/dev/null; then
    git -C "${checkout}" fetch --depth 1 origin "${commit}"
  fi
  git -C "${checkout}" checkout -q --detach "${commit}"
  git -C "${checkout}" config fetch.prune false
  git -C "${checkout}" config remote.origin.prune false
  git -C "${checkout}" update-ref "refs/remotes/origin/${branch}" "${commit}"
  git -C "${SOURCE_ROOT}" config "submodule.${path}.branch" "${branch}"
}
pin_submodule third_party/IsaacLab afca7b09d60d8beb9c1cb28b43066499940b969b
pin_submodule third_party/curobo 895c6517243f8cb091c73c018c8167192d39599a
pin_submodule XPolicyLab c7479d6fb014b0a23dfc292ef214eb1990f27029

# Download the assets while the environment builds; the step that needs them waits below.
# The downloader uses only the standard library, so the kit's Python runs it.
# Verify every asset against the immutable upstream inventory. The optional
# mirror is a byte transport only; it cannot change the accepted hashes.
asset_workers="${ROBODOJO_ASSET_WORKERS:-${ROBOSCOPE_BUILD_CONNECTIONS:-32}}"
(( asset_workers <= 32 )) || asset_workers=32
asset_args=(--transport "${ROBODOJO_ASSET_TRANSPORT:-primary}" --workers "${asset_workers}")
if [[ -n "${ROBODOJO_ASSET_INVENTORY:-}" ]]; then
  asset_args+=(--inventory "${ROBODOJO_ASSET_INVENTORY}")
fi
asset_log="${INSTALL_ROOT}/assets-download.log"
"${KIT_PYTHON}" -I "${BUILDER_DIR}/download_assets.py" "${SOURCE_ROOT}" "${asset_args[@]}" > "${asset_log}" 2>&1 &
asset_pid=$!
trap 'kill "${asset_pid}" 2>/dev/null || true' EXIT

emit_stage env running "Create Python environment"
unset CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_SHLVL PYTHONPATH PYTHONHOME VIRTUAL_ENV || true
installer="${INSTALL_ROOT}/miniforge-installer.sh"
if [[ ! -x "${CONDA_ROOT}/bin/conda" ]]; then
  miniforge_args=(--output "${installer}" --sha256 "${MINIFORGE_SHA256}" --label "Miniforge3.sh")
  if [[ -n "${ROBOSCOPE_GITHUB_MIRROR:-}" ]]; then
    miniforge_args+=(--url "${ROBOSCOPE_GITHUB_MIRROR%/}/${MINIFORGE_URL}" --url "${MINIFORGE_URL}")
  else
    miniforge_args+=(--url "${MINIFORGE_URL}")
  fi
  "${KIT_PYTHON}" -m roboscope_kit.build_fetch get "${miniforge_args[@]}"
  printf '%s  %s\n' "${MINIFORGE_SHA256}" "${installer}" | sha256sum -c -
  bash "${installer}" -b -p "${CONDA_ROOT}"
fi
mkdir -p "${CONDA_ROOT}/envs" "${INSTALL_ROOT}/conda-pkgs" "${INSTALL_ROOT}/cache" "${INSTALL_ROOT}/tmp"
conda_mirror_lines=""
if [[ -n "${CONDARC:-}" && -f "${CONDARC}" ]]; then
  conda_mirror_lines="$("${KIT_PYTHON}" -I - "${CONDARC}" <<'PY'
import sys
from pathlib import Path

lines = Path(sys.argv[1]).read_text(encoding="utf-8").splitlines()
out = []
in_custom = False
for raw in lines:
    stripped = raw.strip()
    if not stripped or stripped.startswith("#"):
        continue
    indent = len(raw) - len(raw.lstrip(" "))
    if indent == 0:
        in_custom = False
        if stripped.startswith("channel_alias:"):
            out.append(raw)
        elif stripped == "custom_channels:":
            out.append(raw)
            in_custom = True
    elif in_custom:
        out.append(raw)
if out:
    print("\n".join(out))
PY
)"
fi
cat > "${INSTALL_ROOT}/condarc.yaml" <<EOF
channels:
  - conda-forge
default_channels: []
envs_dirs:
  - ${CONDA_ROOT}/envs
pkgs_dirs:
  - ${INSTALL_ROOT}/conda-pkgs
solver: classic
EOF
if [[ -n "${conda_mirror_lines}" ]]; then
  printf '%s\n' "${conda_mirror_lines}" >> "${INSTALL_ROOT}/condarc.yaml"
fi
export PATH="${CONDA_ROOT}/bin:${PATH}"
export CONDARC="${INSTALL_ROOT}/condarc.yaml"
export CONDA_ENVS_PATH="${CONDA_ROOT}/envs" CONDA_PKGS_DIRS="${INSTALL_ROOT}/conda-pkgs"
# The upstream installer tries to accept Anaconda's terms when its plugin is
# present. This build uses conda-forge and does not accept those terms.
export CONDA_NO_PLUGINS=true CONDA_SOLVER=classic
export XDG_CACHE_HOME="${INSTALL_ROOT}/cache" PIP_CACHE_DIR="${INSTALL_ROOT}/cache/pip"
export TMPDIR="${INSTALL_ROOT}/tmp" PYTHONNOUSERSITE=1
if [[ ! -x "${ENV_ROOT}/bin/python" ]]; then
  conda create -p "${ENV_ROOT}" 'python=3.11.18' -y
fi
"${ENV_ROOT}/bin/python" -c 'import sys; assert sys.version_info[:3] == (3, 11, 18), "RoboDojo needs Python 3.11.18"'

# RoboDojo writes its videos with ffmpeg's libx264 and IsaacLab's installer needs
# cmake. The ones the host lacks are installed in a prefix of their own, away from
# the simulator's pinned environment; the Worker puts it on PATH too.
# grep reads to the end: with -q it would close the pipe early and fail ffmpeg.
tool_packages=()
export PATH="${TOOLS_ROOT}/bin:${PATH}"
command -v cmake >/dev/null || tool_packages+=('cmake=3.31')
ffmpeg -hide_banner -encoders 2>/dev/null | grep libx264 >/dev/null || tool_packages+=('ffmpeg=7.1.1=gpl_*')
if [[ ${#tool_packages[@]} -gt 0 ]]; then
  echo "Installing from conda-forge into ${TOOLS_ROOT}: ${tool_packages[*]}"
  action=create
  [[ ! -d "${TOOLS_ROOT}/conda-meta" ]] || action=install
  # The classic solver needs many minutes for ffmpeg; libmamba is a Conda plugin.
  CONDA_NO_PLUGINS=false CONDA_SOLVER=libmamba \
    conda "${action}" -q -p "${TOOLS_ROOT}" "${tool_packages[@]}" -y
fi

# A CuRobo dependency (pyliblzfse) has no Linux wheel and builds one C extension with gcc.
# Install conda-forge's gcc in a build-only prefix when the host has none (not added to
# the runtime Worker's PATH).
if ! command -v gcc >/dev/null; then
  if [[ ! -x "${BUILD_TOOLS_ROOT}/bin/x86_64-conda-linux-gnu-gcc" ]]; then
    echo "Installing C compiler from conda-forge into ${BUILD_TOOLS_ROOT}: gcc_linux-64"
    CONDA_NO_PLUGINS=false CONDA_SOLVER=libmamba \
      conda create -q -p "${BUILD_TOOLS_ROOT}" gcc_linux-64 -y
  fi
  ln -sf x86_64-conda-linux-gnu-gcc "${BUILD_TOOLS_ROOT}/bin/gcc"
  ln -sf x86_64-conda-linux-gnu-gcc "${BUILD_TOOLS_ROOT}/bin/cc"
  ln -sf x86_64-conda-linux-gnu-ar "${BUILD_TOOLS_ROOT}/bin/ar"
  ln -sf x86_64-conda-linux-gnu-ld "${BUILD_TOOLS_ROOT}/bin/ld"
  export PATH="${BUILD_TOOLS_ROOT}/bin:${PATH}"
fi

emit_stage deps running "Install Python dependencies"
# IsaacLab briefly installs starlette 0.49.1 before upstream pins Isaac Sim's
# 0.45.3. Constrain all other packages during installation and fix IsaacLab's
# metadata after the unchanged upstream script has completed.
awk 'tolower($0) !~ /^starlette==/' "${BUILDER_DIR}/runtime-requirements.txt" > "${INSTALL_ROOT}/bootstrap-constraints.txt"
export PIP_CONSTRAINT="${INSTALL_ROOT}/bootstrap-constraints.txt"
export ACCEPT_EULA=Y
# Upstream activates $HOME/miniconda3 before the Conda hook; use only the hook.
# shellcheck disable=SC2016 # Match the literal variable in the upstream script.
sed -i 's#source "$HOME/miniconda3/bin/activate" RoboDojo 2>/dev/null || ##' "${SOURCE_ROOT}/scripts/install.sh"
# The submodules are already at their pinned commits; do not fetch their full branches again.
sed -i 's#git submodule update --init --remote --progress#git submodule update --init --remote --no-fetch --progress#' \
  "${SOURCE_ROOT}/scripts/install.sh"
( cd "${SOURCE_ROOT}" && bash scripts/install.sh --from conda )
for spec in \
  'third_party/IsaacLab:afca7b09d60d8beb9c1cb28b43066499940b969b' \
  'third_party/curobo:895c6517243f8cb091c73c018c8167192d39599a' \
  'XPolicyLab:c7479d6fb014b0a23dfc292ef214eb1990f27029'; do
  path="${spec%%:*}" expected="${spec#*:}"
  [[ "$(git -C "${SOURCE_ROOT}/${path}" rev-parse HEAD)" == "${expected}" ]] || {
    echo "Unexpected RoboDojo submodule revision: ${path}" >&2; exit 5;
  }
done

apply_once() {
  local repository="$1" patch_file="$2" strip="${3:-1}"
  if git -C "${repository}" apply --check -p"${strip}" "${patch_file}"; then
    git -C "${repository}" apply -p"${strip}" "${patch_file}"
  elif ! git -C "${repository}" apply --reverse --check -p"${strip}" "${patch_file}"; then
    echo "Cannot apply ${patch_file}; the existing source differs from its expected state" >&2
    exit 5
  fi
}
apply_once "${SOURCE_ROOT}" "${BUILDER_DIR}/patches/layout-shards.patch"
apply_once "${SOURCE_ROOT}" "${BUILDER_DIR}/patches/policy-bridge.patch"
for name in unpaced-render physics-threads control-state bbox-cache camera-sizes deferred-batch-planner \
    compact-physx-buffers fast-inner-loop fast-sim-mode fast-rigid-physics persistent-worker; do
  apply_once "${SOURCE_ROOT}" "${BUILDER_DIR}/patches/${name}.patch"
done
apply_once "${SOURCE_ROOT}/third_party/IsaacLab" "${BUILDER_DIR}/patches/isaaclab-deps.patch" 3
install -m 0644 "${BUILDER_DIR}/roboscope.headless.exact.kit" \
  "${SOURCE_ROOT}/third_party/IsaacLab/apps/roboscope.headless.exact.kit"
install -d "${SOURCE_ROOT}/XPolicyLab/policy/RoboScopeKit"
for file in __init__.py client.py deploy.py deploy.yml; do
  install -m 0644 "${BUILDER_DIR}/roboscope_policy/${file}" "${SOURCE_ROOT}/XPolicyLab/policy/RoboScopeKit/${file}"
done

python="${ENV_ROOT}/bin/python"
"${python}" -m pip install --no-deps --no-build-isolation -e "${SOURCE_ROOT}/third_party/IsaacLab/source/isaaclab"
"${python}" -m pip install pytest huggingface-hub 'pydantic>=2.5' 'h5py>=3.8' 'pyyaml>=6' 'msgpack>=1.0.8' msgpack-numpy
# A previous unpinned upstream installation may have left these behind after
# downgrading huggingface-hub; they conflict with Isaac Sim's pinned idna.
"${python}" -m pip uninstall -y httpx2 httpcore2
# The Worker imports the kit that runs the evaluation; earlier builds installed a copy here.
"${python}" -m pip uninstall -y roboscope-kit
"${python}" -m pip check
emit_stage deps done "Install Python dependencies"

if kill -0 "${asset_pid}" 2>/dev/null; then
  emit_stage assets running "Finish asset downloads"
fi
wait "${asset_pid}" || {
  emit_stage assets failed "Download & verify assets"
  tail -n 10 "${asset_log}" >&2 || true
  echo "RoboDojo asset download failed (full log: ${asset_log})" >&2
  exit 6
}
tail -n 1 "${asset_log}" || true
trap - EXIT
emit_stage check running "Self-test runtime"
( cd "${SOURCE_ROOT}" && "${python}" utils/update_embodiment_config_path.py )
if [[ -e "${INSTALL_ROOT}/env" && ! -L "${INSTALL_ROOT}/env" ]]; then
  echo "Existing env is not the RoboDojo environment symlink: ${INSTALL_ROOT}/env" >&2; exit 5
fi
ln -sfn "miniforge/envs/RoboDojo" "${INSTALL_ROOT}/env"
install -m 0644 "${BUILDER_DIR}/benchmark-manifest.json" "${INSTALL_ROOT}/benchmark-manifest.json"
rm -rf -- "${INSTALL_ROOT}/self-test"
"${KIT_PYTHON}" -I -m roboscope_kit check robodojo "${INSTALL_ROOT}" --output-dir "${INSTALL_ROOT}/self-test"
emit_stage check done "Self-test runtime"
echo "RoboDojo runtime built at ${INSTALL_ROOT}"

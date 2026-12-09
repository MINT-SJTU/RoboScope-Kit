#!/usr/bin/env bash
set -Eeuo pipefail

# Build the pinned ManiSkill multi-task runtime at any chosen install prefix.
# Needs Linux x86_64, NVIDIA GPU/driver, Vulkan loader, uv, curl and tar.
# Rebuild at a new prefix to change location; an existing Python env is not relocatable.
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
[[ $# -eq 1 ]] || { echo "usage: $0 <install-dir>" >&2; exit 2; }
[[ "$(uname -s):$(uname -m)" == Linux:x86_64 ]] || {
  echo "ManiSkill runtime builds require Linux x86_64" >&2; exit 3;
}
for executable in curl tar sha256sum; do
  command -v "$executable" >/dev/null || {
    echo "Missing required executable: $executable" >&2; exit 3;
  }
done
UV_BIN="${UV_BIN:-uv}"
command -v "$UV_BIN" >/dev/null || {
  echo "uv is required; set UV_BIN to its executable, or install it with: python -m pip install uv" >&2; exit 3;
}
KIT_PYTHON="$(command -v "${KIT_PYTHON:-python3}" || printf '%s' "${KIT_PYTHON:-python3}")"
KIT_MODULE="$("$KIT_PYTHON" -c 'import roboscope_kit; print(roboscope_kit.__file__)' 2>/dev/null || true)"
KIT_VERSION="$("$KIT_PYTHON" -c '
from importlib.metadata import PackageNotFoundError, version
import roboscope_kit
try:
    print(version("roboscope-kit"))
except PackageNotFoundError:
    print(getattr(roboscope_kit, "__version__", "source"))
' 2>/dev/null || true)"
if [[ -z "$KIT_MODULE" ]]; then
  echo "KIT_PYTHON=$KIT_PYTHON cannot import roboscope_kit; install roboscope-kit into it or set KIT_PYTHON" >&2
  exit 3
fi
install -d -m 0755 "$1"
INSTALL_DIR="$(cd -- "$1" && pwd -P)"
SOURCE_COMMIT="baab60ede2e89167c1b7aaed41a9aa8e690a9d1e"
SOURCE_SHA256="db7f1fb49038a1a11612876022ba31fdb8c9095e4e3f4a408728abf8b821f49e"
SOURCE_URL="https://codeload.github.com/mani-skill/ManiSkill/tar.gz/$SOURCE_COMMIT"
SOURCE_ROOT="$INSTALL_DIR/ManiSkill"
ENV_PREFIX="$INSTALL_DIR/env"
ENV_PYTHON="$ENV_PREFIX/bin/python"
RUNTIME_HOME="$INSTALL_DIR/home"
ASSET_ROOT="$INSTALL_DIR/assets"
PHYSX_VERSION="105.1-physx-5.3.1.patch0"
PHYSX_PARENT="$RUNTIME_HOME/.sapien/physx/$PHYSX_VERSION"
PHYSX_LIBRARY="$PHYSX_PARENT/libPhysXGpu_64.so"
PHYSX_URL="https://github.com/sapien-sim/physx-precompiled/releases/download/$PHYSX_VERSION/linux-so.zip"
export UV_PYTHON_INSTALL_DIR="$INSTALL_DIR/python"
export UV_PYTHON_INSTALL_BIN=0
export UV_NO_PROGRESS=1
export PIP_CONFIG_FILE=/dev/null
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
if [[ -n "${MANISKILL_ASSET_DIR:-}" ]]; then
  install -d "$MANISKILL_ASSET_DIR"
  EXTERNAL_ASSET_ROOT="$(cd -- "$MANISKILL_ASSET_DIR" && pwd -P)"
  if [[ "$EXTERNAL_ASSET_ROOT" != "$ASSET_ROOT" ]]; then
    if [[ -e "$ASSET_ROOT" || -L "$ASSET_ROOT" ]]; then
      [[ "$(readlink -f -- "$ASSET_ROOT")" == "$EXTERNAL_ASSET_ROOT" ]] || {
        echo "existing runtime assets point to another directory; use a fresh prefix" >&2; exit 4;
      }
    else
      ln -s -- "$EXTERNAL_ASSET_ROOT" "$ASSET_ROOT"
    fi
  fi
else
  install -d "$ASSET_ROOT"
fi
export MS_ASSET_DIR="$ASSET_ROOT"

STAGING="$(mktemp -d "$INSTALL_DIR/.build.XXXXXX")"
trap 'rm -rf -- "$STAGING"' EXIT
ARCHIVE="${MANISKILL_SOURCE_ARCHIVE:-}"
if [[ -z "$ARCHIVE" ]]; then
  install -d "$INSTALL_DIR/downloads"
  ARCHIVE="$INSTALL_DIR/downloads/maniskill-$SOURCE_COMMIT.tar.gz"
  if [[ ! -f "$ARCHIVE" ]]; then
    if [[ -n "${ROBOSCOPE_GITHUB_MIRROR:-}" ]]; then
      MIRROR_SOURCE_URL="${ROBOSCOPE_GITHUB_MIRROR%/}/https://github.com/mani-skill/ManiSkill/archive/$SOURCE_COMMIT.tar.gz"
      curl --fail --location --retry 2 --output "$ARCHIVE.part" "$MIRROR_SOURCE_URL" || \
        curl --fail --location --retry 3 --output "$ARCHIVE.part" "$SOURCE_URL"
    else
      curl --fail --location --retry 3 --output "$ARCHIVE.part" "$SOURCE_URL"
    fi
    mv -- "$ARCHIVE.part" "$ARCHIVE"
  fi
fi
[[ -f "$ARCHIVE" ]] || { echo "source archive not found: $ARCHIVE" >&2; exit 4; }
[[ "$(sha256sum "$ARCHIVE" | awk '{print $1}')" == "$SOURCE_SHA256" ]] || {
  echo "ManiSkill source archive checksum mismatch" >&2; exit 4;
}
if [[ ! -d "$SOURCE_ROOT" ]]; then
  install -d "$STAGING/source"
  tar -xzf "$ARCHIVE" --strip-components=1 -C "$STAGING/source"
  for path in setup.py mani_skill/envs/tasks/tabletop/pick_cube.py \
    mani_skill/agents/robots/panda/panda.py \
    mani_skill/utils/scene_builder/table/assets/table.glb; do
    [[ -f "$STAGING/source/$path" ]] || { echo "source is missing $path" >&2; exit 4; }
  done
  printf '%s\n' "$SOURCE_SHA256" > "$STAGING/source/.roboscope-source-sha256"
  mv -- "$STAGING/source" "$SOURCE_ROOT"
else
  [[ -f "$SOURCE_ROOT/.roboscope-source-sha256" ]] &&
    [[ "$(cat "$SOURCE_ROOT/.roboscope-source-sha256")" == "$SOURCE_SHA256" ]] || {
      echo "existing source has no matching provenance; use a fresh install directory" >&2; exit 4;
    }
fi
"$UV_BIN" python install 3.11.15 || {
  echo "uv could not install CPython 3.11.15 (found $("$UV_BIN" --version)). If it does not know the option or the version above, update it with: uv self update (or: python -m pip install --upgrade uv)" >&2
  exit 3
}
PYTHON_BIN="$("$UV_BIN" python find --managed-python 3.11.15)"
"$PYTHON_BIN" -c 'import sys; assert sys.version_info[:3] == (3, 11, 15), sys.version'
if [[ ! -x "$ENV_PYTHON" ]]; then
  "$UV_BIN" venv --python "$PYTHON_BIN" "$ENV_PREFIX"
fi
"$ENV_PYTHON" -c 'import sys; assert sys.version_info[:3] == (3, 11, 15), sys.version'
PHYSX_SHA256="$("$ENV_PYTHON" - "$SCRIPT_DIR/benchmark-manifest.json" <<'PY'
import json
import sys
from pathlib import Path

digest = json.loads(Path(sys.argv[1]).read_text())["benchmark_protocols"]["maniskill"]["physx_gpu_library_sha256"]
if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
    raise ValueError("ManiSkill manifest requires a valid physx_gpu_library_sha256")
print(digest)
PY
)"
install -d "$PHYSX_PARENT"
if [[ ! -f "$PHYSX_LIBRARY" ]]; then
  if [[ -n "${MANISKILL_PHYSX_GPU_LIBRARY:-}" ]]; then
    [[ "$(sha256sum "$MANISKILL_PHYSX_GPU_LIBRARY" | awk '{print $1}')" == "$PHYSX_SHA256" ]] || {
      echo "supplied PhysX GPU library checksum mismatch" >&2; exit 4;
    }
    install -m 0644 "$MANISKILL_PHYSX_GPU_LIBRARY" "$PHYSX_LIBRARY"
  else
    install -d "$INSTALL_DIR/downloads"
    PHYSX_ARCHIVE="$INSTALL_DIR/downloads/physx-$PHYSX_VERSION-linux-so.zip"
    if [[ ! -f "$PHYSX_ARCHIVE" ]]; then
      if [[ -n "${ROBOSCOPE_GITHUB_MIRROR:-}" ]]; then
        curl --fail --location --retry 2 --output "$PHYSX_ARCHIVE.part" "${ROBOSCOPE_GITHUB_MIRROR%/}/$PHYSX_URL" || \
          curl --fail --location --retry 3 --output "$PHYSX_ARCHIVE.part" "$PHYSX_URL"
      else
        curl --fail --location --retry 3 --output "$PHYSX_ARCHIVE.part" "$PHYSX_URL"
      fi
      mv -- "$PHYSX_ARCHIVE.part" "$PHYSX_ARCHIVE"
    fi
    "$ENV_PYTHON" - "$PHYSX_ARCHIVE" "$PHYSX_LIBRARY" <<'PY'
import shutil
import sys
import zipfile
from pathlib import Path

with zipfile.ZipFile(sys.argv[1]) as archive:
    members = [name for name in archive.namelist() if Path(name).name == "libPhysXGpu_64.so"]
    if len(members) != 1:
        raise RuntimeError("PhysX release ZIP does not contain exactly one GPU library")
    with archive.open(members[0]) as source, open(sys.argv[2], "wb") as destination:
        shutil.copyfileobj(source, destination)
PY
  fi
fi
[[ "$(sha256sum "$PHYSX_LIBRARY" | awk '{print $1}')" == "$PHYSX_SHA256" ]] || {
  echo "PhysX GPU library checksum mismatch" >&2; exit 4;
}
"$UV_BIN" pip install --python "$ENV_PYTHON" --requirement "$SCRIPT_DIR/runtime-requirements.txt"
"$UV_BIN" pip install --python "$ENV_PYTHON" --no-deps --no-build-isolation "$SOURCE_ROOT"
# Remove any roboscope-kit left in the simulator env by an earlier build; the kit runs from PYTHONPATH.
"$UV_BIN" pip uninstall --python "$ENV_PYTHON" roboscope-kit >/dev/null 2>&1 || true
"$UV_BIN" pip check --python "$ENV_PYTHON"
"$UV_BIN" pip freeze --python "$ENV_PYTHON" > "$INSTALL_DIR/runtime-requirements-resolved.txt"
install -m 0644 "$SCRIPT_DIR/benchmark-manifest.json" "$INSTALL_DIR/benchmark-manifest.json"
install -m 0755 "$SCRIPT_DIR/prepare-assets.py" "$INSTALL_DIR/prepare-assets.py"
IFS=',' read -r -a ASSET_SUITES <<< "${MANISKILL_ASSET_SUITES:-baseline_state_v1}"
IFS=',' read -r -a ASSET_TASKS <<< "${MANISKILL_ASSET_TASKS:-}"
ASSET_ARGUMENTS=()
if [[ -n "${MANISKILL_ASSET_ARCHIVE_DIR:-}" ]]; then
  ASSET_ARGUMENTS+=(--archive-dir "$MANISKILL_ASSET_ARCHIVE_DIR")
fi
for suite in "${ASSET_SUITES[@]}"; do
  [[ -n "$suite" ]] && ASSET_ARGUMENTS+=(--suite "$suite")
done
for task in "${ASSET_TASKS[@]}"; do
  [[ -n "$task" ]] && ASSET_ARGUMENTS+=(--task-id "$task")
done
HOME="$RUNTIME_HOME" "$ENV_PYTHON" -I "$INSTALL_DIR/prepare-assets.py" \
  --benchmark-manifest "$INSTALL_DIR/benchmark-manifest.json" --asset-dir "$ASSET_ROOT" \
  "${ASSET_ARGUMENTS[@]}" --download --output "$INSTALL_DIR/asset-provenance.json"
HOME="$RUNTIME_HOME" "$ENV_PYTHON" -I - "$INSTALL_DIR" "$SOURCE_COMMIT" "$SOURCE_SHA256" "$KIT_VERSION" "$KIT_MODULE" <<'PY'
import hashlib
import json
import sys
from importlib.metadata import version
from pathlib import Path

import mani_skill
import sapien
import sapien.physx
import torch

expected = {
    "mani_skill": "3.0.0b15", "sapien": "3.0.0b1", "gymnasium": "0.29.1",
    "torch": "2.6.0", "numpy": "1.26.4",
}
versions = {name: version(name) for name in expected}
for name, wanted in expected.items():
    if versions[name].split("+")[0] != wanted:
        raise RuntimeError(f"{name} is {versions[name]}, expected {wanted}")
if not torch.cuda.is_available():
    raise RuntimeError("GPU runtime build requires torch.cuda.is_available()")
if sapien.physx.version() != "105.1-physx-5.3.1.patch0":
    raise RuntimeError(f"Unexpected PhysX version: {sapien.physx.version()}")
root = Path(sys.argv[1])
records = []
asset_root = Path(mani_skill.__file__).parent
for relative in (
    "assets/robots/panda/panda_v2.urdf",
    "assets/robots/panda/panda_stick.urdf",
    "utils/scene_builder/table/assets/table.glb",
):
    path = asset_root / relative
    if not path.is_file():
        raise FileNotFoundError(f"Bundled profile asset is missing: {path}")
    records.append({
        "path": relative, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    })
(root / "build-provenance.json").write_text(json.dumps({
    "source_commit": sys.argv[2], "source_archive_sha256": sys.argv[3],
    "python": sys.version, "versions": versions, "kit_version": sys.argv[4],
    "kit_module": sys.argv[5], "maniskill_module": mani_skill.__file__,
    "cuda_runtime": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
    "profile_asset_checksums": records,
    "physx_gpu_library": {
        "version": sapien.physx.version(),
        "relative_path": "home/.sapien/physx/105.1-physx-5.3.1.patch0/libPhysXGpu_64.so",
        "sha256": hashlib.sha256((root / "home/.sapien/physx/105.1-physx-5.3.1.patch0/libPhysXGpu_64.so").read_bytes()).hexdigest(),
    },
    "manifest_sha256": hashlib.sha256((root / "benchmark-manifest.json").read_bytes()).hexdigest(),
    "asset_provenance": "asset-provenance.json",
    "scope": "Manifest-driven ManiSkill state/RGB suites; representative runtime validation",
}, indent=2) + "\n", encoding="utf-8")
print(json.dumps(versions))
PY
SELF_TEST_OUTPUT="$INSTALL_DIR/self-test-$(date -u +%Y%m%dT%H%M%SZ)-$$"
env -u PYTHONNOUSERSITE "$KIT_PYTHON" -m roboscope_kit check maniskill "$INSTALL_DIR" --output-dir "$SELF_TEST_OUTPUT"
echo "Built ManiSkill $SOURCE_COMMIT in $INSTALL_DIR"
echo "Self-test evidence: $SELF_TEST_OUTPUT"

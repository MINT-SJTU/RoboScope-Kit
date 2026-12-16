#!/usr/bin/env bash
set -Eeuo pipefail

# Build the LIBERO-Max benchmark environment under <install-dir>:
#
#   <install-dir>/
#     benchmark-manifest.json   this directory's manifest; runtime paths are relative to it
#     upstream-files.sha256     SHA-256 of every LIBERO-MAX file the evaluation runs or depends on
#     pro-files.sha256          SHA-256 of every LIBERO-PRO BDDL and initial-state file
#     LIBERO-MAX/               liberomax/LIBERO-MAX at SOURCE_REF, checked against upstream-files.sha256
#     LIBERO-PRO/               Zxy-MLlab/LIBERO-PRO at PRO_REF, the revision LIBERO-MAX was released on
#     libero-pro-data/          bddl_files/ and init_files/ of zhouxueyang/LIBERO-Pro at PRO_FILES_REVISION
#     libero_plus/              LIBERO-plus substrate runtime (linked from ROBOSCOPE_RUNTIME_LIBERO_PLUS or built);
#                               its interpreter and LIBERO-plus checkout run the plus cases
#     libero_pro/               LIBERO-Pro runtime (linked from ROBOSCOPE_RUNTIME_LIBERO_PRO or built); only its
#                               interpreter is used, with LIBERO-PRO/ above as the source tree
#     config/libero-plus/       LIBERO path config of the plus substrate (docs/RUNTIME_INTEGRATION.md)
#     config/libero-pro/        LIBERO path config of the PRO substrate (scripts/setup_libero_pro_substrate.py)
#     self-test/                output of `roboscope check libero_max`
#
# Usage: build-runtime.sh <install-dir>
# Then:  roboscope eval libero_max lite --runtime <install-dir> ...
#
# Optional inputs:
#   LIBERO_MAX_URL                mirror of liberomax/LIBERO-MAX serving SOURCE_REF
#   LIBERO_PRO_URL                mirror of Zxy-MLlab/LIBERO-PRO serving PRO_REF
#   HF_ENDPOINT                   Hugging Face mirror (default https://huggingface.co)
#   LIBERO_MAX_PRO_FILES_URL      base URL serving the LIBERO-Pro dataset files at PRO_FILES_REVISION
#   ROBOSCOPE_RUNTIME_LIBERO_PLUS existing built LIBERO-Plus runtime to reuse via symlink
#   ROBOSCOPE_RUNTIME_LIBERO_PRO  existing built LIBERO-Pro runtime to reuse via symlink
#   KIT_PYTHON                    Python 3.11+ importing roboscope_kit (default: python3)

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
[[ $# -eq 1 ]] || {
  echo "usage: $0 <install-dir>" >&2
  exit 2
}
install -d -m 0755 "$1"
INSTALL_DIR="$(cd -- "$1" && pwd -P)"

MANIFEST="${SCRIPT_DIR}/benchmark-manifest.json"
UPSTREAM_SUMS="${SCRIPT_DIR}/upstream-files.sha256"
UPSTREAM_SUMS_SHA256="14d27e50425c2ddcc8b8a35824fe1b0fd81c8a2d4bbf40c5e7f8dc34f24061a8"
UPSTREAM_SUMS_FILES=29
PRO_SUMS="${SCRIPT_DIR}/pro-files.sha256"
PRO_SUMS_SHA256="d2d0edf7aaa198435a6b758bc970393e62e2144613d404e688a264c99f9dcf2d"
PRO_SUMS_FILES=670
SOURCE_ROOT="${INSTALL_DIR}/LIBERO-MAX"
SOURCE_URL="${LIBERO_MAX_URL:-https://github.com/liberomax/LIBERO-MAX}"
SOURCE_REF="01625e290b1aa07511bdc820781e635e851353cc"
MAX8000_SHA256="d26c38517b08709645a44b7fcf572f47eca056f7d01f1a7f5555dacf159dd1ed"
LITE_SHA256="0f2b7fc879e91f1ab85156f005adbb708c68966c631603f179f8153f4f2e22f7"
PLUS_REF="4976dc30028e805ff8094b55501d532c48fec182"
PRO_ROOT="${INSTALL_DIR}/LIBERO-PRO"
PRO_URL="${LIBERO_PRO_URL:-https://github.com/Zxy-MLlab/LIBERO-PRO}"
PRO_REF="2b910b5b5f53016bef9907632f6f840f1ce2229c"
PRO_FILES_REPO="zhouxueyang/LIBERO-Pro"
PRO_FILES_REVISION="c86fc3b8293185a6f373677018ff3e37f8391602"
HF_ENDPOINT_BASE="${HF_ENDPOINT:-https://huggingface.co}"
HF_ENDPOINT_BASE="${HF_ENDPOINT_BASE%/}"
PRO_FILES_URL="${LIBERO_MAX_PRO_FILES_URL:-${HF_ENDPOINT_BASE}/datasets/${PRO_FILES_REPO}/resolve/${PRO_FILES_REVISION}}"
PRO_DATA="${INSTALL_DIR}/libero-pro-data"
KIT_PYTHON="${KIT_PYTHON:-python3}"

fail() {
  echo "$1" >&2
  exit "${2:-3}"
}

check_list() {
  local list="$1" digest="$2" count="$3"
  [[ -f "${list}" ]] || fail "LIBERO-Max checksum list is missing: ${list}"
  [[ "$(sha256sum "${list}" | cut -d' ' -f1)" == "${digest}" ]] ||
    fail "${list##*/} does not match its pinned SHA-256 ${digest}"
  [[ "$(wc -l <"${list}")" -eq "${count}" ]] || fail "${list##*/} must list ${count} files"
}

# Fetch one commit into <dir> (or keep an existing checkout at that commit) and refuse local edits.
checkout_pinned() {
  local dir="$1" url="$2" ref="$3" name="$4"
  if [[ -d "${dir}" ]]; then
    local actual
    actual="$(git -C "${dir}" rev-parse HEAD)"
    [[ "${actual}" == "${ref}" ]] || fail "${dir} is at ${actual}, expected ${ref}; remove it to rebuild" 4
  else
    git init --quiet "${STAGING}/${name}"
    git -C "${STAGING}/${name}" fetch --quiet --depth 1 "${url}" "${ref}"
    git -C "${STAGING}/${name}" checkout --quiet --detach FETCH_HEAD
    [[ "$(git -C "${STAGING}/${name}" rev-parse HEAD)" == "${ref}" ]] ||
      fail "${url} served a different commit than ${ref}" 4
    mv -- "${STAGING}/${name}" "${dir}"
  fi
  [[ -z "$(git -C "${dir}" status --porcelain --untracked-files=no)" ]] ||
    fail "${dir} has local changes to tracked files; remove it to rebuild" 5
}

[[ "$(uname -s):$(uname -m)" == "Linux:x86_64" ]] || fail "LIBERO-Max runtime builds require Linux x86_64"
[[ -f "${MANIFEST}" ]] || fail "LIBERO-Max manifest is missing: ${MANIFEST}"
check_list "${UPSTREAM_SUMS}" "${UPSTREAM_SUMS_SHA256}" "${UPSTREAM_SUMS_FILES}"
check_list "${PRO_SUMS}" "${PRO_SUMS_SHA256}" "${PRO_SUMS_FILES}"
for tool in git sha256sum; do
  command -v "${tool}" >/dev/null || fail "${tool} is required to build the LIBERO-Max runtime"
done
"${KIT_PYTHON}" -c 'import roboscope_kit' 2>/dev/null ||
  fail "KIT_PYTHON=${KIT_PYTHON} cannot import roboscope_kit; install roboscope-kit into it or set KIT_PYTHON"

STAGING="$(mktemp -d "${INSTALL_DIR}/.build.XXXXXX")"
trap 'rm -rf -- "${STAGING}"' EXIT

# LIBERO-MAX: frozen track manifests and every other pinned upstream file.
checkout_pinned "${SOURCE_ROOT}" "${SOURCE_URL}" "${SOURCE_REF}" LIBERO-MAX
(
  cd -- "${SOURCE_ROOT}"
  printf '%s  %s\n%s  %s\n' \
    "${MAX8000_SHA256}" "benchmark/max8000/libero_max_8000.json" \
    "${LITE_SHA256}" "benchmark/lite/libero_max_lite.json" |
    sha256sum --check --quiet --strict -
) || fail "LIBERO-Max track manifests failed SHA-256 verification" 5
(cd -- "${SOURCE_ROOT}" && sha256sum --check --quiet --strict "${UPSTREAM_SUMS}") ||
  fail "LIBERO-MAX upstream files do not match upstream-files.sha256" 5

# Substrate interpreters: reuse already-built Kit runtimes when registered, or build them. A substrate build
# writes its benchmark-manifest.json only after it finished, so an interrupted one is resumed here.
PLUS_TARGET="${INSTALL_DIR}/libero_plus"
if [[ -n "${ROBOSCOPE_RUNTIME_LIBERO_PLUS:-}" && -d "${ROBOSCOPE_RUNTIME_LIBERO_PLUS}" ]]; then
  ln -sfn "$(realpath -e "${ROBOSCOPE_RUNTIME_LIBERO_PLUS}")" "${PLUS_TARGET}"
elif [[ ! -f "${PLUS_TARGET}/benchmark-manifest.json" ]]; then
  bash "${SCRIPT_DIR}/../libero_plus/build-runtime.sh" "${PLUS_TARGET}"
fi
PRO_TARGET="${INSTALL_DIR}/libero_pro"
if [[ -n "${ROBOSCOPE_RUNTIME_LIBERO_PRO:-}" && -d "${ROBOSCOPE_RUNTIME_LIBERO_PRO}" ]]; then
  ln -sfn "$(realpath -e "${ROBOSCOPE_RUNTIME_LIBERO_PRO}")" "${PRO_TARGET}"
elif [[ ! -f "${PRO_TARGET}/benchmark-manifest.json" ]]; then
  bash "${SCRIPT_DIR}/../libero_pro/build-runtime.sh" "${PRO_TARGET}"
fi
PLUS_ROOT="${PLUS_TARGET}/LIBERO-plus"
[[ "$(git -C "${PLUS_ROOT}" rev-parse HEAD)" == "${PLUS_REF}" ]] ||
  fail "${PLUS_ROOT} is not LIBERO-plus ${PLUS_REF}, the revision LIBERO-MAX was released on" 4
[[ -z "$(git -C "${PLUS_ROOT}" status --porcelain --untracked-files=no)" ]] ||
  fail "${PLUS_ROOT} has local changes to tracked files" 5

# LIBERO-PRO source at the release revision (codex/pr1-bddl-robustness, recorded in pro_source_lock.json),
# and the dataset files scripts/setup_libero_pro_substrate.py downloads, each checked against its SHA-256.
checkout_pinned "${PRO_ROOT}" "${PRO_URL}" "${PRO_REF}" LIBERO-PRO
for relative in libero/libero/assets libero/libero/envs/perturbation_config.py \
  libero/libero/envs/robustness_perturbations.py; do
  [[ -e "${PRO_ROOT}/${relative}" ]] || fail "LIBERO-PRO source tree is missing ${relative}" 5
done
PRO_BATCH="${STAGING}/pro-files.json"
"${KIT_PYTHON}" - "${PRO_SUMS}" "${PRO_DATA}" "${PRO_FILES_URL}" "${PRO_BATCH}" <<'PY'
import json
import re
import sys
from pathlib import Path

sums_path, data_root, files_url, batch_path = sys.argv[1:5]
allowed = re.compile(r"^(bddl_files|init_files)/[A-Za-z0-9_./-]+\.(bddl|init|pruned_init)$")
jobs = []
for raw in Path(sums_path).read_text(encoding="utf-8").splitlines():
    digest, relative = raw.split("  ", 1)
    if not allowed.fullmatch(relative) or ".." in Path(relative).parts:
        raise SystemExit(f"unexpected path in pro-files.sha256: {relative}")
    jobs.append(
        {"url": f"{files_url}/{relative}", "sha256": digest, "output": str(Path(data_root) / relative), "label": relative}
    )
Path(batch_path).write_text(json.dumps(jobs), encoding="utf-8")
PY
"${KIT_PYTHON}" -m roboscope_kit.build_fetch stage assets running "Download LIBERO-Pro dataset files (670)"
"${KIT_PYTHON}" -m roboscope_kit.build_fetch batch \
  --manifest "${PRO_BATCH}" --jobs 8 --label "LIBERO-Pro dataset files" ||
  fail "LIBERO-Pro dataset files failed to download for revision ${PRO_FILES_REVISION}" 5
(cd -- "${PRO_DATA}" && sha256sum --check --quiet --strict "${PRO_SUMS}") ||
  fail "LIBERO-Pro dataset files do not match pro-files.sha256" 5

# LIBERO path configs, as docs/RUNTIME_INTEGRATION.md and setup_libero_pro_substrate.py write them.
"${KIT_PYTHON}" - "${INSTALL_DIR}" "${PLUS_ROOT}" "${PRO_ROOT}" "${PRO_DATA}" <<'PY'
import json
import sys
from pathlib import Path

install, plus_root, pro_root, pro_data = (Path(value) for value in sys.argv[1:5])
plus = plus_root / "libero" / "libero"
pro = pro_root / "libero" / "libero"
configs = {
    "libero-plus": {
        "benchmark_root": plus,
        "bddl_files": plus / "bddl_files",
        "init_states": plus / "init_files",
        "assets": plus / "assets",
        "datasets": install / "datasets" / "libero-plus",
    },
    "libero-pro": {
        "benchmark_root": pro,
        "bddl_files": pro_data / "bddl_files",
        "init_states": pro_data / "init_files",
        "assets": pro / "assets",
        "datasets": pro_data,
    },
}
for name, paths in configs.items():
    directory = install / "config" / name
    directory.mkdir(parents=True, exist_ok=True)
    config = {key: str(value.resolve()) for key, value in sorted(paths.items())}
    (directory / "config.yaml").write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")
PY

cp -- "${UPSTREAM_SUMS}" "${INSTALL_DIR}/upstream-files.sha256"
cp -- "${PRO_SUMS}" "${INSTALL_DIR}/pro-files.sha256"
cp -- "${MANIFEST}" "${INSTALL_DIR}/benchmark-manifest.json"
"${KIT_PYTHON}" -m roboscope_kit check libero_max "${INSTALL_DIR}" --output-dir "${INSTALL_DIR}/self-test"

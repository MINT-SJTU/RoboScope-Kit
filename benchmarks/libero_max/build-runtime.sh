#!/usr/bin/env bash
set -Eeuo pipefail

# Build the LIBERO-Max benchmark environment under <install-dir>:
#
#   <install-dir>/
#     benchmark-manifest.json   this directory's manifest; runtime paths are relative to it
#     LIBERO-MAX/               liberomax/LIBERO-MAX at SOURCE_REF with SHA-256 verified manifests
#     upstream-files.sha256     SHA-256 of every upstream file the protocol depends on; checked here, by
#                               `roboscope check` and by every Worker
#     libero_plus/              LIBERO-Plus substrate runtime (linked from ROBOSCOPE_RUNTIME_LIBERO_PLUS or built)
#     libero_pro/               LIBERO-Pro substrate runtime (linked from ROBOSCOPE_RUNTIME_LIBERO_PRO or built)
#     self-test/                output of `roboscope check libero_max`
#
# Usage: build-runtime.sh <install-dir>
# Then:  roboscope eval libero_max max8000 --runtime <install-dir> ...
#
# Optional inputs:
#   LIBERO_MAX_URL                mirror of liberomax/LIBERO-MAX serving SOURCE_REF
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
UPSTREAM_SUMS_SHA256="8592ad993e70ec5b2af29fd890ad02b6e189953c70ac6836bb4568953ba3f613"
UPSTREAM_SUMS_FILES=27
SOURCE_ROOT="${INSTALL_DIR}/LIBERO-MAX"
SOURCE_URL="${LIBERO_MAX_URL:-https://github.com/liberomax/LIBERO-MAX}"
SOURCE_REF="01625e290b1aa07511bdc820781e635e851353cc"
MAX8000_SHA256="d26c38517b08709645a44b7fcf572f47eca056f7d01f1a7f5555dacf159dd1ed"
LITE_SHA256="0f2b7fc879e91f1ab85156f005adbb708c68966c631603f179f8153f4f2e22f7"
KIT_PYTHON="${KIT_PYTHON:-python3}"

fail() {
  echo "$1" >&2
  exit "${2:-3}"
}

[[ "$(uname -s):$(uname -m)" == "Linux:x86_64" ]] || fail "LIBERO-Max runtime builds require Linux x86_64"
[[ -f "${MANIFEST}" ]] || fail "LIBERO-Max manifest is missing: ${MANIFEST}"
[[ -f "${UPSTREAM_SUMS}" ]] || fail "LIBERO-Max checksum list is missing: ${UPSTREAM_SUMS}"
for tool in git sha256sum; do
  command -v "${tool}" >/dev/null || fail "${tool} is required to build the LIBERO-Max runtime"
done
[[ "$(sha256sum "${UPSTREAM_SUMS}" | cut -d' ' -f1)" == "${UPSTREAM_SUMS_SHA256}" ]] ||
  fail "upstream-files.sha256 does not match its pinned SHA-256 ${UPSTREAM_SUMS_SHA256}"
[[ "$(wc -l <"${UPSTREAM_SUMS}")" -eq "${UPSTREAM_SUMS_FILES}" ]] ||
  fail "upstream-files.sha256 must list ${UPSTREAM_SUMS_FILES} files"
"${KIT_PYTHON}" -c 'import roboscope_kit' 2>/dev/null ||
  fail "KIT_PYTHON=${KIT_PYTHON} cannot import roboscope_kit; install roboscope-kit into it or set KIT_PYTHON"

STAGING="$(mktemp -d "${INSTALL_DIR}/.build.XXXXXX")"
trap 'rm -rf -- "${STAGING}"' EXIT

if [[ -d "${SOURCE_ROOT}" ]]; then
  ACTUAL_REF="$(git -C "${SOURCE_ROOT}" rev-parse HEAD)"
  [[ "${ACTUAL_REF}" == "${SOURCE_REF}" ]] ||
    fail "${SOURCE_ROOT} is at ${ACTUAL_REF}, expected ${SOURCE_REF}; remove it to rebuild" 4
else
  git init --quiet "${STAGING}/LIBERO-MAX"
  git -C "${STAGING}/LIBERO-MAX" fetch --quiet --depth 1 "${SOURCE_URL}" "${SOURCE_REF}"
  git -C "${STAGING}/LIBERO-MAX" checkout --quiet --detach FETCH_HEAD
  [[ "$(git -C "${STAGING}/LIBERO-MAX" rev-parse HEAD)" == "${SOURCE_REF}" ]] ||
    fail "${SOURCE_URL} served a different commit than ${SOURCE_REF}" 4
  mv -- "${STAGING}/LIBERO-MAX" "${SOURCE_ROOT}"
fi
[[ -z "$(git -C "${SOURCE_ROOT}" status --porcelain --untracked-files=no)" ]] ||
  fail "${SOURCE_ROOT} has local changes to tracked files; remove it to rebuild" 5

# Verify the frozen track manifests and every other pinned upstream file against their SHA-256 digests.
(
  cd -- "${SOURCE_ROOT}"
  printf '%s  %s\n%s  %s\n' \
    "${MAX8000_SHA256}" "benchmark/max8000/libero_max_8000.json" \
    "${LITE_SHA256}" "benchmark/lite/libero_max_lite.json" |
    sha256sum --check --quiet --strict -
) || fail "LIBERO-Max track manifests failed SHA-256 verification" 5
(cd -- "${SOURCE_ROOT}" && sha256sum --check --quiet --strict "${UPSTREAM_SUMS}") ||
  fail "LIBERO-MAX upstream files do not match upstream-files.sha256" 5

# Reuse already-built sibling runtimes when registered, or build them under <install-dir>.
PLUS_TARGET="${INSTALL_DIR}/libero_plus"
if [[ -n "${ROBOSCOPE_RUNTIME_LIBERO_PLUS:-}" && -d "${ROBOSCOPE_RUNTIME_LIBERO_PLUS}" ]]; then
  ln -sfn "$(realpath -e "${ROBOSCOPE_RUNTIME_LIBERO_PLUS}")" "${PLUS_TARGET}"
elif [[ ! -e "${PLUS_TARGET}" ]]; then
  bash "${SCRIPT_DIR}/../libero_plus/build-runtime.sh" "${PLUS_TARGET}"
fi

PRO_TARGET="${INSTALL_DIR}/libero_pro"
if [[ -n "${ROBOSCOPE_RUNTIME_LIBERO_PRO:-}" && -d "${ROBOSCOPE_RUNTIME_LIBERO_PRO}" ]]; then
  ln -sfn "$(realpath -e "${ROBOSCOPE_RUNTIME_LIBERO_PRO}")" "${PRO_TARGET}"
elif [[ ! -e "${PRO_TARGET}" ]]; then
  bash "${SCRIPT_DIR}/../libero_pro/build-runtime.sh" "${PRO_TARGET}"
fi

cp -- "${UPSTREAM_SUMS}" "${INSTALL_DIR}/upstream-files.sha256"
cp -- "${MANIFEST}" "${INSTALL_DIR}/benchmark-manifest.json"
"${KIT_PYTHON}" -m roboscope_kit check libero_max "${INSTALL_DIR}" --output-dir "${INSTALL_DIR}/self-test"

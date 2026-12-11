#!/usr/bin/env bash
set -euo pipefail
# Usage: build-runtime.sh INSTALL_DIR
# Needs Linux x86_64, Python 3.10 (PYTHON310 selects it), git, curl, unzip, a C++ toolchain, a CUDA compiler
# (nvcc on PATH or under CUDA_HOME), an NVIDIA Vulkan driver, and KIT_PYTHON importing roboscope_kit.
#
# The RoboTwin assets (about 15 GB at the revision pinned below) come from the first of:
#   ROBOINF_ASSETS            an existing RoboTwin assets directory with expanded planner configurations,
#                             linked as it is;
#   ROBOSCOPE_RUNTIME_ROBOTWIN  a RoboTwin runtime built by the Kit (`roboscope build` sets this for a
#                             registered one): its assets are the same pinned archives, so they are copied
#                             with hard links, or as files when the runtime is on another file system;
#   a download of the three archives.
# Re-running on an existing INSTALL_DIR keeps every finished step: the environment, the CuRobo build, the
# checkouts and each asset archive in place. An interrupted archive download resumes.
fail() { echo "$1" >&2; exit "${2:-1}"; }
root=$(realpath -m "${1:?usage: build-runtime.sh INSTALL_DIR}")
src=$(dirname "$(realpath "$0")")
python=${PYTHON310:-python3.10}
KIT_PYTHON=${KIT_PYTHON:-python3}
for tool in git curl unzip sha256sum; do
  command -v "$tool" >/dev/null || fail "$tool is required to build the RoboInF runtime"
done
command -v "$python" >/dev/null || fail "Python 3.10 is required: install it or set PYTHON310 to its interpreter"
"$python" -c 'import sys; assert sys.version_info[:2] == (3, 10)' || fail "$python is not Python 3.10; set PYTHON310"
command -v nvcc >/dev/null || [[ -x ${CUDA_HOME:-/usr/local/cuda}/bin/nvcc ]] ||
  fail "a CUDA compiler is required to build CuRobo: put nvcc on PATH or set CUDA_HOME"
"$KIT_PYTHON" -c 'import roboscope_kit' 2>/dev/null ||
  fail "KIT_PYTHON=$KIT_PYTHON cannot import roboscope_kit; install roboscope-kit into it or set KIT_PYTHON"
archives=(background_texture embodiments objects)
# The planner configuration each embodiment's *_tmp.yml expands to must be there: RoboTwin reads only those.
expanded() {
  local template
  while read -r template; do [[ -f ${template%_tmp.yml}.yml ]] || return 1; done \
    < <(find -L "$1/embodiments" -name '*_tmp.yml')
}
linked=
if [[ -n ${ROBOINF_ASSETS:-} ]]; then
  linked=$(realpath -e "$ROBOINF_ASSETS")
  for part in "${archives[@]}"; do
    [[ -d $linked/$part ]] || fail "ROBOINF_ASSETS has no $part directory: $linked"
  done
  expanded "$linked" || fail "ROBOINF_ASSETS has planner templates that are not expanded (curobo*.yml): $linked"
fi
assets="$root/RoboTwin/assets"
if [[ -n $linked && -d $assets && ! -L $assets ]]; then
  fail "$assets already holds this runtime's own assets; unset ROBOINF_ASSETS, or remove that directory to link $linked"
fi
reuse=
if [[ -n ${ROBOSCOPE_RUNTIME_ROBOTWIN:-} && -d $ROBOSCOPE_RUNTIME_ROBOTWIN/RoboTwin/assets ]]; then
  reuse=$(realpath -e "$ROBOSCOPE_RUNTIME_ROBOTWIN/RoboTwin/assets")
fi
mkdir -p "$root"
export PYTHONNOUSERSITE=1
unset PYTHONPATH
py="$root/sim-env/bin/python"
[[ -x $py ]] || "$python" -m venv "$root/sim-env"
constraints="$src/constraints-sim.txt"
requirements_file="$src/requirements-sim.txt"
if [[ -n "${PIP_INDEX_URL:-}" ]]; then
  # When a PyPI mirror is configured, resolve the pinned toppra wheel through that mirror instead of
  # fetching directly from files.pythonhosted.org; version pinning and post-install checks stay intact.
  requirements_file="$root/.requirements-sim.mirror.txt"
  sed 's|^toppra @ https://files\.pythonhosted\.org/.*|toppra==0.6.10|' \
    "$src/requirements-sim.txt" > "$requirements_file"
fi
"$py" -m pip install -c "$constraints" pip setuptools
"$py" -m pip install -c "$constraints" --build-constraint "$constraints" -r "$requirements_file"

fetch_commit() {
  local url=$1 commit=$2 dir=$3
  [[ $(git -C "$dir" rev-parse HEAD 2>/dev/null) != "$commit" ]] || return 0
  git init --quiet "$dir"
  git -C "$dir" fetch --depth 1 "$url" "$commit"
  git -C "$dir" checkout --quiet --detach FETCH_HEAD
  test "$(git -C "$dir" rev-parse HEAD)" = "$commit"
}
fetch_commit https://github.com/NVlabs/curobo.git d64c4b005459db10c5dd867d8b30a87d5bda9bdb "$root/curobo"
# A depth-one SHA fetch does not include the release tag used by setuptools-scm.
# The CUDA build takes a long time, so an installed CuRobo is kept.
"$py" -m pip show --quiet nvidia-curobo 2>/dev/null || SETUPTOOLS_SCM_PRETEND_VERSION_FOR_NVIDIA_CUROBO=0.7.8 \
  "$py" -m pip install -c "$constraints" --no-build-isolation "$root/curobo"
"$py" -m pip check
mkdir -p "$root/data/evaluation"
fetch_commit https://github.com/SJTU-DeepVisionLab/RoboInF.git d9922020e6b32136b759cfe82d1e0e5536a7a0a6 "$root/RoboInF"
if [[ ! -d $root/RoboTwin ]]; then
  rm -rf "$root/RoboTwin.partial"
  cp -R "$root/RoboInF/third_party/robotwin" "$root/RoboTwin.partial"
  mv "$root/RoboTwin.partial" "$root/RoboTwin"
fi
if [[ -n $linked ]]; then
  ln -sfn "$linked" "$assets"
elif [[ -L $assets ]]; then
  # An earlier build linked these assets. They belong to their owner, so nothing is written through the link.
  echo "Keeping the linked RoboTwin assets: $(realpath -e "$assets")"
  expanded "$assets" || fail "the linked assets lost their expanded planner configurations: $(realpath "$assets")"
else
  # The three archives RoboTwin's own assets/_download.py fetches, at the revision the Kit's RoboTwin runtime pins.
  assets_url="${HF_ENDPOINT:-https://huggingface.co}/datasets/TianxingChen/RoboTwin2.0/resolve/3dc3b798668feb99ac61cc9086d84cbcc3d79186"
  mkdir -p "$assets"
  if [[ -z $reuse ]]; then
    batch_file="$assets/.roboscope-assets-batch.json"
    "$KIT_PYTHON" - "$assets" "$assets_url" "$batch_file" <<'PY'
import json
import sys
from pathlib import Path

assets_dir, url_base, out_path = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
specs = [
    ("background_texture", "54ede0fb5b783e0faa2bc98720d3affd6ca3bb9280b225b48c1aafaf31473070"),
    ("embodiments", "85ffeff55a5066def5931224a85cfa3f8abaa1fbf779bd17789a7fb3f85bc789"),
    ("objects", "6aa56b3cf1e1064f7c809308144da36b00815f8b137fef2d7e4de856f8becf27"),
]
jobs = []
for archive, digest in specs:
    if (assets_dir / f".{archive}.extracted").is_file():
        continue
    jobs.append({
        "url": f"{url_base}/{archive}.zip",
        "sha256": digest,
        "output": str(assets_dir / f"{archive}.zip"),
        "label": f"{archive}.zip",
    })
out_path.write_text(json.dumps(jobs), encoding="utf-8")
PY
    if [[ -s "$batch_file" ]] && grep -q '"url"' "$batch_file"; then
      "$KIT_PYTHON" -m roboscope_kit.build_fetch stage assets running "Download & verify RoboInF assets"
      "$KIT_PYTHON" -m roboscope_kit.build_fetch batch --manifest "$batch_file" --jobs 2
    fi
    rm -f -- "$batch_file"
  fi
  while read -r archive size sha256; do
    [[ ! -f $assets/.$archive.extracted ]] || continue
    if [[ -n $reuse && -d $reuse/$archive ]]; then
      echo "Copying $archive from the RoboTwin runtime: $reuse"
      rm -rf "$assets/$archive.partial" "${assets:?}/$archive"
      cp -al "$reuse/$archive" "$assets/$archive.partial" 2>/dev/null || {
        rm -rf "$assets/$archive.partial"
        cp -a "$reuse/$archive" "$assets/$archive.partial"
      }
      mv "$assets/$archive.partial" "$assets/$archive"
    else
      zip="$assets/$archive.zip"
      echo "$sha256  $zip" | sha256sum -c --status - 2>/dev/null || {
        echo "Downloading $archive.zip ($size GB)"
        "$KIT_PYTHON" -m roboscope_kit.build_fetch get \
          --url "$assets_url/$archive.zip" --sha256 "$sha256" --output "$zip" --label "$archive.zip"
      }
      echo "$sha256  $zip" | sha256sum -c -
      unzip -q -o "$zip" -d "$assets"
      rm -rf "$zip" "$zip.part" "$zip.part.meta.json" "$assets/__MACOSX"
    fi
    touch "$assets/.$archive.extracted"
  done <<'ARCHIVES'
background_texture 11.0 54ede0fb5b783e0faa2bc98720d3affd6ca3bb9280b225b48c1aafaf31473070
embodiments 0.2 85ffeff55a5066def5931224a85cfa3f8abaa1fbf779bd17789a7fb3f85bc789
objects 3.7 6aa56b3cf1e1064f7c809308144da36b00815f8b137fef2d7e4de856f8becf27
ARCHIVES
  # Expand the planner configurations for this install: each *_tmp.yml names the assets through ${ASSETS_PATH}.
  # A configuration copied with a hard link is replaced, not rewritten, so the RoboTwin runtime keeps its own.
  "$py" -I - "$root/RoboTwin" <<'PY'
import sys
from pathlib import Path

root = Path(sys.argv[1])
templates = tuple((root / "assets/embodiments").rglob("*_tmp.yml"))
if not templates:
    raise SystemExit("RoboTwin planner configuration templates are missing")
for template in templates:
    text = template.read_text().replace("${ASSETS_PATH}", str(root)).replace("$ASSETS_PATH", str(root))
    target = template.with_name(template.name.replace("_tmp.yml", ".yml"))
    target.unlink(missing_ok=True)
    target.write_text(text)
PY
fi
(cd "$root/RoboTwin" && sha256sum -c "$root/RoboInF/roboinf_benchmark/robotwin.sha256")
for file in test-cases test-scenes; do
  if [[ -n ${ROBOINF_EVALUATION_DIR:-} ]]; then
    cp "$ROBOINF_EVALUATION_DIR/$file.jsonl" "$root/data/evaluation/"
  else
    curl -fLsS --retry 3 \
    "${HF_ENDPOINT:-https://huggingface.co}/datasets/JGuo666/RoboInF-4K/resolve/1893df2369cd9316f4ef56928252ae309d90471d/evaluation/$file.jsonl" \
    -o "$root/data/evaluation/$file.jsonl"
  fi
done
PYTHONPATH="$root/RoboInF" "$root/sim-env/bin/python" -m roboinf_benchmark inspect --domain test --data "$root/data"
install -m644 "$src"/{sim_case.py,shadow.py,joint_runtime.py,benchmark-manifest.json} "$root"
install -m644 "$src/../robotwin/roboscope_robotwin_launcher.py" "$root/robotwin_runtime.py"
install -m755 "$src/replay-judge.sh" "$root"
rm -rf "$root/self-test"
"$KIT_PYTHON" -m roboscope_kit check roboinf "$root" --output-dir "$root/self-test" ||
  fail "the RoboInF runtime in $root failed its self-test; on a host without a display, see the Vulkan note in benchmarks/roboinf/README.md"
echo "Built RoboInF in $root"

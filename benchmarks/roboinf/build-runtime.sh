#!/usr/bin/env bash
set -euo pipefail
# Usage: build-runtime.sh INSTALL_DIR
# The build downloads the RoboTwin assets (about 15 GB) at the revision pinned below. Set ROBOINF_ASSETS to an
# existing RoboTwin assets directory with expanded planner configurations to link that directory instead.
# Re-running on an existing INSTALL_DIR keeps every finished step: the environment, the CuRobo build, the
# checkouts and each downloaded asset archive. An interrupted archive download resumes.
root=$(realpath "${1:?usage: build-runtime.sh INSTALL_DIR}")
src=$(dirname "$(realpath "$0")")
assets=
if [[ -n ${ROBOINF_ASSETS:-} ]]; then
  assets=$(realpath -e "$ROBOINF_ASSETS")
  for part in background_texture embodiments objects; do
    test -d "$assets/$part" || { echo "ROBOINF_ASSETS has no $part directory: $assets" >&2; exit 1; }
  done
fi
mkdir -p "$root"
export PYTHONNOUSERSITE=1
unset PYTHONPATH
python=${PYTHON310:-python3.10}
"$python" -c 'import sys; assert sys.version_info[:2] == (3, 10)'
py="$root/sim-env/bin/python"
[[ -x $py ]] || "$python" -m venv "$root/sim-env"
constraints="$src/constraints-sim.txt"
"$py" -m pip install -c "$constraints" pip setuptools
"$py" -m pip install -c "$constraints" --build-constraint "$constraints" -r "$src/requirements-sim.txt"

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
if [[ -n $assets ]]; then
  ln -sfn "$assets" "$root/RoboTwin/assets"
else
  # The three archives RoboTwin's own assets/_download.py fetches, at the revision the Kit's RoboTwin runtime pins.
  assets_url="${HF_ENDPOINT:-https://huggingface.co}/datasets/TianxingChen/RoboTwin2.0/resolve/3dc3b798668feb99ac61cc9086d84cbcc3d79186"
  mkdir -p "$root/RoboTwin/assets"
  while read -r archive sha256; do
    zip="$root/RoboTwin/assets/$archive.zip"
    [[ ! -f $root/RoboTwin/assets/.$archive.extracted ]] || continue
    echo "$sha256  $zip" | sha256sum -c --status - 2>/dev/null ||
      curl -fLsS --retry 5 -C - "$assets_url/$archive.zip" -o "$zip"
    echo "$sha256  $zip" | sha256sum -c -
    unzip -q -o "$zip" -d "$root/RoboTwin/assets"
    touch "$root/RoboTwin/assets/.$archive.extracted"
    rm -rf "$zip" "$root/RoboTwin/assets/__MACOSX"
  done <<'ARCHIVES'
background_texture 54ede0fb5b783e0faa2bc98720d3affd6ca3bb9280b225b48c1aafaf31473070
embodiments 85ffeff55a5066def5931224a85cfa3f8abaa1fbf779bd17789a7fb3f85bc789
objects 6aa56b3cf1e1064f7c809308144da36b00815f8b137fef2d7e4de856f8becf27
ARCHIVES
  # Expand the planner configurations: each *_tmp.yml names the assets through ${ASSETS_PATH}.
  "$py" -I - "$root/RoboTwin" <<'PY'
import sys
from pathlib import Path

root = Path(sys.argv[1])
templates = tuple((root / "assets/embodiments").rglob("*_tmp.yml"))
if not templates:
    raise SystemExit("RoboTwin planner configuration templates are missing")
for template in templates:
    text = template.read_text().replace("${ASSETS_PATH}", str(root)).replace("$ASSETS_PATH", str(root))
    template.with_name(template.name.replace("_tmp.yml", ".yml")).write_text(text)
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

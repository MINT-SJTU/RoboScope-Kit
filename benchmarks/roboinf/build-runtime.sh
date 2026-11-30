#!/usr/bin/env bash
set -euo pipefail
: "${ROBOINF_ASSETS:?provide the licensed and expanded RoboTwin assets directory}"
root=$(realpath "${1:?usage: build-runtime.sh INSTALL_DIR}")
src=$(dirname "$(realpath "$0")")
assets=$(realpath -e "$ROBOINF_ASSETS")
test -d "$assets/embodiments" && test -d "$assets/background_texture"
mkdir -p "$root"
if [[ -n $(ls -A "$root") ]]; then echo "Installation directory must be empty" >&2; exit 1; fi
export PYTHONNOUSERSITE=1
unset PYTHONPATH
python=${PYTHON310:-python3.10}
"$python" -c 'import sys; assert sys.version_info[:2] == (3, 10)'
"$python" -m venv "$root/sim-env"
py="$root/sim-env/bin/python"
constraints="$src/constraints-sim.txt"
"$py" -m pip install -c "$constraints" pip setuptools
"$py" -m pip install -c "$constraints" --build-constraint "$constraints" -r "$src/requirements-sim.txt"

fetch_commit() {
  local url=$1 commit=$2 dir=$3
  git init --quiet "$dir"
  git -C "$dir" fetch --depth 1 "$url" "$commit"
  git -C "$dir" checkout --quiet --detach FETCH_HEAD
  test "$(git -C "$dir" rev-parse HEAD)" = "$commit"
}
fetch_commit https://github.com/NVlabs/curobo.git d64c4b005459db10c5dd867d8b30a87d5bda9bdb "$root/curobo"
# A depth-one SHA fetch does not include the release tag used by setuptools-scm.
SETUPTOOLS_SCM_PRETEND_VERSION_FOR_NVIDIA_CUROBO=0.7.8 \
  "$py" -m pip install -c "$constraints" --no-build-isolation "$root/curobo"
"$py" -m pip check
mkdir -p "$root/data/evaluation"
fetch_commit https://github.com/SJTU-DeepVisionLab/RoboInF.git d9922020e6b32136b759cfe82d1e0e5536a7a0a6 "$root/RoboInF"
cp -R "$root/RoboInF/third_party/robotwin" "$root/RoboTwin"
ln -s "$assets" "$root/RoboTwin/assets"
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

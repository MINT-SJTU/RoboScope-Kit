#!/usr/bin/env bash
# Runs StarVLA's own SimplerEnv evaluator (its policy server and start_simpler_env.py, unmodified)
# on the 96 widowx_visual_matching episodes, with the arguments of SimplerEnv's rt1x_bridge.sh that
# the Kit suite freezes: 24 episodes per task, 60 steps for spoon, carrot and stack, 120 for eggplant.
# StarVLA's own star_bridge.sh runs the same episodes with 120 steps on every task.
#
#   STARVLA_ROOT=/path/to/starVLA \
#   STARVLA_PYTHON=/path/to/envs/starVLA/bin/python \
#   SIM_PYTHONPATH=/path/to/client-deps \
#   bash run_native.sh <checkpoint .pt> <simpler_env install dir> <new output dir>
#
# STARVLA_ROOT is a StarVLA checkout at demo.yaml's starvla_revision that holds the base model's full
# weights where the checkpoint's config.yaml names them (framework.qwenvl.base_vlm, resolved from
# STARVLA_ROOT), or pass SERVER_ARGS="--config_override framework.qwenvl.base_vlm=/path/to/base".
# The evaluator runs with the SimplerEnv runtime's Python (SIM_PYTHON, default
# <install dir>/env/bin/python) and imports StarVLA's client, which also needs websockets and torch;
# install them into a separate directory (pip install --target) and pass it as SIM_PYTHONPATH.
# If VK_ICD_FILENAMES and VK_DRIVER_FILES are unset on a host with non-NVIDIA Vulkan ICDs,
# this script selects nvidia_icd.json automatically (set VK_ICD_FILENAMES to override).
# SEED (default 0) seeds the server and the evaluator; PORT defaults to 10093.
set -euo pipefail

if [[ -z "${VK_ICD_FILENAMES:-}${VK_DRIVER_FILES:-}" ]]; then
  nvidia_icd=""
  other_icds=()
  for dir in /usr/share/vulkan/icd.d /etc/vulkan/icd.d; do
    [[ -d "$dir" ]] || continue
    for icd in "$dir"/*.json; do
      [[ -f "$icd" && -s "$icd" ]] || continue
      base="$(basename -- "$icd")"
      if [[ "$base" == "nvidia_icd.json" || "$base" == "nvidia_icd.x86_64.json" ]]; then
        nvidia_icd="${nvidia_icd:-$icd}"
      else
        other_icds+=("$icd")
      fi
    done
  done
  if (( ${#other_icds[@]} )); then
    if [[ -n "$nvidia_icd" ]]; then
      export VK_ICD_FILENAMES="$nvidia_icd"
    else
      echo "Vulkan ICDs besides nvidia_icd.json are installed (${other_icds[*]}); export VK_ICD_FILENAMES=<dir>/nvidia_icd.json" >&2
      exit 3
    fi
  fi
fi

if [[ $# -ne 3 ]]; then
  echo "usage: $0 <checkpoint .pt> <simpler_env install dir> <new output dir>" >&2
  exit 2
fi
checkpoint=$(realpath "$1")
runtime=$(realpath "$2")
output=$3
: "${STARVLA_ROOT:?set STARVLA_ROOT to the StarVLA checkout}"
: "${STARVLA_PYTHON:?set STARVLA_PYTHON to the StarVLA environment Python}"
sim_python=${SIM_PYTHON:-$runtime/env/bin/python}
simpler=$runtime/src/SimplerEnv
seed=${SEED:-0}
port=${PORT:-10093}
read -r -a server_args <<< "${SERVER_ARGS:-}"

if [[ -e $output && -n $(ls -A "$output") ]]; then
  echo "$output is not empty; use a new output directory" >&2
  exit 2
fi
mkdir -p "$output/logs" "$output/results"
output=$(realpath "$output")
{
  echo "starvla_commit $(git -C "$STARVLA_ROOT" rev-parse HEAD)"
  echo "simpler_env_commit $(git -C "$simpler" rev-parse HEAD)"
  echo "checkpoint $checkpoint"
  echo "seed $seed"
  echo "server_args ${server_args[*]}"
} > "$output/run-identity.txt"

cd "$STARVLA_ROOT"
PYTHONPATH=$STARVLA_ROOT "$STARVLA_PYTHON" deployment/model_server/server_policy.py \
  --ckpt_path "$checkpoint" --port "$port" --use_bf16 --seed "$seed" "${server_args[@]}" \
  > "$output/logs/policy_server.log" 2>&1 &
server=$!
trap 'kill "$server" 2>/dev/null || true; wait "$server" 2>/dev/null || true' EXIT
until (exec 3<> "/dev/tcp/127.0.0.1/$port") 2> /dev/null; do
  if ! kill -0 "$server" 2> /dev/null; then
    echo "policy server exited; see $output/logs/policy_server.log" >&2
    exit 1
  fi
  sleep 5
done

# env_name scene robot overlay robot_init_x robot_init_y max_episode_steps, as in rt1x_bridge.sh
tasks=(
  "PutCarrotOnPlateInScene-v0 bridge_table_1_v1 widowx bridge_real_eval_1.png 0.147 0.028 60"
  "StackGreenCubeOnYellowCubeBakedTexInScene-v0 bridge_table_1_v1 widowx bridge_real_eval_1.png 0.147 0.028 60"
  "PutSpoonOnTableClothInScene-v0 bridge_table_1_v1 widowx bridge_real_eval_1.png 0.147 0.028 60"
  "PutEggplantInBasketScene-v0 bridge_table_1_v2 widowx_sink_camera_setup bridge_sink.png 0.127 0.06 120"
)
for task in "${tasks[@]}"; do
  read -r env_name scene robot overlay x y steps <<< "$task"
  echo "$(date -u +%FT%TZ) $env_name ($steps steps)"
  PYTHONPATH=$STARVLA_ROOT${SIM_PYTHONPATH:+:$SIM_PYTHONPATH} "$sim_python" \
    examples/simBenchmarks/SimplerEnv/eval_files/start_simpler_env.py \
    --port "$port" --seed "$seed" --ckpt-path "$checkpoint" \
    --robot "$robot" --policy-setup widowx_bridge \
    --control-freq 5 --sim-freq 500 --max-episode-steps "$steps" \
    --env-name "$env_name" --scene-name "$scene" \
    --rgb-overlay-path "$simpler/ManiSkill2_real2sim/data/real_inpainting/$overlay" \
    --robot-init-x "$x" "$x" 1 --robot-init-y "$y" "$y" 1 \
    --obj-variation-mode episode --obj-episode-range 0 24 \
    --robot-init-rot-quat-center 0 0 0 1 --robot-init-rot-rpy-range 0 0 1 0 0 1 0 0 1 \
    --logging-dir "$output/videos" --results-file "$output/results/$env_name.json" \
    > "$output/logs/$env_name.log" 2>&1
done
echo "$(date -u +%FT%TZ) done"

"$sim_python" - "$output" << 'PY'
import json
import sys
from pathlib import Path

output = Path(sys.argv[1])
total = episodes = 0
for path in sorted((output / "results").glob("*.json")):
    summary = json.loads(path.read_text(encoding="utf-8"))
    total += summary["num_successes"]
    episodes += summary["num_episodes"]
    print(f"{summary['environment']}: {summary['num_successes']}/{summary['num_episodes']} "
          f"({summary['max_episode_steps']} steps)")
print(f"total: {total}/{episodes} ({100 * total / episodes:.2f}%)")
PY

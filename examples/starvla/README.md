# StarVLA Policy examples

`roboscope-kit` `Policy` code for StarVLA checkpoints, with one runnable demo per benchmark. The LIBERO and
RoboTwin demos are the configurations behind the StarVLA results in the RoboScope Kit technical report; the
report's StarVLA listing is a condensed version of [`starvla_policy.py`](starvla_policy.py).

## Demos

Each demo directory holds a `demo.yaml` that names a published checkpoint, the StarVLA revision to run it
with, the Policy file, and the configuration merged into the checkpoint's `config.yaml`.

| Demo | Checkpoint | Suites | StarVLA revision | Policy |
| --- | --- | --- | --- | --- |
| [`libero/`](libero/demo.yaml) | [`StarVLA/Qwen2.5-VL-OFT-LIBERO-4in1`](https://huggingface.co/StarVLA/Qwen2.5-VL-OFT-LIBERO-4in1) | `libero_spatial`, `libero_object`, `libero_goal`, `libero_10` | `7e4a473` | `starvla_libero_policy.py` |
| [`libero_pro/`](libero_pro/demo.yaml) | [`StarVLA/Qwen2.5-VL-OFT-LIBERO-4in1`](https://huggingface.co/StarVLA/Qwen2.5-VL-OFT-LIBERO-4in1) | the 16 `libero_{goal,spatial,10,object}_{object,swap,lan,task}` suites | `7e4a473` | `starvla_policy.py` |
| [`libero_plus/`](libero_plus/demo.yaml) | [`StarVLA/Qwen3-VL-OFT-LIBERO-4in1`](https://huggingface.co/StarVLA/Qwen3-VL-OFT-LIBERO-4in1) | `libero_spatial`, `libero_object`, `libero_goal`, `libero_10` | `985c223` | `starvla_policy.py` |
| [`robotwin/`](robotwin/demo.yaml) | [`StarVLA/Qwen3-VL-OFT-Robotwin2`](https://huggingface.co/StarVLA/Qwen3-VL-OFT-Robotwin2) | `demo_clean`, `demo_randomized` | `7e4a473` | `starvla_policy.py` |
| [`robodojo/`](robodojo/demo.yaml) | [`StarVLA/Qwen3vl4b-OFT-RoboDojo`](https://huggingface.co/StarVLA/Qwen3vl4b-OFT-RoboDojo) | `arx_x5` | `fcb0075` | `starvla_policy.py` |
| [`robocasa/`](robocasa/demo.yaml) | [`StarVLA/Qwen3-VL-OFT-Robocasa`](https://huggingface.co/StarVLA/Qwen3-VL-OFT-Robocasa) | `tabletop` | `985c223` | `starvla_policy.py` |
| [`calvin/`](calvin/demo.yaml) | [`Simplicissimus-S/StarVLA-QwenGR00T_Qwen2.5-VL-3B-Instruct-Action_calvin_D_D`](https://huggingface.co/Simplicissimus-S/StarVLA-QwenGR00T_Qwen2.5-VL-3B-Instruct-Action_calvin_D_D) | `task_D_D` | `985c223` | `starvla_policy.py` |
| [`metaworld/`](metaworld/demo.yaml) | [`MINT-SJTU/starvla_metaworld_qwenpiv3_baseline_finetune`](https://huggingface.co/MINT-SJTU/starvla_metaworld_qwenpiv3_baseline_finetune) | `mt50` | `985c223` | `starvla_policy.py` |
| [`simpler_env/`](simpler_env/demo.yaml) | [`StarVLA/Qwen3VL-GR00T-Bridge-RT-1`](https://huggingface.co/StarVLA/Qwen3VL-GR00T-Bridge-RT-1) | `widowx_visual_matching` | `fcb0075` | `starvla_simpler_policy.py` |

StarVLA publishes LIBERO-trained checkpoints for LIBERO-Plus and evaluates them zero-shot; the LIBERO-Plus
demo does the same. The LIBERO-Pro demo evaluates the LIBERO demo's checkpoint zero-shot with
`starvla_policy.py`, which preprocesses like the LIBERO client of StarVLA `7e4a473`, the native evaluator it
was compared against. The RoboDojo demo pins `StarVLA/Qwen3vl4b-OFT-RoboDojo` (predicting 50-step absolute
joint chunks and executing 16 steps per replanning cycle with 14-D `state.joints`). StarVLA publishes no
CALVIN, MetaWorld, or RoboCasa365 checkpoint, so CALVIN and MetaWorld use community checkpoints while
RoboCasa365 is supported directly by `starvla_policy.py` for user-exported snapshots (see [Run snapshot](#run-snapshot)).

## Run a demo

Use a new or empty `--output-dir` for each quick test, self-test, or evaluation. Only directories
containing `errors.jsonl` alone can be retried in place. Existing run artifacts are preserved, not resumed.
Keep shell and scheduler logs outside the output directory.

The example directory, the StarVLA checkout, and every environment can live wherever you choose; the paths
below are placeholders.

1. Check out [StarVLA](https://github.com/starVLA/starVLA) at the demo's revision, for example in
   `/path/to/starVLA`, and create a Python environment for it (called `starVLA` below) with StarVLA's
   requirements, `roboscope-kit`, and `huggingface_hub`.
2. Build the benchmark's simulator environment with
   [`benchmarks/<benchmark>/build-runtime.sh <install-dir>`](https://github.com/MINT-SJTU/RoboScope-Kit/tree/main/benchmarks);
   it copies the benchmark manifest to `<install-dir>/benchmark-manifest.json`.
3. Build the run snapshot. `prepare_snapshot.py` downloads the checkpoint at the pinned revision, merges
   the demo's `config` section into `config.yaml`, and downloads the Qwen base model's configuration and
   tokenizer (no weights) from Hugging Face into the path `config.yaml` names:

   ```bash
   /path/to/envs/starVLA/bin/python /path/to/RoboScope-Kit/examples/starvla/prepare_snapshot.py \
     libero ./models/starvla-libero
   ```

4. Edit the Policy process contract: [`libero/roboscope-policy.json`](libero/roboscope-policy.json) for the
   LIBERO demo, [`simpler_env/roboscope-policy.json`](simpler_env/roboscope-policy.json) for the SimplerEnv
   demo, and [`roboscope-policy.json`](roboscope-policy.json) for every other demo. Replace the `/path/to/...`
   placeholders: `command[0]` is the absolute path of the `starVLA` environment's Python, `command[1]` the
   absolute path of the Policy file in this directory, and `cwd` the StarVLA checkout. The runtime checks that
   `command[0]` is an executable file and `cwd` an existing directory before every run.
5. Evaluate with the benchmark CLI, from any Python environment that has `roboscope-kit` installed. The run
   snapshot is the checkpoint source:

   ```bash
   roboscope eval libero libero_10 \
       --checkpoint-source ./models/starvla-libero \
       --benchmark-manifest /path/to/libero-install/benchmark-manifest.json \
       --policy-config /path/to/RoboScope-Kit/examples/starvla/libero/roboscope-policy.json \
       --output-dir ./runs/starvla/libero_10
   ```

   Add `--quick-test` for a short smoke run, or `--concurrency K --replicas G` to evaluate at a fixed K/g
   instead of letting Autotune choose. Results, progress, and logs are written under `--output-dir`.

The Policy files import each other, so keep them together in this directory. They import StarVLA from the
Policy's working directory (the contract's `cwd`); set `STARVLA_ROOT` to use another checkout. The Policy
loads offline and stops if the snapshot lacks its base-model metadata; for a snapshot you exported yourself,
fetch it with `python starvla_base_assets.py <run-snapshot>`.

## Files

| File | Purpose |
| --- | --- |
| `starvla_policy.py` | The `Policy`: loads one StarVLA run snapshot, preprocesses observations, returns action chunks |
| `starvla_libero_policy.py` | The LIBERO `Policy` of the technical report: follows the StarVLA `eaa51c4` LIBERO client |
| `starvla_simpler_policy.py` | Stateful SimplerEnv `Policy` (validated on `widowx_visual_matching`): `AdaptiveEnsembler`, `sxyz` Euler-to-axis-angle, WidowX gripper binarization, `(1, 8)` `float64` actions |
| `starvla_full_checkpoint.py` | Builds the StarVLA framework from `config.yaml` and strictly loads one full checkpoint |
| `starvla_base_assets.py` | Fetches the Qwen base-model metadata the framework needs to build, from Hugging Face |
| `prepare_snapshot.py` | Builds a demo's run snapshot from its `demo.yaml` |
| `export_starvla_eval_run.py` | Exports your own training run as a self-contained snapshot with relative resource paths |
| `roboscope-policy.json` | Policy process contract, passed to the runtime with `--policy-config` |
| `libero/roboscope-policy.json` | Policy process contract of the LIBERO demo |
| `simpler_env/roboscope-policy.json` | Policy process contract of the SimplerEnv demo |
| `simpler_env/run_native.sh` | Runs StarVLA's own SimplerEnv evaluator on the episodes and step limits of `widowx_visual_matching` |


## Behavior

- `load` declares the benchmark and suite of the session, the features named in `config.yaml`, one
  action-chunk size equal to `inference.execute_horizon` (defaulting to `framework.action_model.action_horizon`),
  and an observation stride equal to that horizon. On RoboTwin the stride lets the runtime render only at
  chunk boundaries.
- `act` / `act_batch` resizes each camera image to the 224x224 model input the same way the pinned StarVLA
  client of that benchmark does: OpenCV `INTER_AREA` for RoboTwin, RoboDojo, RoboCasa GR-1 Tabletop,
  RoboCasa365, LIBERO-Plus, MetaWorld, and SimplerEnv; PIL bilinear for LIBERO and LIBERO-Pro; StarVLA's resize-and-pad
  for CALVIN. When a benchmark sends temporal history stacks (such as RoboCasa365's 2-step `(2, H, W, 3)`
  images and `(2, D)` state vectors), the Policy selects the latest frame/state step. It then unnormalizes
  the predicted `(action_horizon, action_dim)` chunk with the training statistics, slices the leading
  `execute_horizon` steps, and applies the configured action transforms.
- `starvla_libero_policy.py` instead resizes LIBERO images with OpenCV `INTER_AREA`, clips the normalized
  actions to [-1, 1], binarizes the gripper, and then unnormalizes with the min/max statistics.
- To coalesce CALVIN requests with the pinned QwenGR00T demo, apply the action-noise patch to the
  StarVLA checkout and set `inference.action_noise_seed: 0` and `inference.max_batch_size: 8` in the
  snapshot's `config.yaml`. Run the evaluation with `--eval-mode fast`. The default `strict` mode
  serves each action request separately. Use the same seed for comparisons. The Policy seeds each
  prediction from the configured seed, the episode ID, and the observation step. Actual batch sizes
  depend on how many Workers share the replica and have requests queued.
  [CALVIN batching setup and evidence](../../packages/roboscope-kit/CALVIN_EVALUATION_PROTOCOL.md)
- `starvla_simpler_policy.py` serves SimplerEnv's `widowx_visual_matching` suite. Its post-processing is a port
  of StarVLA's SimplerEnv client at the demo's revision (`ModelClient.step` and `AdaptiveEnsembler`), with the
  client's state kept per `episode_id`: the cosine-similarity ensembler over the predicted chunks (horizon 7,
  `alpha=0.1`, in the chunks' `float32`; a horizon longer than the chunk stops the load), static XYZ
  Euler-to-axis-angle conversion, gripper binarization (`2 * (open_gripper > 0.5) - 1`), and `(1, 8)` `float64`
  actions (`[world_vector, rot_axangle, gripper, 0.0]`). Without `inference.unnorm_key` it uses `oxe_bridge`
  and stops if the checkpoint lacks it. The port does not follow later changes to the upstream client; its
  tests compare it with values recorded from upstream's `ModelClient`. It also ports upstream's Google Robot
  steps (horizon 2, 10-step sticky relative gripper, reset on an instruction change), but the Google Robot
  suites have not been evaluated.
- `starvla_policy.py` and `starvla_libero_policy.py` keep no per-episode state, so `reset` does nothing;
  `starvla_simpler_policy.py` initializes per-episode state in `reset` and releases it in `end_episode`.

## Run snapshot

`SessionContext.checkpoint_path` points to a StarVLA run directory, or to the checkpoint inside it:

```text
<run>/
├── config.yaml
├── dataset_statistics.json
├── checkpoints/
│   └── <one full checkpoint, .pt or .safetensors>
└── <local resources referenced by config.yaml>
```

`config.yaml` must carry an `inference` section that names the observation features the Policy reads and the
action transforms it applies; the demo files show one per benchmark:

```yaml
inference:
  dtype: bfloat16                    # required: bfloat16, float16 or float32
  unnorm_key: franka                 # optional: training normalization statistics key
  execute_horizon: 8                 # optional: executed chunk length (<= action_horizon)
  max_batch_size: 1                  # optional: max observations per act_batch (set 5 for RoboCasa365)
  inputs:                            # required
    images:                          # required, non-empty; order is the camera order
      - images.primary
      - images.wrist
    language: language.instruction   # required
    state: state.proprioception      # optional: single feature name or ordered list of state features
  kwargs:                            # optional, forwarded to predict_action
    do_sample: false
  action_transforms:                 # optional, applied in order
    - index: 6
      operation: threshold
      threshold: 0.5
      above: -1.0
      below: 1.0
```

`action_transforms` supports `threshold` (`index`, `threshold`, `above`, `below`) and `affine` (`index`,
`scale`, `offset`). The example reproduces the LIBERO gripper binarization. Camera order, state feature
order, and transforms must match training; the runtime cannot detect a wrong but well-formed choice.

For a self-exported StarVLA RoboCasa365 checkpoint (`robocasa365-multitask-v1`, 5 native slots per worker,
8-step action chunks), add an `inference` section matching the checkpoint's training inputs (list the cameras
your checkpoint was trained with from `images.agentview_left`, `images.agentview_right`, and `images.wrist`;
omit `state` for stateless checkpoints, or list all five PandaOmron state features in StarVLA's training
order):

```yaml
inference:
  dtype: bfloat16
  unnorm_key: new_embodiment
  execute_horizon: 8
  max_batch_size: 5
  inputs:
    images: [images.agentview_left]
    language: language.instruction
    state:
      - state.base_position
      - state.base_rotation
      - state.end_effector_position_relative
      - state.end_effector_rotation_relative
      - state.gripper_qpos
  kwargs:
    do_sample: false
```

A training run usually references resources by absolute paths on the training host. Export it before
evaluation:

```bash
STARVLA_ROOT=/path/to/starVLA /path/to/envs/starVLA/bin/python \
  /path/to/RoboScope-Kit/examples/starvla/export_starvla_eval_run.py \
  --run-dir <training run> \
  --checkpoint <training run>/checkpoints/<selected checkpoint> \
  --output <export directory> \
  --resource-root <root of the local construction resources>
```

The exporter copies the local resources referenced by the `framework` and `inference` sections, rewrites them
to relative paths, and checks that the snapshot loads strictly.

## RoboDojo Demo Evaluation

Measured on 2026-11-29 with `starvla_policy.py` and `robodojo/demo.yaml` at `096033b` (0.8.0b97)
(`StarVLA/Qwen3vl4b-OFT-RoboDojo` @ `97123d6ef9f88b99801d07f3ad0720ca7c539777`, upstream
`starVLA@fcb00759f3b0fcc02aae71cc67aa7a3306317d5a`, `bfloat16`, `unnorm_key: arx_x5`, `execute_horizon: 16`,
`state.joints` enabled, `do_sample: false`, `replicas=1`, `concurrency=1`, RTX 4090 D simulator + RTX 4090
Policy server over LAN) on the four highest-success RoboDojo tasks (50 layouts each, 200 episodes total,
`140,021` steps, `254.5 min` / `4.24 h` wall time). The simulator host ran a RoboDojo runtime built with
roboscope-kit 0.8.0b35; the RoboDojo adapter and simulator patches have changed since only by negotiated
camera sizes, and this Policy requests none, so its cameras render at 480 × 640 either way. The official
columns are QwenOFT's per-task results in StarVLA's
[RoboDojo README](https://github.com/starVLA/starVLA/blob/fcb00759f3b0fcc02aae71cc67aa7a3306317d5a/examples/simBenchmarks/RoboDojo/README.md#per-task-results):

| Task | Layouts | Kit SR | Kit Mean Score | Kit Time | Official QwenOFT SR | Official Mean Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `insert_tubes` (`arx_x5`) | 50 | 38.00% (19/50) | 49.60 | 40.9 min | 40.00% | 51.60 |
| `build_tower` (`arx_x5`) | 50 | 26.00% (13/50) | 43.80 | 79.0 min | 36.00% | 50.60 |
| `put_bottles_into_dustbin` (`arx_x5`) | 50 | 24.00% (12/50) | 40.60 | 60.1 min | 22.00% | 40.90 |
| `stack_bowls` (25 `arx_x5` + 25 `arx_x5_randomized`) | 50 | 14.00% (7/50) | 16.70 | 74.5 min | 18.00% | 21.00 |
| **4-task Mean** | **200** | **25.50% (51/200)** | **37.68** | **254.5 min** | **29.00%** | **41.03** |

Per RoboDojo's `summarize_result.py` Generalization protocol, `stack_bowls` pools 25 base (`arx_x5`) and 25
randomized (`arx_x5_randomized`) layouts for the 50-episode figure; the per-split breakdown is `stack_bowls`
(`arx_x5`): `28.00%` (`7/25`), mean score `33.40`, `33.3 min`, and `stack_bowls_random` (`arx_x5_randomized`):
`0.00%` (`0/25`), mean score `0.00`, `41.2 min`.

## SimplerEnv WidowX results

[`StarVLA/Qwen3VL-GR00T-Bridge-RT-1`](https://huggingface.co/StarVLA/Qwen3VL-GR00T-Bridge-RT-1) (`8ddb811`) on the
96 `widowx_visual_matching` episodes, three runs with the Kit and three with StarVLA's own evaluator
([`simpler_env/run_native.sh`](simpler_env/run_native.sh): StarVLA `fcb0075`'s policy server and
`start_simpler_env.py`, unmodified). Measured on 2026-11-30 at commit `dc1788b` of pull request #223
(`roboscope-kit` 0.8.0b101); the rebase onto 0.9.0b1 changed only the command-line entry points, not the Policy
files, the SimplerEnv worker, or `run_native.sh`. Both sides used one RTX 4090, the same checkpoint file, the
SimplerEnv runtime of `benchmarks/simpler_env/build-runtime.sh`, and SimplerEnv's `rt1x_bridge.sh` step limits:
60 steps for spoon, carrot, and stack, 120 for eggplant.

| Task | Steps | Kit, 3 runs | StarVLA evaluator, 3 runs | Hugging Face logs at these limits, 4 runs |
| --- | ---: | ---: | ---: | ---: |
| `put_spoon_on_tablecloth` | 60 | 55/72 (76.4%) | 54/72 (75.0%) | 65/96 (67.7%) |
| `put_carrot_on_plate` | 60 | 40/72 (55.6%) | 36/72 (50.0%) | 45/96 (46.9%) |
| `stack_green_block_on_yellow_block` | 60 | 16/72 (22.2%) | 14/72 (19.4%) | 15/96 (15.6%) |
| `put_eggplant_in_basket` | 120 | 67/72 (93.1%) | 70/72 (97.2%) | 96/96 (100.0%) |
| **Total** | | **178/288 (61.8%)** | **174/288 (60.4%)** | **221/384 (57.6%)** |

The runs scored 64, 55, and 59 episodes with the Kit and 61, 52, and 61 with StarVLA's evaluator (server and
evaluator seeds 0, 1, and 2). The action head samples flow-matching noise, so outcomes change between runs: two
Kit runs differ in 23 to 25 of the 96 episodes, two StarVLA runs in 21 to 23, and a Kit run and a StarVLA run in
15 to 26. The runs show no difference between the Kit and StarVLA's evaluator beyond this variation; they do not
establish equivalence. A Kit run took 7.2 minutes (`--concurrency 2 --replicas 1`) and a StarVLA run 12 minutes
(one server, the four tasks in sequence); the times are not a throughput comparison.

The last column reads the evaluation logs stored with the checkpoint
(`checkpoints/steps_20000_pytorch_model_infer_*.log.run{1..4}`, dated 2025-10-16) at the step limits above.
They come from StarVLA's `star_bridge.sh`, which stops every task at 120 steps (243/384, 63.3%, at 120 steps), and
from the StarVLA client of that time (`e872a857`), which clips the normalized actions to [-1, 1]; `fcb0075` does
not.

To reproduce, evaluate the demo's run snapshot with the benchmark CLI and run StarVLA's evaluator on the
checkpoint as downloaded from Hugging Face (the same file):

```bash
roboscope eval simpler_env widowx_visual_matching --concurrency 2 --replicas 1 \
    --checkpoint-source ./models/starvla-simpler \
    --benchmark-manifest ./runtimes/simpler-env/benchmark-manifest.json \
    --policy-config /path/to/RoboScope-Kit/examples/starvla/simpler_env/roboscope-policy.json \
    --output-dir ./runs/starvla/widowx-kit
STARVLA_ROOT=/path/to/starVLA STARVLA_PYTHON=/path/to/envs/starVLA/bin/python SIM_PYTHONPATH=/path/to/client-deps \
    bash /path/to/RoboScope-Kit/examples/starvla/simpler_env/run_native.sh \
    ./models/Qwen3VL-GR00T-Bridge-RT-1/checkpoints/steps_20000_pytorch_model.pt ./runtimes/simpler-env \
    ./runs/starvla/widowx-native
```

`run_native.sh` lists what StarVLA's evaluator needs: the base model's full weights in the StarVLA checkout, and
`websockets` and `torch` for its client next to the SimplerEnv runtime.

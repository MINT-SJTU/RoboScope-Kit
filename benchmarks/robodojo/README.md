# RoboDojo simulation

`roboscope build robodojo` builds the pinned Linux x86-64 simulator, downloads the benchmark assets, and
writes `benchmark-manifest.json` under the install directory; `build-runtime.sh <install-dir>` does the same
from a clone with a `KIT_PYTHON` (default `python3`) that has `roboscope-kit`. It requires `git`, `curl`,
`sha256sum`, glibc 2.35 or newer (Ubuntu 22.04 or later, which the Isaac Sim 5.1 wheels need) and a
compatible NVIDIA GPU; CUDA comes from pip wheels, so the host needs no `nvcc`. The builder installs an isolated Miniforge, runs RoboDojo's
`scripts/install.sh --from conda`, which skips its system package step, then applies the Kit patches and checks the resulting
environment. An existing `$HOME/miniconda3` is left alone. When the host has no `cmake`, or no `ffmpeg` with
libx264, the build installs them from conda-forge into `<install-dir>/tools`, and the Worker uses them from
there; when the host has no `gcc`, the build installs a conda-forge C compiler into `<install-dir>/build-tools`
for building CuRobo's `pyliblzfse` dependency. The asset download is approximately 41 GB. The first simulator launch on an account also downloads
Isaac Sim extensions from NVIDIA into `~/.local/share/ov`, and can sit silent for minutes; if a selective HTTP
proxy (such as a GitHub/Hugging Face-only proxy) blocks the Omniverse extension registry while direct HTTPS
works, the Worker bypasses the proxy for the Isaac Sim subprocess automatically. On Blackwell GPUs (`sm_120`,
such as RTX PRO 6000 or RTX 50-series), Isaac Sim 5.1 crashes in `librtx.scenedb.plugin.so` on NVIDIA `595.x`
drivers; use NVIDIA driver `580.xx` or a non-Blackwell RTX GPU.

Isaac Sim is licensed by NVIDIA; read its
[license](https://docs.isaacsim.omniverse.nvidia.com/latest/common/NVIDIA_Omniverse_License_Agreement.html).
The build asks whether you accept it. `--accept-licenses` or `OMNI_KIT_ACCEPT_EULA=YES` accepts it without
asking, which a build without a terminal needs. The build records the acceptance in
`<install-dir>/accepted-licenses.json` and evaluations read it there; a runtime built before the record
existed needs `OMNI_KIT_ACCEPT_EULA=YES` or a rebuild. The build does not set `PRIVACY_CONSENT`.

The `arx_x5` suite contains the 42 base simulation tasks at the pinned RoboDojo revision.
`arx_x5_randomized` contains the 12 additional randomized variants. The manifest records each task's
upstream default of 25 or 50 layouts and uses seed 1. `--episodes` can request a smaller common prefix,
and `--tasks` selects tasks; requests above a selected task's limit are rejected. Work is divided into non-overlapping fixed-layout
shards. A shard returning an invalid or inconsistent result fails rather than reporting a partial run.

The simulator abandons a layout after a PhysX break or an unstable reset. The Worker evaluates such a layout
again, up to three passes per shard. A layout RoboDojo still does not evaluate after the last pass is excluded,
as RoboDojo's own evaluation leaves it out: it is neither a success nor a failure, the run completes, and
`result.json` lists it under `excluded` (task, `layout_id`, reason `not_evaluated_by_robodojo`) and counts it
in `result.excluded_episodes`; success rates count the evaluated episodes only. The experimental manifest default `envs_per_worker` (1 to 10, default 1)
runs that many environments in one simulator, one Kit episode each. A retry keeps that environment count: when
fewer layouts are missing than environments, it fills the batch with layouts already evaluated and discards
their new results. The last pass runs only the layouts still missing, so they can run with fewer environments:
`make_kong` layout 1 resets unstably with three environments every time but not with one. Each episode records
the environment count it ran with as `evaluator_num_envs`.

Isaac Sim does not exit when Vulkan runs out of GPU memory; it waits in an error dialog. The Worker watches the
native log for `ERROR_OUT_OF_DEVICE_MEMORY`, stops the simulator and reports an OOM, so the Kit lowers the GPU's
concurrency and requeues the shard.

Simulators start through shared start slots. A simulator that renders its first frames while five or more others
are starting can produce them with a colour cast, so at most `simulator_start_slots` simulators (default 2; 0
disables the slots) are between their launch and 15 s after their first observation. With
`simulator_start_free_gpu_mib` (default 0, off), a simulator also starts only when its GPU has that much free
memory for each simulator still starting; a Worker that waits says so in its native log once a minute.

Two manifest defaults (now on by default) lower a simulator's GPU memory and startup time without changing what
it simulates or renders:

- `deferred_batch_planner` builds each arm's `CuroboPlanner` (and its batch motion planner) lazily on first lookup
  instead of at startup. A joint-position Policy (`robodojo.x5-joint-v1`) never queries `ik_solver`/`planner` and
  skips cuRobo's ~15 s startup graph warm-up and ~1.8–2 GB VRAM; an end-effector Policy
  (`robodojo.x5-ee-compact-quat-v1`) constructs and warms the exact same planner on its first `solve_ik` call.
- `compact_physx_buffers` sizes PhysX's GPU buffers for one table instead of Isaac Lab's defaults for thousands
  of environments, about 1.4–2 GB less. After every physics step the simulator compares what the step needed with
  each capacity and stops with an error if a buffer was too small, so a task that needs more fails instead of
  losing contacts. Each simulator reports its peak needs in the native log when it closes (audited across all 54
  tasks; highest utilization is 15.2% on `gpu_collision_stack_size`).

Four additional pixel- and physics-equivalent optimizations are also enabled by default in newly built runtimes:

- `roboscope.headless.exact.kit`: passed via `--experience` when present in `third_party/IsaacLab/apps/`, keeping
  all RTX renderer, FSD and PhysX settings identical to `isaaclab.python.kit` while removing the unused 1280 × 720
  editor viewport and ~25 GUI/USD-listener extensions. This halves per-step Vulkan RTX pixels and substantially
  reduces Vulkan↔CUDA MPS preemption.
- `bbox-cache.patch`: caches static `oriented_bbox.vertices` arrays in `LayoutManager.get_instance_bbox_vertices`
  (cleared on `clear_object_records`), removing per-step `deepcopy()` of full object metadata dicts.
- Strided intermediate render-only step: when `observation_stride > 1` skips delivering an intermediate step to
  the Policy, `deploy.py` calls `TASK_ENV.obs_manager.render_for_capture()` directly instead of `TASK_ENV.get_obs()`,
  preserving every-step RTX temporal state while skipping unused GPU→CPU readbacks, deep copies, and intermediate
  video encoding.
- Horizon-first shard ordering: `work_items()` orders shards by descending `TASK_STEP_LIMITS[task] * count` so
  long-horizon tasks (`fasten_screws`, `make_toast`, etc.) start immediately on cold runs (`--run-cache off`)
  instead of creating alphabetical tail idle time.

The Policy receives `images.head`, `images.left_wrist`, and `images.right_wrist` as RGB uint8 arrays,
`language.instruction` as a string, and `state.joints` as 14 float32 values ordered as six left-arm joints,
left gripper, six right-arm joints, right gripper. `state.ee_pose` contains both end-effector poses as `[x, y,
z, qw, qx, qy, qz]` in the environment frame. The default `robodojo.x5-joint-v1` action uses the joint-state
order for absolute targets and gripper commands. The `robodojo.x5-ee-compact-quat-v1` action instead has `[x,
y, z, qx, qy, qz, gripper]` for each arm; the missing quaternion `w` is reconstructed as nonnegative. The
cameras render 480 × 640; a Policy can request any `(height, width)` from 64 to 2048 pixels per side for each
camera with `PolicyCapabilities.image_sizes`. A camera with a negotiated size renders natively at that size
with its own lens and pose, and is neither cropped nor resized. The build's `camera-sizes.patch` passes these
sizes to RoboDojo's camera templates and changes only each camera's `resolution`, so the horizontal field of
view stays the camera's own and the vertical one follows the aspect ratio, as RoboDojo's camera manager
derives its intrinsics. A size whose aspect ratio is not 4:3 therefore shows more or less of the scene
vertically: the Gemini head camera at 224 × 224 sees about 96° vertically instead of about 80°. Saved
videos pad odd sizes by one pixel. Negotiated sizes need roboscope-kit 0.8.0b83 or later in the
Policy environment. Runtimes built before this patch have no `negotiated_camera_sizes` in their installed
manifest, so the Kit offers them 480 × 640 only; rebuild the runtime to use other sizes. Without `image_sizes`
the cameras, observations and videos are unchanged. A Policy that needs every intermediate observation can
declare `step_observation_updates=("robodojo",)` and implement `observe(Observation)`: `act()` receives the
first observation of a chunk, and `observe()` receives the intermediate observations in step order.

The manifest also exposes `unpaced_render` and `control_state_reuse` (both enabled by default after pixel- and
outcome-equivalence verification), `async_video` (no-op on the pinned RoboDojo, which always writes videos on a
background thread), and `physics_threads` (default `null`; optional 1, 4 or 8). `observation_queue_size` defaults
to 0 (synchronous) and can be set to 1–10 for bounded asynchronous observation delivery when the Policy
declares step updates. Pending updates finish before the next `act()` or episode end. These candidates
originate in @QLL-CCDD's RoboDojo work.

`simulator_cuda_mps` (on) lets `roboscope eval --cuda-mps` run the simulators, not only the Policy replicas,
under the run's CUDA MPS daemon, so the GPU PhysX kernels of simulators sharing a GPU run concurrently; see
[simulator Workers under CUDA MPS](#2026-12-10-simulator-workers-under-cuda-mps). Without `--cuda-mps` it has no
effect. A runtime built before this default has no `simulator_cuda_mps` in its installed manifest, so its
simulators are not attached.

The simulator source, IsaacLab, CuRobo, XPolicyLab, package constraints, and the asset dataset are pinned
by the build script. Its submodule selections keep the upstream installer's `--remote` updates at those
tested revisions.
Model code and checkpoints are supplied separately through `roboscope eval --policy`;
[`examples/xpolicylab/`](../../examples/xpolicylab/README.md) serves XPolicyLab policies this way.
The experimental [`examples/pyrua/`](../../examples/pyrua/README.md) uses the interactive Policy
contract to preserve PyRUA-Lean's waiting, early finish and native verdict on one environment per Worker;
it also provides an optional local SAM3 service shared across Policy replicas.
The layout-sharding patch is adapted from @QLL-CCDD's RoboDojo work.

The asset downloader verifies the pinned inventory and each file's hash. `HF_ENDPOINT` selects the metadata
and primary download host; `ROBODOJO_ASSET_TRANSPORT=modelscope` uses ModelScope as a first byte source
with the same pinned hashes. `ROBODOJO_ASSET_INVENTORY` may point to pre-fetched inventory metadata when
the metadata service is unavailable, and `ROBODOJO_ASSET_WORKERS` controls download concurrency.

For a space-constrained machine with an existing pinned RoboDojo runtime, `build-runtime.sh` can
create a separate overlay environment with `ROBODOJO_BASE_RUNTIME=/path/to/base`. Set
`ROBODOJO_ASSET_SOURCE` to a read-only copy of the pinned assets, `ROBODOJO_ASSET_INVENTORY` to
the pinned inventory, and `ROBODOJO_WHEELHOUSE` to an offline directory containing a Kit wheel
built from this source and wheels for any dependencies missing from the base. The builder verifies
source revisions, checks the wheel against the staged SDK code, installs into the new environment,
and hashes every asset. Generated robot configuration files stay in the new runtime.

This mode reuses the base environment's installed dependencies and CuRobo source: it does not make
a self-contained runtime. Keep the base unchanged while evaluating, and retain the generated
`base-provenance.json` for comparisons. The default full build remains available when an independent
environment is required.

## Profiling

Profiled with the Kit's `--profile`; how to run and read a capture is in the
[profiling notes](../../packages/roboscope-kit/docs/profiling.md).

### 2026-11-05: simulator Worker with a placeholder Policy

- **Machine:** AutoDL, RTX 4090 48 GB, driver 580.105.08, 208 cores; Nsight Systems 2026.5.1.
- **Configuration:** RoboDojo `arx_x5` with a placeholder Policy that returns the same action every step
  and takes almost no time, so the run measures mostly the simulator's own cost. Kit 0.8.0b16 development build
  of `--profile` (PR #55).
- **Results:**

| Run | Worker | `episode` | `policy.act` | GPU busy | Share |
|---|---|---:|---:|---:|---:|
| `--quick-test` | 000 | 19.0 s | 20 calls, 0.8 s | 2.2 s | 12% |
| K=3, g=1 | 000 | 110.2 s | 105 calls, 3.8 s | 11.2 s | 10% |
| K=3, g=1 | 001 | 19.7 s | 20 calls, 0.8 s | 2.2 s | 11% |
| K=3, g=1 | 002 | 101.7 s | 105 calls, 3.9 s | 11.0 s | 11% |

- **Conclusion:** the captured Worker's GPU kernel intervals cover about 10–12% of its episode and Policy
  round trips about 4%. The Worker capture excludes the separate Policy Server and GPU graphics pipeline;
  it does not partition the remaining time among CPU work, synchronization and waiting. These figures
  describe the placeholder workload, not full-device utilization with a real Policy.
- **Next steps:** enable CPU sampling in the Kit's `nsys` arguments (currently `--sample=none`) to find where the
  CPU time goes, and profile again with a real Policy to include its cost.

## Throughput

[#18](https://github.com/MINT-SJTU/RoboScope-Kit/issues/18) sets a target of at least 2× the evaluation
throughput of the #17 example, separately for a compute-bound Policy (`Simate_beta`) and for a latency-bound
agent (PyRUA-Lean). `Simate_beta` averages 1.96× over four runs on the #17 scope, just below the target.
PyRUA-Lean with four Workers and a shared SAM3 service reaches 3.16× on a four-task sample; its full task scope
has not been measured.

Throughput is episodes per hour of evaluation time, which excludes setup and autotuning. A speed-up is the ratio
of two throughputs unless its section says otherwise. K is the number of Workers, one simulator each, and G the
number of Policy replicas. The sections below follow the order of this table.

| Policy | Configuration | Baseline | Speed-up | Outcomes | Details |
|---|---|---|---|---|---|
| `Simate_beta` | K=3, stride 10, 4 Policy threads | K=2, JSON, Kit 0.8.0b26 | 1.57× and 1.60× | 28 and 29 of 126 successes against 23 (paired p ≥ 0.19) | [one environment per Worker](#2026-11-07-simate_beta-with-one-environment-per-worker) |
| `Simate_beta` | K=3 | K=1, same Kit commit | 1.95×, one pair of runs | 11 of 126 layouts differ in verdict | [one environment per Worker](#2026-11-07-simate_beta-with-one-environment-per-worker) |
| `Simate_beta` | K=3 × 3 environments, stride 10, 4 Policy threads | K=2, JSON, Kit 0.8.0b26 | 1.96×, mean of four runs (1.89–2.04×) | 26–31 of 126 successes against 23 (paired p ≥ 0.12) | [three environments per Worker](#2026-11-08-simate_beta-with-three-environments-per-worker) |
| PyRUA-Lean, GPT-6.1 Terra | K=G=2 | K=G=1 | 1.78× and 2.01× | 4 paired layouts changed verdict | [two Workers](#2026-11-08-pyrua-lean-with-two-workers) |
| PyRUA-Lean, GPT-6.1 Terra | K=G=4, shared SAM3 | K=G=1, local SAM3 | 3.16× | 2 of 8 layouts differ in each round, as between repeats | [shared SAM3](#2026-11-08-pyrua-lean-with-shared-sam3) |
| PyRUA-Lean, scripted agent | K=G=4, shared SAM3, `cover_blocks` | two native single-Worker runs | 3.59× | 24 of 24 verdicts match | [one table per Worker](#2026-11-10-pyrua-lean-with-one-table-per-worker) |
| PyRUA-Lean, scripted agent | K=G=5, shared SAM3, `cover_blocks` | two native single-Worker runs | 4.18× | 24 of 24 verdicts match | [one table per Worker](#2026-11-10-pyrua-lean-with-one-table-per-worker) |
| PyRUA-Lean, GPT-6.1 Terra | K=G=4, shared SAM3, `cover_blocks` | no paired run | estimated 3.39× | 48 of 48 successes | [one table per Worker](#2026-11-10-pyrua-lean-with-one-table-per-worker) |
| PyRUA-Lean, GPT-6.1 Terra | 2 processes × 24 tiled tables, `cover_blocks` | four single-table Workers | 2.05×, partial run | camera images differ from native | [one table per Worker](#2026-11-10-pyrua-lean-with-one-table-per-worker) |
| PyRUA-Lean, scripted agent | K=G=7, start slots, compact GPU memory, all 54 tasks | K=G=1, unmodified runtime | 4.81× on `arx_x5`, 3.46× on `arx_x5_randomized` | 162 of 162 verdicts match; images differ no more than between two serial runs | [seven Workers on every task](#2026-11-12-pyrua-lean-with-seven-workers-on-every-task) |
| PyRUA-Lean, GPT-6.1 Terra | K=G=7, start slots, compact GPU memory, all 42 `arx_x5` tasks | K=G=1, same runtime, 21 of the 42 tasks | estimated 4.8–5.1× | 27 and 29 of 63 successes on the paired tasks | [seven Workers with a real agent](#2026-11-14-pyrua-lean-with-seven-workers-and-a-real-agent) |
| Latency Policy (synthetic) | K=G=5 | K=G=1 | 4.69× | not applicable: the Policy holds still | [latency-bound Policy](#2026-11-07-latency-bound-policy-synthetic) |
| Latency Policy (synthetic) | K=8, simulators under a hand-started CUDA MPS daemon | K=8 without MPS, same commit | 1.72× | not compared: the Policy holds still | [simulator Workers under CUDA MPS](#2026-12-10-simulator-workers-under-cuda-mps) |

### 2026-11-07: `Simate_beta` with one environment per Worker

Measured on an AutoDL RTX 4090 48 GB with a 20-CPU cgroup quota on a host that reports 208 cores. The workload
is the #17 scope: `arx_x5`, 42 tasks × 3 layouts = 126 episodes, the same layouts in every run. The baseline is
the #17 Kit default on Kit 0.8.0b26 with JSON Policy messages: autotune chose K=2, G=1 there, and the baseline
run fixes K=2. The other runs use this branch at `155ff86` (a development build labelled 0.8.0b31, which is not
the published 0.8.0b31) with MessagePack and G=1. `stride` is `--observation-stride 10`
([XPolicyLab notes](../../examples/xpolicylab/README.md#skip-observations-the-model-never-reads)), and
`4 threads` sets `OMP_NUM_THREADS=4 MKL_NUM_THREADS=4` for the Policy process.

| Run | Configuration | Evaluation | Episodes/h | Steps/s | Successes | Gain (episodes/h) |
|---|---|---:|---:|---:|---:|---:|
| `g0` | K=2, JSON (baseline) | 15,810 s | 28.69 | 5.63 | 23/126 | 1.00× |
| `g1` | K=2 | 14,837 s | 30.57 | 5.93 | 28/126 | 1.07× |
| `g1` | K=3, stride | 11,216 s | 40.44 | 7.71 | 32/126 | 1.41× |
| `h1` | K=3, 4 threads | 11,054 s | 41.03 | 8.05 | 28/126 | 1.43× |
| `h2` | K=3, 4 threads | 10,597 s | 42.80 | 8.19 | 27/126 | 1.49× |
| `h1` | K=3, stride, 4 threads | 9,897 s | 45.83 | 8.84 | 28/126 | 1.60× |
| `h2` | K=3, stride, 4 threads | 10,075 s | 45.02 | 8.60 | 29/126 | 1.57× |
| `auto` | autotune (chose K=2), stride, 4 threads | 12,409 s | 36.55 | 6.83 | 30/126 | 1.27× |

- **Result:** K=3 with the stride and four threads reaches 1.57× and 1.60×, short of the 2× target. End to end,
  the #17 default takes 17,576 s, including its 30 min of autotuning. A fixed K=3 run needs no autotuning and
  takes about 9,900–10,100 s (1.74–1.77×). Policy load takes 6 s in every run.
- **Stride and threads:** stride 10 gives `Simate_beta` identical actions. Without the thread cap, PyTorch opens
  104 threads and the 20-CPU quota throttles the whole container (throttled fraction 0.26–0.44).
- **Outcomes:** every run returned 126 unique episodes with no OOM, and each head-camera video has one frame per
  step plus one. Every later run succeeded more often than the baseline (27–32 against 23). Paired by task and
  layout, the largest difference has p = 0.022 (exact McNemar, `g1` K=3), which is not significant after
  correcting for the seven comparisons; the others have p ≥ 0.19. #17 found that the same layout can succeed in
  one run and fail in the next.
- **Autotune:** `auto` kept K=2, about 20% slower than fixed K=3; end to end it takes 14,213 s (1.24×). Its K=4
  probe ran out of GPU memory and waited until the 900 s timeout, so the 30 min budget ran out before K=3 was
  tried. The run predates the OOM detection.
- **Limits:** each simulator takes 8.0–10.3 GB of GPU memory and the Policy 15.2 GB, so K=3 is the most that
  fits in 48 GB (peak 42.8 GB). GPU utilization is 0.77 at K=3. The baseline differs from the other runs in Kit
  version and message encoding.

On 2026-11-08, on one Kit commit, `e4e5682`, with the same 126 task/layout pairs and one environment per Worker,
K=1/G=1 took 24,002.5 s (24 successes) and K=3/G=1 took 12,295.1 s (31 successes): a 1.95× elapsed-time ratio.
Eleven paired layouts had different verdicts. The baseline here is K=1, not the autotuned K=2 above, and one
pair of runs establishes neither outcome equivalence nor variance.

### 2026-11-08: `Simate_beta` with three environments per Worker

Same machine, scope and baseline as above. Each run uses MessagePack, G=1 and `envs_per_worker: 3`, so K=3 runs
nine environments in three simulators. The `m` runs used a local build of the retry change (`dcc5da2`); the `o`
runs used `10b3497`, which adds the OOM handling.

| Run | Configuration | Evaluation | Episodes/h | Steps/s | Successes | Gain (episodes/h) |
|---|---|---:|---:|---:|---:|---:|
| `g0` | K=2, one environment, JSON (baseline) | 15,810 s | 28.69 | 5.63 | 23/126 | 1.00× |
| `m5` | K=3 | 9,339 s | 48.57 | 9.30 | 29/126 | 1.69× |
| `m5` | K=3, stride, 4 threads | 8,094 s | 56.04 | 10.61 | 29/126 | 1.95× |
| `m7` | K=3, stride, 4 threads | 7,759 s | 58.46 | 11.20 | 28/126 | 2.04× |
| `o2` | K=3, stride, 4 threads | 8,107 s | 55.95 | 10.65 | 31/126 | 1.95× |
| `o3` | K=3, stride, 4 threads | 8,375 s | 54.16 | 10.50 | 26/126 | 1.89× |
| `o1` | K=4 → 3 after an OOM, stride, 4 threads | 8,385 s | 54.09 | 10.40 | 29/126 | 1.89× |

- **Result:** the four K=3 runs with the stride and four threads average 56.15 episodes/h, 1.96× (1.89–2.04×;
  steps/s 1.91×): close to the 2× target but below it. End to end, the #17 default's 17,576 s, including 30 min
  of autotuning, drops to 7,764–8,380 s (2.10–2.26×); policy load takes 5–6 s.
- **Stride and threads:** without them the 20-CPU quota throttles the container 38% of the time and GPU
  utilization is 0.59; with them throttling is 0 and utilization 0.75.
- **Outcomes:** each listed run returned 126 unique episodes, and every head-camera video has one frame per step
  plus one. Successes paired with the baseline give p ≥ 0.12 (exact McNemar).
- **Limits:** GPU memory has no headroom. Every run peaked at 48.5 GB on the 48 GB card, and one more run of
  this configuration, before the OOM handling, ran out of memory when `play_tic_tac_toe` ran beside two `pour_*`
  tasks. With the OOM handling the Kit recovers: `o1` started four Workers, two ran out of memory, and the Kit
  retired one Worker, requeued three shards and finished at K=3. `make_kong` layout 1 resets unstably in every
  three-environment attempt, so every run evaluated it on its own on the last retry pass; the cause is open.
  The baseline differs from these runs in Kit version and message encoding.

### 2026-11-08: PyRUA-Lean with two Workers

On the same RTX 4090, [PyRUA-Lean](../../examples/pyrua/README.md) at `c686120` used GPT-6.1 Terra with max
reasoning, Kit `e4e5682` and the PyRUA example at `73078f7`. Each run evaluated `align_blocks`, `deposit_coin`,
`insert_key` and `solve_equation`, layouts 0 and 1 at seed 1: 8 episodes, with one environment per Worker. The
runs are listed in the order they ran.

| Run | K/G | Evaluation | Episodes/h | Steps/s | Successes | Requests | Peak GPU (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline 1 | 1/1 | 5,278.3 s | 5.46 | 0.274 | 4/8 | 182 | 15,557 |
| optimized 1 | 2/2 | 2,971.3 s | 9.69 | 0.489 | 3/8 | 205 | 30,653 |
| optimized 2 | 2/2 | 2,971.6 s | 9.69 | 0.578 | 3/8 | 172 | 30,609 |
| baseline 2 | 1/1 | 5,976.1 s | 4.82 | 0.270 | 4/8 | 215 | 15,557 |

- **Result:** the two paired rounds give 1.78× and 2.01×. Dividing the combined baseline time by the combined
  optimized time gives 1.89×.
- **Outcomes:** the 16 single-Worker episodes had 3,058 steps and 8 successes; the 16 two-Worker episodes had
  3,172 steps and 6 successes. Four of the 16 paired layouts changed verdict. The two single-Worker runs differ
  from each other on 4 of 8 layouts, and the two two-Worker runs on none.
- **Where the time goes:** in the two single-Worker runs, a streamed model request took a median 15.5–16.7 s,
  and the request intervals totaled 3,425 s and 4,207 s, 65% and 70% of evaluation time. They include network
  and response streaming and can overlap simulator and tool work. With two Workers, the union of the request
  intervals covered 88% of evaluation time in each run.
- **Limits:** these are 8-episode samples from four tasks, not the 126-episode scope from #17. The model's
  actions and trajectory lengths vary from run to run, so the sample neither establishes statistical
  equivalence nor attributes the verdict differences to concurrency. The table excludes interrupted attempts
  and recovery time.

### 2026-11-08: PyRUA-Lean with shared SAM3

These runs used the same RTX 4090, PyRUA-Lean `c686120`, GPT-6.1 Terra at max reasoning, Kit `e4e5682`, the
`73078f7` Policy and the eight episodes above. The baseline is one Worker with a local SAM3 model. The
optimized configuration is four Workers, four Policy replicas and one loopback SAM3 service from PyRUA-Lean
`5238f76`, whose `sam3_local.py` is byte-identical to the pinned local version. Both use the same checkpoint
and storage path. The runs are listed in the order they ran.

| Run | Workers / SAM3 | Successes | Steps | Kit wall | End-to-end | Peak GPU | Model requests |
|---|---|---:|---:|---:|---:|---:|---:|
| baseline 1 | 1 / local | 3/8 | 1,503 | 5,830.0 s | 5,832.2 s | 15,557 MiB | 195 |
| optimized 1 | 4 / shared | 3/8 | 1,620 | 2,013.3 s | 2,032.3 s | 41,247 MiB | 192 |
| optimized 2 | 4 / shared | 5/8 | 1,365 | 1,426.2 s | 1,446.3 s | 41,279 MiB | 170 |
| baseline 2 | 1 / local | 5/8 | 1,455 | 5,026.7 s | 5,029.3 s | 15,685 MiB | 170 |

The next table samples the same runs. GPU samples were taken about every 30 seconds: they are snapshots, not
time-weighted utilization. Request stream time includes network and streaming and can overlap across the four
agents.

| Run | Request stream total | GPU zero samples / samples | Sampled GPU p95 |
|---|---:|---:|---:|
| baseline 1 | 4,117.3 s | 173/189 | 15.8% |
| optimized 1 | 4,018.0 s | 53/69 | 60.0% |
| optimized 2 | 3,019.9 s | 34/47 | 31.7% |
| baseline 2 | 3,387.2 s | 141/163 | 27.5% |

- **Result:** the two single-Worker evaluation phases totaled 10,855.4 s for 16 episodes (5.31 episodes/h,
  0.272 steps/s), and the two four-Worker phases 3,438.6 s (16.75 episodes/h, 0.868 steps/s): 3.16×. The
  evaluation phase excludes shared-service startup. End to end, the paired speed-ups are 2.87× and 3.48×, and
  the combined times give 3.12×. End-to-end time starts after input checks and includes service startup and
  evaluator execution.
- **Outcomes:** the verdict differed on 2/8 paired layouts in each round. Repeating one configuration also
  changed 2/8 baseline and 2/8 optimized verdicts. The shared service matched local segmentation for 16
  text/point queries on eight retained camera images, including 16 concurrent shared queries.
- **Limits:** this is a four-task sample of 8 episodes per run, so it establishes neither episode-by-episode
  equivalence nor a full-suite success rate. The speed-up combines more concurrency with one shared model copy;
  it does not measure a SAM3 speed-up. The measured wrapper differs from the committed
  `pyrua-shared-sam3-wrapper.py` in import order and whitespace only.

### 2026-11-10: PyRUA-Lean with one table per Worker

A table is one simulated environment: `--num_envs` sets how many tables one Isaac Sim process holds. On the same
RTX 4090, these runs used Kit `e4e5682` with its unmodified RoboDojo runtime, K=G, one shared SAM3 service as
above, seed 1 and the task `cover_blocks`.

A scripted agent replayed a fixed tool program per layout without model calls, on layouts 0–23. Native A and B
are two single-Worker repeats; their differences give the native run-to-run spread, and gains are against their
mean.

| Run | K=G | Evaluation | Episodes/h | Gain | Peak GPU | Same steps as A / B | Same verdict | 30/37/43-step episodes |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| native A | 1 | 2,412.6 s | 35.8 | — | 14,729 MiB | — / 17 | 24/24 | 13/3/8 |
| native B | 1 | 2,497.5 s | 34.6 | — | 14,697 MiB | 17 / — | 24/24 | 13/4/7 |
| 4 Workers | 4 | 684.6 s | 126.2 | 3.59× | 38,803 MiB | 21 / 20 | 24/24 | 13/2/9 |
| 5 Workers | 5 | 587.5 s | 147.1 | 4.18× | 46,895 MiB | 18 / 17 | 24/24 | 13/5/6 |

- **Result:** four single-table Workers run 3.59× faster than one and agree with native as closely as native
  agrees with itself; all 24 tool sequences matched in every pair. Use K=4 on a 48 GB card: K=5 leaves about
  2 GB of headroom.
- **Real agent:** with GPT-6.1 Terra at max reasoning, K=4 evaluated layouts 0–47 in 5,585.6 s: 48/48 successes,
  30.9 episodes/h, 17,823 steps (3.19 steps/s) and 721 model requests, with a 38,803 MiB peak. Episodes took
  326–494 s (median 387 s); the one `cover_blocks` episode of a single-Worker 42-task run with the same agent
  took 366 s. Summed episode time is 3.39 times the evaluation time. No single-Worker run of these 48 layouts
  exists, so this gain is an estimate.
- **Several tables per process:** `num_envs` > 1 is faster but changes the camera images. These runs used an
  experimental multi-table runtime that is not part of the Kit, which accepts an interactive Policy only with
  one table per Worker. RoboDojo renders each camera type for all tables as one tiled render product, and with
  the scripted agent, 11/24 episodes at 24 tables ended at 44 steps, which native never produced. Rendering each
  camera separately removes most of the difference, but 3/24 episodes at 8 tables still ended at 44 steps, and
  24 tables (72 render products) fail to allocate render resources. Physics state matched native to about 1e-8
  in both cases.
- **Tiled tables, speed only:** two processes × 24 tiled tables ran the same 48 layouts with GPT-6.1 Terra on
  another RTX 4090 48 GB (same 580.105.08 driver, video off, idle tables asleep). A tool-transport error on one
  agent's `finish` call stopped the run 1,987 s after launch. By then, 35 episodes had ended normally, all
  successful, after 1,415–1,824 s each; 13 were cut short. Over the 1,987 s, that is 63.4 completed episodes/h,
  2.05× the four single-table Workers measured the same way (48 episodes in 5,590.6 s). Each episode took about
  4.6 times as long, and the run used 1,653 model requests, about 34 per episode against 15.
- **Limits:** every run here is one task. The tiled figure is a partial-run rate, not a bound on full
  48-episode throughput: the 13 cut-short episodes may have needed longer.

### 2026-11-12: PyRUA-Lean with seven Workers on every task

On the same RTX 4090 (49,140 MiB), seven Workers evaluated every task of both suites, one table each, with the
manifest defaults `deferred_batch_planner` and `compact_physx_buffers` on, `simulator_start_free_gpu_mib` 8000,
the default two start slots and one shared SAM3 service. The runtime was built by `build-runtime.sh` from this
branch at `62a1aa1`. The serial runs used Kit `e4e5682` with its unmodified runtime and one Worker, in which one
simulator plays a task's layouts in order.

A scripted agent ran the same tool program on every task without model calls: read the state, locate three
generic prompts with SAM3, move each arm through fixed poses low over the table, close and open one gripper,
return home and locate again. The workload is layouts 0–2 of the 42 `arx_x5` tasks and the 12
`arx_x5_randomized` tasks, 162 episodes.

| Run | K=G | Suite | Evaluation | Episodes/h | Gain | Peak GPU |
|---|---:|---|---:|---:|---:|---:|
| serial 1 | 1 | `arx_x5` | 9,624.8 s | 47.1 | — | 16,840 MiB |
| serial 2 | 1 | `arx_x5` | 9,456.0 s | 48.0 | — | 16,811 MiB |
| 7 Workers | 7 | `arx_x5` | 1,966.3 s | 230.7 | 4.81× | 43,749 MiB |
| serial 1 | 1 | `arx_x5_randomized` | 4,446.7 s | 29.1 | — | 17,036 MiB |
| serial 2 | 1 | `arx_x5_randomized` | 3,412.8 s | 38.0 | — | 16,912 MiB |
| 7 Workers | 7 | `arx_x5_randomized` | 985.7 s | 131.5 | 3.46× | 41,201 MiB |

Gains are against serial 2: serial 1 also filled Omniverse's texture cache for most tasks.

The image difference below is the mean absolute difference of two frames after averaging each over 16×16 pixel
blocks, on a 0–255 scale, for the head camera. A motion end point differs when two runs report positions more
than 0.05 mm apart for the same motion call.

| Comparison, 162 episodes | Same verdict | Same tool sequence | Same steps | First frame, mean / max | Last frame, mean | Different motion end point |
|---|---:|---:|---:|---:|---:|---:|
| serial 1 and serial 2 | 162 | 162 | 155 | 0.174 / 1.32 | 0.218 | 8 |
| 7 Workers and serial 1 | 162 | 162 | 155 | 0.157 / 0.59 | 0.213 | 9 |
| 7 Workers and serial 2 | 162 | 162 | 152 | 0.167 / 1.52 | 0.234 | 10 |

- **Result:** seven Workers agree with a serial run as closely as two serial runs agree with each other, in
  verdicts, tool sequences, step counts and camera images, on every task.
- **Tasks that vary between repeats:** every episode with a different step count or motion end point is one of
  `pour_by_language`, `pour_liquid_into_cup`, `pour_liquid_into_cup_random` and `make_toast_random`, in all three
  comparisons; the other 50 tasks are identical in both. Layout 0 of `make_toast_random` took 160 steps in both
  serial runs and 163 with seven Workers. In seven further single-Worker runs it took 163 steps in both runs of
  the unmodified runtime, and 160 or 163 with the switches on (160 with the PhysX switch alone and in one of two
  runs with both), with identical motion end points within each group.
- **GPU memory:** a simulator peaked at 4,946–7,151 MiB on `arx_x5` (median 5,313) and 5,163–7,372 MiB on
  `arx_x5_randomized` (median 6,264), against 8,057–10,523 MiB (median 8,565) and 8,326–10,991 MiB (median
  9,414) unmodified. The SAM3 service held 6,264 MiB from its first request, which the Policy wrapper makes
  before the simulators start.
- **PhysX buffers:** the largest need of any step, as a share of the compact capacity, was 12% of the collision
  stack, 3% of the particle contacts and of the found and lost aggregate pairs, and under 2% of every other
  buffer. With capacities set to 16 instead, the simulator stopped at its first step, reporting the need PhysX
  itself reports.
- **Starts:** with episodes of about 75 s, simulators start often: 20 of the 54 simulators waited for free GPU
  memory, and 4.97 (`arx_x5`) and 3.76 (`arx_x5_randomized`) simulators ran at once on average. An agent that
  waits for a model keeps a simulator for much longer.
- **Limits:** a scripted agent without waiting time measures agreement, not an agent's throughput. On this card
  the seven heaviest `arx_x5` simulators together with SAM3 would need more memory than it has, which is what
  the free-memory requirement guards against.

### 2026-11-14: PyRUA-Lean with seven Workers and a real agent

On the same RTX 4090, PyRUA-Lean with GPT-6.1 Terra at `max` reasoning played layouts 0–2 of the 42 `arx_x5`
tasks, 126 episodes, with seven Workers in the configuration of the previous section: the runtime built from
`62a1aa1`, `deferred_batch_planner` and `compact_physx_buffers` on, `simulator_start_free_gpu_mib` 8000, two
start slots and one shared SAM3 service. PyRUA ran with its default budgets of 100 tool calls and 5,400 s per
episode. The serial baseline used the same runtime with the manifest defaults, one Worker and a local SAM3 in the
Policy, in batches of seven tasks in alphabetical order; three of its six batches ran.

| Run | Tasks | Episodes | Evaluation | Successes | Sum of episode times |
|---|---:|---:|---:|---:|---:|
| 7 Workers | 42 | 126 | 33,097.2 s | 62 | 193,167.5 s |
| serial, batch 1 | 7 | 21 | 18,096.8 s | 15 | 17,478.9 s |
| serial, batch 2 | 7 | 21 | 28,788.1 s | 10 | 28,090 s |
| serial, batch 3 | 7 | 21 | 32,743.5 s (run time) | 4 | 32,088 s |

On the 21 tasks of the three serial batches, episode by episode:

| Batch | Serial successes | 7-Worker successes | Tasks with a different success count | Serial episode times | 7-Worker episode times |
|---|---:|---:|---:|---:|---:|
| 1: `align_blocks` to `deposit_coin` | 15/21 | 13/21 | 2, one episode each | 17,479 s | 19,039 s |
| 2: `fasten_screws` to `imitate_sorting_sequence` | 10/21 | 10/21 | 0 | 28,090 s | 32,019 s |
| 3: `insert_key` to `pack_objects_into_box` | 4/21 | 4/21 | 0 | 32,088 s | 40,949 s |
| total | 29/63 | 27/63 | 2 | 77,657 s | 92,007 s |

- **Throughput:** the three serial batches took 79,628 s for 21 tasks. Doubling that for all 42 tasks gives 4.8×
  the serial rate. Scaling it by the 7-Worker episode time of the other 21 tasks, which are longer, gives 5.1×.
- **Outcomes:** in batches 2 and 3 every task has the same success count in both runs. The two differences in
  batch 1 are one episode each of `align_blocks` (2/3 serial, 1/3 with seven Workers) and
  `arrange_largest_number` (3/3 and 2/3), within the variation between repeats of one configuration.
- **Episode times:** an episode took 18% longer with seven Workers on these 21 tasks: 9% in batch 1, 14% in
  batch 2 and 28% in batch 3, whose tasks are longer.
- **Seven-Worker run:** no Worker failed and no simulator ran out of GPU memory; the GPU peaked at 45,531 MiB. Three episodes ended at the
  tool-call budget and one at the time budget, each with the simulator's verdict. The last 2.3 hours ran fewer
  than seven simulators: tasks are queued alphabetically, and the last two, `store_laptop_and_headphones` and
  `sweep_blocks`, take about 2.7 hours each.
- **Limits:** the serial baseline covers half of the tasks, so the throughput gain is an estimate. Each task has
  three layouts, too few to show whether seven Workers change an agent's success rate.

### 2026-11-07: latency-bound Policy (synthetic)

[`examples/latency-policy/`](../../examples/latency-policy/README.md) sleeps 3 s per `act()` and returns 10
actions. It characterizes scheduling only; acceptance for #18 needs a real agent. Measured on the same machine
and development build (`155ff86`) as the `Simate_beta` runs, with six step-limited episodes per Worker on one
task.

| K = G | Episodes/h | Gain | Peak GPU memory |
|---:|---:|---:|---:|
| 1 | 38.4 | 1.00× | 8.2 GB |
| 4 | 148.3 | 3.86× | 32.5 GB |
| 5 | 180.1 | 4.69× | — |
| 6 | 214.9 | 5.60× | 48.4 GB |

- **Other workloads:** across all 42 tasks at K=5, two runs each completed 42/42 episodes (43.6 and 44.1
  episodes/h) with a 44.6 GB peak. With 0.5 s, 1 s and 10 s per call, K=5 gains 4.22×, 4.48× and 4.88× over K=1.
- **Autotune:** it chose K=1, G=1 for this Policy and never tried K=G. It adds Workers before replicas
  (`bound_hint` is `gpu_infer`), and K=2 sharing one replica serves the same number of requests per second as
  K=1, so its probe took twice as long and timed out at 900 s.
- **Limits:** autotune's K=1 evaluation of the 42 tasks reached 33 episodes in about 12,400 s (about 9.6
  episodes/h) before a 4 h guard stopped it. Those are not all 42 tasks, so K=5's gain on the full mix, about
  4.6×, is approximate.

### 2026-12-10: simulator Workers under CUDA MPS

Each RoboDojo simulator runs GPU PhysX and launches about 216 small CUDA kernels per physics substep, so several
simulators on one GPU time-slice it and each slows down: one simulator's in-episode rate fell from 19 steps/s at
K=1 to 9.4 steps/s at K=8. Measured on a Google Colab VM with an RTX PRO 6000 Blackwell 96 GB (driver
580.82.07) and 48 logical CPUs, at Kit commit `f8bf9525` with RoboDojo `a2bf7a7e` and Isaac Sim 5.1. The MPS
control daemon was started by hand before the run, so every simulator was its client. The Policy was
[`examples/latency-policy/`](../../examples/latency-policy/README.md) with `--latency-s 0 --chunk 10`, which uses
no GPU. The tasks were `align_blocks`, `build_tower`, `classify_objects`, `cover_blocks`, `fill_pen_holder`,
`fasten_screws`, `fill_egg_holder` and `insert_key`, 25 layouts each; both runs evaluated 198 of the 200
episodes, as RoboDojo excluded 2 layouts.

| K = 8 | Steps | Evaluation | Gain |
|---|---:|---:|---:|
| without MPS | 177,350 | 5,723 s | 1.00× |
| simulators under MPS | 177,350 | 3,327 s | 1.72× |

- **Stability:** no Worker failed, and Isaac Sim's Vulkan rendering kept working beside MPS.
- **Outcomes:** not compared, because the Policy holds still.
- **Limits:** one run per side, a Policy that uses no GPU, and one GPU model.

### 2026-12-11: `Simate_beta` end-to-end profiling and 100%-equivalent optimization stack

Measured on the same Google Colab VM (1× NVIDIA RTX PRO 6000 Blackwell 96 GB, driver 580.82.07, 48 logical CPUs)
with RoboDojo `a2bf7a7e` (assets `7289160f`), Isaac Sim 5.1, and real
[`Simate_beta`](https://huggingface.co/SIPAILab/sipai-robodojo-eval-ae) (`0738aab5`, `--observation-stride 10`,
`OMP_NUM_THREADS=4 MKL_NUM_THREADS=4`, `--run-cache off`).

#### Hardware PMU and pipeline profiling

Nsight Systems Blackwell GB20x hardware PMU counters (`--gpu-metrics-set=gb20x`, 35 s steady-state window),
per-stage 10-step chunk timers, and `py-spy --native` showed that `nvidia-smi`'s 99% GPU utilization hid low true
SM issue (<20%), low DRAM bandwidth (<10%), and 82.8% idle CPU:

**GPU hardware PMU (35 s steady-state window):**

| Metric (mean / med / p90) | `K=1, G=1` before | `K=6, G=2 + MPS` before | `K=6, G=2 + MPS` after (`headless.exact` + `bbox` + `csr`) |
|---|---:|---:|---:|
| **GR Active** (`nvidia-smi` view) | 53.2% / 59% / 100% | 95.6% / 99% / 100% | 93.1% / 99% / 100% |
| **SMs Active** | 25.5% / 1% / 88% | 50.9% / — / — | **53.2% / 56% / 97%** |
| **SM Issue** | 9.6% / 1% / 35% | 17.4% / 11% / — | **18.5% / 11% / 48%** |
| **Compute Warps in Flight** | 9.7% / 1% / 32% | — | **23.6% / 16% / 67%** |
| **Tensor Active** | 0.6% / 0% / 1% | 1.2% (FP32 SGEMMs) | — |
| **DRAM Read / Write BW** | 4.0% / 4.4% | 7.8% / 9.1% | 7.6% / 9.0% |
| **PCIe RX / TX** | 0.8% / 1.0% | 1.8% | — |
| **CUDA kernel launch rate** | 37,501 /s | 61,170 /s | — |

**CUDA kernel & sync inflation under multi-worker Vulkan↔CUDA MPS preemption (before `headless.exact`):**

| Process & metric | `K=1, G=1` | `K=6, G=2 + MPS` (before) | Slowdown |
|---|---:|---:|---:|
| Sim PhysX `artiSolveInternalConstraints` | 25.6 µs | 42.7–46.4 µs | **1.8×** |
| Sim PhysX mean kernel duration | 6.1 µs (874k / 35 s) | 8.4–13.4 µs | **1.8×** |
| Policy `Simate_beta` GEMM `Kernel2` | 93.7 µs | 163.5–172.1 µs | **1.8×** |
| Policy `sgemm_largek_lds64` | 143.2 µs | 143.6–342.6 µs | up to **2.4×** |
| Policy `cudaStreamSynchronize` | 880 µs (5,399 / 35 s) | **2,794–2,864 µs** | **3.2×** |

**10-step chunk stage breakdown (`K=6, G=2 + MPS`, same 3 tasks back-to-back):**

| Task | Before: `take_act` / `render` / `act_rpc` (chunk) | After (`headless.exact`+`bbox`+`csr`): `take_act` / `render` / `act_rpc` (chunk) | Gain |
|---|---|---|---|
| `build_tower` | 162.1 / 77.5 / 959.0 ms (3,355 ms → 2.98 sps) | **107.1 / 58.5 / 671.7 ms** (2,331 ms → **4.29 sps**) | **1.44×** |
| `classify_objects` | 175.9 / 78.9 / 946.5 ms (3,495 ms → 2.86 sps) | **153.5 / 66.1 / 803.7 ms** (3,002 ms → **3.33 sps**) | **1.16×** |
| `cover_blocks` | 192.9 / 84.0 / 934.3 ms (3,703 ms → 2.69 sps) | **155.5 / 74.5 / 705.2 ms** (3,014 ms → **3.32 sps**) | **1.23×** |
| **6-task aggregate share (after)** | — | **`10× take_act` 53.1% / `act_rpc` 25.2% / `10× render` 21.5%** | 19.7 sps steady |

**Root causes identified and fixed:**

- **Vulkan RTX ↔ CUDA MPS preemption & unused 1280 × 720 editor viewport:** CUDA MPS multiplexes PhysX and
  `Simate_beta` CUDA contexts, not Vulkan RTX. Every control step's Vulkan `render_for_capture()` (`waitIdle=true`)
  preempted CUDA MPS, stretching both PhysX kernels and `Simate_beta` GEMMs by ~1.8×. Under `--headless`, RoboDojo
  still launched full GUI `isaaclab.python.kit`, rendering an unused 1280 × 720 editor viewport every step
  (doubling RTX pixels from 0.92M to 1.84M) plus ~25 GUI/USD-listener extensions. Stripping them in
  `roboscope.headless.exact.kit` sped up `build_tower` 1.44×, 6-task steady-state +22%, and cut `Simate_beta`
  `act()` RPC latency by **27%** (959 → 672 ms) without modifying `Simate_beta`.
- **`py-spy --native` CPU hotspots & per-step `take_action` breakdown:**
  - *Startup (4 tasks, ~1,080 samples each):* **92.2%–93.6%** spent in
    `RobotManager._setup_planner → CuroboPlanner GraphExecutor._initialize` (**88.3%–89.8%** leaf time in
    `gc_collect_main`). Deferring `CuroboPlanner` construction via `_LazyPlannerMap` cut single-shard startup from
    48.3 s to **26.6 s (-45%)** and simulator peak VRAM from ~9.6 GB to **5.48 GiB**.
  - *In-episode `take_action` (late `cover_blocks`):* **41.4%** of simulator CPU spent in `deepcopy()` inside
    `LayoutManager.get_instance_bbox_vertices`. Fixed by `bbox-cache.patch` (`+5.3%` on `cover_blocks`, `+9.6%` on
    `build_tower` together with `control_state_reuse`).
  - *Post-fix isolated `K=1` per-step `take_action` breakdown (200 steps, 10 substeps/step):*
    `build_tower` `sim.step` 38.43 ms + `reward` 5.35 ms; `fill_egg_holder` 40.17 + 4.66 ms;
    `cover_blocks` 40.41 + 4.12 ms; `fasten_screws` 39.71 + 2.38 ms (`is_end` 0.02 ms across all four; ~3.9 ms per
    physics substep inside Isaac Sim/PhysX and USD/Fabric sync, with no remaining Python hot spot).
- **Strided intermediate `get_obs()` overhead:** with `--observation-stride 10`, steps 1–9 are never delivered to
  the Policy, yet `get_obs()` ran `nanosleep` pacing, GPU→CPU readbacks, `deepcopy`, and 3-camera `ffmpeg`
  encoding on every step. Calling `obs_manager.render_for_capture()` on skipped steps with `unpaced_render` gave
  **1.16×** at `K=1` (+9.1% from `unpaced_render`, +6.3% from render-only) while preserving every-step RTX temporal
  state. Skipping intermediate renders altogether shifted pixels (Step 50 MAE 1.68–2.41, p99 11–26) and flipped
  `cover_blocks` to failure, so it was rejected.
- **Kit-integrated `--cuda-mps` on real `Simate_beta` (16 tasks × 2 episodes = 32 episodes, `K=6, G=2`):**
  enabling `--cuda-mps` with `simulator_cuda_mps` cut evaluation time from 3,006 s (8.11 steps/s, 38.3 ep/h) to
  2,095 s (11.55 steps/s, 55.0 ep/h) — **1.43×** end-to-end (**1.61×** in-episode), matching 7/32 (21.9%)
  successes with zero Worker failures.

**Remaining hard bottlenecks under 100% pixel/physics equivalence:**
1. **GPU PhysX + USD/Fabric sync (53.1%):** 10 substeps × ~216 small CUDA kernels per step inside Isaac Sim 5.1;
   multi-table batching (`envs_per_worker > 1`) amortizes this but alters camera frames and unstable-layout checks.
2. **Native 3-camera RTX Vulkan preemption (21.5% direct + CUDA stretch):** cannot be removed without replacing
   the RTX renderer (e.g., SpatialRT) or skipping intermediate renders, both of which change rendered pixels.
3. **`Simate_beta` FP32 inference & ~208 `cudaStreamSynchronize` calls per `act()` (25.2%):** external Policy
   implementation, kept bit-for-bit untouched.

#### Open-loop pixel and physics equivalence

Replaying identical `Simate_beta` action chunks on `cover_blocks` layout 0 with the full new default stack
(`roboscope.headless.exact.kit`, `unpaced_render`, strided `render_for_capture()`, `bbox-cache.patch`,
`control_state_reuse`, lazy `CuroboPlanner`, `compact_physx_buffers`) versus baseline `a2bf7a7e` gave:

- **Joint positions (`state.joints`)**: `max |Δ| = 0.000000` at steps 0, 10, 20, 30, 40, 50.
- **Camera frames at step 50 (`head / left_wrist / right_wrist`)**: full new stack vs baseline MAE
  `0.427 / 0.352 / 0.299` (p99 `2.0`), matching two identical baseline repeats (`0.438 / 0.349 / 0.300`, p99 `2.0`).
- **Single-worker `Simate_beta` (`cover_blocks` × 2 episodes, `K=1, G=1`)**: wall evaluation time dropped from
  215.4 s to **161.1 s** (**1.34×**), shard startup overhead from 48.3 s to **26.6 s** (-45%, 0 cuRobo init),
  in-episode rate from 6.36 to **7.90 steps/s**, and simulator peak VRAM from ~9.6 GB to **5.48 GB** (5,613 MiB),
  with identical steps (`531 + 532 = 1,063`) and 2/2 successes. An end-effector smoke test
  (`robodojo.x5-ee-compact-quat-v1` on `align_blocks`) verified lazy `CuroboPlanner` creation on first `solve_ik`.

#### Back-to-back A/B results (`Simate_beta`, RoboDojo `a2bf7a7e`, cold `--run-cache off`)

**Full 42 `arx_x5` tasks × 3 layouts (126 episodes, 96 GB GPU):**
Baseline is the pre-#102 Kit behavior on the same RoboDojo `a2bf7a7e` (`isaaclab.python.kit`, all new defaults off,
alphabetical shard order) at `K=6, G=2` (maximum concurrency fitting 96 GB without VRAM reductions, peaking at
87.3 GiB). Optimized runs the full default stack at `K=10, G=2` with `--cuda-mps` (90.7 GiB peak, 0 Worker
failures, 0 OOMs).

| Configuration | Eval time | Throughput | Episodes/h | Steady steps/s | Evaluated successes | Mean score | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline `K=6, G=2` (raw / hang-adj.¹) | 11,168 s / 10,070 s | 7.61 / 8.44 steps/s | 40.3 / 44.7 | 11.47 | 31/125 (24.8%) | 0.323 | 87.3 GiB |
| **Optimized `K=10, G=2 + MPS`** | **5,695 s (94.9 min)** | **14.71 steps/s** | **79.0** | **16.95** | **30/125 (24.0%)** | **0.311** | **90.7 GiB** |
| **Gain vs strong `K=6, G=2` baseline** | **1.96× / 1.77×** | **1.93× / 1.74×** | **1.96× / 1.77×** | **1.48×** | **McNemar *p* = 1.00** | — | — |

¹ In the unoptimized GUI baseline, `worker-004` (`imitate_sorting_sequence`) hit a Vulkan `ERROR_DEVICE_LOST`
crash loop (`zenity: not found`) at 52 min; after killing that hung simulator PID, Kit retried and completed the
shard cleanly. `10,070 s` subtracts the ~1,098 s idle wait before the hung PID was terminated (a clean 16-task
`K=6, G=2` baseline averaged 8.11 steps/s, projecting 10,478 s = 1.84×).

- **Paired outcomes (125 common evaluated episodes; both runs excluded the same `deposit_coin-1-0001` layout):**
  114/125 (91.2%) exact episode agreement (25 both succeed, 89 both fail, 5 optimized-only, 6 baseline-only;
  exact two-sided McNemar *p* = 1.0000).
- **All 54 tasks `compact_physx_buffers` coverage:** across all 42 `arx_x5` tasks (126 episodes) plus all 12
  `arx_x5_randomized` tasks (12 episodes, 825.2 s, 5/12 succeeded, 0 excluded), zero tasks hit any PhysX buffer
  limit (highest peak utilization: `gpu_collision_stack_size` 15.2%, `gpu_max_particle_contacts` 3.1%, all others
  ≤ 2.8%).

**48 GB single-GPU budget & `(K, G)` scaling (12 long `arx_x5` tasks × 1 episode, `~11,100` steps):**

| Configuration | Peak VRAM | Eval time | Throughput | Episodes/h | Steady steps/s | Successes |
|---|---:|---:|---:|---:|---:|---:|
| Baseline `K=3, G=1` (48 GB max) | 43.1 GiB | 1,371.7 s | 8.05 steps/s | 31.5 | 10.47 | 3/12 |
| **Optimized `K=5, G=1 + MPS` (48 GB max)** | **43.0 GiB** | **942.9 s** | **11.79 steps/s** | **45.8** | **14.84** | **3/12** |
| Optimized `K=6, G=2 + MPS` | 63.4 GiB | 874.3 s | 12.80 steps/s | 49.4 | 15.67 | 2/12 |
| Optimized `K=8, G=2 + MPS` | 74.8 GiB | 880.0 s | 13.15 steps/s | 49.1 | 17.68 | 1/12 |
| Optimized `K=8, G=3 + MPS` | 89.0 GiB | 850.6 s | 13.16 steps/s | 50.8 | 17.90 | 3/12 |
| **Optimized `K=10, G=2 + MPS`** | **85.8 GiB** | **809.5 s** | **13.29 steps/s** | **53.4** | **19.52** | **3/12** |

Within the 48 GB single-GPU budget (`<= 43.1 GiB`), the optimized stack fits 5 Workers instead of 3 and gains
**1.46×** end-to-end (1.42× steady-state) even with an uneven 12 ÷ 5 wave split versus baseline's exact 12 ÷ 3.
- **Limits:** one run per configuration on one Blackwell 96 GB GPU model; full 126-episode baseline experienced one
  Vulkan `ERROR_DEVICE_LOST` hang on `imitate_sorting_sequence` (reported both raw and hang-adjusted above).

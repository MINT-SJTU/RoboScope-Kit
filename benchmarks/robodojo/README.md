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
shards, ordered by descending `TASK_STEP_LIMITS[task] * count` so long-horizon tasks launch first on cold runs
(`--run-cache off`). A shard returning an invalid or inconsistent result fails rather than reporting a partial run.

The simulator abandons a layout after a PhysX break or an unstable reset. The Worker evaluates such a layout
again, up to three passes per shard. A layout RoboDojo still does not evaluate after the last pass is excluded,
as RoboDojo's own evaluation leaves it out: it is neither a success nor a failure, the run completes, and
`result.json` lists it under `excluded` (task, `layout_id`, reason `not_evaluated_by_robodojo`) and counts it
in `result.excluded_episodes`; success rates count evaluated episodes only. Episodes that raise inside the
simulator count as failed episodes, recording `error` in metadata.

Isaac Sim does not exit when Vulkan runs out of GPU memory; it waits in an error dialog. The Worker watches the
native log for `ERROR_OUT_OF_DEVICE_MEMORY`, stops the simulator and reports an OOM, so the Kit lowers the GPU's
concurrency and requeues the shard.

Simulators start through per-GPU start slots (`simulator_start_slots`, default 4; 0 disables the gate): at most
that many simulators on the same GPU are between launch and 5 s after their first observation, avoiding the
colour cast that can appear when five or more simulators initialize concurrently. Each concurrent Worker also
receives its own seeded copy of NVIDIA's Vulkan `GLCache` via `driverShaderCachePath` to prevent exclusive lock
contention and multi-core shader recompilation stalls at `K >= 4`. With
`simulator_start_free_gpu_mib` (default 0, off), a simulator also waits until its GPU has that much free memory
for each simulator currently starting on that GPU.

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

The manifest enables the following pixel- and physics-equivalent runtime optimizations by default:

- `headless_experience`: passes `third_party/IsaacLab/apps/roboscope.headless.exact.kit` via `--experience`,
  preserving the exact RTX renderer, FSD and PhysX settings of `isaaclab.python.kit` while dropping the unused
  1280 × 720 editor viewport and ~25 GUI/USD-listener extensions. This halves per-step Vulkan RTX pixels and
  reduces Vulkan↔CUDA MPS preemption.
- `deferred_batch_planner`: constructs each arm's `CuroboPlanner` (and its batch motion planner) lazily on first
  `ik_solver`/`planner` lookup instead of at startup. Joint-position Policies (`robodojo.x5-joint-v1`) skip
  cuRobo's ~15 s startup graph warm-up and ~1.8–2 GB VRAM; end-effector Policies
  (`robodojo.x5-ee-compact-quat-v1`) build the identical planner on first `solve_ik`.
- `compact_physx_buffers`: sizes PhysX's GPU buffers for one table instead of Isaac Lab's defaults for thousands
  of environments (~1.4–2 GB less per simulator). Every physics step verifies peak usage against each capacity
  and raises if exceeded (audited across all 54 tasks; highest peak utilization is 15.2% on
  `gpu_collision_stack_size`).
- `unpaced_render` and `control_state_reuse`: remove artificial render `nanosleep` pacing, batch per-substep
  gripper/arm control reads and tensor uploads (`fast-inner-loop.patch`), compute `RigidObject`/`ArticulationObject`
  local poses by direct `env_origin` translation subtraction instead of 4×4 matrix solves, and vectorize the
  `Articulation` NaN endpose guard (`j_max_diff = 0.000000`).
- `bbox-cache.patch`: caches static `oriented_bbox.vertices` arrays in `LayoutManager.get_instance_bbox_vertices`
  (cleared on `clear_object_records`), eliminating per-step `deepcopy()` of object metadata dicts.
- Strided intermediate render-only step: when a Policy declares `observation_strides={"robodojo": N}` with
  `N > 1`, skipped intermediate steps call `obs_manager.render_for_capture()` directly instead of `get_obs()`,
  preserving every-step RTX temporal state while omitting unused GPU-to-CPU readbacks, deep copies, and
  intermediate native video frame writes.
- `simulator_cuda_mps`: lets `roboscope eval --cuda-mps` run RoboDojo simulator Workers (not only Policy
  replicas) under the run's CUDA MPS daemon so small GPU PhysX kernels run concurrently instead of time-slicing.
  Without `--cuda-mps` it has no effect.
- **Online LPT + coalescing work-stealing + Guided Self-Scheduling (`episode_shard_size: 1`, `max_episodes_per_launch: 10`)**:
  RoboDojo emits 1-episode atomic `WorkItem`s grouped by `task`. Workers coalesce up to `10` items of one task into
  a single simulator launch via `WorkQueue.claim_batch` and shrink batch sizes cleanly (aligned to `fast_envs_per_worker`
  in `fast`, capped by `--episodes`; `10 → 1` in `strict`) as the queue drains, while the core orchestrator publishes live
  measured per-group episode durations (`queue/schedule.json`, plus live `running/` mtime age) so idle workers
  automatically steal slow tasks without any hardcoded task-duration priors.
- `persistent_simulator` (`persistent-worker.patch`, default `true`): keeps one warm `SimulationApp` process alive
  per Worker across tasks over a Unix control socket, replacing `~31–36 s` cold process restarts with `~0.16 s`
  stage swaps while cleanly resetting `SimulationContext`, Replicator, PhysX buffer handles, and CUDA cache between
  tasks.

When `--eval-mode fast` is requested (`--eval-mode strict` leaves all of the following off), the manifest
additionally enables:

- `fast_rigid_physics` (`fast-rigid-physics.patch`, default `true`): enables `use_fabric=True` and CPU PhysX
  (`overwrite_gpu_setting(0)`) on pure rigid-body tasks (43/55) to avoid per-substep USD writeback (`65.6%` of
  step time), automatically falling back to the upstream GPU PhysX path on all 12 Garment/Fluid/Articulation/
  Deformable tasks. The zero-approximation per-step `RewardManager` pose/polygon cache and fast CPU joint-target
  write stay active in both `strict` and `fast`.

- `fast_envs_per_worker` (default `10`): runs up to 10 layouts per Isaac Sim process via `eval_one_episode_batch`
  with CPU PhysX across all 54 tasks (auto-capped to `--episodes` when fewer layouts are requested per task, and to `5`
  on `_random` tasks by upstream RoboDojo's `resolve_random_task_num_envs`); any layout missed by a batched pass is
  automatically retried one-by-one at `--num_envs 1`.
- `fast_reset` (default `true`): keeps the 10 pre-settle `render()` warm-up frames (so Hydra/Fabric initializes USD materials and PhysX PBD cloth meshes and starts async texture streaming before settling), all 300 stability-check steps, and all 200 post-stability settle physics steps (`198 × sim_step(render=False)` + `2 × sim_step()`), followed by 14 `render_for_capture()` camera warm-up frames (26 total reset renders vs. 250 in `strict`, eliminating all 40 discarded reset `get_obs()` readbacks while matching `strict` Step 0 across Rigid `MAE 1.48`, Garment cloth `MAE 0.79`, Fluid `MAE 1.04`, and batched `N=3` `MAE 1.97`).
- `fast_render_warmup_frames` (default `3`, i.e., a 4-frame render window = 3 warmup + 1 observed, `4/10` at
  `stride=10`): renders the last `N` intermediate steps before each observed step so RTX NRD/DLAA temporal
  denoising converges (`head MAE 2.69/255`, wrist `1.77–1.92/255`, `j_max=0.000000`) while cutting 60% of
  intermediate ray tracing. Higher-frequency policies (`observation_stride <= N + 1` or `chunk_len <= N + 1`,
  e.g., observing every 2 or 4 steps) automatically render every step (`100%`) without extra configuration.
  Configurable via `benchmark-manifest.json` (`fast_render_warmup_frames`; set `-1` to render every step,
  `10/10`, `head MAE 1.60/255`).
- PyTorch TF32 (`examples/xpolicylab/xpolicylab_policy.py`): enables `torch.backends.cuda.matmul.allow_tf32`
  and `cudnn.allow_tf32` when `eval_mode == "fast"` without modifying model code (`--no-tf32` opts out),
  leaving other benchmarks' Policies untouched.

The manifest also exposes `physics_threads` (default `null`; optional 1, 4 or 8) and `observation_queue_size`
(default 0, synchronous; optional 1–10 for bounded asynchronous step observation delivery). Pending updates
finish before the next `act()` or episode end. Several of these candidates originate in @QLL-CCDD's RoboDojo
work.

The simulator source, IsaacLab, CuRobo, XPolicyLab, package constraints, and the asset dataset are pinned
by the build script. Its submodule selections keep the upstream installer's `--remote` updates at those
tested revisions.
Model code and checkpoints are supplied separately through `roboscope eval --policy`;
[`examples/xpolicylab/`](../../examples/xpolicylab/README.md) serves XPolicyLab policies this way.
The layout-sharding patch is adapted from @QLL-CCDD's RoboDojo work.

The asset downloader verifies the pinned inventory and each file's hash. `HF_ENDPOINT` selects the metadata
and primary download host; `ROBODOJO_ASSET_TRANSPORT=modelscope` uses ModelScope as a first byte source
with the same pinned hashes. `ROBODOJO_ASSET_INVENTORY` may point to pre-fetched inventory metadata when
the metadata service is unavailable, and `ROBODOJO_ASSET_WORKERS` controls download concurrency.

## Profiling

Profiled with the Kit's `--profile`; how to run and read a capture is in the
[profiling notes](../../packages/roboscope-kit/docs/profiling.md).

### 2026-12-14: General simulator & protocol optimizations for RUA workloads (`HexaShell` + `PyRUA-Lean`)

- **Machine:** Google Colab VM, 1× NVIDIA L4 24 GB, 12 vCPUs, driver 580.82.07; Kit `0.15.0b2`
  (`perf/robodojo-agentic`), RoboDojo `a2bf7a7e` (assets `72891601`), unmodified `HexaFuture/HexaShell` (`main` /
  HexaRUA) and `DAGroup-PKU/PyRUA-Lean` (`main` `264862317e`, pure-RGB `robodojo_xpl_rgb`).
- **Workload characteristics common across RoboDojo RUA methods:**
  - All RUA methods run `arx_x5` single-env (`eval_batch=false`), pure RGB + `state.joints` + `state.ee_pose`,
    `robodojo.x5-joint-v1`, spending most wall time waiting on LLM API turns while executing bursty 10–60 step
    closed-loop joint trajectories where intermediate motion steps read only proprioception (`112 B`) and camera
    frames (`2.76 MB`, 3 × 480 × 640 RGB) are read only between motions/turns.
- **General simulator & Kit runtime optimizations (zero model-specific patches):**
  - **On-demand visual capture (`ActionChunk(observe_images=False)` + `EpisodeControl("observe")`)**: during
    closed-loop motion steps, `deploy._state_only_raw` suppresses `obs_manager.capture_manager` around
    `obs_manager.get_obs(env_idx_list=[0])` to return exact upstream joint/EE/gripper state with zero GPU→CPU
    camera readback or 2.76 MB IPC copy. Under `--eval-mode strict`, intermediate steps still call
    `obs_manager.render_for_capture()` every step for RTX temporal equivalence; under `--eval-mode fast`,
    intermediate RTX renders are skipped and `fast_render_warmup_frames` (`3`) warmup renders are flushed right
    before each on-demand `TASK_ENV.get_obs()`.
  - **Disable unused native `ffmpeg` writers (`ROBOSCOPE_ROBODOJO_SKIP_VIDEO=1`)**: Kit's RoboDojo Worker skips
    upstream's 3 background `libx264` `ffmpeg` encoders per worker (`0` `ffmpeg` processes), saving host CPU and
    memory when scratch native videos are not retained.
  - **Interactive Policy concurrency & MPS compatibility**: `BenchmarkAutotuneController` honors
    `PolicyCapabilities.max_workers_per_replica=1` for 1:1 Worker-to-Replica scaling (`K=1, G=1 -> K=2, G=2`),
    and `InferencePool` skips `cuda_mps.require_attached()` for interactive API/CPU-driven Policy replicas.
- **Controlled 3-arm A/B & exact parity (`cover_blocks` layout 0, 2-arm motion + 2 grippers + 4 head images):**

| Method & Arm | `ep_wall` | `step_wait` | `obs_wait` | Full RGB obs | Trajectory parity | Head RGB MAE (`/255`, `img0..3`) |
|---|---:|---:|---:|---:|---|---|
| **`HexaShell` Baseline (`strict`, no on-demand)** | 18.95 s | 15.88 s | 0.00 s | 87 (86 steps) | reference (8 moves) | reference |
| **`HexaShell` Opt (`strict`, on-demand)** | 17.77 s (`1.07×`) | 14.48 s | 0.26 s | **4 (`21.8×` fewer)** | **`moves_equal=True`** | `0.50 / 0.48 / 0.66 / 1.10` |
| **`HexaShell` Opt (`fast`, on-demand + `warmup=3`)** | **12.84 s (`1.48×`)** | **8.74 s (`1.82×`)** | 0.81 s | **4 (`21.8×` fewer)** | **`moves_equal=True`** | `1.40 / 1.90 / 2.23 / 2.61` |
| **`PyRUA-Lean` Baseline (`strict`, no on-demand)** | 25.58 s | 18.04 s | 0.00 s | 99 (98 steps) | reference (4 moves + 2 grips + 2 homes) | reference |
| **`PyRUA-Lean` Opt (`strict`, on-demand)** | 24.90 s (`1.03×`) | 16.71 s | 0.60 s | **8 (`12.4×` fewer)** | **`0.0000 mm`**, `exact_json=True` | `0.42 / 0.55 / 0.78 / 1.28` |
| **`PyRUA-Lean` Opt (`fast`, on-demand + `warmup=3`)** | **19.47 s (`1.31×`)** | **10.12 s (`1.78×`)** | 1.91 s | **8 (`12.4×` fewer)** | **`0.0000 mm`**, `exact_json=True` | `1.41 / 1.42 / 1.90 / 2.33` |

- **Single-GPU L4 strict parity audit & full-length real long-run speedup (`persistent_simulator` + `fast_rigid_physics` + per-worker `GLCache` isolation + deduplicated `strict` observe render):**
  - **6-category strict/fast parity (`PyRUA-Lean`, 3 cameras `head`/`left_wrist`/`right_wrist`, `t0..t3`, `K=1` + `K=4` 4 layouts):** `strict` achieves `0.000000 mm` / `0.0000000 rad` across rigid (`cover_blocks`, `make_toast`), dynamic conveyor (`match_and_pick_from_conveyor`), articulation (`store_laptop_and_headphones`), garment cloth (`fold_clothes`), and all 4 `K=4` workers, and `0.221 mm` on fluid (`pour_liquid_into_cup`, below native repeat variance `0.614 mm`); 3-camera pixel MAE (`head 0.39–0.49`, `lw 0.31–0.42`, `rw 0.29–0.43`, `p95=1, max=20, >10 0.01%`) matches the native repeat RTX noise floor (`head 0.39–0.53`, `p95=1, max=20, >10 0.01%`). `fast` matches all step counts identically (`0.000439 mm` on pure rigid, `0.000000 mm` auto-fallback on articulation/cloth, `0.350 mm` on fluid; 3-camera MAE `1.66–2.65/255`).
  - **20-ep 5-task pure simulation long-run (`HexaShell`, `cover_blocks`/`make_toast`/`align_blocks`/`store_laptop_and_headphones`/`fold_clothes`, `1,675` steps, `0` excluded):** native `K=1` `1,001.15 s` (`4.5 GiB`) → `strict K=4` **`400.75 s` (`2.50×`, `16.8 GiB`)** / `fast K=4` **`262.99 s` (`3.81×`, `16.5 GiB`)**.
  - **24-ep 3-task real LLM-wait long-run (`HexaShell`, 24 × 24 s LLM wait = 576 s serial wait, `1,299` steps, `0` excluded, `0` `ffmpeg`):** native `K=1` `1,469.69 s` (`4.2 GiB`) → `strict K=4` **`508.79 s` (`2.89×`, `16.0 GiB`)** / `fast K=4` **`430.73 s` (`3.41×`, `15.9 GiB`)**.
  - **Recorded real-VLM closed-loop replay (`PyRUA-Lean` + shared `sam3_http`, 35 real `gemini-4-neon-medium` cells across all 4 Agent Track dimensions with exact recorded per-turn LLM think latency `1,000 s` / 8 ep, replayed via `--replay-workload --replay-think-delay`):**

| Arm (Single 24 GB Colab L4 + shared `sam3_http`) | Wall (E2E speedup) | Sim total (`step` latency) | Success | Match vs `Native` | Peak VRAM |
|---|---:|---:|---:|---:|---:|
| **`Native K=1`** (cold per task, full-step RGB, no rigid fabric) | 2,289.2 s (`1.00×`) | 465.1 s (`189.7 ms/step`) | 5/8 (`62.5%`) | baseline | 10.9 GiB |
| `strict K=1` (`persistent_simulator` + `--observe-on-demand`) | 2,157.5 s (`1.06×`) | 434.5 s (`175.8 ms/step`) | 5/8 (`62.5%`) | **8/8 (`100.0%`)** | 10.9 GiB |
| `fast K=1` (+ `fast_rigid_physics` + `fast_reset`) | 1,898.8 s (`1.21×`) | 218.7 s (`45.3 ms/step`) | 5/8 (`62.5%`) | 6/8 (`75.0%`) | 10.6 GiB |
| `fast K=2` | 999.5 s (`2.29×`) | 220.8 s (`46.1 ms/step`) | 5/8 (`62.5%`) | 6/8 (`75.0%`) | 15.0 GiB |
| **`strict K=3`** | **955.7 s (`2.40×`)** | 549.0 s (`222.1 ms/step`) | 5/8 (`62.5%`) | **8/8 (`100.0%`)** | 19.4 GiB |
| **`fast K=3`** | **806.9 s (`2.84×`)** | 239.9 s (`48.8 ms/step`) | 5/8 (`62.5%`) | 6/8 (`75.0%`) | 18.9 GiB |
| **`fast K=4`** | **714.2 s (`3.21×`)** | 248.0 s (`51.0 ms/step`) | 4/8 (`50.0%`) | 7/8 (`87.5%`) | 22.1 GiB (0 OOM) |

  - **High-volume 48-pair (96-ep) multi-layout replay (4 Agent Track dims × 12 layouts, `6,060 s` recorded LLM think latency/arm, `3,120+` live SAM3 calls):** `strict K=3` `4,210.6 s` (`2,094.8 s` sim, `223.6 ms/step`, 7/48) vs `fast K=3` **`3,690.1 s`** (`837.0 s` sim, **`47.5 ms/step` = `4.71×` step speedup**, 5/48), achieving **`46/48` (`95.8%`)** paired episode outcome agreement (`cover_blocks` 12/12 & exact `29.58%` mean score, `build_tower` 12/12, `classify_objects` & `stack_blocks` 11/12 each).

### 2026-11-05: `arx_x5` keeps the GPU busy only about 11% of the time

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

- **Conclusion:** GPU kernels take about 11% of an episode and Policy round trips about 4%. The rest is
  spent outside the GPU: the simulator's CPU work and the synchronization and waiting between kernels. To
  raise RoboDojo throughput, work on the simulator side; more GPU work will not help. This matches the
  earlier manual `nsys` measurement of about 11%.

### 2026-12-11: `Simate_beta` end-to-end profiling and 100%-equivalent optimization stack

Measured on a Google Colab VM (1× NVIDIA RTX PRO 6000 Blackwell 96 GB, driver 580.82.07, 48 logical CPUs)
with RoboDojo `a2bf7a7e` (assets `72891601`), Isaac Sim 5.1, and real
[`Simate_beta`](https://huggingface.co/SIPAILab/sipai-robodojo-eval-ae) (`0738aab5`, `--observation-stride 10`,
`OMP_NUM_THREADS=4 MKL_NUM_THREADS=4`, `--run-cache off`).

#### Hardware PMU and pipeline profiling

Nsight Systems Blackwell GB20x hardware PMU counters (`--gpu-metrics-set=gb20x`, 35 s steady-state window),
per-stage 10-step chunk timers, and `py-spy --native` showed that `nvidia-smi`'s 99% GPU utilization hid low true
SM issue (<20%), low DRAM bandwidth (<10%), and 82.8% idle CPU:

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
  `Simate_beta` CUDA contexts, not Vulkan RTX. Under `--headless`, RoboDojo still launched GUI `isaaclab.python.kit`,
  rendering an unused 1280 × 720 editor viewport every step (0.92M → 1.84M pixels) plus ~25 GUI/USD-listener
  extensions. Removing them in `roboscope.headless.exact.kit` cut `Simate_beta` `act()` RPC latency by 27%
  (959 → 672 ms) with zero Policy changes.
- **Eager cuRobo planner startup:** `py-spy --native` showed 92.2%–93.6% of startup time in
  `RobotManager._setup_planner → CuroboPlanner GraphExecutor._initialize`. Deferring construction via
  `_LazyPlannerMap` cut single-shard startup from 48.3 s to 26.6 s (-45%) and simulator peak VRAM from ~9.6 GB to
  5.48 GiB.
- **Per-step `deepcopy()` in `LayoutManager.get_instance_bbox_vertices`:** accounted for 41.4% of simulator CPU in
  late `cover_blocks`; eliminated by `bbox-cache.patch`.
- **Strided intermediate `get_obs()` overhead:** calling `obs_manager.render_for_capture()` on skipped steps with
  `unpaced_render` sped up `K=1` by 1.16× while keeping identical RTX temporal state.
- **Kit-integrated `--cuda-mps` (`16 tasks × 2 episodes`, `K=6, G=2`):** cut evaluation time from 3,006 s
  (8.11 steps/s) to 2,095 s (11.55 steps/s, **1.43×** e2e / **1.61×** in-episode) with identical 7/32 successes.

#### Open-loop pixel and physics equivalence

Replaying identical `Simate_beta` action chunks on `cover_blocks` layout 0 with the full optimization stack versus
baseline `a2bf7a7e`:

- **Joint positions (`state.joints`)**: `max |Δ| = 0.000000` at steps 0–50.
- **Camera frames at step 50 (`head / left_wrist / right_wrist`)**: full stack vs baseline MAE
  `0.393 / 0.282 / 0.294` (p99 `2.0`), matching two identical baseline repeats (`0.388 / 0.283 / 0.295`, p99 `2.0`);
  800-step open-loop evaluation runs in `84.3 s` vs `128.5 s` (`1.52×`, 0 failures).
- **End-effector smoke test** (`robodojo.x5-ee-compact-quat-v1` on `align_blocks`): verified lazy `CuroboPlanner`
  creation on first `solve_ik` (200 steps, 0 failures).
- **Manifest toggle verification** (`align_blocks`, 200 steps): `headless_experience: false` falls back to
  `isaaclab.python.kit`; `unpaced_render: false` re-enables main-loop frame pacing (`13.14` → `11.19 steps/s`).

#### Back-to-back A/B results (`Simate_beta`, RoboDojo `a2bf7a7e`, `--run-cache off`)

| Scope & GPU budget | Optimized | Matched baseline (`a2bf7a7e`, pre-optimization defaults) | Eval time | Throughput | Speed-up | Equivalence |
|---|---|---|---|---|---|---|
| **12 long `arx_x5` tasks × 1 ep (48 GB budget)** | `K=5, G=1 + MPS` (43.0 GiB) | `K=3, G=1` (43.1 GiB) | **942.9 s** vs 1,371.7 s | **11.79** vs 8.05 steps/s | **1.46×** e2e (1.42× steady) | 3/12 vs 3/12 successes |
| **16 `arx_x5` tasks × 2 eps (`--cuda-mps` isolation)** | `K=6, G=2 + MPS` (68.4 GiB) | `K=6, G=2` no MPS (68.6 GiB) | **2,095 s** vs 3,006 s | **11.55** vs 8.11 steps/s | **1.43×** e2e (1.61× in-ep) | 7/32 vs 7/32 successes |
| **Single-worker (`cover_blocks` × 2 eps)** | `K=1, G=1` (5.48 GiB sim VRAM) | `K=1, G=1` (~9.6 GiB sim VRAM) | **161.1 s** vs 215.4 s (startup 26.6 vs 48.3 s) | **7.90** vs 6.36 in-ep steps/s | **1.34×** wall (-45% startup) | Exact steps (`531 + 532`), 2/2 vs 2/2 |
| **All 42 `arx_x5` tasks × 3 layouts (126 eps, `strict`, 96 GB)** | `K=10, G=2 + MPS` (`simulator_cuda_mps=true`, `stride=10`, 90.6 GiB, 0 failures) | `K=6, G=2 + Policy-only MPS` (`simulator_cuda_mps=false`, `stride=1`, 88.0 GiB, 0 failures) | **5,590.5 s** (93.2 min) vs 9,115.9 s (151.9 min) | **14.82** vs 9.04 steps/s (**15.70** vs 8.95 steady) | **1.63×** eval time (**1.64×** throughput, **1.75×** steady) | 32/125 (25.6%, mean score 0.318) vs 32/125 (25.6%, mean score 0.319), 109/125 exact match, McNemar *p* = 1.0000; same 1 excluded layout (`deposit_coin-1-0001`) |
| **All 42 `arx_x5` tasks × 3 layouts (126 eps, `fast` `4/10` default, `--run-cache use`, 96 GB)** | `K=6, G=3 + MPS` (`N=3` CPU PhysX, fixed `fast_reset`, `warmup=3`, TF32, dynamic LPT schedule, 92.2 GiB, 0 failures) | Same `main`-parity baseline (`9,115.9 s`, `9.04 steps/s`, 32/125, mean score 0.319) | **2,262.5 s** (37.7 min) vs 9,115.9 s | **37.49** vs 9.04 steps/s | **4.03×** eval time (**4.15×** throughput, **2.47×** vs `strict`) | **31/126 (24.6%, mean score 0.314)**, 0 excluded; 115/125 (**92.0%**) exact match vs `strict` (*p* = 0.7539), 113/125 (**90.4%**) vs `main` (*p* = 0.7744); tail `14.0 s` |
| **All 42 `arx_x5` tasks × 3 layouts (126 eps, `fast` `4/10` cold `--run-cache off`, 96 GB)** | `K=6, G=3 + MPS` (`N=3` CPU PhysX, fixed `fast_reset`, `warmup=3`, TF32, 94.3 GiB, 0 failures) | Same `main`-parity baseline | **2,480.4 s** (41.3 min) vs 9,115.9 s | **33.85** vs 9.04 steps/s | **3.68×** eval time (**3.74×** throughput, **2.25×** vs `strict`) | **33/126 (26.2%, mean score 0.323)**, 0 excluded; 112/125 (**89.6%**) exact match vs `strict`, McNemar *p* = 1.0000 vs `main` and `strict`; tail `260.7 s` |
| **All 42 `arx_x5` tasks × 3 layouts (126 eps, `fast` `10/10` ablation, 96 GB)** | `K=6, G=3 + MPS` (`N=3` CPU PhysX, `fast_reset`, `warmup=-1`, TF32, 93.4 GiB, 0 failures) | Same `main`-parity baseline | **3,032.9 s** (50.5 min) vs 9,115.9 s | **27.83** vs 9.04 steps/s | **3.01×** eval time (**3.08×** throughput) | 29/126 (23.0%, mean score 0.310), 110/125 exact match, McNemar *p* = 0.6072 vs `main` |
| **All 12 `arx_x5_randomized` tasks × 1 ep (`fast`, 96 GB)** | `K=6, G=2 + MPS` (1 ep/task so `num_envs` auto-caps to `1` per shard, 0 failures) | — (randomized fast-mode smoke) | 529.4 s | 18.21 steps/s | — | 3/12 (25.0%), 0 excluded, 0 overflows |
| **All 12 `arx_x5_randomized` tasks × 1 ep (`strict`, 96 GB)** | `K=10, G=2 + MPS` (80.4 GiB) | — (54-task compact-buffer coverage) | 825.2 s | 10.55 steps/s | — | 5/12 (41.7%), 0 excluded, 0 overflows across all 54 tasks (<= 15.2% peak utilization) |

#### Opt-in `--eval-mode fast` ablation and 54-task stratified comparison (non-equivalent; RTX warmup & `N=3` batching)

**Denoiser warmup sweep (`arx_x5` 126 episodes, `K=6, G=3 + MPS`, `N=3` CPU PhysX + TF32; ablation rows collected prior to the `fast_reset` Step-0 warmup fix, plus post-fix re-runs):**

| Render cadence (`warmup`) | Step 50 `head` / `lw` / `rw` MAE (p99) | Eval time | Throughput | Successes (mean score) | McNemar *p* vs `main` |
|---|---:|---:|---:|---:|---:|
| **`4/10` (`w=3`, default, `--run-cache use`, `180c217`)** | **2.69 (14) / 1.77 (10) / 1.92 (10)** | **2,262.5 s** | **37.49 steps/s** | **31/126 (0.314)** | **0.7744** |
| `4/10` (`w=3`, cold `--run-cache off`, `6a16559`) | 2.69 (14) / 1.77 (10) / 1.92 (10) | 2,480.4 s | 33.85 steps/s | 33/126 (0.323) | 1.0000 |
| `10/10` (`w=-1`, pre-fix `fast_reset`) | 1.60 (10) / 1.34 (8) / 1.29 (8) | 3,032.9 s | 27.83 steps/s | 29/126 (0.310) | 0.6072 |
| `4/10` (`w=3`, pre-fix `fast_reset`) | 2.69 (14) / 1.77 (10) / 1.92 (10) | 2,257.8 s | 38.05 steps/s | 29/126 (0.315) | 0.6776 |
| `3/10` (`w=2`, pre-fix `fast_reset`) | 3.38 (17) / 2.00 (10) / 2.05 (11) | 2,294.1 s | 37.79 steps/s | 20/126 (0.248) | 0.0042 |
| `2/10` (`w=1`, pre-fix `fast_reset`) | 4.41 (22) / 2.23 (11) / 2.45 (12) | 2,212.4 s | 38.76 steps/s | 25/126 (0.289) | 0.1185 |

Below 3 warmup frames (`3/10` and `2/10`), RTX rendering is already hidden behind policy inference (no further wall-clock gain), while unconverged temporal denoising degrades closed-loop success (`3/10` *p* = 0.0042). With fixed Step-0 `fast_reset`, `4/10` (`w=3`) cold (`--run-cache off`) runs in `2,480.4 s` (`3.68×`, `33/126`, *p* = `1.0000`) because 3 episodes/task is a single indivisible `N=3` batch and `pour_liquid_into_cup` (400-step limit, scheduled late) leaves a `260.7 s` tail; with Kit's default `--run-cache use` seeding the online LPT schedule, the 6 slowest tasks launch at `t = 0`, cutting the last-worker tail to **`14.0 s` (−94.6%)** and reproducing **`2,262.5 s` (`4.03×` vs `main`, `2.47×` vs `strict`, `31/126`, `92.0%` exact match vs `strict`, *p* = `0.7539` vs `strict` / `0.7744` vs `main`)**.

**All 54 tasks stratified scale-up (collected prior to the `fast_reset` Step-0 warmup fix; `42 arx_x5 + 12 arx_x5_randomized`, 12 layouts/task = 648 requested episodes/arm; 647 evaluated in `fast` / 646 in `strict`, 646 paired, 0 worker failures / 0 OOM on the reported runs):**

| Slice | Paired eps | `fast` `4/10` | `strict` `10/10` | Exact match | Δ success (95% CI) / McNemar *p* | Eval-time speedup vs `strict` |
|---|---:|---|---|---:|---|---:|
| **All 54 tasks (`648/arm` req.)** | 646 | **149 (23.07%, score 0.3086)** | 150 (23.22%, score 0.3088) | 87.2% (`41 vs 42`) | **−0.15 pp `[−2.93, +2.62]`** / *p* = 1.0000 | **2.45×** (`35.51` vs `14.40 sps`) |
| **54-task official 50:25 proportional (24% of 2,100)** | 502 | 110 (21.91%, score 0.2925) | 117 (23.31%, score 0.3057) | 89.4% (`23 vs 30`) | −1.39 pp `[−4.26, +1.46]` / *p* = 0.4101 | — |
| `arx_x5` (42 tasks × 12) | 502 | **116 (23.11%, score 0.3087)** (`K=6, G=3`, 8,963.8 s) | 116 (23.11%, score 0.3117) (`K=10, G=2`, 22,694.7 s) | 87.6% (`31 vs 31`) | 0.00 pp `[−3.09, +3.09]` / *p* = 1.0000 | **2.53×** (`38.04` vs `14.97 sps`) |
| `arx_x5_randomized` (12 tasks × 12) | 144 | **33 (22.92%, score 0.3083)** (`K=5, G=3`, 3,813.3 s) | 34 (23.61%, score 0.2990) (`K=8, G=2`, 8,605.5 s) | 85.4% (`10 vs 11`) | −0.69 pp `[−7.0, +5.6]` / *p* = 1.0000 | **2.26×** (`29.55` vs `12.89 sps`) |
| Physics strata: Rigid / Articulation / Conveyor / Garment / Fluid | 490 / 84 / 24 / 24 / 24 | 93 / 26 / 9 / 11 / 10 | 97 / 26 / 9 / 11 / 7 | 90.6 / 78.6 / 100 / 58.3 / 62.5% | Small-`n` strata have wide CIs (e.g., `n=24` ±24 pp) | — |
| Horizon strata: Short (`<=400`) / Med (`500–800`) / Long (`900–1900`) | 118 / 288 / 240 | 15 / 100 / 34 | 12 / 101 / 37 | 87.3 / 85.1 / 89.6% | *p* = 0.61 / 1.00 / 0.69 | — |

54-task macro-average success rate (paired) is `23.01%` (`0.3080`) vs `23.15%` (`0.3081`); 2,100-episode official-weight estimate is `21.55%` (`0.2931`) vs `21.73%` (`0.2930`), with mean-score Δ = `−0.0002` (95% CI `[−0.025, +0.025]`). For context, `strict` vs `main` in the 126-episode A/B had the same `87.2%` (109/125) episode-agreement floor. Hardware 1 kHz PMU profiling (`nsys gb20x` + `gb20x-gfxt`) on RTX PRO 6000 Blackwell shows `fast 4/10` raises Tensor Pipe active from `1.6%` to `25.6%` (p95 `73%`) and reduces Vulkan `Sync Compute` queue occupancy from `33.7%` to `21.7%` (while overall `SMs Active` moves from `73.2%` to `53.8%` as fewer render frames are issued); isolated TF32 `Simate_beta` (`G=3`) reaches `52.9%` Tensor Pipe at `536 W` and `83.7%` L2 read hit rate (vs `395 W` and `75.4%` colocated), consistent with single-GPU colocation being constrained by Vulkan/CUDA queue switching, L2 contention, and simulator observation pacing.

- **Limits:**
  - Single model (`Simate_beta`), single GPU model (RTX PRO 6000 Blackwell 96 GB), and a single run per arm across both the 126-episode and 54-task comparisons (no pre-registered equivalence margin; the 54-task comparison has no `main` arm and measures `fast` vs `strict` only).
  - **VRAM headroom in `fast` mode:** peak GPU memory reached `93.95 GiB` on `arx_x5` (`K=6, G=3`) and `94.13 GiB` on `arx_x5_randomized` (`K=5, G=3`) out of `95.6 GiB` total; an initial `arx_x5_randomized` attempt at `K=6, G=3` peaked at `96.3 GiB` and triggered a CUDA MPS fatal teardown (which prompted adding `FATAL_CUDA_MARKERS` in `worker.py` and re-running `arx_x5_randomized` cleanly at `K=5, G=3`). Smaller GPUs (48/80 GB) require lower `K`/`G` (selected automatically by autotune).
  - **Non-identity & exclusions:** `fast` mode is not bit-exact physics- or pixel-identical to `strict` (`head MAE 2.69/255`). Across 1,296 requested episodes, 3 layouts were excluded by upstream stability/PhysX checks: `solve_equation-1-0007` in both arms, and `deposit_coin-1-0001` in `strict` (and `main`), whereas `fast` evaluated `deposit_coin-1-0001` as failed (score `0.2`).
  - **Unscoped stateful Policies:** models that hold one global episode of state without `evaluation_id` scoping cannot serve multiple concurrent episodes per Worker; run them with `--eval-mode strict` (or set `fast_envs_per_worker: 1`).
  - **Final-code verification (`180c217` / `8cc4519` runtime & `N=10` 54-task validation, RTX PRO 6000 96 GB):** verified TF32 persists after `Simate_beta` `Model(config)` (`allow_tf32=True`, `--no-tf32` keeps `False`); default `--eval-mode fast` autotune (`arx_x5` 3 tasks × 6 layouts) probed `N=3` shards across `K=1/2/4` with 0 OOM, selected `K=2, G=1`, and completed 18/18 episodes (`5/18`, `25.17 steps/s`, `430.9 s`); `fast_reset` Step-0 parity verified across Rigid (`cover_blocks`, `MAE 1.48/255`, `p99 7`), Garment cloth (`fold_clothes_random`, `MAE 0.79/255`, `p99 8`), Fluid (`pour_liquid_into_cup_random`, `MAE 1.04/255`, `p99 7`), and batched `N=3` (`cover_blocks` `env_0..2`, `MAE 1.97/255`). Dynamic scheduling verified on both multi-batch cold and single-batch warm runs: (1) cold `--run-cache off` on `arx_x5_randomized` 144 episodes (`12 tasks × 12`, `K=5, G=3 + MPS`) cut evaluation time from **`3,813.3 s` to `3,410.8 s`** (**−402.5 s / −10.6%**, **2.52×** vs. `strict`'s `8,605.5 s`, `32.37` vs. `29.54 steps/s`), slashing last-worker tail from `368.9 s` to **`24.0 s` (−93.5%)** and mean worker idle from `459.9 s` to **`74.1 s` (−83.9%)** at **`34/144` (23.61%, score `0.3062`, McNemar *p* = `1.0000`, 0 OOM / 0 failures)**; (2) default `--run-cache use` on `arx_x5` 126 episodes (`42 tasks × 3`, `K=6, G=3 + MPS`, seeded from the prior `6a16559` run on the same host) launched the 6 slowest tasks at `t = 0`, cutting last-worker tail from `260.7 s` to **`14.0 s` (−94.6%)** and mean worker idle to **`27.7 s`**, reproducing **`2,262.5 s` (`4.03×` vs. `main`, `2.47×` vs. `strict`, `37.49 steps/s`, `31/126 = 24.60%`, `92.0%` exact match vs. `strict`, McNemar *p* = `0.7539` vs. `strict` / `0.7744` vs. `main`, `92.2 GiB` peak VRAM, 0 OOM / 0 failures)**; (3) **`N=10` full 54-task consistency validation** (post-`fast_reset`-fix, all 42 `arx_x5` × 10 layouts + all 12 `arx_x5_randomized` × 10 layouts = 540 requested / 539 evaluated / **538 paired** against `strict` layouts `0..9`, `K=4, G=3 + MPS`, `--run-cache off`, 0 PhysX buffer overflows): combined **`125/538 (23.23%, mean score 0.3017)`** vs `strict` **`130/538 (24.16%, mean score 0.3172)`** (Δ = `−0.93 pp`, 95% Newcombe CI `[−4.18, +2.32] pp`, `85.32%` exact match, McNemar *p* = **`0.6530`**; vs `fast N=3` `125/539` vs `124/539`, *p* = **`1.0000`**), with `arx_x5` **`97/418 (23.21%)`** vs `102/418 (24.40%)` (*p* = `0.5758`, far-corner `l5..l9` `49/209` vs `49/209` *p* = `1.0000`, `qpos_max_diff = 1e-6`, steady **`47.30 steps/s`** before 1 OOM scale-down `K=4→3` at `94.64 GiB` on `store_laptop_and_headphones`, whole-run `36.86 steps/s`) and `arx_x5_randomized` (upstream-capped to `N=5`) **`28/120 (23.33%, score 0.2983)`** vs `28/120 (23.33%, score 0.2942)` (*p* = **`1.0000`**, 0 OOM, `92.67 GiB` peak, steady **`37.29 steps/s`**); on an 8-task 80-ep `arx_x5` squeeze (`K=4, G=3`), `N=10` cut wall time `8.2%` (`917.3 s → 842.5 s`, `42.41` vs `38.28 steps/s`, 0 OOM, `89.4 GiB`).

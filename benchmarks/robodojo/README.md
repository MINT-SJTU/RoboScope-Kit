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

Simulators start through per-GPU start slots (`simulator_start_slots`, default 2; 0 disables the gate): at most
that many simulators on the same GPU are between launch and 15 s after their first observation, avoiding the
colour cast that can appear when five or more simulators initialize concurrently. With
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
- `unpaced_render` and `control_state_reuse`: remove artificial render `nanosleep` pacing and reuse per-step
  control-state buffers.
- `bbox-cache.patch`: caches static `oriented_bbox.vertices` arrays in `LayoutManager.get_instance_bbox_vertices`
  (cleared on `clear_object_records`), eliminating per-step `deepcopy()` of object metadata dicts.
- Strided intermediate render-only step: when a Policy declares `observation_strides={"robodojo": N}` with
  `N > 1`, skipped intermediate steps call `obs_manager.render_for_capture()` directly instead of `get_obs()`,
  preserving every-step RTX temporal state while omitting unused GPU-to-CPU readbacks, deep copies, and
  intermediate native video frame writes.
- `simulator_cuda_mps`: lets `roboscope eval --cuda-mps` run RoboDojo simulator Workers (not only Policy
  replicas) under the run's CUDA MPS daemon so small GPU PhysX kernels run concurrently instead of time-slicing.
  Without `--cuda-mps` it has no effect.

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
| **All 42 `arx_x5` tasks × 3 layouts (126 eps, 96 GB)** | `K=10, G=2 + MPS` (`simulator_cuda_mps=true`, `stride=10`, 90.6 GiB, 0 failures) | `K=6, G=2 + Policy-only MPS` (`simulator_cuda_mps=false`, `stride=1`, 88.0 GiB, 0 failures) | **5,590.5 s** (93.2 min) vs 9,115.9 s (151.9 min) | **14.82** vs 9.04 steps/s (**15.70** vs 8.95 steady) | **1.63×** eval time (**1.64×** throughput, **1.75×** steady) | 32/125 (25.6%, mean score 0.318) vs 32/125 (25.6%, mean score 0.319), 109/125 exact match, McNemar *p* = 1.0000; same 1 excluded layout (`deposit_coin-1-0001`) |
| **All 12 `arx_x5_randomized` tasks × 1 ep** | `K=10, G=2 + MPS` (80.4 GiB) | — (54-task compact-buffer coverage) | 825.2 s | 10.55 steps/s | — | 5/12 (41.7%), 0 excluded, 0 overflows across all 54 tasks (<= 15.2% peak utilization) |

- **Limits:** one run per configuration on one Blackwell 96 GB GPU model; full 126-episode A/B ran fault-free
  (0 worker failures, 0 OOM) on both arms against a `main`-parity baseline that retains Policy-only `--cuda-mps`.

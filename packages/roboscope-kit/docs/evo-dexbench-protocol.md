# Evo-DexBench evaluation protocol

The `evo_dexbench` benchmark runs Evo-DexBench's standard `evaluation_v1` protocol: dexterous
single-hand (Panda + Shadow hand) and bimanual tasks on ManiSkill 3.0.1 / SAPIEN 3.0.3, physics
stepped on the CPU at 120 Hz and controlled at 30 Hz. It is tracked in
[issue #140](https://github.com/MINT-SJTU/RoboScope-Kit/issues/140).

## Frozen workload

Evo-DexBench is pinned to
[`03503ec06eb22a20f07616420a2f48227ed969b0`](https://github.com/MINT-SJTU/Evo-DexBench/tree/03503ec06eb22a20f07616420a2f48227ed969b0)
(which includes upstream PRs #3, #4, #5 and #7: glibc arena capping, in-place camera/lighting
updates, shared CPU tactile contact scan, and upstream `dex_benchmark.evaluation.central_render`)
and its public asset bundle to revision `09868871eafe6fffdbd8e37b053b6b1f7e9ea6ec`. The 30 tasks,
their horizons (1,000 to 5,000 control steps) and splits are frozen in
[`protocol.py`](../src/roboscope_kit/runtime/benchmarks/evo_dexbench/protocol.py); every Worker
checks the installed upstream protocol fields and source revision before it runs.

| Suite | Tasks | Episodes per task | Expected records |
|---|---|---:|---:|
| `single_hand` | `m01_v1`–`m15_v1` | 100 | 1,500 |
| `bimanual` | `b01_v1`–`b15_v1` | 100 | 1,500 |

Each task's 100 episodes are upstream's schedule: 20 per condition (`nominal`, `spatial`, `camera`,
`lighting`, `physical`), 34/33/33 over the task's three layouts, generalization seeds 1001–1005, in
upstream's execution order. `--episodes N` accepts multiples of four and runs upstream's own N-episode
schedule, balanced over the conditions; `--quick-test` runs one wave of the suite's first task, one
episode in each of four of the five conditions. Runs with fewer tasks or episodes are labeled
`full_suite: false` or `standard_protocol: false`.

## Execution

One work item is one upstream wave: four consecutive episodes of the execution order, stepped by the
upstream `CPUParallelEnv` (four simulator subprocesses) and `CPUProtocolEvaluator` with the frozen
settings (`obs_mode=rgb`, `action_bounds_policy=clip`, observation elision allowed). Only the policy
session is replaced: it is upstream's `BatchedPolicySession` contract with a Kit Policy behind it. A
finished environment freezes until its wave ends, so every outcome depends only on its own
environment and the Policy, as in the native evaluator. Upstream's native log for each wave is kept
under `native-logs/<task>-wave-<NN>.jsonl`; a retried wave keeps the failed attempt's log as
`.failed-N.jsonl`.

## Host memory

A simulator subprocess needs much more memory while its scene loads than afterwards. While the
render resources load, SAPIEN's native layer (`SVModel::loadAsync`) runs about 1,100 (`kitchen`
scenes) to 2,700 (`studio` scenes) short-lived threads per environment, independent of CPU affinity.
Under glibc's default arena ceiling (`8 * nproc`, up to 1,024 arenas on 128-core hosts), those
threads allocate hundreds of 64 MiB non-main arenas that each retain 16–32 MiB during the build and
leave fragmented arenas pinned even after `malloc_trim(0)`. Until
[Evo-DexBench #2](https://github.com/MINT-SJTU/Evo-DexBench/pull/2), the four environments of a
wave loaded at once and glibc kept most of the freed peak, so a Worker held 27–36 GiB (`kitchen`)
or 79–89 GiB (`studio`) for its whole run; with #2 alone, one `studio` Worker still peaked at
23–28 GiB while loading (`m01_v1`: 26.7 GiB on a 128-core RTX 4090 host, glibc 2.35; `m04_v1`:
13.3 GiB).

Workers and `--self-test` therefore default `MALLOC_ARENA_MAX=4` (honoring any explicit
`MALLOC_ARENA_MAX` in the caller's environment) and pass a shared `build_lock_dir` under
`worker-state/evodex-build-locks` to upstream `CPUParallelEnv`, so both environments within a Worker
and multiple Workers in one run build scenes one at a time. Measured with four environments on
2026-11-29 (glibc 2.35, `MALLOC_ARENA_MAX=4`, cgroup v2 hard memory cap):

| Scene | Tasks | Peak while loading (default glibc → `MALLOC_ARENA_MAX=4`) | After loading |
|---|---|---:|---:|
| `studio` (`m01_v1`) | m01 m03 m05 m07 m13–m15, b02 b04 b06 b09 b11–b15 | 22.9–28.4 GiB → **6.0–7.3 GiB** | ~5–6 GiB |
| `kitchen` (`m04_v1`) | the other 14 | 13.3–16.0 GiB → **~7.9 GiB** | ~5 GiB |

Memory grows about 35% during a rollout. A Worker that exceeds its container's memory limit loses
environment subprocesses (`BrokenPipeError`/`EOFError`), usually with no OOM kill reported. Capping
malloc arenas and serializing scene builds changes no simulation result: observations, rewards and
episode records match bit for bit.

## Policy interface

Per slot the Policy receives the two most recent control-step frames:

| Feature | Shape | Content |
|---|---|---|
| `images.<camera>` | `(2, H, W, 3)` uint8 | single hand: `context`, `interaction`, `wrist_right`; bimanual: `context`, `wrist_left`, `wrist_right`, and `interaction` when the scene has one |
| `state.<role>.end_effector_pose` | `(2, 7)` | upstream TCP pose: scene-frame position, then quaternion in ManiSkill wxyz order |
| `state.<role>.joint_position` | `(2, 31)` | arm and hand joint positions |
| `language.instruction` | string | the task instruction |

It returns an action chunk of `evo-dexbench.semantic-v1` actions, 30 dimensions per role (6D
end-effector delta and 24 hand joints; 60 for bimanual), which upstream's `decode_semantic_action`
turns into controller commands. As in the upstream DP session, frames are rendered only when the next
request needs them.

## Validation

Status: full runnable matrix completed (**29 of 30 tasks** paired with the native evaluator at 100
episodes each, plus 3 native repeat controls; **6,100 episodes total**). Maintainer sign-off on the
statistical tolerance (proposed: per-task SR and StageScore difference within 2 standard errors) is
requested before marking `native_equivalence_verified: true`.

From 2026-11-24 to 2026-12-01 on an RTX 4090-48G host (`96 GiB` cgroup RAM, CUDA MPS), upstream DP-T
checkpoints ran the standard 100 episodes of every task through both the native evaluator
(`dexbench evaluate` with upstream `dp_policy.server`) and the Kit (`concurrency=1, replicas=1`,
native four-environment waves, CUDA-graph DDPM sampling). Each task uses its group's Core checkpoint
(or Gen for `m05`, `m10`, `m15`, `b05`, `b10`, `b15`); Double3 tasks use `interaction` instead of
`context`.

- **29 / 29 runnable tasks agree statistically**: every SR difference is within `1.95` standard
  errors (`max |z| = 1.95 < 2.0`, 0/29 outliers at `p = 0.05`).
  - Single-hand (`m01_v1`–`m15_v1`, 15 tasks): Kit mean SR **15.93%** / StageScore **0.3268** vs
    Native **17.20%** / **0.3387**.
  - Bimanual (`b01_v1`–`b15_v1` excl. `b03_v1`, 14 tasks): Kit mean SR **6.07%** / StageScore
    **0.1959** vs Native **6.64%** / **0.2018**.
  - Overall (29 tasks): Kit mean SR **11.17%** / StageScore **0.2636** vs Native **12.10%** /
    **0.2726**.
  - Across the 27 paired tasks with both wall times logged, Kit finished in **58.46 h** vs Native
    **65.37 h** (**1.12×** faster overall, up to **1.46×** on single-hand tasks) even before
    enabling `render_mode: central`.
- **Native repeatability (`r1` vs `r2`, unseeded DP sampling)**:
  - `m02_v1`: Kit `0.340 / 0.553` vs Native `r1` `0.370 / 0.586`, `r2` `0.340 / 0.562`
  - `m11_v1`: Kit `0.000 / 0.125` vs Native `r1` `0.000 / 0.115`, `r2` `0.020 / 0.128`
  - `b11_v1`: Kit `0.580 / 0.652` vs Native `r1` `0.570 / 0.651`, `r2` `0.570 / 0.651`
- **Upstream `b03_v1` bug**: Both Kit and Native fail identically on `b03_v1`'s `physical` condition
  in pinned `818ac28` with `ValueError: Physical actor values reference unknown or non-dynamic layout
  items: b03_bread_bottom, b03_cheese_slice`.

| Task | Native SR | Kit SR | Native StageScore | Kit StageScore | `z` (SR) | Wall (Native / Kit) |
|---|---:|---:|---:|---:|---:|---:|
| `m01_v1` | 0.25 | 0.18 | 0.313 | 0.222 | -1.20 | — / 0.90 h |
| `m02_v1` | 0.37 (r2: 0.34) | 0.34 | 0.586 (r2: 0.562) | 0.553 | -0.44 | 0.54 h / 0.53 h |
| `m03_v1` | 0.09 | 0.07 | 0.123 | 0.097 | -0.52 | 1.53 h / 1.20 h |
| `m04_v1` | 0.48 | 0.50 | 0.792 | 0.800 | +0.28 | 0.58 h / 0.58 h |
| `m05_v1` | 0.21 | 0.18 | 0.429 | 0.408 | -0.54 | 1.04 h / 0.78 h |
| `m06_v1` | 0.16 | 0.21 | 0.235 | 0.270 | +0.91 | 1.60 h / 1.61 h |
| `m07_v1` | 0.42 | 0.39 | 0.677 | 0.650 | -0.43 | 1.51 h / 1.06 h |
| `m08_v1` | 0.14 | 0.11 | 0.525 | 0.515 | -0.64 | 2.57 h / 1.76 h |
| `m09_v1` | 0.14 | 0.12 | 0.483 | 0.478 | -0.42 | 2.53 h / 1.77 h |
| `m10_v1` | 0.32 | 0.26 | 0.491 | 0.461 | -0.93 | 1.70 h / 1.83 h |
| `m11_v1` | 0.00 (r2: 0.02) | 0.00 | 0.115 (r2: 0.128) | 0.125 | +0.00 | 2.03 h / 2.08 h |
| `m12_v1` | 0.00 | 0.00 | 0.015 | 0.015 | +0.00 | 2.40 h / 2.04 h |
| `m13_v1` | 0.00 | 0.02 | 0.224 | 0.245 | +1.42 | 2.34 h / 1.92 h |
| `m14_v1` | 0.00 | 0.01 | 0.046 | 0.052 | +1.00 | 3.17 h / 2.63 h |
| `m15_v1` | 0.00 | 0.00 | 0.028 | 0.013 | +0.00 | 3.13 h / 2.54 h |
| `b01_v1` | 0.00 | 0.00 | 0.012 | 0.006 | +0.00 | 3.27 h / 2.66 h |
| `b02_v1` | 0.00 | 0.00 | 0.000 | 0.000 | +0.00 | 4.39 h / 4.31 h |
| `b03_v1` | *upstream error* | *upstream error* | — | — | — | — |
| `b04_v1` | 0.00 | 0.00 | 0.003 | 0.000 | +0.00 | 4.22 h / 3.85 h |
| `b05_v1` | 0.00 | 0.00 | 0.000 | 0.000 | +0.00 | 4.69 h / 4.80 h |
| `b06_v1` | 0.00 | 0.00 | 0.130 | 0.128 | +0.00 | 2.77 h / 2.75 h |
| `b07_v1` | 0.01 | 0.00 | 0.158 | 0.152 | -1.00 | 3.56 h / 2.85 h |
| `b08_v1` | 0.00 | 0.00 | 0.249 | 0.222 | +0.00 | 2.77 h / 2.82 h |
| `b09_v1` | 0.08 | 0.02 | 0.163 | 0.120 | -1.95 | 2.57 h / 2.43 h |
| `b10_v1` | 0.02 | 0.00 | 0.112 | 0.098 | -1.42 | 2.58 h / 2.33 h |
| `b11_v1` | 0.57 (r2: 0.57) | 0.58 | 0.651 (r2: 0.651) | 0.652 | +0.14 | 1.28 h / 1.11 h |
| `b12_v1` | 0.02 | 0.03 | 0.242 | 0.283 | +0.45 | 1.82 h / 1.64 h |
| `b13_v1` | 0.07 | 0.10 | 0.454 | 0.466 | +0.76 | 1.73 h / 1.62 h |
| `b14_v1` | 0.14 | 0.12 | 0.416 | 0.411 | -0.42 | 1.35 h / 1.33 h |
| `b15_v1` | 0.02 | 0.00 | 0.236 | 0.204 | -1.42 | 2.25 h / 2.16 h |

### Centralized rendering (`render_mode: central`)

Opt-in centralized rendering delegates directly to upstream Evo-DexBench's
`dex_benchmark.evaluation.central_render` service and `CPUParallelEnv(render_mode="central", render_service=...)`:
`EvoDexBenchRenderServices` runs one shared per-GPU Vulkan render service across Workers, moving
SAPIEN Vulkan rendering out of the four `CPUParallelEnv` child processes per Worker and deduplicating
static scenes across slots and Workers by `scene_digest` via POSIX shared memory.

- **0-byte pixel parity** verified across 8 diverse tasks/conditions on one shared render service
  (`m04_v1` nominal/camera/lighting, `m01_v1` studio rectangular aperture + dynamic desk lamp,
  `m02_v1` dynamic ceiling switch hitting `m04`'s scene cache, `m07_v1` post-build part material
  overrides, `m08_v1` procedural mesh, and `b05_v1` bimanual 4-camera `RenderTexture2D`).
- **End-to-end DP-T (CUDA graph, RTX 4090-48G, 16 episodes `m04_v1`)**:

| Mode | Eval wall | Throughput | Peak VRAM | Peak Host RAM |
|---|---:|---:|---:|---:|
| `native` (`K=1, g=1, cb=2`) | 261.1 s | 46.4 step/s | 22.0 GiB | 15.38 GiB |
| `central` (`K=1, g=1, cb=2`) | 238.1 s (`1.10×`) | 50.9 step/s | **4.22 GiB (`5.21×`↓)** | **10.38 GiB (-32.5%)** |
| `central` (`K=2, g=1, cb=4`) | 139.1 s (`1.88×`) | 78.6 step/s | **4.29 GiB (`5.12×`↓)** | 11.89 GiB |
| `central` (`K=4, g=1, cb=4`) | **101.3 s (`2.58×`)** | **96.6 step/s (`2.08×`)** | **4.33 GiB (`5.08×`↓)** | 15.08 GiB |
| `central` (`K=4, g=2, cb=4`, MPS) | **99.2 s (`2.63×`)** | **114.3 step/s (`2.46×`)** | **6.53 GiB (`3.37×`↓)** | 17.31 GiB |
| `central` (`K=4, g=1`, 4-task mixed `m04+m01+m02+m08`) | 227.9 s (18,681 steps) | 82.0 step/s | **6.70 GiB** | 17.49 GiB |

- **Post-upstream-merge (`03503ec`) 4-task sampled check (`m04_v1, m02_v1, m01_v1, m05_v1` × 8 ep = 32 ep, RTX 4090-48G)**:
  - `roboscope check evo_dexbench`, `single_hand --quick-test` (`native` & `central`), and `bimanual` `b11_v1` (`central`) all passed with zero errors or leftover processes.
  - `kit native` (`K=1, g=1`, `665.7 s`, `44.0 step/s`, `10.65 GiB` VRAM) and `kit central` (`K=1, g=1`, `559.9 s`, `52.3 step/s`, `5.93 GiB` VRAM) matched on **32/32 episodes** (`29,295` steps, `SR=0.500`, `Stage=0.6406`), confirming end-to-end equivalence when delegating to upstream `dex_benchmark.evaluation.central_render`.
  - Against upstream `03503ec` `dexbench evaluate --render-mode central` (`1,092.9 s`, `30.3 step/s`, `2.61 GiB` VRAM, eager `dp_policy.server`), RoboScope-Kit with `render_mode: central` at `K=4, g=2` ran in `305.4 s` (`113.9 step/s`, `3.58×` wall / `3.76×` throughput, `10.10 GiB` VRAM) without MPS and `297.3 s` (`113.0 step/s`, `3.68×` wall / `3.73×` throughput, `9.57 GiB` VRAM) with `--cuda-mps`.
  - **Autotune & MPS notes for stochastic DP-T**: `--cuda-mps` composes cleanly with `render_mode: central` (zero Vulkan-CUDA interop conflict), though throughput is nearly unchanged for lightweight CUDA-graph DP-T (`~35%` GPU util; CPU physics is the binding limit at `K=4`). Live `autotune` runs cleanly end-to-end (`0` worker failures, `0` OOMs), but because unseeded DP-T sampling has high small-sample variance on a 12-episode probe (`3/12` baseline), the default relative `autotune_maximum_success_rate_drop: 0.15` guard can reject healthy higher-`K` probes (`K=2, g=1` ran 16 ep in `343.5 s` vs `K=1` 12 ep in `409.1 s` but hit `1/12` on the matched subset); pass explicit `--concurrency K --replicas G` when evaluating unseeded stochastic diffusion policies.

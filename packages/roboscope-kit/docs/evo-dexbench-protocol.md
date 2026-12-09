# Evo-DexBench evaluation protocol

The `evo_dexbench` benchmark runs Evo-DexBench's standard `evaluation_v1` protocol: dexterous
single-hand (Panda + Shadow hand) and bimanual tasks on ManiSkill 3.0.1 / SAPIEN 3.0.3, physics
stepped on the CPU at 120 Hz and controlled at 30 Hz. It is tracked in
[issue #140](https://github.com/MINT-SJTU/RoboScope-Kit/issues/140).

## Frozen workload

Evo-DexBench is pinned to
[`03503ec06eb22a20f07616420a2f48227ed969b0`](https://github.com/MINT-SJTU/Evo-DexBench/tree/03503ec06eb22a20f07616420a2f48227ed969b0)
and its public asset bundle to revision `09868871eafe6fffdbd8e37b053b6b1f7e9ea6ec`. The 30 tasks,
their horizons (1,000 to 5,000 control steps) and splits are frozen in
[`protocol.py`](../src/roboscope_kit/runtime/benchmarks/evo_dexbench/protocol.py); every Worker
checks the installed upstream protocol fields and source revision before it runs.

The 49 PartNet-Mobility models the tasks use come from the gated Hugging Face dataset
[`sapien-sim/PartNetMobility`](https://huggingface.co/datasets/sapien-sim/PartNetMobility): access is
granted on request, and its terms allow only non-commercial research and educational use. The maintainer
approved this prerequisite in [issue #140](https://github.com/MINT-SJTU/RoboScope-Kit/issues/140#issuecomment-7559757694).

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
settings (`obs_mode=rgb`, `action_bounds_policy=clip`, observation elision allowed) and otherwise
upstream's defaults, as `dexbench evaluate` uses them. Only the policy session is replaced: it is
upstream's `BatchedPolicySession` contract with a Kit Policy behind it, and like upstream's DP session
it asks the Policy for every slot of the wave whenever the action chunks run out, finished slots
included. A finished environment freezes until its wave ends, so every outcome depends only on its own
environment and the Policy, as in the native evaluator. Upstream's native log for each wave is kept
under `native-logs/<task>-wave-<NN>.jsonl`; a retried wave keeps the failed attempt's log as
`.failed-N.jsonl`.

## Host memory

A simulator subprocess needs much more memory while its scene loads than afterwards. While the
render resources load, SAPIEN's native layer (`SVModel::loadAsync`) runs about 1,100 (`kitchen`
scenes) to 2,700 (`studio` scenes) short-lived threads per environment; under glibc's default arena
ceiling (`8 * nproc`), those threads leave hundreds of 64 MiB arenas holding most of the freed peak.
Environments that load at the same time add their peaks up.

The pinned upstream `CPUParallelEnv` addresses both: it caps glibc malloc arenas at 4 in every
environment subprocess (an explicit `MALLOC_ARENA_MAX` in the caller's environment takes precedence)
and builds one scene at a time per `CPUParallelEnv`. The Kit adds one setting: every Worker of a run
passes the same `build_lock_dir`, `worker-state/evodex-build-locks`, so the Workers also take turns
building scenes instead of stacking their load peaks. Neither changes a simulation result. Measured
with four environments on 2026-11-29, on the earlier pin `818ac28` with the same arena cap set through
`MALLOC_ARENA_MAX=4` (glibc 2.35, cgroup v2 hard memory cap):

| Scene | Tasks | Peak while loading (default glibc → arenas capped at 4) | After loading |
|---|---|---:|---:|
| `studio` (`m01_v1`) | m01 m03 m05 m07 m13–m15, b02 b04 b06 b09 b11–b15 | 22.9–28.4 GiB → **6.0–7.3 GiB** | ~5–6 GiB |
| `kitchen` (`m04_v1`) | the other 14 | 13.3–16.0 GiB → **~7.9 GiB** | ~5 GiB |

Memory grows about 35% during a rollout. A Worker that exceeds its container's memory limit loses
environment subprocesses (`BrokenPipeError`/`EOFError`), usually with no OOM kill reported.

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

Status: the native comparison must be rerun on this integration. The 29-task comparison below ran on
upstream `818ac28`, before the current pin `03503ec`, with CUDA-graph DDPM sampling in the Kit's DP
Policy, which this integration no longer uses: the Kit now samples eagerly, as upstream's
`dp_policy.server` does. Until the comparison is repeated on the final head, and the maintainers agree
on the statistical tolerance (proposed: per-task SR and StageScore difference within 2 standard
errors), runs report `native_equivalence_verified: false`.

From 2026-11-24 to 2026-12-01 on an RTX 4090-48G host (`96 GiB` cgroup RAM, CUDA MPS), upstream DP-T
checkpoints ran the standard 100 episodes of every task through both the native evaluator
(`dexbench evaluate` with upstream `dp_policy.server`) and the Kit (`concurrency=1, replicas=1`,
native four-environment waves). Each task uses its group's Core checkpoint (or Gen for `m05`, `m10`,
`m15`, `b05`, `b10`, `b15`); Double3 tasks use `interaction` instead of `context`. 29 of the 30
tasks ran (6,100 episodes including 3 native repeat runs):

- Every SR difference is within `1.95` standard errors (`max |z| = 1.95`, 0 of 29 tasks outside 2).
  - Single-hand (`m01_v1`–`m15_v1`, 15 tasks): Kit mean SR 15.93% / StageScore 0.3268 vs Native
    17.20% / 0.3387.
  - Bimanual (`b01_v1`–`b15_v1` without `b03_v1`, 14 tasks): Kit mean SR 6.07% / StageScore 0.1959
    vs Native 6.64% / 0.2018.
  - Overall (29 tasks): Kit mean SR 11.17% / StageScore 0.2636 vs Native 12.10% / 0.2726.
- Native repeatability (`r1` vs `r2`, unseeded DP sampling):
  - `m02_v1`: Kit `0.340 / 0.553` vs Native `r1` `0.370 / 0.586`, `r2` `0.340 / 0.562`
  - `m11_v1`: Kit `0.000 / 0.125` vs Native `r1` `0.000 / 0.115`, `r2` `0.020 / 0.128`
  - `b11_v1`: Kit `0.580 / 0.652` vs Native `r1` `0.570 / 0.651`, `r2` `0.570 / 0.651`
- `b03_v1`: Kit and native both fail on its `physical` condition in `818ac28` with
  `ValueError: Physical actor values reference unknown or non-dynamic layout items: b03_bread_bottom,
  b03_cheese_slice`.

Per task, upstream `818ac28`, Kit with CUDA-graph sampling (to be rerun on `03503ec`):

| Task | Native SR | Kit SR | Native StageScore | Kit StageScore | `z` (SR) |
|---|---:|---:|---:|---:|---:|
| `m01_v1` | 0.25 | 0.18 | 0.313 | 0.222 | -1.20 |
| `m02_v1` | 0.37 (r2: 0.34) | 0.34 | 0.586 (r2: 0.562) | 0.553 | -0.44 |
| `m03_v1` | 0.09 | 0.07 | 0.123 | 0.097 | -0.52 |
| `m04_v1` | 0.48 | 0.50 | 0.792 | 0.800 | +0.28 |
| `m05_v1` | 0.21 | 0.18 | 0.429 | 0.408 | -0.54 |
| `m06_v1` | 0.16 | 0.21 | 0.235 | 0.270 | +0.91 |
| `m07_v1` | 0.42 | 0.39 | 0.677 | 0.650 | -0.43 |
| `m08_v1` | 0.14 | 0.11 | 0.525 | 0.515 | -0.64 |
| `m09_v1` | 0.14 | 0.12 | 0.483 | 0.478 | -0.42 |
| `m10_v1` | 0.32 | 0.26 | 0.491 | 0.461 | -0.93 |
| `m11_v1` | 0.00 (r2: 0.02) | 0.00 | 0.115 (r2: 0.128) | 0.125 | +0.00 |
| `m12_v1` | 0.00 | 0.00 | 0.015 | 0.015 | +0.00 |
| `m13_v1` | 0.00 | 0.02 | 0.224 | 0.245 | +1.42 |
| `m14_v1` | 0.00 | 0.01 | 0.046 | 0.052 | +1.00 |
| `m15_v1` | 0.00 | 0.00 | 0.028 | 0.013 | +0.00 |
| `b01_v1` | 0.00 | 0.00 | 0.012 | 0.006 | +0.00 |
| `b02_v1` | 0.00 | 0.00 | 0.000 | 0.000 | +0.00 |
| `b03_v1` | *upstream error* | *upstream error* | — | — | — |
| `b04_v1` | 0.00 | 0.00 | 0.003 | 0.000 | +0.00 |
| `b05_v1` | 0.00 | 0.00 | 0.000 | 0.000 | +0.00 |
| `b06_v1` | 0.00 | 0.00 | 0.130 | 0.128 | +0.00 |
| `b07_v1` | 0.01 | 0.00 | 0.158 | 0.152 | -1.00 |
| `b08_v1` | 0.00 | 0.00 | 0.249 | 0.222 | +0.00 |
| `b09_v1` | 0.08 | 0.02 | 0.163 | 0.120 | -1.95 |
| `b10_v1` | 0.02 | 0.00 | 0.112 | 0.098 | -1.42 |
| `b11_v1` | 0.57 (r2: 0.57) | 0.58 | 0.651 (r2: 0.651) | 0.652 | +0.14 |
| `b12_v1` | 0.02 | 0.03 | 0.242 | 0.283 | +0.45 |
| `b13_v1` | 0.07 | 0.10 | 0.454 | 0.466 | +0.76 |
| `b14_v1` | 0.14 | 0.12 | 0.416 | 0.411 | -0.42 |
| `b15_v1` | 0.02 | 0.00 | 0.236 | 0.204 | -1.42 |

# Evaluation Results

Detailed results for the headline numbers in the [main README](../README.md#results), organized by benchmark. All
evaluation times exclude initialization, autotuning or offline tuning, and cleanup unless noted otherwise.

## LIBERO-Long

Evaluated on `libero_10` (10 tasks × 50 initial states, seed 7, 500 episodes) on one 48 GiB RTX 4090 with
[`StarVLA/Qwen2.5-VL-OFT-LIBERO-4in1`](https://huggingface.co/StarVLA/Qwen2.5-VL-OFT-LIBERO-4in1). From the
[technical report](https://arxiv.org/abs/2611.03850) (Table 3):

| System | Success | Δ success vs. StarVLA [95% CI] | Agreement | Eval time | Throughput | Speedup vs. StarVLA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| StarVLA official | 90.2% | reference | reference | 2,990 s (49.8 min) | 45.8 steps/s | 1.00× |
| RLinf (tuned) | 90.3% | +0.1 pp [-2.6, +3.3] | 88.1% | 1,882 s (31.4 min) | 74.2 steps/s | 1.60× |
| vla-eval (tuned) | 89.8% | -0.4 pp [-1.6, +0.7] | 91.7% | 1,016 s (16.9 min) | 133.5 steps/s | 2.93× |
| **RoboScope Kit** (`K12/g3`) | **89.9%** | -0.3 pp [-0.8, 0.0] | **97.9%** | **671 s (11.2 min)** | **204.6 steps/s** | **4.45×** (2.78× RLinf, 1.52× vla-eval) |
| **RoboScope Kit** (`K16/g4`, CUDA MPS) | **89.9%** | -0.3 pp [-1.3, +0.8] | **96.5%** | **485 s (8.1 min)** | **282.5 steps/s** | **6.16×** (3.85× RLinf, 2.10× vla-eval) |

Run records: [`autotune-diag-w1-20261101`](https://github.com/suica/evostudio-kit-tech-report/tree/main/data/results/autotune-diag-w1-20261101)
(and H1 autotune search in [`autotune-paper-20261031`](https://github.com/suica/evostudio-kit-tech-report/tree/main/data/results/autotune-paper-20261031)).

### OpenVLA across four LIBERO suites (200-episode subset)

Ten tasks × initial states 0–4 per suite on one RTX 4090 at `K2/g2`
([experiment report](../examples/openvla/EXPERIMENT_REPORT.md)):

| Suite | Native success | Kit `2/2` success | Native eval (min) | Kit eval (min) |
| --- | ---: | ---: | ---: | ---: |
| Spatial | 43/50 | 40/50 | 22.96 | 19.22 |
| Object | 42/50 | 43/50 | 28.66 | 24.19 |
| Goal | 33/50 | 38/50 | 29.11 | 22.66 |
| Long | 28/50 | 30/50 | 64.20 | 57.62 |
| **Total** | **146/200** | **151/200** | **144.93** | **123.68** |

## RoboTwin Easy

Evaluated on `demo_clean` with
[`StarVLA/Qwen3-VL-OFT-Robotwin2`](https://huggingface.co/StarVLA/Qwen3-VL-OFT-Robotwin2) (chunk length 16).

### 1× RTX 4090 (500 episodes, 50 tasks × 10)

| System | Configuration | Successes | Same outcome | Same step | Eval time | End-to-end | Throughput | Slowdown vs. Kit |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| StarVLA official | 1 env | 232/500 | 500/500 | 500/500 | 25,238 s (7.0 h) | 27,165 s | 8.4 steps/s | 13.2× |
| vla-eval | 9 shards, batch 1 | 232/500 | 500/500 | 500/500 | 14,072 s (3.9 h) | 14,085 s | 15.0 steps/s | 7.3× |
| RLinf | 8 envs | 230/500 | 434/500 | 287/500 | 4,237 s (70.6 min) | 4,286 s | 49.9 steps/s | 2.2× |
| **RoboScope Kit** | `K8/g1` | **232/500** | reference | reference | **1,916 s (31.9 min)** | **1,931 s** | **110.2 steps/s** | **1.0×** |

Run records: [`robotwin-baselines-20261031`](https://github.com/suica/evostudio-kit-tech-report/tree/main/data/results/robotwin-baselines-20261031).

### 4× RTX PRO 5000 (500 and 5,000 episodes)

Against four parallel official StarVLA evaluators on the same four GPUs. Every RoboScope Kit launch matches the
official evaluation on every success outcome and terminal step:

| Workload | System | Runs | Successes | Eval time | vs. official |
| --- | --- | ---: | ---: | ---: | ---: |
| 500 episodes (50 × 10) | StarVLA official | 3 | 230/500 | 7,076 s (mean) | 1.0× |
| 500 episodes (50 × 10) | **RoboScope Kit** (`K60/g8`) | 1 | **230/500** | **706 s (11.8 min)** | **10.0×** |
| 5,000 episodes (50 × 100) | StarVLA official | 1 | 2,313/5,000 | 63,036 s (17.5 h) | 1.0× |
| 5,000 episodes (50 × 100) | **RoboScope Kit** (`K60/g8`) | 1 | **2,313/5,000** | **3,985 s (66.4 min)** | **15.8×** |

Run records: [`robotwin-4gpu-pro5000-20261109`](https://github.com/suica/evostudio-kit-tech-report/tree/main/data/results/robotwin-4gpu-pro5000-20261109),
[`robotwin-4gpu-pro5000-5000-20261111`](https://github.com/suica/evostudio-kit-tech-report/tree/main/data/results/robotwin-4gpu-pro5000-5000-20261111).

## RoboDojo

126 episodes (layouts 0–2 of all 42 `arx_x5` tasks) on one 48 GiB RTX 4090 with
[`Simate_beta`](https://huggingface.co/SIPAILab/sipai-robodojo-eval-ae) (`K2/g1`, autotuned). Paired by task and
layout, 6 episodes succeed only in Kit and 6 only upstream (McNemar *p* = 1.0). From
[`examples/xpolicylab/README.md`](../examples/xpolicylab/README.md#results):

| Metric | RoboScope Kit | Upstream native |
| --- | ---: | ---: |
| Successes | 26/126 (20.6%) | 26/126 (20.6%) |
| Mean score | 0.278 | 0.271 |
| Evaluation time | **4.4 h (15,770 s)** | 6.6 h (23,753 s) |
| Total time (incl. 30 min autotuning) | 4.9 h (17,576 s) | 6.6 h (23,753 s) |

Run records: [`robodojo-simate-acceptance-20261106`](https://github.com/suica/evostudio-kit-tech-report/tree/main/data/results/robodojo-simate-acceptance-20261106).

### 1× RTX PRO 6000 Blackwell 96 GB (126 episodes, optimization stack A/B)

Back-to-back A/B on all 42 `arx_x5` tasks × 3 layouts (126 episodes; 125 evaluated + 1 upstream-excluded layout
`deposit_coin-1-0001`, 0 worker failures and 0 OOM on both arms) with RoboDojo `a2bf7a7e` and
[`Simate_beta`](https://huggingface.co/SIPAILab/sipai-robodojo-eval-ae) (`--run-cache off`). Paired across all 125
evaluated episodes, 109/125 match exactly (8 opt-only, 8 baseline-only; McNemar *p* = 1.0000). From
[`benchmarks/robodojo/README.md`](../benchmarks/robodojo/README.md#2026-12-11-simate_beta-end-to-end-profiling-and-100-equivalent-optimization-stack):

| Configuration | Successes | Mean score | Eval time | Throughput (steady) | Speedup | Peak GPU memory |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Kit baseline (`K6/G2`, Policy-only CUDA MPS, `stride=1`) | 32/125 (25.6%) | 0.319 | 9,115.9 s (151.9 min) | 9.04 (8.95) steps/s | 1.00× | 88.0 GiB |
| **Kit `strict`** (`K10/G2`, CUDA MPS incl. simulators, `stride=10`) | **32/125 (25.6%)** | **0.318** | **5,590.5 s (93.2 min)** | **14.82 (15.70) steps/s** | **1.63×** (1.64× sps, 1.75× steady) | 90.6 GiB |
| Kit `fast` cold (`K6/G3`, `N=3` CPU PhysX, `4/10`, TF32, `--run-cache off`, *p* = 1.00) | 33/126 (26.2%) | 0.323 | 2,480.4 s (41.3 min) | 33.85 steps/s | 3.68× (3.74× sps, 2.25× vs. `strict`) | 94.3 GiB |
| **Kit `fast`** (`K6/G3`, `N=3` CPU PhysX, `4/10`, TF32, default `--run-cache use`, *p* = 0.77) | **31/126 (24.6%)** | **0.314** | **2,262.5 s (37.7 min)** | **37.49 steps/s** | **4.03×** (4.15× sps, 2.47× vs. `strict`) | 92.2 GiB |

On the 126-episode `arx_x5` run, default `--run-cache use` seeds the online LPT schedule with measured per-task
durations so the slowest 6 tasks (including `pour_liquid_into_cup`) launch at `t = 0`, cutting the last-worker tail
from `260.7 s` to **`14.0 s` (−94.6%)** and mean worker idle time to **`27.7 s`**, reproducing **`4.03×`** vs.
`main` (`2,262.5 s`, `115/125 = 92.0%` exact match vs. `strict`, McNemar *p* = `0.75` vs. `strict` / `0.77` vs.
`main`, 0 OOM / 0 failures). With `--run-cache off`, 3 episodes/task is one indivisible `N=3` batch so there is no
second batch for online stealing (`2,480.4 s`, `3.68×`).

At larger stratified scale across **all 54 RoboDojo tasks** (collected prior to the `fast_reset` Step-0 warmup fix; `42 arx_x5` + `12 arx_x5_randomized`, 12 layouts/task =
648 requested episodes/arm; 647 evaluated in `fast` / 646 in `strict`, 646 paired, 3 upstream-excluded layouts total,
0 worker failures / 0 OOM on the reported runs): `fast` `4/10` stays within single-run variance of `strict` `10/10`
at **149/646 (23.07%, mean score 0.3086)** vs **150/646 (23.22%, mean score 0.3088)** (Δ = `−0.15 pp`, 95% Newcombe
CI `[−2.93, +2.62] pp`; mean score Δ = `−0.0002`, 95% CI `[−0.025, +0.025]`; `87.2%` exact match—identical to
`strict` vs `main`'s `87.2%` run-to-run floor; McNemar *p* = `1.0000`, `arx_x5` `116/502` vs `116/502`,
`arx_x5_randomized` `33/144` vs `34/144`, proportional 50:25 slice `110/502` vs `117/502`, *p* = `0.4101`), while
cutting total evaluation time from **31,300.2 s (8.69 h)** to **12,777.1 s (3.55 h)** (**2.45×** eval time /
**2.47×** throughput vs `strict`; no pre-optimization `main` arm was run at 54-task scale). On multi-batch workloads
(>= 2 batches/task), the dynamic scheduler works fully cold (`--run-cache off`): re-running the 144-episode
`arx_x5_randomized` arm (12 layouts/task, fixed `fast_reset` + Online LPT, live running-age work-stealing, and
`align_to`-preserving Guided Self-Scheduling) cut evaluation time from **3,813.3 s (63.6 min)** to
**3,410.8 s (56.8 min)** (**−10.6%**, **2.52×** vs. `strict`, last-worker tail `368.9 s → 24.0 s`) while matching
`strict` at **34/144 (23.61%, McNemar *p* = 1.0000)**. Scaling `fast_envs_per_worker` to the manifest default **`N=10`**
(`max_episodes_per_launch: 10`; auto-capped to `--episodes` on smaller runs and to `5` on `_random` tasks by upstream
RoboDojo) was validated post-fix across **all 54 tasks × 10 layouts (538 paired episodes vs. `strict` layouts `0..9`,
`K=4, G=3 + MPS`)**: **125/538 (23.23%, score 0.3017)** vs. `strict` **130/538 (24.16%, score 0.3172)** (Δ = `−0.93 pp`,
95% CI `[−4.18, +2.32] pp`, McNemar *p* = **`0.6530`**; vs. `N=3` `125/539` vs. `124/539`, *p* = **`1.0000`**;
`arx_x5_randomized` `28/120` vs. `28/120`, *p* = **`1.0000`**), reaching **`47.30 steps/s`** steady throughput on
`arx_x5` (`3.16×` vs. `strict`) and **`37.29 steps/s`** steady on `arx_x5_randomized`.

### 1× L4 24 GB (Agent / RUA Track)

Model-agnostic interactive evaluation optimizations (`ActionChunk(observe_images=False)` + `EpisodeControl("observe")`,
cross-task `persistent_simulator`, per-worker NVIDIA Vulkan `GLCache` isolation, single-wave batch dispatch, and
`fast_rigid_physics` on 43/55 pure-rigid tasks with automatic fallback on 12 garment/fluid/articulation tasks), measured
on a single 24 GB Colab L4 against native `K=1` (cold per-task simulator, full-step RGB, no rigid fabric). From
[`benchmarks/robodojo/README.md`](../benchmarks/robodojo/README.md#2026-12-14-general-simulator-optimizations-for-interactive-rua-workloads-hexashell--pyrua-lean):

- **6-category strict/fast parity (`PyRUA-Lean`, 3 cameras `head`/`left_wrist`/`right_wrist`, `K=1` + `K=4`):**
  `strict` achieves `0.000000 mm` / `0.0000000 rad` across rigid (`cover_blocks`, `make_toast`), conveyor
  (`match_and_pick_from_conveyor`), articulation (`store_laptop_and_headphones`), garment (`fold_clothes`), and all 4
  `K=4` workers, and `0.221 mm` on fluid (`pour_liquid_into_cup`, below native repeat variance `0.614 mm`); 3-camera
  pixel MAE (`head 0.39–0.49`, `lw 0.31–0.42`, `rw 0.29–0.43`, `p95=1, max=20`) sits on the native repeat RTX noise
  floor (`head 0.39–0.53`, `p95=1, max=20`). `fast` matches all step counts identically (`0.000439 mm` on pure rigid,
  `0.000000 mm` auto-fallback on articulation/garment, `0.350 mm` on fluid; 3-camera MAE `1.66–2.65/255`).
- **20-episode 5-task pure simulation (`HexaShell`, `cover_blocks`/`make_toast`/`align_blocks`/`store_laptop_and_headphones`/`fold_clothes`, 1,675 steps, 0 excluded):**
  native `K=1` `1,001.2 s` (`4.5 GiB`) → `strict K=4` **`400.8 s` (`2.50×`, `16.8 GiB`)** / `fast K=4`
  **`263.0 s` (`3.81×`, `16.5 GiB`)**.
- **Recorded real-VLM closed-loop replay (`PyRUA-Lean` + shared `sam3_http`, 8 episodes / 35 real `gemini-4-neon-medium` cells across all 4 Agent Track dimensions + `1,000 s` exact recorded per-turn LLM think latency):**

| Configuration (1× L4 24 GB + `sam3_http`) | Wall (E2E speedup) | Sim total (step latency) | Success | Match vs. native | Peak VRAM |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native `K=1` (cold per task, full-step RGB) | 2,289.2 s (`1.00×`) | 465.1 s (`189.7 ms/step`) | 5/8 (`62.5%`) | baseline | 10.9 GiB |
| Kit `strict K=1` | 2,157.5 s (`1.06×`) | 434.5 s (`175.8 ms/step`) | 5/8 (`62.5%`) | **8/8 (`100.0%`)** | 10.9 GiB |
| Kit `fast K=1` | 1,898.8 s (`1.21×`) | 218.7 s (`45.3 ms/step`) | 5/8 (`62.5%`) | 6/8 (`75.0%`) | 10.6 GiB |
| Kit `fast K=2` | 999.5 s (`2.29×`) | 220.8 s (`46.1 ms/step`) | 5/8 (`62.5%`) | 6/8 (`75.0%`) | 15.0 GiB |
| **Kit `strict K=3`** | **955.7 s (`2.40×`)** | 549.0 s (`222.1 ms/step`) | 5/8 (`62.5%`) | **8/8 (`100.0%`)** | 19.4 GiB |
| **Kit `fast K=3`** | **806.9 s (`2.84×`)** | 239.9 s (`48.8 ms/step`) | 5/8 (`62.5%`) | 6/8 (`75.0%`) | 18.9 GiB |
| **Kit `fast K=4`** | **714.2 s (`3.21×`)** | 248.0 s (`51.0 ms/step`) | 4/8 (`50.0%`) | 7/8 (`87.5%`) | 22.1 GiB (0 OOM) |

- **High-volume 48-pair (96-ep) multi-layout replay (4 Agent Track dims × 12 layouts, `6,060 s` recorded LLM think latency/arm, `3,120+` live SAM3 calls):**
  `strict K=3` `4,210.6 s` (`2,094.8 s` sim, `223.6 ms/step`, 7/48) vs. `fast K=3` **`3,690.1 s`** (`837.0 s` sim,
  **`47.5 ms/step` = `4.71×` step speedup**, 5/48), achieving **`46/48` (`95.8%`)** paired outcome agreement
  (`cover_blocks` 12/12 and exact `29.58%` mean score, `build_tower` 12/12, `classify_objects` and `stack_blocks` 11/12 each).

## RoboInF

16 episodes (one case of each of the eight tasks in `test` and `test_random`) on one 80 GB A100 with
[`GR00T-N1.7-RoboInF-C2C-30K`](https://huggingface.co/JGuo666/GR00T-N1.7-RoboInF-C2C-30K), median of three runs per
configuration. The baseline is the previous RoboInF worker, which replays each episode in a second simulator to score
it. All 144 episodes match the released Kit and native records on prediction bytes, action counts, task success and
instruction success. From
[`benchmarks/roboinf/THROUGHPUT.md`](../benchmarks/roboinf/THROUGHPUT.md):

| Configuration | Eval time | Throughput | Speedup | Peak GPU memory |
| --- | ---: | ---: | ---: | ---: |
| Kit baseline (`K1/g1`, replay scoring) | 3,597 s (59.9 min) | 16.0 episodes/h | 1.00× | 12.2 GiB |
| Kit, live scoring (`K1/g1`) | 2,007 s (33.4 min) | 28.7 episodes/h | 1.79× | 12.2 GiB |
| **Kit optimized** (`K4/g1`, shared GR00T, resident simulators) | **477 s (8.0 min)** | **120.7 episodes/h** | **7.53×** | 21.1 GiB |

Run records: [`roboinf-review-192`](https://github.com/GuoCalix/RoboScope-Kit/tree/00c2f4c6b09493032f346479e2586a4500b86196/reports/roboinf-review-192).

## RoboCasa365

250 episodes (`target50` × 5, 452,250 steps at official horizons) on one 48 GiB RTX 4090 with the official
[`Diffusion Policy`](https://huggingface.co/robocasa/robocasa365_checkpoints) (`pretrain_human300`, FP32, 100 DDPM
steps) at `K4/g2` with CUDA MPS, three runs per arm. All six runs pass the native comparison checks. From
[`benchmarks/robocasa365/README.md`](../benchmarks/robocasa365/README.md#throughput):

| Metric | Kit baseline | Kit optimized (threaded slots + CUDA graph) | Speedup |
| --- | ---: | ---: | ---: |
| Median eval time | 9,810 s (163.5 min) | **4,850 s (80.8 min)** | **2.02×** |
| Best eval time | 9,703 s (161.7 min) | **4,637 s (77.3 min)** | **2.09×** |
| Throughput (median) | 46.1 steps/s | **93.2 steps/s** | **2.02×** |

Run records: [`robocasa365-throughput-20261121`](https://github.com/QLL-CCDD/RoboScope-Kit/releases/tag/robocasa365-throughput-20261121).

## ManiSkill

1,100 episodes across the 11 official PPO tasks (of the 55 inventory tasks; full integration acceptance is incomplete)
on one 48 GiB RTX 4090 with
[`Official PPO`](https://huggingface.co/datasets/haosulab/ManiSkill_Demonstrations/tree/3558f72cf99d51d04a6ac4779e88b3da4bbf1628)
checkpoints, matching all native records. From
[`benchmarks/maniskill/VALIDATION.md`](../benchmarks/maniskill/VALIDATION.md#throughput-by-worker-count):

| Workers | Eval before task-spread (s) | Eval after task-spread (s) | Speedup vs. 1 Worker (426.2 s) | Peak VRAM after (GiB) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 426.2 ± 3.1 | 425.1 | 1.00× | 4.7 |
| 4 | 245.1 ± 1.6 | 196.9 ± 2.4 | 2.16× | 16.5–16.8 |
| 8 | 226.6 ± 3.3 | **182.7 ± 0.5** | **2.33×** | 32.5–32.6 |
| 12 | 192.5 ± 3.9 | 184.1 ± 0.4 | 2.32× | 47.3–47.4 |

## LIBERO-Pro

500 episodes on `libero_goal_object` (10 tasks × 50 initial states, seed 7) on one 48 GiB RTX 4090 with
[`StarVLA/Qwen2.5-VL-OFT-LIBERO-4in1`](https://huggingface.co/StarVLA/Qwen2.5-VL-OFT-LIBERO-4in1) at `K16/g4` with
CUDA MPS, three interleaved runs per arm (`--run-cache off`, canonical 256 × 256 RGB, `max_batch_size=1`). All six runs
completed 500/500 episodes with 0/500 3-vs-3 opposite outcomes. From
[`benchmarks/libero_pro/THROUGHPUT.md`](../benchmarks/libero_pro/THROUGHPUT.md):

| Configuration | Eval time (mean ± SD) | Throughput (mean ± SD) | Speedup | Successes (mean ± SD) |
| --- | ---: | ---: | ---: | ---: |
| Kit baseline (`K16/g4`, CUDA MPS, JSON) | 305.16 ± 3.59 s (5.1 min) | 269.68 ± 2.92 steps/s | 1.000× | 340.0 ± 3.0 (68.0%) |
| **Kit optimized** (`chunk_camera_rendering` + `msgpack`) | **277.72 ± 3.98 s (4.6 min)** | **295.32 ± 2.65 steps/s** | **1.099×** | **343.0 ± 4.6 (68.6%)** |

Run records: [`pr214-libero-pro-evidence-2026-12-01`](https://github.com/Tab-ibito/RoboScope-Kit/releases/tag/pr214-libero-pro-evidence-2026-12-01).

## Other validated benchmarks

All remaining benchmarks in the repository have native-comparison or acceptance validation without cross-system
speedup measurements:

- **LIBERO-Plus:** [LIBERO protocol](../packages/roboscope-kit/LIBERO_EVALUATION_PROTOCOL.md)
- **RoboCasa GR-1 Tabletop:** [Benchmark manifest](../benchmarks/robocasa/benchmark-manifest.json)
- **CALVIN:** [CALVIN protocol](../packages/roboscope-kit/CALVIN_EVALUATION_PROTOCOL.md)
- **MetaWorld:** [MetaWorld protocol](../packages/roboscope-kit/METAWORLD_EVALUATION_PROTOCOL.md)
- **RLBench:** [PerAct comparison](../examples/peract/README.md)
- **robomimic:** [robomimic comparison](../examples/robomimic/README.md)
- **SimplerEnv:** [RT-1-X comparison](../examples/rt1/README.md)

# LIBERO-Pro throughput

## Hardware and protocol

Measured in a Linux container with one dedicated NVIDIA GeForce RTX 4090 (`49,140 MiB` VRAM, driver
`580.105.08`), a 20-core cgroup CPU quota, and a `100.9 GB` host-memory limit under the frozen
`libero-pro-v1` protocol: 16 single-perturbation suites × 10 tasks × 50 initial states (`8,000` episodes),
seed 7, 10 settle steps, perturbed BDDL instructions, canonical `256 × 256` RGB observations
(`canonical_observations: true`), no video recording, Policy `OMP_NUM_THREADS=1`, and unchanged StarVLA
[`examples/starvla/libero_pro/demo.yaml`](../../examples/starvla/libero_pro/demo.yaml)
(`StarVLA/Qwen2.5-VL-OFT-LIBERO-4in1@a60fff4`, StarVLA `7e4a473`, `bf16`, `max_batch_size=1`).

Formal evaluation throughput is `episodes / sum(evaluation_s)` (`evaluation_s` is `result.json`
`phase_timings.evaluation_s`, from first episode dispatch to last terminal record), reported alongside
`sum(total_steps) / sum(evaluation_s)` and end-to-end CLI wall time.

## Headline comparison on `libero_goal_object` (`K=16, g=4`, `--cuda-mps`, 3 runs/arm, 2026-12-01)

Clean unpatched simulator runtime built from scratch with `benchmarks/libero_pro/build-runtime.sh` and
verified with `roboscope check libero_pro`, followed by three interleaved 500-episode passes per arm
(`--run-cache off`) on `libero_goal_object` comparing `origin/main` (`7d94531`) against final runtime
commit `8552da4` (`policy_encoding: "msgpack"` + `chunk_camera_rendering: true`, zero `robosuite`
patches):

| Arm | `evaluation_s` (`r1, r2, r3`) | `evaluation_s` (`mean ± SD`) | `steps/s` (`mean ± SD`) | `cli_wall_s` (`mean ± SD`) | Speedup | Successes (`mean ± SD`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `main` (`7d94531`, JSON, gating off) | `309.11, 302.08, 304.28` | 305.16 ± 3.59 s | 269.68 ± 2.92 | 365.48 ± 25.15 s | 1.000× | 340.0 ± 3.0 |
| **`8552da4` (`msgpack` + `chunk_camera_rendering`)** | **`281.51, 273.57, 278.09`** | **277.72 ± 3.98 s** | **295.32 ± 2.65** | **324.54 ± 3.35 s** | **1.099×** | **343.0 ± 4.6** |

- **Throughput:** **`1.099×`** (`−27.44 s` formal `evaluation_s`, **`+9.51%`** `steps/s`, `1.126×`
  `cli_wall_s`), with zero range overlap across all 3 interleaved rounds (`main` `302.08–309.11 s` vs
  `8552da4` `273.57–281.51 s`; `20.57 s` separation). Worker non-Policy episode time dropped from
  `1,516.36 s` to `1,174.08 s` (`−22.6%`), and `ChunkCameraGate` skipped `153,442 / 151,374 / 154,066`
  RGB renders (`mean 152,961` of `174,023`, **`87.9%`**, backed by `queue/completed/item-*.json` in the
  `2026-12-01` release).
- **Correctness:** `500/500` episodes completed per run (`0` failures, `0` OOMs); `51/500` episodes
  varied across any of the 6 runs and **`0/500`** were 3-vs-3 opposite between `main` and `8552da4`.
- **Ablation provenance (2026-11-30):** In the earlier 5-arm × 3-repeat ablation on `libero_goal_object`
  (see PR #214 for the dropped intermediate arms), `chunk_camera_rendering` alone accounted for
  **`−27.26 s`** (`295.84 ± 0.97 s` → `268.58 ± 0.61 s`, `+10.1%` `steps/s`, no overlap), while a
  single-run confirmation of `ce1d7a0` (before `compiled_model_cache` was dropped) measured `270.46 s`,
  `299.10 steps/s`, `351/500` successes (`312.6 steps/s` steady rate).

## Zero-simulator Policy ceiling on `libero_goal_object` (`g=4`, `--cuda-mps`, 2026-11-30)

Four `StarVLAPolicy` replicas under `--cuda-mps` (`OMP_NUM_THREADS=1`, real
`StarVLA/Qwen2.5-VL-OFT-LIBERO-4in1` checkpoint, `max_batch_size=1`) driven by `4` and `16` concurrent
`PolicyClient` worker processes replaying `190` recorded canonical `256 × 256` LIBERO-Pro chunk
observations across all 10 tasks of `libero_goal_object` with **no simulator** (`3` synchronized windows
× `200` `act` RPCs/client = `3,200` `act` RPCs/window at `16` clients; script attached to the `2026-11-30`
evidence release):

| SDK & framing | Clients / replicas (`--cuda-mps`) | Sustained `act/s` (`mean ± SD`) | Equivalent `steps/s` (`8 × act/s`) | Mean `act` latency | `p95` `act` latency |
| --- | --- | ---: | ---: | ---: | ---: |
| `main` (`7734935`), `json` | `4 / 4` (1 client/replica) | 43.37 ± 0.28 | 346.97 ± 2.28 | 89.5 ms | 95.2 ms |
| `main` (`7734935`), `msgpack` | `4 / 4` (1 client/replica) | **46.36 ± 0.24** | **370.91 ± 1.93** | **83.8 ms** | **90.1 ms** |
| `main` (`7734935`), `json` | `16 / 4` (4 clients/replica) | 45.48 ± 0.14 | 363.81 ± 1.12 | 329.0 ms | 370.2 ms |
| **`main` (`7734935`), `msgpack`** | **`16 / 4` (4 clients/replica)** | **45.71 ± 0.14** | **365.69 ± 1.10** | **327.1 ms** | **367.5 ms** |

Four replicas without a simulator serve `45.71 ± 0.14 act/s` with `16` clients and `46.36 ± 0.24 act/s`
with `4` clients on `libero_goal_object` — **`1.29–1.31×`** `main`'s `35.34 act/s` on that suite — so
simulator-side changes alone cannot reach `2×` at `g=4` and `max_batch_size=1` (`g > 4` was not measured).

## Full 16-suite (`8,000`-episode) and 4-suite comparison at `534f746` (2026-11-28 to 2026-11-29)

Same-session comparison between `origin/main` (`8d12cf4`, Kit `0.8.0b93`) and earlier revision `534f746`
(`0.8.0b94`, which also enabled the dropped `compiled_model_cache`, `egl_context_reuse`, and `c3a0262`
SDK changes):

### Configuration selection (`libero_goal_object`, 500 episodes)

| Arm & mode | `CUDA MPS` | Selected `K/g` | `autotune_s` | Formal `evaluation_s` | Successes / 500 |
| --- | --- | --- | ---: | ---: | ---: |
| `main` (`8d12cf4`), default `diagonal` Autotune | Off | `12 / 3` | 416.05 | 424.42 | 344 (68.8%) |
| `main` (`8d12cf4`), fastest MPS-off fixed `K/g` | Off | `16 / 4` | 0.00 | 412.38 | 338 (67.6%) |
| `main` (`8d12cf4`), `diagonal` Autotune | On | `16 / 4` | 393.32 | 297.79 | 341 (68.2%) |
| `main` (`8d12cf4`), fastest valid fixed `K/g` (baseline) | On | `16 / 4` | 0.00 | **295.68** | 345 (69.0%) |
| `534f746`, `diagonal` Autotune | On | `16 / 4` | 333.44 | 265.03 | 337 (67.4%) |
| `534f746`, matched fixed `K/g` | On | `16 / 4` | 0.00 | 269.53 | 333 (66.6%) |

### Full 16-suite (`8,000`-episode) comparison (`K=16, g=4`, `--cuda-mps`, `--run-cache off`)

Every suite completed all `500` expected `(task_id, episode_index)` pairs (`8,000 / 8,000` per side) with
`0` gaps, `0` duplicates, `0` OOM events, and `0` Worker failures or retries:

| Metric (summed or aggregated over 16 suites) | `main` (`8d12cf4`, `K16/g4` MPS) | `534f746` (`K16/g4` MPS) | Ratio / delta |
| --- | ---: | ---: | ---: |
| Formal `evaluation_s` | 6,956.45 s | 6,307.11 s | 1.103× (−649.34 s) |
| Formal throughput (`episodes/s`) | 1.1500 | 1.2684 | +10.30% |
| Formal step rate (`steps/s`) | 287.70 | 317.33 | +10.30% |
| `runtime_prepare_s` / `policy_load_s` / teardown (`s`) | 22.73 / 793.66 / 91.79 | 27.72 / 871.58 / 95.90 | — |
| End-to-end CLI wall time (`cli_wall_s`) | 7,864.63 s | 7,302.31 s | 1.077× (−562.32 s) |
| Worker Policy-wait sum (`inference_wait_s`) | 56,595.79 s | 56,306.09 s | −0.51% |
| Worker non-Policy episode sum (`s`) | 42,497.30 s | 35,129.89 s | −17.34% |
| Mean GPU utilization / Peak VRAM | 95.4% / 45,977 MiB | 94.6% / 48,163 MiB | — |
| Mean CPU cores / Peak host RAM | 12.14 / 44.27 GiB | 10.74 / 43.50 GiB | −1.40 cores |
| Total successes (`/ 8,000`) | **3,778 (47.23%)** | **3,778 (47.23%)** | **0 net difference** |

| Suite | `main` SR (`/500`) | `534f746` SR (`/500`) | `main` `evaluation_s` | `534f746` `evaluation_s` | `main` `steps/s` | `534f746` `steps/s` | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `libero_goal_object` | 339 (67.8%) | 339 (67.8%) | 297.46 | 268.44 | 277.60 | 307.46 | 1.108× |
| `libero_goal_swap` | 5 (1.0%) | 5 (1.0%) | 512.93 | 453.07 | 291.77 | 330.32 | 1.132× |
| `libero_goal_lan` | 449 (89.8%) | 450 (90.0%) | 237.06 | 209.81 | 260.18 | 293.02 | 1.130× |
| `libero_goal_task` | 47 (9.4%) | 45 (9.0%) | 478.62 | 427.15 | 289.90 | 324.90 | 1.120× |
| `libero_spatial_object` | 477 (95.4%) | 472 (94.4%) | 207.79 | 184.77 | 258.56 | 294.15 | 1.125× |
| `libero_spatial_swap` | 0 (0.0%) | 0 (0.0%) | 409.39 | 361.62 | 268.69 | 304.19 | 1.132× |
| `libero_spatial_lan` | 461 (92.2%) | 469 (93.8%) | 224.69 | 197.44 | 242.43 | 271.87 | 1.138× |
| `libero_spatial_task` | 276 (55.2%) | 274 (54.8%) | 302.10 | 272.80 | 260.02 | 289.46 | 1.107× |
| `libero_10_object` | 230 (46.0%) | 233 (46.6%) | 683.81 | 614.44 | 301.02 | 333.90 | 1.113× |
| `libero_10_swap` | 0 (0.0%) | 0 (0.0%) | 850.90 | 767.10 | 305.56 | 338.94 | 1.109× |
| `libero_10_lan` | 456 (91.2%) | 452 (90.4%) | 464.30 | 449.12 | 293.10 | 305.32 | 1.034× |
| `libero_10_task` | 51 (10.2%) | 52 (10.4%) | 833.81 | 752.34 | 304.68 | 337.33 | 1.108× |
| `libero_object_object` | 452 (90.4%) | 451 (90.2%) | 265.21 | 254.95 | 279.45 | 291.02 | 1.040× |
| `libero_object_swap` | 0 (0.0%) | 0 (0.0%) | 477.53 | 441.16 | 293.17 | 317.35 | 1.082× |
| `libero_object_lan` | 487 (97.4%) | 488 (97.6%) | 253.65 | 229.39 | 270.25 | 298.02 | 1.106× |
| `libero_object_task` | 48 (9.6%) | 48 (9.6%) | 457.19 | 423.51 | 291.66 | 314.84 | 1.080× |

### Three-repeat comparison on four representative suites (`8d12cf4` vs `534f746`, `K=16, g=4`, `--cuda-mps`)

| Suite | `main` `evaluation_s` (`mean ± SD`) | `534f746` `evaluation_s` (`mean ± SD`) | Mean speedup | `main` successes (runs; `mean ± SD`) | `534f746` successes (runs; `mean ± SD`) | Any-run flips (`/500`) | 3-vs-3 opposite |
| --- | ---: | ---: | ---: | --- | --- | ---: | ---: |
| `libero_10_object` | 688.04 ± 3.83 s | 627.96 ± 11.98 s | 1.096× | `230, 232, 228` (230.0 ± 2.0) | `233, 231, 234` (232.7 ± 1.5) | 35 (`30` within `main`, `22` within `534f746`) | 0 |
| `libero_goal_task` | 484.16 ± 4.85 s | 431.27 ± 5.20 s | 1.123× | `47, 47, 48` (47.3 ± 0.6) | `45, 47, 46` (46.0 ± 1.0) | 3 (`1` within `main`, `2` within `534f746`) | 1 (`t3/e48`) |
| `libero_spatial_lan` | 228.01 ± 2.94 s | 201.08 ± 3.69 s | 1.134× | `461, 466, 466` (464.3 ± 2.9) | `469, 468, 466` (467.7 ± 1.5) | 27 (`17` within `main`, `17` within `534f746`) | 1 (`t9/e28`) |
| `libero_object_swap` | 480.73 ± 2.94 s | 436.56 ± 4.06 s | 1.101× | `0, 0, 0` (0.0 ± 0.0) | `0, 0, 0` (0.0 ± 0.0) | 0 | 0 |

## Limitations

- Four `StarVLAPolicy` replicas under `--cuda-mps` without a simulator serve `45.71 ± 0.14 act/s` with
  `16` clients and `46.36 ± 0.24 act/s` with `4` clients on `libero_goal_object` (`1.29–1.31×` `main`'s
  `35.34 act/s` on that suite), so simulator-side changes alone cannot reach `2×` at `g=4` and
  `max_batch_size=1` (`g > 4` was not measured). `#21` stays open.
- `chunk_camera_rendering` applies only to `robosuite==1.4.0` standard two-camera environments without
  sensor corruptors, filters, or delays, and disables itself when `save_videos=True`.

## Reproduction

Build a clean simulator runtime (`roboscope build libero_pro`, which installs into
`~/.roboscope/benchmarks/libero_pro` by default), prepare the StarVLA snapshot
(`python examples/starvla/prepare_snapshot.py libero_pro ./models/starvla-libero-pro`), and run from the
StarVLA checkout (or set `STARVLA_ROOT`):

```bash
# Default diagonal Autotune (selects K=16, g=4 under --cuda-mps on a 48 GiB RTX 4090)
roboscope eval libero_pro libero_goal_object \
  --checkpoint ./models/starvla-libero-pro \
  --policy "OMP_NUM_THREADS=1 /path/to/RoboScope-Kit/examples/starvla/starvla_policy.py" \
  --cuda-mps --run-cache off \
  --output-dir ./runs/libero-pro-autotune/libero_goal_object

# Matched fixed K=16, g=4 reproduction under CUDA MPS
roboscope eval libero_pro libero_goal_object \
  --checkpoint ./models/starvla-libero-pro \
  --policy "OMP_NUM_THREADS=1 /path/to/RoboScope-Kit/examples/starvla/starvla_policy.py" \
  --concurrency 16 --replicas 4 --cuda-mps --run-cache off \
  --output-dir ./runs/libero-pro-k16g4/libero_goal_object
```

## Raw evidence

- [2026-12-01 clean-build headline release (`7d94531` vs `8552da4`, 6 interleaved runs)](https://github.com/Tab-ibito/RoboScope-Kit/releases/tag/pr214-libero-pro-evidence-2026-12-01)
  (`pr214-headline-evidence.tar.gz`, `headline_report.json`, `clean-build-head.log`, `SHA256SUMS`)
- [2026-11-30 ablation and zero-simulator ceiling release](https://github.com/Tab-ibito/RoboScope-Kit/releases/tag/pr214-libero-pro-evidence-2026-11-30)
  (`pr214-round2-evidence.tar.gz`, `round2_report.json`, `measure_policy_ceiling.py`, `clean-build-final.log`, `confirm-final-result.json`, `SHA256SUMS`)
- [2026-11-29 full 16-suite and 4-suite 3-repeat release (`8d12cf4` vs `534f746`)](https://github.com/Tab-ibito/RoboScope-Kit/releases/tag/pr214-libero-pro-evidence-2026-11-29)
  (`pr214-evidence.tar.gz`, `final_report.json`, `stage1_selection.json`, `SHA256SUMS`)

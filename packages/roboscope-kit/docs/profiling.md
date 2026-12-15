# RoboScope Kit Profiling

Updated: 2026-11-30

This document explains how to use `--profile` to see where an evaluation's time goes, and records what
profiling has found so far. After every profiling run, add its findings to the benchmark's own documentation and link them from
[Findings](#findings), so results accumulate instead of being measured again from scratch.

## Requirements

- **Nsight Systems CLI.** The machine that runs the evaluation needs
  [Nsight Systems](https://developer.nvidia.com/nsight-systems/get-started) with `nsys` on `PATH`. The Kit
  does not install it. Version 2026.5.1 is verified (installed under `/opt/nvidia/nsight-systems-cli/2026.5.1`
  in the AutoDL container). Without `nsys`, `--profile` stops before any Worker starts.
- **No extra Python package.** NVTX ranges are written with `ctypes` through Nsight Systems' own injection
  library (see [How it works](#how-it-works)), so neither the simulator environment nor the Policy
  environment needs `nvtx`. Without `--profile`, nothing is loaded.
- **A fixed configuration.** `--profile` works only with `--quick-test` or a fixed
  `--concurrency K --replicas G`; autotune probes are never captured.
- **Disk space.** Each Worker writes one report, roughly proportional to the episode's steps: on RoboDojo,
  about 27 MB for a 20-step episode and about 150 MB for a 105-step episode. `nsys` also writes temporary
  files under `/tmp` while capturing.

## Running

```bash
roboscope eval robodojo arx_x5 \
  --checkpoint <ckpt> --runtime <install-dir> \
  --policy <policy.py> --output-dir <out> \
  --quick-test --profile
```

To look at concurrent Workers, replace `--quick-test` with `--concurrency K --replicas G`.

## Output

- `<out>/profile/worker-<id>-attempt-<n>.nsys-rep`: the first episode of each Worker, with the CUDA kernels
  and API calls of the Worker and its child processes (such as the Isaac Sim evaluator), and NVTX ranges:
  - `episode` (domain `roboscope`): from `PolicyClient.reset` to `end_episode`; this is the capture range.
  - `policy.<operation>`: each Policy round trip, such as `policy.act`, `policy.observe`, and
    `policy.reset`.
- `<out>/manifest.json` records `"profile": true`. Tracing slows the run, so its throughput is not a
  measurement.

## Reading a report

- **GUI:** open the `.nsys-rep` in Nsight Systems and inspect the timeline.
- **Command line:** `nsys stats <report>.nsys-rep`.
- **Custom metrics:** export to SQLite and query it. This script prints the total time of each NVTX range
  and the GPU busy time (the union of all kernel intervals):

```bash
nsys export --type=sqlite -o report.sqlite worker-000-attempt-000.nsys-rep
python3 - <<'PY'
import sqlite3
c = sqlite3.connect("report.sqlite")
for row in c.execute("""select coalesce(n.text, s.value), count(*), sum(n.end - n.start) / 1e9
                        from NVTX_EVENTS n left join StringIds s on n.textId = s.id
                        where n.end is not null group by 1 order by 3 desc"""):
    print(row)
busy, covered = 0, 0
kernels = c.execute("select start, end from CUPTI_ACTIVITY_KIND_KERNEL order by start").fetchall()
for start, end in kernels:
    start = max(start, covered)
    if end > start:
        busy, covered = busy + end - start, end
print("kernels", len(kernels), "busy s", busy / 1e9, "window s", (kernels[-1][1] - kernels[0][0]) / 1e9)
PY
```

## Coverage

Capture starts when the Worker opens the `episode` range. Most workers do this through
`PolicyClient`; RoboCasa365 keeps one range open around its complete native episode group. The Policy Server does not run under `nsys`: its own GPU time
is not in the report, only the round-trip time of each request.
RoboCasa365 opens that range after its group's environment resets and before
Policy reset calls. Construction/reset timing uses separate worker wall timers;
these timers do not establish verified Nsight hardware coverage.

| Benchmark | Uses `PolicyClient` | Verified on hardware |
|---|---|---|
| RoboDojo | Yes | Yes (2026-11-05, K=1 and K=3) |
| LIBERO, LIBERO-Plus | Yes | Not yet |
| LIBERO-Pro | Yes | Yes (2026-11-16 to 2026-11-18, RTX 4090, StarVLA QwenOFT) |
| MetaWorld | Yes | Not yet |
| robomimic | Yes | Yes (2026-11-08, real BC-RNN, K=5/G=1 diagnostic) |
| RLBench | Yes | Not yet |
| ManiSkill | Yes | Worker CPU ranges wired; Nsight GPU capture not yet verified |
| SimplerEnv | Yes | Not yet |
| RoboCasa GR-1 Tabletop | Yes | Not yet |
| RoboCasa365 | Yes; first native group after environment resets | Nsight not verified; worker wall timers recorded separately |
| CALVIN | Yes | Not yet |
| RoboTwin | No; its launcher writes the same ranges through Kit's helper, loaded from `ROBOSCOPE_PROFILING_MODULE` | Not yet |
| RoboInF | Yes, during rollout; the live checker records every physics step | A100 process wall profiles for the previous replay-based worker; Nsight GPU capture not verified |

## How it works

- The runtime wraps each Worker's command in `nsys profile` with `--trace=cuda,nvtx --sample=none
  --cpuctxsw=none --capture-range=nvtx --nvtx-capture=episode@roboscope --capture-range-end=stop`, so only
  the first episode is captured and no time window has to be guessed.
- When `nsys` launches a process, it names its injection library in `NVTX_INJECTION64_PATH`.
  `roboscope_kit.profiling` loads that library with `ctypes`, follows the same initialization as NVTX's
  header-only C API (`InitializeInjectionNvtx2` and the export tables) to obtain `nvtxDomainCreateA`,
  `nvtxDomainRangeStartEx`, and `nvtxDomainRangeEnd`, and writes the ranges with them.
- Ranges are written only when `ROBOSCOPE_PROFILE` is set and the process actually runs under `nsys`.

## Findings

Each benchmark keeps its profiling findings in its own documentation, newest first, with the date, machine,
configuration, and Kit version:

- [RoboDojo general RUA simulator & protocol optimizations (`HexaShell` + `PyRUA-Lean`)](https://github.com/MINT-SJTU/RoboScope-Kit/blob/main/benchmarks/robodojo/README.md#2026-12-14-general-simulator--protocol-optimizations-for-rua-workloads-hexashell--pyrua-lean):
  Colab L4 24 GB profiling (`2026-12-14`, Kit `0.15.0b2`, RoboDojo `a2bf7a7e`, unmodified `HexaShell` `main`
  and `PyRUA-Lean` `264862317e`) added protocol-level on-demand visual capture (`ActionChunk.observe_images=False`
  + `EpisodeControl("observe")` + `fast_render_warmup_frames`), disabled unused native `ffmpeg` writers
  (`0` processes/worker), and fixed interactive concurrency/MPS handling: cutting single-episode wall **`1.48×`**
  on `HexaShell` (`18.95 → 12.84 s`, `step_wait 1.82×`, `21.8×` fewer camera readbacks, `moves_equal=True`) and
  **`1.31×`** on `PyRUA-Lean` (`25.58 → 19.47 s`, `step_wait 1.78×`, `12.4×` fewer camera readbacks, `0.0000 mm`
  error / `exact_json=True`), and scaling 4-episode `K=2, G=2` **`1.44×`** (`238.88 → 166.08 s`) at `7.5 GiB` VRAM.
- [LIBERO-Pro](https://github.com/MINT-SJTU/RoboScope-Kit/blob/main/benchmarks/libero_pro/README.md#profiling):
  Nsight Systems (`cuda-sw,nvtx,opengl`) on one dedicated RTX 4090 (2026-11-16 to 2026-11-18, StarVLA
  `Qwen2.5-VL-OFT-LIBERO-4in1`, `OMP_NUM_THREADS=1`) showed unconsumed RGB sensor renders within 8-step
  action chunks and Policy JSON/base64 framing overhead, motivating chunk camera gating and MessagePack
  framing; zero-simulator 4-replica CUDA MPS replay (`2026-11-30`) serves `45.71 ± 0.14 act/s` (`16`
  clients) and `46.36 ± 0.24 act/s` (`4` clients) on `libero_goal_object`. See the
  [LIBERO-Pro throughput notes](https://github.com/MINT-SJTU/RoboScope-Kit/blob/main/benchmarks/libero_pro/THROUGHPUT.md).
- [RoboInF](https://github.com/MINT-SJTU/RoboScope-Kit/blob/main/benchmarks/roboinf/THROUGHPUT.md):
  on one A100, the same 16 cases took 3596.54 s with replay, 2006.58 s with live scoring
  and 477.43 s with four resident simulators sharing one GR00T model (medians of three;
  2026-11-30, measured candidates `9e8a60f`/`6b624c3`/`fd0d35e`). Batch size two did not
  improve throughput beyond the observed spread.
- [robomimic](https://github.com/MINT-SJTU/RoboScope-Kit/blob/main/benchmarks/robomimic/README.md#profiling):
  repeated model compilation and Policy waits motivate the compiled-model cache and fixed-K/G comparison (2026-11-08).
  The [throughput notes](https://github.com/MINT-SJTU/RoboScope-Kit/blob/main/benchmarks/robomimic/THROUGHPUT.md) record matched repeats, per-step cache agreement and native throughput (2026-11-09).
- [ManiSkill](https://github.com/MINT-SJTU/RoboScope-Kit/blob/main/benchmarks/maniskill/VALIDATION.md#throughput-by-worker-count):
  eleven official PPO tasks on one RTX 4090 48G (Kit 0.8.0b36, now 0.8.0b67, 2026-11-12) keep the GPU 34% busy
  with one Worker and 94% with twelve, which run 2.09x faster; Policy wait is under 5% of Worker
  time. Spreading recycling Workers across tasks (0.8.0b71, 2026-11-19, three runs) reaches 2.33x with eight Workers.
  Measured from Kit timing records and GPU sampling, not an Nsight capture.
- [RoboDojo `Simate_beta` Blackwell PMU profiling & 100%-equivalent optimization stack](https://github.com/MINT-SJTU/RoboScope-Kit/blob/main/benchmarks/robodojo/README.md#2026-12-11-simate_beta-end-to-end-profiling-and-100-equivalent-optimization-stack):
  Nsight GB20x PMU counters (`GR Active 95.6%` vs `SMs Active 50.9%` / `SM Issue 17.4%`) pinpoint Vulkan RTX ↔
  CUDA MPS preemption from the unused 1280 × 720 editor viewport, per-step `deepcopy` in `LayoutManager`, and eager
  cuRobo startup; removing them alongside `--cuda-mps` and horizon-first sharding improves throughput on RTX PRO 6000
  96 GB with open-loop pixel and physics equivalence (2026-12-11).
- [RoboDojo](https://github.com/MINT-SJTU/RoboScope-Kit/blob/main/benchmarks/robodojo/README.md#profiling):
  `arx_x5` keeps the GPU busy only about 11% of an episode (2026-11-05).

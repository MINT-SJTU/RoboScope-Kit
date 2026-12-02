# Evo-DexBench runtime

The [protocol](../../packages/roboscope-kit/docs/evo-dexbench-protocol.md) freezes Evo-DexBench's
standard `evaluation_v1` workload: 30 dexterous-hand tasks in two suites, 100 episodes per task.
It is tracked in [issue #140](https://github.com/MINT-SJTU/RoboScope-Kit/issues/140).

## Build

Use Linux x86_64, `uv`, `curl`, `tar` and an NVIDIA GPU whose driver provides Vulkan. Physics runs
on the CPU, but ManiSkill hands rendered camera images to CUDA torch, so the environment installs
torch 2.5.1 for CUDA 12.4 (`TORCH_INDEX_URL` selects another index with the same build). Allow about
7 GB for the environment and 2 GB for the assets, about 14,000 files: check the filesystem's
file-count quota.

PartNet-Mobility, which 49 task objects come from, is gated on Hugging Face. Give the builder either
your own download or a token of an account that accepted its terms; the rest of the asset bundle is
public.

```bash
EVO_DEXBENCH_PARTNET_DIR=/data/partnet-mobility \
  roboscope build evo_dexbench /sim/evo-dexbench
# or: HF_TOKEN=... roboscope build evo_dexbench /sim/evo-dexbench
```

`EVO_DEXBENCH_ASSET_DIR` uses an existing, complete upstream asset root instead of downloading;
`EVO_DEXBENCH_SOURCE_ARCHIVE` an already downloaded source tarball. The build checks the source
checksum, installs the source editable with its revision marker, verifies the assets with upstream's
`assets verify` and writes `/sim/evo-dexbench/benchmark-manifest.json`. The simulator venv does not
install `roboscope-kit`; `roboscope check` and `roboscope eval` inject the running kit via `PYTHONPATH`.

Containers often default to 1,024 open files. A PartNet-heavy scene opens more meshes than that while
loading, so Workers raise their soft limit to the hard limit; raise the hard limit if it is lower.

## Run

```bash
roboscope check evo_dexbench /sim/evo-dexbench \
  --output-dir /results/evo-dexbench-self-test

roboscope eval evo_dexbench single_hand \
  --runtime /sim/evo-dexbench \
  --policy "/sim/evo-dexbench-dp/env/bin/python examples/evo_dexbench_dp/policy.py" \
  --checkpoint /models/evo-dexbench-dp-t \
  --quick-test --output-dir /results/evo-dexbench-quick-test
```

The self-test checks all 30 schedules against `evaluation_v1` and resets and renders one environment.
The Quick Test runs one wave of the suite's first task: upstream's four-episode schedule, one episode in
each of four of the five conditions. For a full suite remove `--quick-test` (or pass `--tasks m02_v1` /
`--episodes N`, where `N` is a multiple of 4) and set `--concurrency K --replicas G`; each Worker runs
one wave of four simulator environments at a time. The [DP-C / DP-T example](../../examples/evo_dexbench_dp/README.md)
serves the upstream Diffusion Policy checkpoints and describes the native comparison.

## Central rendering (`render_mode: central`)

In the default `native` mode each `CPUParallelEnv` child process (4 per Worker) owns its own CUDA
context, Vulkan device and copy of scene meshes/textures (~2.9–3.7 GiB VRAM per env process). To
lift the VRAM cap on concurrency, enable centralized rendering in `benchmark-manifest.json` under
`defaults` (`"render_mode": "central"`, `"render_services_per_gpu": 1`) or via
`EVO_DEXBENCH_RENDER_MODE=central`:

- CPU physics env children run with `CUDA_VISIBLE_DEVICES=""` (0 MiB VRAM) and record SAPIEN visual
  descriptions, lights and cameras.
- Shared per-GPU render services (upstream `dex_benchmark.evaluation.central_render`, managed by
  `EvoDexBenchRenderServices` and passed via `CPUParallelEnv(render_mode="central", render_service=...)`)
  hold one Vulkan renderer, deduplicate identical static scenes across env slots and Workers by
  `scene_digest`, apply differential pose/visibility/light/camera updates, and return bit-identical
  RGB frames through POSIX shared memory.
- Because env children and render services do not use Vulkan-CUDA interop, central rendering also
  composes cleanly with `--cuda-mps` and multi-Worker scaling (`--concurrency K --replicas G`).

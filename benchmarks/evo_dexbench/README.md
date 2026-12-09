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
ROBOSCOPE_EVO_DEXBENCH_PARTNET_DIR=/path/to/partnet-mobility roboscope build evo_dexbench
# or: HF_TOKEN=... roboscope build evo_dexbench
```

The runtime goes into `~/.roboscope/benchmarks/evo_dexbench`. `ROBOSCOPE_EVO_DEXBENCH_ASSETS_DIR` uses an
existing, complete upstream asset root instead of downloading; `ROBOSCOPE_EVO_DEXBENCH_SOURCE_ARCHIVE` an
already downloaded source tarball. The build checks the source checksum, installs the source editable
with its revision marker, verifies the assets with upstream's `assets verify` and copies
`benchmark-manifest.json`, whose runtime paths are relative to it. The simulator venv does not install
`roboscope-kit`; `roboscope check` and `roboscope eval` inject the running kit via `PYTHONPATH`.

Containers often default to 1,024 open files. A PartNet-heavy scene opens more meshes than that while
loading, so Workers raise their soft limit to the hard limit; raise the hard limit if it is lower.

## Run

```bash
roboscope check evo_dexbench

roboscope eval evo_dexbench single_hand \
  --policy "~/.roboscope/policies/evo-dexbench-dp/env/bin/python examples/evo_dexbench_dp/policy.py" \
  --checkpoint ~/.roboscope/models/evo-dexbench-dp-t \
  --quick-test
```

The self-test checks all 30 schedules against `evaluation_v1` and resets and renders one environment.
The Quick Test runs one wave of the suite's first task: upstream's four-episode schedule, one episode in
each of four of the five conditions. For a full suite remove `--quick-test` (or pass `--tasks m02_v1` /
`--episodes N`, where `N` is a multiple of 4) and set `--concurrency K --replicas G`; each Worker runs
one wave of four simulator environments at a time. The [DP-C / DP-T example](../../examples/evo_dexbench_dp/README.md)
serves the upstream Diffusion Policy checkpoints and describes the native comparison.

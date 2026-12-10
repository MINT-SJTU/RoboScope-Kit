# LIBERO-Pro runtime

Build the pinned Linux x86_64 simulator runtime with `roboscope build libero_pro` (installs into
`~/.roboscope/benchmarks/libero_pro` by default, or pass a directory with `build-runtime.sh <install-dir>`). The builder
verifies the `Zxy-MLlab/LIBERO-PRO` commit, all 320 perturbed BDDL and initial-state SHA-256 digests,
the CPython 3.11.18 conda lock, and `roboscope check`.

See the [LIBERO evaluation protocol](../../packages/roboscope-kit/LIBERO_EVALUATION_PROTOCOL.md#11-libero-pro)
for the frozen 16-suite `libero-pro-v1` scope, [`examples/starvla`](../../examples/starvla/README.md)
for the Qwen2.5-VL OFT Policy setup, and [`THROUGHPUT.md`](THROUGHPUT.md) for throughput measurements,
the zero-simulator Policy ceiling, and reproduction commands.

## Runtime defaults

[`benchmark-manifest.json`](benchmark-manifest.json) keeps `diagonal` Autotune as the default so the
runtime selects `(K, g)` for the host GPU, CPU quota, and RAM (`--concurrency K --replicas G` overrides;
`--cuda-mps` runs Policy replicas under a private CUDA MPS daemon). Two lossless, observation-preserving
options are enabled in `defaults` and can be toggled in `<install-dir>/benchmark-manifest.json`:

| Manifest key | Default | Behavior |
| --- | --- | --- |
| `policy_encoding` | `"msgpack"` | Negotiates MessagePack framing per Worker with automatic JSON fallback |
| `chunk_camera_rendering` | `true` | Skips unconsumed RGB sensor calls during the first `settle_steps - 1` settle steps and intermediate action-chunk steps, verified against `robosuite 1.4.0` without corruptors, filters, or delays; with `--videos`, a video holds the frames rendered for Policy requests |

All camera observations remain canonical `256 × 256` (`canonical_observations: true`).

## Profiling

On 2026-11-16 to 2026-11-18, `libero_goal_object` was profiled on one dedicated RTX 4090 (49,140 MiB
VRAM, 20-core CPU quota, 72 GiB RAM) with StarVLA `Qwen2.5-VL-OFT-LIBERO-4in1` (`bf16`, SDPA, chunk 8,
`OMP_NUM_THREADS=1`) using Nsight Systems 2026.5.1 (`cuda-sw,nvtx,opengl`) (Kit `0.8.0b70`–`0.8.0b72`):

- **Unconsumed RGB camera renders:** With an 8-action chunk horizon and 10 settle steps, 7 of every 8
  action steps and the first 9 settle steps discard rendered RGB arrays. `ChunkCameraGate` skips those
  unconsumed `sim.render` calls while preserving `robosuite 1.4.0` `Observable` sampling substeps
  (`−27.26 s`, `+10.1%` `steps/s` on `libero_goal_object` at `K=16, g=4 --cuda-mps`).
- **Policy framing:** Base64 JSON encoding/decoding of two `256 × 256 × 3` RGB arrays per chunk
  motivated enabling the Kit's negotiated MessagePack framing (`policy_encoding: "msgpack"`).

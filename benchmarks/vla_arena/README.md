# VLA-Arena runtime

Build the pinned Linux x86_64 simulator runtime with `roboscope build vla_arena` (installs into
`~/.roboscope/benchmarks/vla_arena` by default, or pass an explicit directory to
`build-runtime.sh <install-dir>`). The builder checks out `PKU-Alignment/VLA-Arena` (Apache-2.0) at
pinned commit `babe582ebffc82b979b77964a7e56417d02f63a4`, installs the isolated CPython 3.11.18 /
`robosuite==1.5.1` environment from the fully hashed `runtime-requirements.txt` (`--require-hashes`), checks
every protocol file of the checkout against `upstream-files.sha256`, and runs `roboscope check vla_arena`.
`roboscope check` and every evaluation Worker re-check those files, so an edited, added or missing BDDL file,
initial state or environment module stops the run.

See the [VLA-Arena evaluation protocol](../../packages/roboscope-kit/VLA_ARENA_EVALUATION_PROTOCOL.md)
for the frozen 11-suite / 170-task / 1,700-episode `vla-arena-v1` specification, safety-cost gating,
and aggregation rules.

## Runtime defaults

| Manifest key | Default | Behavior |
| --- | --- | --- |
| `episodes` | `10` | Episodes per `(suite, level, task_id)` using upstream `selection_mode="first"` |
| `seed` | `7` | Upstream evaluators' default `seed` (`set_seed_everywhere`, environment construction and reset retries) |
| `settle_steps` | `10` | Dummy settle steps (`[0, 0, 0, 0, 0, 0, -1]`) before Policy control |
| `safety_cost_threshold` | `10.0` | Maximum cumulative cost of a safe episode (upstream `cost <= 10`) |
| `safety_cost_gating` | `false` | Upstream `safety: false`: success is the environment's success; `true` also requires the cost threshold. The gated rate is reported as `safe_success_rate` either way |
| `policy_encoding` | `"msgpack"` | Negotiates MessagePack framing per Worker with JSON fallback |
| `chunk_camera_rendering` | `true` | Skips unconsumed RGB sensor calls during settle and action chunks via `ArenaChunkCameraGate` (verified against `robosuite==1.5.1`) |

## Public Baseline Policy Example

See [`examples/vla_arena_openvla_oft/`](../../examples/vla_arena_openvla_oft/README.md) for the runnable
OpenVLA-OFT `Policy`, SHA-256 checkpoint downloader (`VLA-Arena/openvla-7b-oft-finetuned-vla-arena`, MIT),
and native comparison script.

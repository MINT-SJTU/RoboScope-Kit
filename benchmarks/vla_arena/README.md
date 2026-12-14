# VLA-Arena runtime

Build the pinned Linux x86_64 simulator runtime with `roboscope build vla_arena` (installs into
`~/.roboscope/benchmarks/vla_arena` by default, or pass an explicit directory to
`build-runtime.sh <install-dir>`). The builder checks out `PKU-Alignment/VLA-Arena` (Apache-2.0) at
pinned commit `babe582ebffc82b979b77964a7e56417d02f63a4`, installs the isolated CPython 3.11.18 /
`robosuite==1.5.1` environment, and runs `roboscope check vla_arena`.

See the [VLA-Arena evaluation protocol](../../packages/roboscope-kit/VLA_ARENA_EVALUATION_PROTOCOL.md)
for the frozen 11-suite / 170-task / 1,700-episode `vla-arena-v1` specification, safety-cost gating,
and aggregation rules.

## Runtime defaults

| Manifest key | Default | Behavior |
| --- | --- | --- |
| `episodes` | `10` | Episodes per `(suite, level, task_id)` using upstream `selection_mode="first"` |
| `settle_steps` | `10` | Dummy settle steps (`[0, 0, 0, 0, 0, 0, -1]`) before Policy control |
| `safety_cost_threshold` | `10.0` | Maximum cumulative safety cost allowed on the 5 `safety_*` suites |
| `policy_encoding` | `"msgpack"` | Negotiates MessagePack framing per Worker with JSON fallback |
| `chunk_camera_rendering` | `true` | Skips unconsumed RGB sensor calls during settle and action chunks via `ArenaChunkCameraGate` (verified against `robosuite==1.5.1`) |

# Failed-episode reruns

Run `roboscope eval BENCHMARK SUITE --rerun-failed SOURCE --checkpoint PATH --policy POLICY`
with a fresh output directory. SOURCE is a completed run directory, its `result.json`, a parent containing
exactly one matching suite, or a `roboscope merge` output. Ordinary sources retain their manifest and
completed queue; merged sources use the `record_success` ledger written by merge. Incomplete, inconsistent,
unknown-record and overlapping-output sources are refused before the Policy loads. The source is read only.

The original task/episode selection and quick-test instruction semantics are preserved, including across
repeated reruns. Each benchmark factory maps failed record ids to canonical episode payloads:

| Granularity | Benchmarks | Reproducibility |
| --- | --- | --- |
| Episode | toy, CALVIN, robomimic, SimplerEnv, RoboTwin, RoboInF | Exact simulator episode selection |
| Episode | LIBERO, LIBERO-Plus, LIBERO-Pro, RLBench, RoboDojo | Warning: simulator process history can change observations |
| Vector group | ManiSkill | Keep the original protocol vector width, seeds, lane order and episode offsets |
| Task | MetaWorld, RoboCasa365 | Keep the source task's entire episode group and its sequential reset streams |
| Refused | RoboCasa GR-1 Tabletop | Unseeded `reset()` means a record id does not identify a scene; use `--tasks` |

RLBench reruns use independent `{"task": t, "episodes": [i]}` work items even for a formal source.
RoboDojo sends the failed `layout_ids` explicitly; process history changes the first frame. A grouped rerun
can execute previously successful records along with failures. The scoped adapter scores only executed
tasks/cases and ManiSkill prepares assets and checks cameras only for executed profiles.

`selection` in `result.json` records `failed_record_ids`, `executed_record_ids`, `granularity`,
`work_items`, `source_run`, `source_kind` (`run` or `merge`) and `source_workload`. Its episode count
is the number actually executed, including passed group members. Reruns are always partial and non-formal;
full-suite/formal-selection markers are false. A complete source with no failures produces a reusable
zero-episode result with `"record_success": {}`, without starting the Policy or requiring a GPU.

Concurrency uses explicit K/g first, then manifest defaults, then this host's cached full-evaluation K/g,
and finally 1/1. K is capped to the selected item count and g to K. Cache reads can be disabled with
`--run-cache off`; reruns never write or invalidate the normal evaluation cache and never autotune.
`--tasks`, `--episodes`, `--quick-test`, sharding, profiling, explicit autotune and cache refresh cannot
be combined with `--rerun-failed`.

Reproducing an outcome also requires the same Policy, checkpoint, inference settings and deterministic
Policy RNG handling. An exact simulator selection does not make an arbitrary stochastic Policy deterministic.

## GPU acceptance evidence

On 2026-12-04, an RTX 4090 (48 GiB) ran StarVLA Qwen3-VL-OFT-RoboTwin2-All step 140000 on three
RoboTwin `demo_randomized` tasks, five episodes each. The source completed 15 episodes (13 successes,
two failures). The same Policy, checkpoint and inference configuration reran exactly those two failures;
both `success` and `steps` matched (700 and 1200 steps). All 70 source artifacts retained their hashes.

- [Source result summary](evidence/failed-reruns/robotwin-source-result.json)
- [Rerun result summary](evidence/failed-reruns/robotwin-rerun-result.json)
- [Commands, checkpoint digest and per-record agreement](evidence/failed-reruns/robotwin-agreement.json)

ManiSkill's vector-group behavior is covered by regression tests; the real GPU acceptance used the
already installed RoboTwin runtime.

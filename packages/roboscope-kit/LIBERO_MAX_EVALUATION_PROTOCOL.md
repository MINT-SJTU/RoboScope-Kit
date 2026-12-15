# LIBERO-Max Evaluation Protocol (`libero-max-v1`)

This document specifies the frozen `libero-max-v1` paired dynamic robustness protocol implemented by
RoboScope Kit for [liberomax/LIBERO-MAX](https://github.com/liberomax/LIBERO-MAX). The Kit runs upstream's own
episode, intervention, pairing and validity code; it supplies only the Policy connection, the workload
scheduling and the aggregation over Workers.

## 1. Upstream provenance and license note

| Component | Source | Pin | License |
| --- | --- | --- | --- |
| Benchmark manifests, event runtime, pair classifier | `https://github.com/liberomax/LIBERO-MAX` | `01625e290b1aa07511bdc820781e635e851353cc` | **No `LICENSE` file (as of `90536fe4`)** |
| `plus` substrate (70% of cases) | `sylvestf/LIBERO-plus` via `roboscope build libero_plus` | `4976dc30028e805ff8094b55501d532c48fec182` | Upstream LIBERO-plus |
| `pro` substrate source (30% of cases) | `Zxy-MLlab/LIBERO-PRO`, branch `codex/pr1-bddl-robustness` | `2b910b5b5f53016bef9907632f6f840f1ce2229c` | Upstream LIBERO-PRO |
| `pro` task files | Hugging Face dataset `zhouxueyang/LIBERO-Pro` (`bddl_files/`, `init_files/`) | `c86fc3b8293185a6f373677018ff3e37f8391602` | CC-BY-4.0 |
| `pro` interpreter | the Kit's `libero_pro` runtime (`roboscope build libero_pro`) | see `benchmarks/libero_pro/` | — |

> **Acceptance §0 notice:** Upstream `liberomax/LIBERO-MAX` is publicly downloadable without manual
> approval, and all manifests and event triggers are public, but the upstream repository does not
> currently include a `LICENSE` file (commits after `01625e29` up to `90536fe4` only update
> `README.md` and figures; both frozen track SHA-256 digests are identical). Maintainer approval or
> an upstream license addition is required before final acceptance.

The substrate revisions are the ones LIBERO-MAX's release gate used: LIBERO-plus from
`docs/RUNTIME_INTEGRATION.md`, LIBERO-PRO from `benchmark/max8000/pro_source_lock.json`
(`pro_runtime_revision_tested`). LIBERO-PRO `2b910b5b` is `master` (`eafdb809`) plus one commit that adds the
BDDL-driven perturbation runtime (`envs/perturbation_config.py`, `envs/robustness_perturbations.py`) the PRO
cases need, so the build checks it out next to the Kit's `libero_pro` runtime and uses only that runtime's
interpreter. Both substrates run on the Kit's interpreters (robosuite 1.4.0, MuJoCo 3.2.3); upstream's
reference runtime used MuJoCo 3.2.6. Record this difference in any native comparison.

### Drift gates

- **Upstream files.** `benchmarks/libero_max/upstream-files.sha256` lists the SHA-256 of all 29 upstream
  files the evaluation runs or depends on at the pinned commit: both track manifests and their release
  metadata (including `pro_source_lock.json`), the JSON schemas, the `libero_max` package, the LIBERO
  source overlay, `scripts/setup_libero_pro_substrate.py`, and the pair classifier
  (`scripts/summarize_cosmos_paired_smoke.py`) and validity rules (`scripts/aggregate_cosmos_benchmark.py`)
  the Worker loads. The list itself has SHA-256
  `14d27e50425c2ddcc8b8a35824fe1b0fd81c8a2d4bbf40c5e7f8dc34f24061a8`.
- **PRO task files.** `benchmarks/libero_max/pro-files.sha256` lists the SHA-256 of all 670 BDDL and
  initial-state files of the dataset revision (every file a PRO case references is among them); the list
  has SHA-256 `d2d0edf7aaa198435a6b758bc970393e62e2144613d404e688a264c99f9dcf2d`.
- **Where they are checked.** The build refuses a LIBERO-MAX, LIBERO-PRO or LIBERO-plus checkout at another
  commit or with edited tracked files, and any downloaded file whose SHA-256 differs. `roboscope check` and
  every Worker verify both lists and refuse a missing, changed or unlisted file; `roboscope check` also
  requires both substrate checkouts at the revisions above and that each substrate interpreter imports
  `libero` from its pinned tree and every upstream module the Worker runs.
- **Pins in the repository.** `tests/test_libero_max.py` fails when the commit, track digests, checksum-list
  digests, substrate and dataset revisions, events, horizons, warmup or default query interval differ
  between `protocol.py`, the manifest, the build script, `suite_sizes.py` and these documents, and when the
  Worker imports an upstream module or script that is not in the pinned list.

## 2. Frozen tracks (`max8000` and `lite`)

| Suite (track) | Manifest path | Paired cases | SHA-256 | Source split (`plus` / `pro`) | Event quota (8 events) |
| --- | --- | --- | --- | --- | --- |
| `max8000` | `benchmark/max8000/libero_max_8000.json` | 8,000 | `d26c38517b08709645a44b7fcf572f47eca056f7d01f1a7f5555dacf159dd1ed` | 5,600 / 2,400 (70% / 30%) | 1,000 per event |
| `lite` | `benchmark/lite/libero_max_lite.json` | 800 | `0f2b7fc879e91f1ab85156f005adbb708c68966c631603f179f8153f4f2e22f7` | 560 / 240 (70% / 30%) | 100 per event |

Each track spans **4 base LIBERO suites** (`libero_spatial`, `libero_object`, `libero_goal`,
`libero_10`) and **8 mid-execution dynamic intervention events**:
`target_relocation`, `receptacle_relocation`, `camera_shift`, `sensor_noise_onset`,
`illumination_switch`, `visual_theme_switch`, `distractor_burst`, and `obstacle_insertion`.
Every case carries its `task_index`, `init_state_index`, `policy_seed` (195 in both frozen tracks) and
scenario; PRO cases also carry their `substrate_variant` file paths.

## 3. Horizons, query cadence, observations, and actions

| Base suite | Max policy steps | Warmup steps |
| --- | --- | --- |
| `libero_spatial` | 220 | 10 |
| `libero_object` | 280 | 10 |
| `libero_goal` | 300 | 10 |
| `libero_10` | 520 | 10 |

- **Query interval.** The Policy is queried every `query_interval` policy steps and its first
  `query_interval` actions are executed open loop; a chunk shorter than that is an error. The default is the
  frozen manifests' `protocol.query_interval = 16`. Upstream runs each model at its native open-loop length
  (for example X-VLA at 30), so set `defaults.query_interval` in the runtime manifest to the Policy's native
  length; every record carries the value used and the aggregate refuses mixed values.
- **Warmup.** Ten dummy actions `[0, 0, 0, 0, 0, 0, -1]` after the frozen initial state is restored. With
  `libero.absolute-eef-v1`, the controller switches to absolute targets only after warmup.
- **Seeding.** Each arm's environment is created and reset with the case's `policy_seed`. The Policy receives
  `policy_seed` and `query_interval` in `EpisodeContext.metadata`; a sampling Policy should seed each query
  with `policy_seed + observation.step`, as upstream's reference adapters do, for a native comparison.
- **Observations (`Observation.features`).** `images.primary` (`agentview_image`) and `images.wrist`
  (`robot0_eye_in_hand_image`), both rendered at one square resolution (256×256 by default; a negotiated
  size applies to both cameras) and rotated 180 degrees to upright, as the Kit's LIBERO worker delivers them, `state.proprioception` 16-D float32 `[eef_pos, eef_quat, gripper_qpos,
  joint_pos]`, and `language.instruction`.
- **Actions (`ActionSpec`).** `libero.delta-eef-v1` (default) or `libero.absolute-eef-v1` (7-D).

## 4. Paired Base/Dynamic execution

Each case runs in a persistent child process of its own substrate (the LIBERO-plus or LIBERO-PRO interpreter,
with upstream's `scripts/libero_source_overlay` resolving `libero` to the pinned source tree and
`LIBERO_CONFIG_PATH` pointing at that substrate's paths), exactly as upstream's shard runners do:

1. `load_case_task` loads the task and initial states (PRO cases from the pinned dataset files).
2. For each arm, `create_libero_env_with_retry` builds a fresh environment with the case's `policy_seed`,
   `wrap_case_env` applies the PRO perturbations, and `CosmosInterventionEnv` restores `init_state_index`,
   runs the warmup, detects the trigger, applies the change in the intervention arm, and writes the trace.
3. **Control (Base) arm:** the Policy is queried every `query_interval` steps.
4. **Intervention (Dynamic) arm:** the control arm's recorded action chunks are replayed exactly until the
   change is applied; after it, the Policy is queried.
5. **Validity:** upstream's `classify_persistent_pair` and the official aggregator's terminal trace rules,
   with render initialization QA required, check the pair (identical initial state, query interval, no
   control-arm event, exactly one intervention event, identical pre-change action chunks). Only
   `trigger_unreached` and `response_query_unreached` remain valid outcomes and stay in the denominator; any
   other reason fails the work item.

Per case, the Worker keeps upstream's `scenario.json`, `control/trace.jsonl`, `intervention/trace.jsonl`,
`paired_summary.json` (when the trigger was reached) and `status.json` under its state directory.

## 5. Complete-denominator aggregation and shard reduction

All reported metrics use the full track denominator (`8,000` for `max8000`, `800` for `lite`),
including valid untriggered cases:

- `base_sr`: fraction of cases where `control_success == true`.
- `dynamic_sr`: fraction of cases where `intervention_success == true`.
- `sr_drop_pp`: `(dynamic_sr - base_sr) * 100`.
- `conditional_regression_rate`: `P(not intervention_success | control_success)`.
- `trigger_rate` and `response_query_rate`.
- Stratified tables `by_event` (8 events), `by_suite` (4 base suites), and `by_source` (`plus` vs
  `pro`).

Sharded multi-GPU evaluations emit additive `(source, task_suite_name, change_type)` partial count
cells via `aggregate_partial` and reduce losslessly via `shard_reduce._merge_libero_max_results`.

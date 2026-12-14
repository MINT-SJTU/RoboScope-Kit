# LIBERO-Max Evaluation Protocol (`libero-max-v1`)

This document specifies the frozen `libero-max-v1` paired dynamic robustness protocol implemented by
RoboScope Kit for [liberomax/LIBERO-MAX](https://github.com/liberomax/LIBERO-MAX).

## 1. Upstream provenance and license note

| Component | Source | Pin | License |
| --- | --- | --- | --- |
| Benchmark manifests & event logic | `https://github.com/liberomax/LIBERO-MAX` | `01625e290b1aa07511bdc820781e635e851353cc` | **Unlicensed upstream (no `LICENSE` file as of `90536fe4`)** |
| `plus` substrate (70% of cases) | `roboscope build libero_plus` | See `benchmarks/libero_plus/` | Upstream LIBERO-Plus |
| `pro` substrate (30% of cases) | `roboscope build libero_pro` | See `benchmarks/libero_pro/` | Upstream LIBERO-Pro |

> **Acceptance §0 notice:** Upstream `liberomax/LIBERO-MAX` is publicly downloadable without manual
> approval, and all manifests and event triggers are public, but the upstream repository does not
> currently include a `LICENSE` file (commits after `01625e29` up to `90536fe4` only update
> `README.md` and figures; both frozen track SHA-256 digests are identical). Maintainer approval or
> an upstream license addition is required before final acceptance.

## 2. Frozen tracks (`max8000` and `lite`)

| Suite (track) | Manifest path | Paired cases | SHA-256 | Source split (`plus` / `pro`) | Event quota (8 events) |
| --- | --- | --- | --- | --- | --- |
| `max8000` | `benchmark/max8000/libero_max_8000.json` | 8,000 | `d26c38517b08709645a44b7fcf572f47eca056f7d01f1a7f5555dacf159dd1ed` | 5,600 / 2,400 (70% / 30%) | 1,000 per event |
| `lite` | `benchmark/lite/libero_max_lite.json` | 800 | `0f2b7fc879e91f1ab85156f005adbb708c68966c631603f179f8153f4f2e22f7` | 560 / 240 (70% / 30%) | 100 per event |

Each track spans **4 base LIBERO suites** (`libero_spatial`, `libero_object`, `libero_goal`,
`libero_10`) and **8 mid-execution dynamic intervention events**:
`target_relocation`, `receptacle_relocation`, `camera_shift`, `sensor_noise_onset`,
`illumination_switch`, `visual_theme_switch`, `distractor_burst`, and `obstacle_insertion`.

## 3. Horizons, query cadence, observations, and actions

| Base suite | Max policy steps | Native query interval | Settle steps |
| --- | --- | --- | --- |
| `libero_spatial` | 220 | 9 | 10 |
| `libero_object` | 280 | 15 | 10 |
| `libero_goal` | 300 | 13 | 10 |
| `libero_10` | 520 | 11 | 10 |

- **Observations (`Observation.features`):** Identical to LIBERO (`images.primary` 256×256 RGB,
  `images.wrist` 256×256 RGB, `state.proprioception` 16-D float32, `language.instruction` string).
- **Actions (`ActionSpec`):** `libero.delta-eef-v1` (default) or `libero.absolute-eef-v1` (7-D).

## 4. Paired Base/Dynamic execution and pre-event audit

Every case executes two strictly paired arms inside the case's substrate runtime (`plus` or `pro`,
kept process-isolated to prevent package cross-contamination):

1. **Control (Base) arm:** Static rollout from the frozen initial state and policy seed (`0`
   intervention events).
2. **Intervention (Dynamic) arm:** Identical start state, seed, and actions up to the event trigger
   step, followed by applying the frozen dynamic event mid-rollout.
3. **Paired audit invariant:** Pre-event executed actions and query digests must match bit-for-bit
   between `control` and `intervention` (`paired_audit_passed == true`). Cases where the trigger
   condition is never reached remain valid in the full denominator (`trigger_reached = false`,
   identical trajectory lengths).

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

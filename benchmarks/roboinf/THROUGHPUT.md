# RoboInF throughput

## Paired throughput, November 30, 2026

One A100-SXM4-80GB, driver 570.133.20, 72 logical Intel Xeon CPUs at 2.90 GHz.
Round 1, eight fixed tasks each in `test` and `test_random`, three consecutive A/B/C/D
blocks (192 episodes). Each repeat runs the domains serially. Time is the sum of the
two Kit `phase_timings.evaluation_s` values, excluding model loading and preparation.
Throughput is 16 episodes divided by that time. Brackets show min and max across
three repeats. Board memory includes the external model and simulators, sampled every 200 ms.

| Arm | Configuration | Evaluation s, median [range] | Episodes/h, median [range] | Peak MiB, max |
| --- | --- | ---: | ---: | ---: |
| A | `main`, replay, K1/g1, batch 1 | 3596.54 [3580.75, 3610.16] | 16.02 [15.95, 16.09] | 12505 |
| B | live scoring, same order and K1/g1 | 2006.58 [1978.94, 2044.08] | 28.71 [28.18, 29.11] | 12505 |
| C | live, shared GR00T, K4/g1, longest first, joint simulator optimizations, batch 1 | 477.43 [470.66, 483.23] | 120.65 [119.20, 122.38] | 21640 |
| D | C with opportunistic fast batching, limit 2 (experimental only) | 476.57 [468.97, 487.86] | 120.86 [118.07, 122.82] | 21898 |

B reduced median evaluation time by 44.2% against A. C reduced it by another 76.2%
against B: **7.53x A's throughput**, for this sample, not a full-suite extrapolation.
C keeps one process, engine and renderer per worker, constructs a fresh scene per
case, skips expert cuRobo warmup and does not render the unread front camera. These
savings, shared weights and dispatch order were measured **together**, not separately.
No early success exit: all prescribed actions and 250 passive steps still run.

All **144/144** A/B/C episodes matched the released Kit/native reference predictions
byte for byte, action counts, TR and JR (4 TR, 3 JR per 16). The 48 D predictions
all changed, with no action-count changes. Against C, D changed TR/JR in **1/1,
2/2 and 2/1** cases in repeats 1, 2 and 3. The actual server call histograms
(size 1, size 2) were (326, 67), (298, 81), (312, 74): 444/1380 observations
ran in real pairs. D's 0.86 s median advantage (0.18%) is smaller than run-to-run
spread and reverses in repeat 3. **The Kit GR00T example does not ship batching.**
Shared-model concurrency and the live checker remain active at batch size 1.

On **one saved random Place Bottle observation**, the actual primary diffusion
noise had the same SHA-256 in all six diagnostic forwards. Against its singleton,
a batch with an identical copy changed the 12 joint targets by a mean absolute
0.000869 rad over the first 20 actions. Giving its peer a longer prompt added
30 left-padding positions and raised the error to 0.002370 rad. With
`strict_vl_padding_mask=true` and its own masked singleton control, the latter
error was 0.000705 rad. This supports both a batch-shape numerical effect and
padding sensitivity here, not a universal attribution. The measured checkpoint
configuration was not changed.

[Raw results, commands, evidence and CPU verifier](https://github.com/GuoCalix/RoboScope-Kit/tree/00c2f4c6b09493032f346479e2586a4500b86196/reports/roboinf-review-192).
A was timed at `9e8a60f`, B at `6b624c3` with the release-order-only patch,
and C/D at `fd0d35e`. The delivery branch then removed D, removed ablation
switches and reconciled the new CLI; the table describes the measured commits.

## Agreement on the merged code, November 30, 2026

The same GPU, `e1cd6d1`, K4/g1, strict, batch size 1: rounds 1-4 of the published sample, 32 cases in each
domain, one evaluation per domain. All **64/64** episodes matched the released Kit and native records on
prediction bytes, action hash and count, TR and JR (`test`: 8 TR, 3 JR; `test_random`: 7 TR, 6 JR).

Each simulator process ran 7-9 cases, 56 of the 64 in a reused process. They cover every task except
`stack_blocks`, whose four cases per domain each opened a process. Process RSS was 2,986-2,999 MiB after the first
case and at most 3,333 MiB (case 6). Board memory had a median of 21,448 MiB in both halves of each run and
a peak of 21,672 MiB. A full domain runs about 215 cases per process at K4, which is not measured.
[Per-case records, memory traces and verifier](https://github.com/GuoCalix/RoboScope-Kit/tree/4c652610a59d477efa8a9cc43516a5bf36641420/reports/roboinf-review-64).

## Earlier single-episode measurements

Measured on November 29, 2026 on one NVIDIA A100-SXM4-80GB (driver 570.133.20, 72
logical Intel Xeon CPUs at 2.90 GHz), with the simulator and GR00T N1.7 C2C 30K on the
same GPU. Unless noted, K=1/g=1, batch size 1, no MPS and no run cache. Simulator: Python 3.10.20,
SAPIEN 3.0.0b1, torch 2.4.1. Model: Python 3.12.13, torch 2.8.0+cu128, FlashAttention 2.8.3.

The timed case is round 1 `test_random` Place Bottle: 400 actions and 250 passive physics steps.
Every timed run wrote the published prediction bytes and the published judgments.

## Scoring in the rollout

| Measurement | Replay judge (s) | Live scoring (s) | Median change |
| --- | ---: | ---: | ---: |
| Time to the first bound judgment, arms alternated | 173.23, 172.76, 177.37 | 92.48, 91.72, 93.45 | 173.23 → 92.48 |
| Complete scored worker, separate sessions | 179.06, 175.84, 176.24 | 95.77, 91.15, 91.74 | 176.24 → 91.74 |

The first row compares Kit `596b5ba` with `57da197`, whose live arm also ran the replay
judge outside the timer. The second row compares the replay worker at `596b5ba` with the
live worker published at `acafebc7`, in separate sessions on the same GPU. Both rows time
one case, so they give single-episode latency, not a suite throughput comparison.

## Where the time went before this change

| Wall time (s), one profiled run | Policy rollout | Public replay |
| --- | ---: | ---: |
| Process body, including imports | 95.25 | 98.07 |
| Construct the simulator episode, with four CuRobo warmups | 54.41 | 56.30 |
| 20 camera and state observations | 16.00 | 15.51 |
| 400 joint actions | 21.31 | 25.70 |
| 20 policy calls | 3.07 | none |

The replay process is the second simulator that live scoring removes.

## Agreement with the replay judge and the published runs

- **Live scoring and replay:** zero TR or JR disagreements over 861 archived `test` cases
  (175 TR, 54 JR), 32 archived `test_random` cases and 8 fresh `test_random` rollouts.
- **Shared GR00T endpoint, K=4/g=1, batch size 1:** all 80 fresh runs (five rounds, eight
  tasks, both domains) matched both published Kit and native records on prediction bytes,
  actions, TR and JR.
- **Batch size 2:** on Place Bottle and Orient Fan in both domains, Kit and native matched
  each other at the same batch size and order. All four differ from the batch-size-1 runs from the
  first action, and `test_random` Place Bottle changes from TR/JR `0/0` to `1/1`. Use batch size 1
  when comparing with the published predictions.

The per-case records, timers, scripts and commands behind these numbers are in the pull request
at [`acafebc`](https://github.com/MINT-SJTU/RoboScope-Kit/tree/acafebc790ceeb9d369ce9a483abf068d43bc39e/benchmarks/roboinf)
(`THROUGHPUT.md`, `SHADOW.md` and `performance/`).

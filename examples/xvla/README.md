# X-VLA Policy example

A `roboscope-kit` `Policy` that runs the public X-VLA-0.9B checkpoints ([2toINF/X-VLA](https://github.com/2toINF/X-VLA),
arXiv:2510.10274) on five benchmarks: calvin, libero, libero_plus, libero_max, and robotwin. It shows how to write a
stateful Policy and multi-benchmark action contracts. The X-VLA entries on public leaderboards are results recorded by the upstream paper and the community.

## Validation scope and research reference (2026-08-15)

| Benchmark | X-VLA checkpoint used by the demo | Upstream paper/community metric (research reference) | Notes |
|---|---|---|---|
| calvin (task_ABC_D) | `X-VLA-Calvin-ABC_D` | avg_len **4.43** | Community metric available for comparison |
| libero (4 suites) | `X-VLA-Libero` | 98.2/98.6/97.8/97.6, mean **98.1** | Not directly comparable: measured with 800-step (900 on `libero_10`) episodes, the kit uses 220-520 |
| libero_plus (4 suites) | `X-VLA-Libero` | No entry | Reported as is; no community reference |
| libero_max (max8000/lite) | `X-VLA-Libero` | No entry | Validated on `lite` (800 pairs); `query_interval` negotiated automatically from the 30-step chunk |
| robotwin (demo_clean/demo_randomized) | `X-VLA-RoboTwin2` | easy **70.0** / hard **39.0** | Directly comparable when the benchmark protocol matches |
| robocasa (tabletop) | — | No entry | **N/A**: the public X-VLA assets cover only the other benchmarks in this table |

Kit results on LIBERO (2026-11-14, commit `6125783`, one A800, K6/g1, native loop, the suites' 220-520-step
horizons, 500 episodes per suite):

| Suite | Kit success | Evaluation wall clock | Upstream (800/900 steps) |
|---|--:|--:|--:|
| `libero_10` | 96.6 | 912 s | 97.6 |
| `libero_spatial` | 97.8 | 555 s | 98.2 |
| `libero_object` | 98.0 | 511 s | 98.6 |
| `libero_goal` | 96.4 | 457 s | 97.8 |

With `libero_10`'s horizon raised to X-VLA's 900 steps as a diagnostic, the same commit scores 97.0; only 2 of
its 485 successes needed more than 520 steps. X-VLA's flow-matching noise is not seeded per episode, so repeated
runs differ by up to about 2 points per suite.

The RoboTwin research reference numbers come from the leaderboard settings results table at the pinned
upstream X-VLA commit
[`bcc5152`](https://github.com/2toINF/X-VLA/blob/bcc515295e9286394db607e9fe673b41f25df627/evaluation/robotwin-2.0/README.md).
RoboScope Kit results are directly comparable when the benchmark protocol and cache provenance
match.

## Setup

The example directory and each environment can live anywhere. The Policy reads the upstream code and weights from
`XVLA_ROOT` (by default this example directory, that is, the directory containing `xvla_demo_policy.py`):

- `$XVLA_ROOT/X-VLA`: a checkout of the upstream open-source repository [2toINF/X-VLA](https://github.com/2toINF/X-VLA)
- `$XVLA_ROOT/checkpoints/{calvin,libero,robotwin}`: the `X-VLA-Calvin-ABC_D`,
  `X-VLA-Libero`, and `X-VLA-RoboTwin2` weights downloaded from Hugging Face
- A Python environment (called `xvla` below): python 3.11 + torch 2.1.2 cu121 + transformers 4.51.3 + X-VLA
  requirements + `sapien==3.0.0b1` + `mplib==0.2.1`, with `roboscope-kit` installed

The Policy loads weights only from `$XVLA_ROOT/checkpoints/<benchmark>` and ignores `SessionContext.checkpoint_path`;
pass the same directory to `--checkpoint` during evaluation so the result records match the weights actually used.

Build each benchmark's simulation environment with `benchmarks/<benchmark>/build-runtime.sh <install-dir>`, and pass the
install directory to `--runtime`. The RoboTwin Policy also reads RoboTwin's robot configuration,
so before running, set `ROBOTWIN_RUNTIME_ROOT` to the RoboTwin checkout in that install (the directory that
`runtime.benchmark_root` points to in its `benchmark-manifest.json`).

## Running evaluations

Use a new or empty `--output-dir` for each quick test, self-test, or evaluation. Only directories
containing `errors.jsonl` alone can be retried in place. Existing run artifacts are preserved, not resumed.
Keep shell and scheduler logs outside the output directory.

Run the benchmark CLI with the `xvla` environment active and in the X-VLA checkout: the Policy runs with the environment's
Python and starts in the current directory. For example LIBERO-10:

```bash
export XVLA_ROOT=/path/to/RoboScope-Kit/examples/xvla   # defaults to this directory for the Policy
cd "$XVLA_ROOT/X-VLA"
roboscope eval libero libero_10 \
    --checkpoint "$XVLA_ROOT/checkpoints/libero" \
    --runtime /path/to/libero-install \
    --policy "$XVLA_ROOT/xvla_demo_policy.py" \
    --output-dir "$OLDPWD/runs/xvla/libero_10"
```

RoboTwin, in the same directory, additionally sets `ROBOTWIN_RUNTIME_ROOT`:

```bash
export ROBOTWIN_RUNTIME_ROOT=/path/to/robotwin-install/RoboTwin
roboscope eval robotwin demo_clean \
    --checkpoint "$XVLA_ROOT/checkpoints/robotwin" \
    --runtime /path/to/robotwin-install \
    --policy "$XVLA_ROOT/xvla_demo_policy.py" \
    --output-dir "$OLDPWD/runs/xvla/demo_clean"
```

calvin, libero_plus and libero_max work the same way (libero_plus and libero_max use `checkpoints/libero`;
libero_max negotiates `query_interval=30` automatically from X-VLA's declared chunk length). Add `--quick-test` for a bounded smoke run;
`--concurrency K --replicas G` pins K/g, otherwise Autotune selects them. Results are written to `--output-dir` (`result.json`,
`progress.json`, `events.jsonl`, `errors.jsonl`, `autotune/selection.json`, and so on).

## Adaptation notes (2026-08-15, strict port of the community recipe, no tuning)

- **libero / libero_plus / libero_max**: matches libero_client.py verbatim: absolute EE actions
  `[pos3, axis-angle3, grip±1]`, 30-step chunks, proprio tracking (real state on the first frame → target at chunk end),
  domain_id=3, steps=10. Proprio rotation uses the **site frame** (= the controller's ee_ori_mat; the observation
  `robot0_eef_quat` is the body frame in xyzw, offset by a constant 90° z rotation, `_libero_site_rotmat`).
  The Policy declares `libero.absolute-eef-v1`, so the LIBERO worker switches the OSC controllers to absolute
  targets (`use_delta=False`) after the settle steps, as the recipe does. Episodes keep the benchmark's suite
  horizons (220 to 520 policy steps, the convention of OpenVLA's `run_libero_eval.py` that every Policy is
  scored under), while X-VLA's client runs 800 steps (900 on `libero_10`), so its published LIBERO scores and
  the kit's are not directly comparable.
- **calvin**: matches calvin_client.py: absolute `(pos, quat_xyzw, grip)` tuples,
  the first 20 rows of the model chunk, domain_id=2, gripper threshold 0.8. The RoboScope Kit calvin spec is a 7-D
  relative action, so this Policy declares
  `calvin.absolute-compact-quat-v1` through `PolicyCapabilities`; the benchmark adapter picks the absolute
  semantics based on the negotiated contract. The adapter first normalizes the unit quat to `w>=0`, then encodes the 3-D xyz; the worker keeps the xyz
  values as is and rebuilds a non-negative w from the unit constraint (tolerating only slight overshoot caused by floating-point error), so the env receives an absolute action
  equivalent to the recipe's.
- **robotwin**: X-VLA is an EE policy (16-D pos+quat+grip), while the RoboScope Kit RoboTwin spec is 14-D
  qpos. This Policy declares `robotwin.ee-compact-quat-v1` through `PolicyCapabilities`,
  and the benchmark adapter picks the EE execution path based on the negotiated contract; the adapter encodes each arm's action as
  `[pos3, canonical quat_xyz3, grip]`, and the launcher rebuilds the full 16-D action and calls the native
  `take_action(..., action_type="ee")`. For the first chunk, proprio uses SAPIEN FK to recover the real
  endpose; later chunks follow the recipe and use the last target pose of the previous chunk, updating the gripper from the current real joints.
  The seed cache still only skips the expert `play_once`, and EE execution keeps the native
  `CuroboPlanner`. StarVLA explicitly declares the qpos contract.
- robocasa declares no capability (X-VLA has no RoboCasa GR-1 Tabletop weights; see the scope table).

## Real-run validation

- `--quick-test` and other preflights are for bounded smoke runs; full suites provide evidence for comparison with research metrics.
- A full evaluation runs the complete suite defined by the benchmark manifest. `--episodes 1` only reduces the number of episodes per task
  and does not turn the suite into a small sample; for example, LIBERO+ still expands to 10030 variants.
- Pass criteria: CLI exit code 0, `result.json` generated under `--output-dir`, and no terminal failure in `errors.jsonl`
- Metrics are compared with the upstream paper/community X-VLA entries under the same protocol

## LIBERO-Pro2.0

[`xvla_lerobot_policy.py`](xvla_lerobot_policy.py) runs `lerobot/xvla-libero` with LeRobot's X-VLA, the model path
of LIBERO-Pro2.0's reference xVLA runner, on `libero_pro_2` (absolute end-effector actions, 30-action chunks, noise
seeded per episode). Its environment is Python 3.12 with `lerobot[xvla]==0.6.1` (the last release whose LIBERO
processor takes the runner's `robot_state` input) and `roboscope-kit`.

> [!WARNING]
> Install the SDK from this checkout in the Policy environment. Do not use a `roboscope-kit` release
> without the persistent Policy thread fix (#317). `roboscope eval` keeps using the SDK already installed
> in the Policy environment, so an older release can repeat CUDA setup on every `act` call.

```bash
hf download lerobot/xvla-libero --revision 12e8783e996944f5c97e490d37d4c145484ed70a --local-dir ckpt/xvla-libero
hf download facebook/bart-large --revision cb48c1365bd826bd521f650dc2e0940aee54720c \
    --include "*.json" "merges.txt" --local-dir ckpt/bart-large
export XVLA_LEROBOT_MODEL=$PWD/ckpt/xvla-libero XVLA_LEROBOT_TOKENIZER=$PWD/ckpt/bart-large
roboscope eval libero_pro_2 --checkpoint ckpt/xvla-libero --runtime <libero_pro_2 install> \
    --policy "OMP_NUM_THREADS=2 python examples/xvla/xvla_lerobot_policy.py"
```

`model.safetensors` at that revision has SHA-256 `2a0e2944…49ab`. [`libero_pro_2/`](libero_pro_2) runs the same
model through upstream's own evaluator (its service and `scripts/run_policy.py`, with
[`native_adapter.py`](libero_pro_2/native_adapter.py)) and pairs the two runs episode by episode with
[`compare_native.py`](libero_pro_2/compare_native.py); the results are in the
[protocol](https://github.com/MINT-SJTU/RoboScope-Kit/blob/main/packages/roboscope-kit/LIBERO_EVALUATION_PROTOCOL.md#12-libero-pro20).

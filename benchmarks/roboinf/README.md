# RoboInF: `test` and `test_random`

The Kit runs all eight simulated [RoboInF](https://github.com/SJTU-DeepVisionLab/RoboInF)
tasks with **absolute joint14 actions**. `test` (clear) and `test_random` use
the same 861 cases and 115 scenes. Only the randomized domain applies the
released per-scene textures and lighting. Val, training and EEF are out of scope.

## What was verified

**160 real GR00T rollouts.** Kit [`bbd0d3f`](https://github.com/MINT-SJTU/RoboScope-Kit/commit/bbd0d3f8cfe407dab40a28ef562e3ed72f0077f0)
and the [released native runner at `af9d8d5`](https://github.com/SJTU-DeepVisionLab/RoboInF/tree/af9d8d5)
each ran four [frozen cases per task](review-sample-v1.json) in both domains,
then repeated the first round with fresh simulators and model servers.
All **80/80 Kit/native pairs** and **32/32 within-path repeats** agreed on
every executed action, task success (TR) and joint task/instruction success (JR).

| Domain | Distinct cases per runner | TR (Kit = native) | JR (Kit = native) |
| --- | ---: | ---: | ---: |
| `test` | 32 | 8/32 | 3/32 |
| `test_random` | 32 | 7/32 | 6/32 |

These are sample results, not new full-suite scores. The [records and predictions](https://github.com/SJTU-DeepVisionLab/RoboInF/tree/fd4b824dd19ab5a8c1cf3f5a00a76578e0ce445e/reports/groot-kit-native-review)
and [reproduction instructions](https://github.com/SJTU-DeepVisionLab/RoboInF/blob/d1ba22c3ead3bd0818ae3add3f857f08178f8e9c/reports/groot-kit-native-review/reproduce.md)
identify the GR00T N1.7 C2C 30K SFT weights, model environment and commands.

**861 historical clear predictions.** The [public physics judge](https://github.com/SJTU-DeepVisionLab/RoboInF/blob/ca694f8/docs/physics-checker.md)
replayed the actions recorded at Kit `1dfce0b`. All 861 prediction hashes
and both judgments matched the historical records: **0 TR and 0 JR disagreements**
(175 TR, 54 JR). Place Bottle included 28 successes. All 104 Orient Fan cases
failed, so this replay provides no positive-case evidence for Orient Fan.
This checks the judge on recorded actions, not the model on 861 fresh rollouts.
[Predictions, receipts and offline verifier](https://github.com/SJTU-DeepVisionLab/RoboInF/tree/775d60ae22e604474dcd6f3091c5f5e94d8ce78e/reports/groot-clear-861/public-replay).

A [maintainer independently built `bbd0d3f` in an empty directory](https://github.com/MINT-SJTU/RoboScope-Kit/pull/217#pullrequestreview-6102535125)
on an RTX 4090D, self-tested both domains, checked 80 sample judgments, and
physically replayed 56 historical cases. All 16 fresh first-round predictions
were byte-identical **between their Kit and native paths**. Judgments agreed
with the table; actions were not byte-identical across the two machines.

## Build and self-test

Use Linux x86_64, Python 3.10 (`PYTHON310` can select it), a C++ toolchain, a
CUDA compiler compatible with PyTorch 2.4.1, and an NVIDIA Vulkan driver.
Obtain the separately licensed RoboTwin assets, including the expanded planner
configurations. The builder makes an isolated environment from the
[direct requirements](requirements-sim.txt) and [version constraints](constraints-sim.txt),
fetches the pinned CuRobo and RoboInF commits, verifies the bundled RoboTwin
files, and installs the public joint-action judge. It needs only the public
case and scene tables, not demonstrations, predictions or judgments.

```sh
export ROBOINF_ASSETS=/path/to/expanded/RoboTwin/assets
RT=/absolute/path/to/new/runtime
benchmarks/roboinf/build-runtime.sh "$RT"
python -m roboscope_kit.runtime.benchmark --benchmark roboinf --self-test \
  --benchmark-manifest "$RT/benchmark-manifest.json" --output-dir /path/to/new/check
```

Set `ROBOINF_EVALUATION_DIR` before building to reuse downloaded evaluation
tables; the same release hashes are verified. On headless NVIDIA hosts where
SAPIEN cannot find a rendering device, point `VK_ICD_FILENAMES` at a Vulkan
driver manifest that loads the NVIDIA EGL library before self-test or
evaluation. The `nvidia_icd.json` manifests in the driver and the SAPIEN wheel
name `libGLX_nvidia.so.0`, which fails without a display. This manifest worked
on an RTX 4090D with driver 580:

```sh
printf '%s\n' '{"file_format_version":"1.0.1","ICD":{"library_path":"libEGL_nvidia.so.0","api_version":"1.4.312"}}' \
  > "$RT/nvidia_egl_icd.json"
export VK_ICD_FILENAMES="$RT/nvidia_egl_icd.json"
```

## Run and score

Start a [joint-action policy](../../examples/roboinf/README.md) and set:

```sh
export ROBOSCOPE_ROBOINF_METHOD=gr00t
export ROBOSCOPE_ROBOINF_JUDGE="$RT/replay-judge.sh"
python -m roboscope_kit.runtime.benchmark --benchmark roboinf --suite test_random \
  --benchmark-manifest "$RT/benchmark-manifest.json" --checkpoint-source "$CKPT" \
  --policy-config "$POLICY_CONFIG" --output-dir "$OUT" \
  --quick-test
```

Replace `--quick-test` with `--concurrency 1 --replicas 1` for the full suite
with one stateful endpoint; use a new output directory for each
domain. The policy receives three RGB views, measured joint/gripper state and
the instruction. Each episode uses seed 0, at most 20 executed actions per
chunk and the native action limit followed by exactly 250 passive physics
steps. The public judge binds its receipt to the case, domain and SHA-256
of the executed prediction. Full-suite TR and JR are macro-averaged over
tasks; generic Kit success is TR.

To reproduce the sampled comparison, `run_review.py {kit,native} --round N
[--task TASK] -- ...` selects cases after each CLI verifies the release table.
For full judgment exports, `compare_clear.py --cases test-cases.jsonl
--baseline native.jsonl --candidate kit.jsonl [--domain test_random]` requires
each expected case exactly once and zero paired TR/JR disagreements.

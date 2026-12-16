# OpenVLA-OFT VLA-Arena Policy Example

A `roboscope-kit` `Policy` example for the public OpenVLA-OFT checkpoint
[`VLA-Arena/openvla-7b-oft-finetuned-vla-arena`](https://huggingface.co/VLA-Arena/openvla-7b-oft-finetuned-vla-arena)
(MIT license, pinned at revision `c553bf1d163f5717ada47030933948f4321a60cf`) on all 11
[VLA-Arena](../../packages/roboscope-kit/VLA_ARENA_EVALUATION_PROTOCOL.md) suites across
`L0`/`L1`/`L2` (170 tasks, 1,700 episodes).

| File | Purpose |
| --- | --- |
| `openvla_oft_policy.py` | RoboScope Kit `Policy` mirroring upstream `vla_arena/models/openvla_oft/evaluator.py` (`use_l1_regression=True`, `use_film=True`, `num_images_in_input=2`, `center_crop=True`, 8-step open-loop chunk, `float64` actions) |
| `download_checkpoint.py` | Downloads `VLA-Arena/openvla-7b-oft-finetuned-vla-arena` at pinned revision `c553bf1d163f5717ada47030933948f4321a60cf` and checks exact bytes and SHA-256 against `checkpoint-manifest.json` |
| `checkpoint-manifest.json` | Pinned Hugging Face repository, 40-char revision, MIT license, and per-file byte size + SHA-256 digests |
| `compare_native.py` | Verifies 11-suite / 33-cell / 1,700-episode coverage and computes Kit vs Native SR, `safe_success_rate`, mean cost, MAD, and Pearson `r` |

## Preprocessing & Action Precision Parity

- **Upright images:** RoboScope Kit's `vla_arena` worker already rotates `images.primary` and `images.wrist` by 180 degrees to upright frames, matching upstream `get_vla_arena_image` and `get_vla_arena_wrist_image`. The Policy passes them directly to upstream `resize_image_for_policy` (with TensorFlow pinned to CPU so PyTorch owns GPU VRAM).
- **Precision (`float64`):** Upstream `OpenVLA-OFT` returns `float64` unnormalized actions. Returning `dtype=np.float64` chunks (supported via `additional_dtypes=("float64",)` in `vla_arena`'s benchmark spec) avoids `float32` truncation divergences in MuJoCo contact trajectories.
- **Configuration defaults:** `--seed 7` and `--unnorm-key vla_arena_l0_l` match upstream `vla_arena/configs/evaluation/openvla_oft.yaml`. By default, `openvla_oft_policy.py` locates the built checkout at `~/.roboscope/benchmarks/vla_arena/VLA-Arena`; pass `--vla-arena-root` inside `--policy` if you built into another directory.

## Reproduction Commands

1. **Build and check the pinned VLA-Arena simulator runtime** (installs into `~/.roboscope/benchmarks/vla_arena` by default):

   ```bash
   roboscope build vla_arena
   roboscope check vla_arena
   ```

2. **Download and SHA-256-verify the public OpenVLA-OFT checkpoint:**

   ```bash
   python examples/vla_arena_openvla_oft/download_checkpoint.py \
     ./models/openvla-7b-oft-finetuned-vla-arena
   ```

3. **Create the OpenVLA-OFT inference environment** (separately from the simulator runtime) with PyTorch CUDA, `transformers`, `timm`, `tensorflow-cpu` (for upstream JPEG/Lanczos resize), and `roboscope-kit`. No environment variables are required when using the default runtime path and upstream defaults.

4. **Run `--quick-test` and the full 11-suite / 1,700-episode evaluation:**

   ```bash
   roboscope eval vla_arena safety_static_obstacles --quick-test \
     --checkpoint ./models/openvla-7b-oft-finetuned-vla-arena \
     --policy examples/vla_arena_openvla_oft/openvla_oft_policy.py \
     --output-dir runs/vla_arena_quick

   roboscope eval vla_arena \
     --checkpoint ./models/openvla-7b-oft-finetuned-vla-arena \
     --policy examples/vla_arena_openvla_oft/openvla_oft_policy.py \
     --output-dir runs/vla_arena_full11 \
     --eval-mode fast --concurrency 4 --replicas 1 --videos none
   ```

   To use a custom runtime directory, seed, or un-normalization key, pass CLI flags in `--policy`:

   ```bash
   roboscope eval vla_arena safety_static_obstacles --quick-test \
     --checkpoint ./models/openvla-7b-oft-finetuned-vla-arena \
     --runtime ./runtimes/vla_arena \
     --policy "python examples/vla_arena_openvla_oft/openvla_oft_policy.py --vla-arena-root ./runtimes/vla_arena/VLA-Arena --seed 7 --unnorm-key vla_arena_l0_l" \
     --output-dir runs/vla_arena_quick
   ```

5. **Compare against upstream native `vla_arena/models/openvla_oft/evaluator.py` (seed 7, L0/L1/L2):**

   ```bash
   python examples/vla_arena_openvla_oft/compare_native.py \
     --kit-dir runs/vla_arena_full11 \
     --native-l0 runs/native/results_l0.json \
     --native-l1 runs/native/results_l1.json \
     --native-l2 runs/native/results_l2.json \
     --output runs/comparison.json
   ```

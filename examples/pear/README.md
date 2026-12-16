# PEAR & TurboRUA on LIBERO / LIBERO-Plus / LIBERO-Pro

Serves [PEAR](https://github.com/mit-han-lab/pear) (`mit-han-lab/Qwen3.8-27B-PEAR-Fast`,
`Qwen3.8-27B-PEAR`, `Qwen3.8-27B-PEAR-Fast-NVFP4`) and
[TurboRUA](https://github.com/Littleor/TurboRUA) (`336labs/Qwen3.5-4B-TurboRUA-RL`,
`Qwen3.5-4B-TurboRUA-SFT`) on LIBERO, LIBERO-Plus, and LIBERO-Pro through RoboScope Kit's
interactive LIBERO Policy protocol (`ActionChunk(..., observe_images=False)` +
`EpisodeControl("wait" | "observe" | "finish")`).

## Install

```bash
bash examples/pear/install.sh
```

This creates `~/.roboscope/pear-env` with `roboscope-kit`, `numpy`, and `pillow`. Serve the model
checkpoint with any OpenAI-compatible vLLM server (for example on `http://127.0.0.1:8000/v1`).

## Evaluate

### TurboRUA (`Qwen3.5-4B-TurboRUA-RL`)

Serve `336labs/Qwen3.5-4B-TurboRUA-RL` with `--max-model-len 65536` (thinking turns can exceed
8,192 tokens; pass `--max-tokens 24576` or higher to avoid truncating `<think>` blocks):

```bash
roboscope eval libero libero_spatial \
  --runtime ~/.roboscope/runtimes/libero \
  --checkpoint ~/.roboscope/models/Qwen3.5-4B-TurboRUA-RL \
  --episodes 2 --concurrency 4 --replicas 4 \
  --policy "~/.roboscope/pear-env/bin/python examples/pear/pear_policy.py \
    --api-base http://127.0.0.1:8000/v1 \
    --model Qwen3.5-4B-TurboRUA-RL \
    --policy-name turborua \
    --max-tokens 24576 \
    --context-trigger-turns 20 --context-keep-first 1 --context-keep-recent 3 --context-max-milestones 4"
```

### PEAR (`Qwen3.8-27B-PEAR-Fast`)

```bash
roboscope eval libero libero_spatial \
  --runtime ~/.roboscope/runtimes/libero \
  --checkpoint ~/.roboscope/models/Qwen3.8-27B-PEAR-Fast \
  --episodes 2 --concurrency 4 --replicas 4 \
  --policy "~/.roboscope/pear-env/bin/python examples/pear/pear_policy.py \
    --api-base http://127.0.0.1:8000/v1 \
    --model Qwen3.8-27B-PEAR-Fast \
    --policy-name pear"
```

Pass `--no-observe-on-demand` for camera-gating ablations, or `--script /path/to/actions.json` for
deterministic closed-loop simulator profiling without an LLM server.

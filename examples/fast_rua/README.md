# Fast-RUA on RoboDojo

Serves [roboterax/Fast-RUA](https://github.com/roboterax/Fast-RUA) (`rua_harness` with 3D
perception + local vLLM checkpoints such as `Haodong082399/Fast-RUA-27B-RL`,
`Fast-RUA-9B-SFT`, and `Fast-RUA-4B-SFT`) on RoboDojo through RoboScope Kit's interactive Policy
protocol (`ActionChunk(..., observe_images=False)` and `EpisodeControl("wait" | "observe" | "finish")`).

## Install

```bash
bash examples/fast_rua/install.sh
```

This clones `roboterax/Fast-RUA` into `~/.roboscope/Fast-RUA` and installs its Python 3.11
harness environment into `~/.roboscope/fast-rua-env`.

## Evaluate

Serve a Fast-RUA checkpoint with vLLM (for example on `http://127.0.0.1:18080/v1`) and optionally
start Fast-RUA's SAM3 perception service (`--sam3-url http://127.0.0.1:18300`), then evaluate via
`roboscope eval`:

```bash
roboscope eval robodojo arx_x5 \
  --runtime ~/.roboscope/runtimes/robodojo \
  --checkpoint ~/.roboscope/models/Fast-RUA-9B-SFT \
  --tasks cover_blocks --episodes 2 \
  --eval-mode fast --concurrency 2 --replicas 2 \
  --policy "~/.roboscope/fast-rua-env/bin/python examples/fast_rua/fast_rua_policy.py \
    --api-base http://127.0.0.1:18080/v1 \
    --model fast-rua-9b-sft \
    --sam3-url http://127.0.0.1:18300"
```

Pass `--script /path/to/cells.py` for deterministic simulator profiling without LLM calls, or
`--no-observe-on-demand` for visual-capture ablation comparisons.

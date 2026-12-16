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

## Serve (vLLM + SAM3)

Start Fast-RUA's SAM3 perception server (`--port 18300`) and serve a Fast-RUA checkpoint with
upstream `serving/serve_vllm.sh` flags (non-thinking `qwen3_xml` tool calling, `temperature=0.0`):

```bash
vllm serve ~/.roboscope/models/Fast-RUA-27B-SFT \
  --served-model-name fast-rua-27b-sft \
  --host 127.0.0.1 --port 18080 \
  --dtype bfloat16 --max-model-len 65536 \
  --enable-auto-tool-choice --tool-call-parser qwen3_xml \
  --reasoning-parser qwen3 \
  --default-chat-template-kwargs '{"enable_thinking":false}' \
  --generation-config vllm \
  --override-generation-config '{"temperature":0.0,"top_p":1.0,"max_new_tokens":8192}' \
  --mamba-cache-mode align --enable-prefix-caching --trust-remote-code
```

## Evaluate

Evaluate via `roboscope eval` (defaults match upstream `deploy.yml`: `--motion v2 --no-ladder`):

```bash
roboscope eval robodojo arx_x5 \
  --runtime ~/.roboscope/runtimes/robodojo \
  --checkpoint ~/.roboscope/models/Fast-RUA-27B-SFT \
  --tasks general_pickup --episodes 10 \
  --eval-mode fast --concurrency 2 --replicas 2 \
  --policy "~/.roboscope/fast-rua-env/bin/python examples/fast_rua/fast_rua_policy.py \
    --api-base http://127.0.0.1:18080/v1 \
    --model fast-rua-27b-sft \
    --sam3-url http://127.0.0.1:18300"
```

Pass `--script /path/to/cells.py` for deterministic simulator profiling without LLM calls, or
`--no-observe-on-demand` for visual-capture ablation comparisons.

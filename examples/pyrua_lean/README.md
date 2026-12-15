# PyRUA-Lean on RoboDojo

Serves [DAGroup-PKU/PyRUA-Lean](https://github.com/DAGroup-PKU/PyRUA-Lean) (`robodojo_xpl_rgb`,
pure-RGB) on RoboDojo through RoboScope Kit's general interactive Policy protocol
(`EpisodeControl` `wait` / `observe` / `finish` and `ActionChunk(..., observe_images=False)`).

## Install

```bash
bash examples/pyrua_lean/install.sh
```

This installs `PyRUA-Lean` (`264862317e`) into `~/.roboscope/pyrua-lean-env` and downloads SAM3
into `~/.roboscope/models/sam3/sam3.pt`.

## Evaluate

```bash
roboscope eval robodojo arx_x5 \
  --runtime ~/.roboscope/runtimes/robodojo \
  --checkpoint ~/.roboscope/models/sam3/sam3.pt \
  --tasks cover_blocks --episodes 2 \
  --eval-mode fast \
  --policy "~/.roboscope/pyrua-lean-env/bin/python examples/pyrua_lean/pyrua_lean_policy.py \
    --runtime agy --model gemini-4-neon-medium \
    --sam3-checkpoint ~/.roboscope/models/sam3/sam3.pt"
```

Supported runtimes: `--runtime agy` (default), `codex`, `claude`, and `openai`. Pass
`--sam3-endpoint http://127.0.0.1:8123` to point multiple workers at a shared upstream
`pyrualean.hosts.sam3_http` server, `--script /path/to/trace.py` for deterministic simulator
profiling, or `--no-observe-on-demand` for ablation comparisons.

## Record & Replay (Zero-Quota Benchmarking)

Record a live VLM run once (saves every `python`/`finish` tool cell and real per-turn LLM think
latency into a multi-replica-safe JSON workload):

```bash
roboscope eval robodojo arx_x5 \
  --runtime ~/.roboscope/runtimes/robodojo \
  --checkpoint ~/.roboscope/models/sam3/sam3.pt \
  --tasks stack_blocks,build_tower,classify_objects,cover_blocks --episodes 2 \
  --eval-mode strict --concurrency 3 --replicas 3 \
  --policy "~/.roboscope/pyrua-lean-env/bin/python examples/pyrua_lean/pyrua_lean_policy.py \
    --runtime agy --model gemini-4-neon-medium \
    --sam3-endpoint http://127.0.0.1:8123 \
    --record-workload ~/.roboscope/workloads/pyrua_4dim.json"
```

Replay the recorded workload across any `--eval-mode` (`strict` / `fast`), `--concurrency`, or
episode count at zero LLM API cost (with `--replay-think-delay` enabled by default; pass
`--no-replay-think-delay` to measure pure simulation + SAM3 throughput):

```bash
roboscope eval robodojo arx_x5 \
  --runtime ~/.roboscope/runtimes/robodojo \
  --checkpoint ~/.roboscope/models/sam3/sam3.pt \
  --tasks stack_blocks,build_tower,classify_objects,cover_blocks --episodes 12 \
  --eval-mode fast --concurrency 3 --replicas 3 \
  --policy "~/.roboscope/pyrua-lean-env/bin/python examples/pyrua_lean/pyrua_lean_policy.py \
    --sam3-endpoint http://127.0.0.1:8123 \
    --replay-workload ~/.roboscope/workloads/pyrua_4dim.json \
    --replay-think-delay"
```

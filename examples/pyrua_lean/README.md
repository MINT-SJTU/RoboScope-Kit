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

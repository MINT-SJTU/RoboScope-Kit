# HexaShell on RoboDojo

Serves [HexaFuture/HexaShell](https://github.com/HexaFuture/HexaShell) on RoboDojo through
RoboScope Kit's general interactive Policy protocol (`EpisodeControl` `wait` / `observe` / `finish`
and `ActionChunk(..., observe_images=False)`).

## Install

```bash
bash examples/hexashell/install.sh
```

This clones `HexaFuture/HexaShell` into `~/.roboscope/HexaShell` and installs its Python environment
into `~/.roboscope/hexashell-env`.

## Evaluate

With an OpenAI-compatible or Anthropic endpoint (all controls are CLI flags):

```bash
roboscope eval robodojo arx_x5 \
  --runtime ~/.roboscope/runtimes/robodojo \
  --checkpoint ~/.roboscope/HexaShell \
  --tasks cover_blocks --episodes 2 \
  --eval-mode fast \
  --policy "~/.roboscope/hexashell-env/bin/python examples/hexashell/hexashell_policy.py \
    --api openai --api-base https://api.example.com/v1 --model gpt-6.2-astra \
    --api-key-file ~/.config/hexashell/api-key"
```

For deterministic simulator profiling without LLM calls, pass HexaShell's built-in cell script flag
`--script /path/to/cells.py`. Pass `--no-observe-on-demand` to disable on-demand visual capture for
ablation comparisons.

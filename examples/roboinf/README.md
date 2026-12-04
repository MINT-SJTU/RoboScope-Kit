# RoboInF policies

Use `policy.py` in the inference environment, with the Kit and the pinned
`<runtime>/RoboInF` checkout on its Python path. The public judge accepts
14-dimensional absolute joint/gripper targets only. The wrapper delegates
camera preprocessing and action decoding to the selected model's own adapter;
the runner executes at most 20 returned actions before requesting another chunk.

| Argument | Joint-action inference | Evidence on RoboInF in the Kit |
| --- | --- | --- |
| `gr00t` | Kit-managed Isaac-GR00T by default, 40 targets | Paired real-checkpoint rollouts in `test` and `test_random` |
| `pi_05` | OpenPI WebSocket, 50 targets | Client interface tested with fixed replies only |
| `openwam` | OpenWAM ModelClient, one `qpos` target per call | Client interface tested with fixed replies only |

OpenWAM requires a joint-action checkpoint and explicit `"action_mode":"qpos"`
in the client JSON. Setting `qpos` does not convert an EEF checkpoint.
EEF OpenWAM and LingBot-VA are not supported by this integration.

For **GR00T**, follow the [paired run reproduction instructions](https://github.com/SJTU-DeepVisionLab/RoboInF/blob/d1ba22c3ead3bd0818ae3add3f857f08178f8e9c/reports/groot-kit-native-review/reproduce.md)
for the public checkpoint, exact Cosmos revision, offline backbone layout, and
one case on both runners. The measured model server used Python 3.12.13,
PyTorch 2.8.0+cu128, Transformers 4.57.3 and FlashAttention 2 (`flash-attn`
2.8.3 built for torch 2.8), not Isaac-GR00T's torch 2.9 wheel. Keep the
model environment separate from the Python 3.10 simulator.

For **Kit-managed GR00T**, install the Kit in the model environment and apply
the [pinned Isaac-GR00T inference patch](https://github.com/SJTU-DeepVisionLab/RoboInF/blob/d9922020e6b32136b759cfe82d1e0e5536a7a0a6/docs/policies.md#serve-multiple-gr00t-episodes-with-one-model).
Set `--checkpoint` to the prepared checkpoint directory. The Kit loads
one model per replica on the assigned GPU, and each episode has its own random
stream. No separate server is needed. Run `roboscope eval` with this `--policy`
(`$POLICY` in the benchmark guide):

```bash
POLICY="PYTHONPATH=/path/to/runtime/RoboInF:/path/to/Isaac-GR00T \
  /path/to/model-env/bin/python /path/to/Kit/examples/roboinf/policy.py gr00t"
```

On one GPU use `--concurrency 4 --replicas 1`. Every forward still uses one
observation, including in `fast` mode.

For a **historical checkpoint** use its trusted `benchmarking` checkout,
original method manifest, model-specific imports and model environment. Set
the Kit checkpoint source to the method's `config.checkpoint`. This keeps the fine-tuned preprocessing
and stateful inference path, rather than silently substituting a stock model.
Run `roboscope eval` in the experiment directory with this `--policy` (`$POLICY` in the benchmark guide):

```bash
cd /path/to/experiment
POLICY="PYTHONPATH=/path/to/runtime/RoboInF:/path/to/experiment:/path/to/benchmarking-parent \
  /path/to/model-env/bin/python /path/to/Kit/examples/roboinf/policy.py gr00t --method /path/to/experiment/method.json"
```

For an **external upstream server**, start the correct checkpoint separately,
install the model's upstream client, and pass
`--client-config /path/to/client.json` (e.g. `{"host":"localhost","port":8000}`
for pi_05). See the [pinned client documentation](https://github.com/SJTU-DeepVisionLab/RoboInF/blob/af9d8d583885df48b300ae97f1a45bd07d318b6a/docs/policies.md)
for the other ports, layouts and dependencies. The remote API does not
attest its checkpoint: verify its identity independently. Use `--chunk N` to
match the actual returned horizon if the checkpoint differs from the client default.

For an externally served GR00T model, set `"shared":true` in the client JSON
when the server was started with `--shared`. The Kit cannot measure replica
VRAM or place model copies for any external server.

Start other stateful endpoints with `--concurrency 1 --replicas 1` and a fixed
concurrency, not autotuning. Do not share a stateful server across Kit replicas.
Use suite `test` or `test_random` with the benchmark manifest,
policy command and live scoring. The
[benchmark guide](../../benchmarks/roboinf/README.md) distinguishes the
160 real rollouts from the public judge's replay of 861 historical predictions.

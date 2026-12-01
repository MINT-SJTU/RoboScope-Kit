# toy

`toy` is the benchmark of the quick start. A point in the unit square moves to a target; the simulator is a
few lines of NumPy inside the package. It runs wherever `roboscope-kit` is installed, on Linux and macOS,
with no GPU, in the three commands every benchmark takes:

```bash
roboscope build toy ./runtimes/toy
roboscope check toy
roboscope eval toy reach --policy ./runtimes/toy/reach_policy.py
```

`build` copies this directory into `runtimes/toy` and registers it: the manifest, the reference checkpoint, the
example Policy `reach_policy.py` and this guide. Without a directory, `roboscope build toy` installs into
`$ROBOSCOPE_HOME/benchmarks/toy`, else `~/.roboscope/benchmarks/toy`. A rebuild keeps a `reach_policy.py` that is already there. `eval` and `check` also run
without a build, from the package's own copy.

The run takes the same path as every benchmark: the runtime starts the Policy in its own process, Workers
drive the simulator against it, and the episodes are scored into `result.json`. Use it to check an
installation and to try a Policy's `load` and `act` before building a simulator. `toy` is not a benchmark:
it has no upstream, and its numbers are not results.

## Suite `reach`

| Task | Start-to-target distance | Step limit |
| --- | --- | --- |
| `reach_near` | 0.15 to 0.30 | 15 |
| `reach_mid` | 0.35 to 0.55 | 25 |
| `reach_far` | 0.65 to 0.85 | 40 |

Each task has 10 episodes, seeds 0 to 9; the layout of an episode depends only on its task and seed. An
episode succeeds when the point is within 0.02 of the target after a step, and ends there or at the step
limit. `--episodes N` runs the first `N` seeds of every task, `--tasks` selects tasks, and `--quick-test` runs
one episode.

## Observation and action

| Feature | Content |
| --- | --- |
| `images.primary` | 64 x 64 RGB `uint8`, top-down: white background, red target, blue point |
| `state.proprioception` | `float32` (2,): the point's position (x, y) |
| `state.target` | `float32` (2,): the target's position (x, y) |
| `language.instruction` | `"move the blue point to the red target"` |

The action is `float32` (2,): the displacement (x, y) for one step, clipped to [-1, 1]. One unit moves the
point 0.05. A Policy may return a chunk of actions when it declares the chunk size in
`supported_action_chunk_sizes`.

## Checkpoint

`checkpoint/controller.json` holds the gain of a proportional controller, `{"gain": 20.0}`.
`roboscope eval toy` passes the runtime's `checkpoint` directory to `Policy.load()` unless `--checkpoint` names another;
[`reach_policy.py`](reach_policy.py) reads it and solves all 30 episodes.

## Example Policy

`runtimes/toy/reach_policy.py` is a complete Policy:

```python
import json
from pathlib import Path

import numpy as np

from roboscope_kit import ActionChunk, BenchmarkName, Policy, PolicyCapabilities, run


class ReachPolicy(Policy):
    def load(self, context):
        # A real Policy loads its model from context.checkpoint_path here.
        controller = json.loads((Path(context.checkpoint_path) / "controller.json").read_text())
        self.gain = controller["gain"]
        return PolicyCapabilities(
            supported_benchmarks=(BenchmarkName.TOY,),
            required_features=("state.proprioception", "state.target"),
        )

    def act(self, observation):
        position = observation.features["state.proprioception"]
        target = observation.features["state.target"]
        action = np.clip(self.gain * (target - position), -1.0, 1.0)
        return ActionChunk(action.astype(np.float32))


if __name__ == "__main__":
    run(ReachPolicy())
```

`load` receives the checkpoint path and declares the features the Policy reads; `act` turns one observation
into an action or a chunk of actions. Edit the file and run `roboscope eval` again to see the result change.

## Configuration

The manifest fixes 4 Workers and 1 Policy replica, since the episodes are too short to tune concurrency
on; `--concurrency` and `--replicas` override them. On a host without a visible GPU the Policy process
starts with `CUDA_VISIBLE_DEVICES` empty. `roboscope check toy` replays every episode with the reference
controller and with a point that stands still.

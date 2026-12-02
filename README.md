<h1 align="center">RoboScope Kit</h1>

<p align="center">
  <strong>Unified interfaces for fast and scalable embodied-AI evaluation</strong>
</p>

<p align="center">
  <a href="https://mint-sjtu.github.io/"><img alt="MINT Lab@SJTU" src="https://img.shields.io/badge/MINT%20Lab%40SJTU-1565c0"/></a>
  <a href="https://mint-sjtu.github.io/RoboScope-Kit/"><img alt="Project page" src="https://img.shields.io/badge/Project-Page-2ea44f"/></a>
  <a href="https://arxiv.org/abs/2611.03850"><img alt="arXiv" src="https://img.shields.io/badge/arXiv-2611.03850-b31b1b.svg"/></a>
  <a href="https://pypi.org/project/roboscope-kit/"><img alt="PyPI" src="https://img.shields.io/pypi/v/roboscope-kit"/></a>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2611.03850">Paper</a> ·
  <a href="https://mint-sjtu.github.io/RoboScope-Kit/">Project page</a> ·
  <a href="packages/roboscope-kit/README.md">Package guide</a> ·
  <a href="https://github.com/MINT-SJTU/RoboScope-Kit/releases">Releases</a> ·
  <a href="packages/roboscope-kit/CHANGELOG.md">Changelog</a> ·
  <a href="CONTRIBUTING.md">Contributing</a>
</p>

<p align="center">
  <img src="docs/speedup.gif" width="100%" alt="Evaluation time in minutes against the official StarVLA evaluation: 500 LIBERO-Long episodes on one RTX 4090 take 8.1 minutes instead of 49.8 (6.16×), and the 5,000 RoboTwin Easy episodes on four RTX PRO 5000 GPUs take 66.4 minutes instead of 1,050.6 (15.8×)"/>
</p>

RoboScope Kit evaluates your model on standard robot simulation benchmarks. You wrap a model once in a Python
`Policy` class; the benchmark runtime drives the simulators, schedules the evaluation, and scores the results.
Each benchmark is wrapped once in an adapter around its own evaluator, so its rules and scoring stay unchanged.

## News

- 🎉 **2026-12-02:** [v0.12.0](https://github.com/MINT-SJTU/RoboScope-Kit/releases/tag/v0.12.0) is released: `roboscope build` builds every benchmark.
- 🤖 **2026-11-29:** [RoboInF](benchmarks/roboinf/README.md) (`test` and `test_random`) is supported.
- 📄 **2026-11-24:** [Technical report v2](https://arxiv.org/abs/2611.03850v2) is out with new 4-GPU (**15.8×**) and 1-GPU (**13.2×**) RoboTwin Easy results.
- 🤖 **2026-11-19:** [RoboCasa365](packages/roboscope-kit/docs/robocasa365-protocol.md) is supported.
- 🤖 **2026-11-14:** [SimplerEnv](packages/roboscope-kit/SIMPLER_ENV_EVALUATION_PROTOCOL.md) is supported.
- 🤖 **2026-11-10:** [RLBench](packages/roboscope-kit/RLBENCH_EVALUATION_PROTOCOL.md) (the PerAct 18-task suite) is supported.
- 🤖 **2026-11-06:** [robomimic](packages/roboscope-kit/ROBOMIMIC_EVALUATION_PROTOCOL.md) and [LIBERO-Pro](packages/roboscope-kit/LIBERO_EVALUATION_PROTOCOL.md#11-libero-pro) are supported.
- 🎉 **2026-11-05:** RoboScope Kit is released! See the [technical report](https://arxiv.org/abs/2611.03850).
- 🤖 **2026-11-04:** [RoboDojo](benchmarks/robodojo/README.md) is supported.

## Highlights

- 🚀 **Faster evaluation:** with a StarVLA checkpoint, evaluation is **6.16×** faster than the official StarVLA
  evaluator on 500 LIBERO-Long episodes (one RTX 4090, CUDA MPS) and **15.8×** faster on the 5,000 RoboTwin Easy
  episodes (Kit and the official evaluator on the same four RTX PRO 5000 GPUs). See [Results](#results).
- 🧩 **One interface:** every supported benchmark runs through the same `Policy` API and sends its canonical
  observations unchanged.
- ⚙️ **Measured concurrency:** simulator Workers and Policy replicas run as separate pools. Autotune sizes both
  from real probe episodes, or you fix them with `--concurrency` and `--replicas`.
- 🌐 **Scale-out (Beta):** an evaluation can be sharded deterministically across GPU machines and merged
  afterwards.
- 📦 **Reproducible environments:** each benchmark's simulator is built from pinned sources by one script.
- ♻️ **Recoverable runs:** Work Items are claimed from a durable queue. A failed Worker's item returns to the
  queue, and a finished item is scored exactly once.

## Quick start

Install `roboscope-kit` in a Python 3.11+ environment:

```bash
# With uv
uv venv --python 3.12 && source .venv/bin/activate
uv pip install roboscope-kit

# Or with conda
conda create -n roboscope python=3.12 -y && conda activate roboscope
python -m pip install roboscope-kit
```

Verify the installation with the built-in `toy` benchmark (NumPy-only, no GPU needed):

```bash
roboscope build toy ./runtimes/toy
roboscope check toy
roboscope eval toy reach --policy ./runtimes/toy/reach_policy.py
```

To evaluate a model on a real benchmark (Linux x86_64 + GPU), build its simulator runtime once and pass your
Policy command:

```bash
roboscope build libero
roboscope eval libero libero_10 --policy user_policy.py --checkpoint ./models/my-checkpoint
```

See the [package guide](packages/roboscope-kit/README.md) for writing a `Policy`, a full GPU first run
([robomimic](packages/roboscope-kit/README.md#quick-start)), `--policy` options, automatic concurrency tuning,
CUDA MPS, and cross-instance sharding, and the [toy guide](benchmarks/toy/README.md) for `reach_policy.py`.

## Supported benchmarks

| Benchmark | Suites | Contract |
| --- | --- | --- |
| [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) | `libero_spatial`, `libero_object`, `libero_goal`, `libero_10`, `libero_90` | [LIBERO protocol](packages/roboscope-kit/LIBERO_EVALUATION_PROTOCOL.md) |
| [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus) | `libero_spatial`, `libero_object`, `libero_goal`, `libero_10` | [LIBERO protocol](packages/roboscope-kit/LIBERO_EVALUATION_PROTOCOL.md) |
| [LIBERO-Pro](https://github.com/Zxy-MLlab/LIBERO-PRO) | `libero_{goal,spatial,10,object}_{object,swap,lan,task}` | [LIBERO protocol, section 11](packages/roboscope-kit/LIBERO_EVALUATION_PROTOCOL.md#11-libero-pro) |
| [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin) | `demo_clean`, `demo_randomized` | [Seed protocol](benchmarks/robotwin/SEED_PROTOCOL.md) |
| [RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo) | `arx_x5`, `arx_x5_randomized` | [RoboDojo guide](benchmarks/robodojo/README.md) |
| [RoboInF](https://github.com/SJTU-DeepVisionLab/RoboInF) | `test`, `test_random` | [RoboInF guide](benchmarks/roboinf/README.md) |
| [RoboCasa GR-1 Tabletop](https://github.com/robocasa/robocasa-gr1-tabletop-tasks) | `tabletop` | [Manifest](benchmarks/robocasa/benchmark-manifest.json) |
| [RoboCasa365](https://github.com/robocasa/robocasa) | `target50`, `atomic_seen`, `composite_seen`, `composite_unseen` | [Protocol and validation scope](packages/roboscope-kit/docs/robocasa365-protocol.md) |
| [CALVIN](https://github.com/mees/calvin) | `task_D_D`, `task_ABC_D`, `task_ABCD_D` | [CALVIN protocol](packages/roboscope-kit/CALVIN_EVALUATION_PROTOCOL.md) |
| [MetaWorld](https://github.com/Farama-Foundation/Metaworld) | `mt50` | [MetaWorld protocol](packages/roboscope-kit/METAWORLD_EVALUATION_PROTOCOL.md) |
| [RLBench](https://github.com/stepjam/RLBench) | `peract_18` | [RLBench protocol](packages/roboscope-kit/RLBENCH_EVALUATION_PROTOCOL.md) |
| [robomimic](https://github.com/ARISE-Initiative/robomimic) | `ph_low_dim` | [robomimic protocol](packages/roboscope-kit/ROBOMIMIC_EVALUATION_PROTOCOL.md) |
| [SimplerEnv](https://github.com/simpler-env/SimplerEnv) | `google_robot_visual_matching`, `google_robot_variant_aggregation`, `widowx_visual_matching` | [SimplerEnv protocol](packages/roboscope-kit/SIMPLER_ENV_EVALUATION_PROTOCOL.md) |

The simulators, datasets, and assets are not dependencies of the PyPI package; `build-runtime.sh` builds them
separately. Simulator builds, real episodes, and model loading need Linux x86_64, a GPU, and network access.

## Ready-made policies

Start from an existing `Policy` for these models and frameworks:

| Model / Framework | Benchmarks | Example |
| --- | --- | --- |
| [StarVLA](https://github.com/starVLA/starVLA) Compatible | LIBERO, LIBERO-Plus, LIBERO-Pro, RoboTwin, RoboDojo, RoboCasa GR-1 Tabletop, CALVIN, MetaWorld, SimplerEnv | [`examples/starvla/`](examples/starvla/README.md) |
| [OpenVLA](https://github.com/openvla/openvla) | LIBERO | [`examples/openvla/`](examples/openvla/README.md) |
| [X-VLA](https://github.com/2toINF/X-VLA) | LIBERO, LIBERO-Plus, RoboTwin, CALVIN | [`examples/xvla/`](examples/xvla/README.md) |
| [XPolicyLab](https://github.com/XPolicyLab/XPolicyLab) Compatible | RoboDojo | [`examples/xpolicylab/`](examples/xpolicylab/README.md) |
| [PerAct](https://github.com/peract/peract) | RLBench | [`examples/peract/`](examples/peract/README.md) |
| [Official RoboCasa365 Diffusion Policy](https://github.com/robocasa-benchmark/diffusion_policy) | RoboCasa365 | [`examples/robocasa365_diffusion/`](examples/robocasa365_diffusion/README.md) |
| [robomimic model zoo](https://robomimic.github.io/docs/model_zoo/robomimic_v0.1.html) | robomimic | [`examples/robomimic/`](examples/robomimic/README.md) |
| [RT-1-X](https://github.com/google-deepmind/open_x_embodiment) | SimplerEnv | [`examples/rt1/`](examples/rt1/README.md) |
| [GR00T N1.7](https://github.com/NVIDIA/Isaac-GR00T) | RoboInF | [`examples/roboinf/`](examples/roboinf/README.md) |

## Results

Headline speedups across benchmarks (evaluation time, excluding initialization, tuning, and cleanup). See
[full results](docs/results.md) for complete cross-system tables and per-benchmark breakdowns.

### LIBERO-Long

500 episodes on one 48 GiB RTX 4090 (`libero_10`), with equivalent success rates (89.9% vs. 90.2%):

| Model | Configuration | Baseline | Kit | Speedup | Details |
| --- | --- | ---: | ---: | ---: | :---: |
| [StarVLA (`Qwen2.5-VL`)](https://huggingface.co/StarVLA/Qwen2.5-VL-OFT-LIBERO-4in1) | `K12/G3` | 49.8 min (official) | **11.2 min** | **4.45×** (2.78× RLinf, 1.52× vla-eval) | [📊](docs/results.md#libero-long) |
| [StarVLA (`Qwen2.5-VL`)](https://huggingface.co/StarVLA/Qwen2.5-VL-OFT-LIBERO-4in1) | `K16/G4`, CUDA MPS | 49.8 min (official) | **8.1 min** | **6.16×** (3.85× RLinf, 2.10× vla-eval) | [📊](docs/results.md#libero-long) |

### RoboTwin Easy

Evaluation on `demo_clean` (50 tasks × 10 or 100 episodes), matching the official evaluator on every success outcome and terminal step:

| Model | Configuration | Baseline | Kit | Speedup | Details |
| --- | --- | ---: | ---: | ---: | :---: |
| [StarVLA (`Qwen3-VL`)](https://huggingface.co/StarVLA/Qwen3-VL-OFT-Robotwin2) | 500 ep., 1× RTX 4090, `K8/G1` | 7.0 h (official) | **31.9 min** | **13.2×** (7.3× vla-eval, 2.2× RLinf) | [📊](docs/results.md#robotwin-easy) |
| [StarVLA (`Qwen3-VL`)](https://huggingface.co/StarVLA/Qwen3-VL-OFT-Robotwin2) | 5,000 ep., 4× RTX PRO 5000, `K60/G8` | 17.5 h (official) | **66.4 min** | **15.8×** | [📊](docs/results.md#robotwin-easy) |

### RoboDojo

126 episodes (42 `arx_x5` tasks × 3 layouts) on one RTX 4090, matching upstream success rate (20.6%, McNemar *p* = 1.0):

| Model | Configuration | Baseline | Kit | Speedup | Details |
| --- | --- | ---: | ---: | ---: | :---: |
| [`Simate_beta`](https://huggingface.co/SIPAILab/sipai-robodojo-eval-ae) | `K2/G1` | 6.6 h (official) | **4.4 h** | **1.51×** | [📊](docs/results.md#robodojo) |

### RoboInF

16 episodes (8 tasks × `test` and `test_random`) on one A100 80 GB, matching every released prediction and outcome:

| Model | Configuration | Baseline | Kit | Speedup | Details |
| --- | --- | ---: | ---: | ---: | :---: |
| [GR00T N1.7](https://huggingface.co/JGuo666/GR00T-N1.7-RoboInF-C2C-30K) | `K4/G1` | 59.9 min (Kit, `K1/G1`) | **8.0 min** | **7.53×** | [📊](docs/results.md#roboinf) |

### RoboCasa365

250 episodes (`target50` × 5) on one RTX 4090, passing all native comparison checks:

| Model | Configuration | Baseline | Kit | Speedup | Details |
| --- | --- | ---: | ---: | ---: | :---: |
| [Diffusion Policy](https://huggingface.co/robocasa/robocasa365_checkpoints) | `K4/G2`, CUDA MPS | 163.5 min (Kit, unopt.) | **80.8 min** | **2.02×** (93.2 vs. 46.1 steps/s) | [📊](docs/results.md#robocasa365) |

### ManiSkill

1,100 episodes (11 official tasks) on one RTX 4090, matching all native records:

| Model | Configuration | Baseline | Kit | Speedup | Details |
| --- | --- | ---: | ---: | ---: | :---: |
| [Official PPO](https://huggingface.co/datasets/haosulab/ManiSkill_Demonstrations/tree/3558f72cf99d51d04a6ac4779e88b3da4bbf1628) | `K8/G1` (task-spread) | 7.1 min (Kit, `K1/G1`) | **3.0 min** | **2.33×** (182.7 s vs. 426.2 s) | [📊](docs/results.md#maniskill) |

### LIBERO-Pro

500 episodes on one 48 GiB RTX 4090 (`libero_goal_object`), with equivalent success rates (68.0% vs. 68.6%, 0/500 3-vs-3 opposite episodes):

| Model | Configuration | Baseline | Kit | Speedup | Details |
| --- | --- | ---: | ---: | ---: | :---: |
| [StarVLA (`Qwen2.5-VL`)](https://huggingface.co/StarVLA/Qwen2.5-VL-OFT-LIBERO-4in1) | `K16/G4`, CUDA MPS | 5.1 min (Kit, `K16/G4`) | **4.6 min** | **1.10×** (277.7 s vs. 305.2 s) | [📊](docs/results.md#libero-pro) |

## Architecture

![Overview of the RoboScope Kit evaluation architecture](docs/architecture.png)

*The example metrics are for 500 LIBERO-Long episodes with 12 Workers and 3 replicas on one RTX 4090. See the
[interactive overview](https://mint-sjtu.github.io/RoboScope-Kit/#design).*

## Contributing

Contributions are very welcome! 🎉 Bug reports, documentation fixes, new `Policy` examples, new benchmarks, and
performance work all help, and questions are contributions too. Open an
[Issue](https://github.com/MINT-SJTU/RoboScope-Kit/issues) to report a bug or propose a change, and read
[`CONTRIBUTING.md`](CONTRIBUTING.md) for the repository layout, how to set up a checkout, run the checks, and
what a pull request needs. Performance pull requests need a same-machine A/B measurement.

## Contributors

<a href="https://github.com/MINT-SJTU/RoboScope-Kit/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=MINT-SJTU/RoboScope-Kit" alt="RoboScope Kit contributors" />
</a>

## Acknowledgments

RoboScope Kit builds on many open-source projects. We thank the authors of:

- **Benchmarks** whose evaluators Kit wraps:
  [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO),
  [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus),
  [LIBERO-Pro](https://github.com/Zxy-MLlab/LIBERO-PRO),
  [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin),
  [RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo),
  [RoboInF](https://github.com/SJTU-DeepVisionLab/RoboInF),
  [RoboCasa](https://github.com/robocasa/robocasa),
  [CALVIN](https://github.com/mees/calvin),
  [MetaWorld](https://github.com/Farama-Foundation/Metaworld),
  [RLBench](https://github.com/stepjam/RLBench),
  [robomimic](https://github.com/ARISE-Initiative/robomimic),
  [SimplerEnv](https://github.com/simpler-env/SimplerEnv), and
  [ManiSkill](https://github.com/mani-skill/ManiSkill).
- **Simulators and motion planners** these benchmarks run on:
  [MuJoCo](https://github.com/google-deepmind/mujoco),
  [robosuite](https://github.com/ARISE-Initiative/robosuite),
  [SAPIEN](https://github.com/haosulab/SAPIEN),
  [Isaac Sim](https://github.com/isaac-sim/IsaacSim),
  [Isaac Lab](https://github.com/isaac-sim/IsaacLab),
  [PyBullet](https://github.com/bulletphysics/bullet3),
  [CoppeliaSim](https://www.coppeliarobotics.com/),
  [PyRep](https://github.com/stepjam/PyRep), and
  [cuRobo](https://github.com/NVlabs/curobo).
- **Models** the example Policies serve: [StarVLA](https://github.com/starVLA/starVLA), whose checkpoints
  produce the headline speedups, [OpenVLA](https://github.com/openvla/openvla),
  [X-VLA](https://github.com/2toINF/X-VLA), [PerAct](https://github.com/peract/peract),
  [Diffusion Policy](https://github.com/robocasa-benchmark/diffusion_policy),
  [Isaac GR00T](https://github.com/NVIDIA/Isaac-GR00T),
  [RT-1-X](https://github.com/google-deepmind/open_x_embodiment), [Octo](https://github.com/octo-models/octo),
  and [NEWT](https://github.com/nicklashansen/newt).
- **Related evaluation systems:** [vla-eval](https://github.com/allenai/vla-evaluation-harness) evaluates
  vision-language-action models across simulation benchmarks with batch-parallel evaluation;
  [RLinf](https://github.com/RLinf/RLinf), an infrastructure for reinforcement learning of embodied models, runs
  parallel environment evaluation; and [XPolicyLab](https://github.com/XPolicyLab/XPolicyLab) separates policy
  inference from environment execution behind common observation and action schemas. Our
  [results](docs/results.md) compare RoboScope Kit with vla-eval and RLinf.

## Citation

If you find RoboScope Kit helpful in your research, please consider citing our work:

```bibtex
@misc{wu2026roboscopekit,
  title         = {RoboScope Kit: Unified Interfaces for Fast and Scalable Embodied-AI Evaluation},
  author        = {Wu, Deng-Ke and Jin, Yifan and Yang, Yida and Qian, Lei and Zhou, Zhaoye and Zhang, Hongru and Ye, Kai and Hu, Shuyuan and Mao, Yiran and Ye, Zewei and Zhao, Bo},
  year          = {2026},
  eprint        = {2611.03850},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO}
}
```

## License

Copyright 2026 RoboScope Team. Licensed under the Apache License, Version 2.0. See [`LICENSE`](LICENSE).

## Community

Ask questions, share your results, and discuss new benchmarks in
[GitHub Discussions](https://github.com/MINT-SJTU/RoboScope-Kit/discussions). Report bugs as
[Issues](https://github.com/MINT-SJTU/RoboScope-Kit/issues).

WeChat users can also scan the QR code to join the RoboScope Kit group (the invitation is valid before
December 9, 2026):

<img src="docs/community-qr.png" alt="WeChat QR code for the RoboScope Kit community" width="240">

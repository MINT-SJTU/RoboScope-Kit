# Multi-Host Evaluation (Beta)

Updated: 2026-12-10

RoboScope Kit scales a single evaluation across independent GPU hosts by assigning each host a deterministic
shard of Work Items (`position % N == shard_index`) and merging the finished shards into one `result.json`.

- **SSH-orchestrated mode (`--hosts`)** drives host setup, remote runtime builds, sharded evaluation, failure
  recovery, and automatic merging from one controller machine.
- **Manual sharding (`--shard-index` / `roboscope merge`)** lets external schedulers such as Slurm run each
  shard independently and merge the outputs afterwards.

## Requirements

- **Controller machine:** Linux or macOS, Python 3.11+ with `roboscope-kit` installed, and OpenSSH client
  tools (`ssh`, `ssh-copy-id`, `ssh-keygen`). No GPU or simulator runtime is needed on the controller.
- **Worker hosts:** Linux x86_64 with NVIDIA GPU(s) (except built-in `toy`), SSH access from the controller,
  the same `roboscope-kit` version, the same benchmark runtime and manifest, and identical checkpoint files at
  the paths passed to `roboscope eval`.

## Using SSH-orchestrated multi-host (`--hosts`)

### 1. Register hosts (`roboscope hosts`)

Register each worker host once. `hosts add` installs your SSH public key if the host still asks for a
password, installs the matching `roboscope-kit` version into `~/.local/share/roboscope-kit/<version>` whenever
the host does not already have that exact version on `PATH` (and always installs when `--wheel` is given),
probes the host's GPUs, CPU quota, runtimes, and free disk, and writes the entry to `~/.roboscope/hosts.json`
(or `$ROBOSCOPE_HOME/hosts.json`):

```bash
# Using an ~/.ssh/config alias, user@host, or ssh://user@host:port
roboscope hosts add gpu1 ssh://root@gpu1.example.com:2222
roboscope hosts add gpu2 gpu2 --dir /data/roboscope-runs

# Optional: install from a local wheel, use a mirror, or override a host proxy
roboscope hosts add gpu3 ssh://root@gpu3.example.com:2222 \
    --wheel ./dist/roboscope_kit-0.13.0.dev0-py3-none-any.whl \
    --index-url https://mirrors.cloud.tencent.com/pypi/simple \
    --env https_proxy= --env http_proxy=

# Optional: point at an existing roboscope binary without installing
roboscope hosts add gpu4 gpu4 --roboscope /opt/kit/bin/roboscope --no-install
```

Inspect or remove registered hosts at any time:

```bash
roboscope hosts              # table of kit version, GPUs, CPU quota, runtimes, free space
roboscope hosts --json       # machine-readable probe output
roboscope hosts remove gpu4  # remove a host from hosts.json
```

After upgrading `roboscope-kit` on the controller, re-run `roboscope hosts add` for each host so every host
runs the same version. `--hosts` also accepts unregistered SSH destinations directly.

### 2. Build benchmark runtimes across hosts (`roboscope build --hosts`)

Build a benchmark's simulator environment on multiple hosts in parallel:

```bash
roboscope build libero /data/runtimes/libero --hosts gpu1,gpu2
```

- `INSTALL_DIR` names a directory on each remote host. Omit it to use each host's default
  `$ROBOSCOPE_HOME/benchmarks/<benchmark>`.
- `--dry-run` checks reachability, kit version, OS requirements, and free disk on every host without building.
- `--env NAME=VALUE` passes an environment variable to every host; `--env HOST:NAME=VALUE` scopes it to one
  host in `--hosts` and overrides global `--env` regardless of argument order:

```bash
roboscope build metaworld /data/runtimes/metaworld --hosts gpu1,gpu2 \
    --env gpu2:https_proxy= \
    --env gpu2:UV_INDEX_URL=https://mirrors.cloud.tencent.com/pypi/simple
```

- `--accept-licenses` accepts third-party simulator licenses (`rlbench`, `robodojo`) non-interactively;
  `--no-mirror` disables automatic download mirror detection.
- `--detach` starts remote builds and exits immediately.
- Builds run detached from SSH and log to `<dir>/builds/<benchmark>-<kit version>-<digest>` on each host.
  Re-running the same `roboscope build --hosts` command follows builds still running, skips hosts that
  finished, and retries hosts that failed. Ctrl-C stops every running build; closing the terminal leaves them
  running.

### 3. Run sharded evaluation and merge (`roboscope eval --hosts`)

Pass `--hosts` with the comma-separated list of hosts to evaluate one shard per host and merge automatically:

```bash
roboscope eval libero libero_10 \
    --policy /opt/policy/run_policy.sh \
    --checkpoint /models/my-checkpoint \
    --runtime /data/runtimes/libero \
    --hosts gpu1,gpu2 \
    --output-dir ./runs/libero-2host
```

Key rules and flags:

- **Remote vs. local paths:** `--policy`, `--checkpoint`, and `--runtime` are paths **on the remote hosts**.
  `--output-dir` is a **local** directory on the controller (default `./roboscope-runs/<benchmark>-...`) where
  `hosts.json` and the merged `result.json` are written.
- **Preflight (`--dry-run`):** before starting any shard, the controller runs `roboscope eval --dry-run` on
  each host and aborts if any host is unreachable, runs a different kit version, has a different benchmark
  manifest digest, has different checkpoint file names or sizes, or lacks an NVIDIA GPU. Run with `--dry-run`
  to verify setup without launching shards.
- **Detached execution and recovery:** each shard runs detached on its host under
  `<dir>/<run-name>/shard-<i>` (or `<dir>/<run-name>/<suite>/shard-<i>` for multi-suite runs). Use `--detach`
  to return after launching. If the controller disconnects, is restarted, or one shard fails, re-run the exact
  same command with the same `--output-dir`: completed shards are kept, still-running shards are re-attached,
  failed shards are retried in `shard-<i>-retry<n>`, and the final merge runs once every shard succeeds.
  Ctrl-C stops every running shard; closing the terminal leaves them running.
- **Automatic merge:** when all shards finish, the controller copies only the merge inputs (`manifest.json`,
  `result.json`, `evaluation-config.json`, `queue/completed`) from hosts `1..N-1` through the controller to
  host `0`, runs `roboscope merge` on host `0`, and downloads the merged `result.json` to local `--output-dir`.
- **Concurrency and autotune:** standard flags (`--concurrency`, `--replicas`, `--cuda-mps`, `--tasks`,
  `--episodes`, `--eval-mode`, `--run-cache`) are forwarded to every shard. Without `--concurrency` /
  `--replicas`, each host autotunes on its own hardware.

## Manual sharding (`--shard-index` and `roboscope merge`)

For cluster schedulers (such as Slurm) where each host is launched independently without SSH orchestration,
run shard `0..N-1` directly and merge afterwards:

```bash
# On host I (0 <= I < N)
roboscope eval robotwin demo_clean \
    --checkpoint /models/ckpt --runtime /data/robotwin --policy /opt/policy/serve.py \
    --shard-index I --shard-count N --output-dir ./runs/shard-I

# After all N shards finish, on any machine with the same benchmark runtime
roboscope merge robotwin demo_clean \
    --shard-dir ./runs/shard-0 --shard-dir ./runs/shard-1 \
    --output-dir ./runs/merged
```

Pass the same `--tasks` and `--episodes` flags to `roboscope merge` as were passed to the shards. When only
the shard `result.json` files are available (without the runtime or `queue/completed` trees), use
`roboscope_kit.runtime.benchmark.shard_reduce.merge_shard_results`.

## Results

Verified on commit `a71a5efc` (`roboscope-kit 0.13.0.dev0`) across two idle AutoDL `west-D` hosts (`h1`,
`h2`), comparing 1-host (`--hosts h1`) against 2-host (`--hosts h1,h2`, 250 + 250 episodes, merged
automatically).

### Testbed

- **Hardware (each host):** 1× RTX 4090 48 GiB (AutoDL `west-D` 48 GiB variant, VBIOS `95.02.3C.00.02`),
  Intel Xeon Platinum 8470Q (20-core cgroup `2000000 100000`), 96 GiB RAM, Linux `5.15.0-78-generic`.
- **Host NVIDIA drivers:** `h1` `620.73.04`, `h2` `595.71.05`.
- **Policy environment:** StarVLA commit `7e4a4736` on both hosts. Each Policy wrapper script sets
  `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1` (prevents OpenMP thread
  oversubscription inside the 20-core cgroup) and launches `examples/starvla/starvla_libero_policy.py` for
  LIBERO and `examples/starvla/starvla_policy.py` for RoboTwin with the matching benchmark config.

### Test commands

Host registration from the controller:

```bash
roboscope hosts add h1 ssh://root@<host1>:<port1> \
    --wheel ./dist/roboscope_kit-0.13.0.dev0-py3-none-any.whl --dir pr294-runs
roboscope hosts add h2 ssh://root@<host2>:<port2> \
    --wheel ./dist/roboscope_kit-0.13.0.dev0-py3-none-any.whl --dir pr294-runs
roboscope hosts
```

LIBERO-Long (`libero_10`, 10 tasks × 50 = 500 episodes,
[`StarVLA/Qwen2.5-VL-OFT-LIBERO-4in1`](https://huggingface.co/StarVLA/Qwen2.5-VL-OFT-LIBERO-4in1),
`K16/g4 --cuda-mps`):

```bash
# 1 host
roboscope eval libero libero_10 \
    --policy /root/pr294-bench/run_starvla_libero.sh \
    --checkpoint /dev/shm/starvla-libero \
    --runtime /root/pr294-bench/libero-rt \
    --concurrency 16 --replicas 4 --cuda-mps \
    --hosts h1 --output-dir ./out-libero500-1h

# 2 hosts (250 + 250 shards, automatic merge)
roboscope eval libero libero_10 \
    --policy /root/pr294-bench/run_starvla_libero.sh \
    --checkpoint /dev/shm/starvla-libero \
    --runtime /root/pr294-bench/libero-rt \
    --concurrency 16 --replicas 4 --cuda-mps \
    --hosts h1,h2 --output-dir ./out-libero500-2h
```

RoboTwin Easy (`demo_clean`, partial run: 50 tasks × `--episodes 10` = 500 of 5,000 full-suite episodes,
protocol `robotwin2-native-step-lim-v3` / `0fe7d15a`,
[`StarVLA/Qwen3-VL-OFT-Robotwin2`](https://huggingface.co/StarVLA/Qwen3-VL-OFT-Robotwin2), `K8/g1`):

```bash
# 1 host
roboscope eval robotwin demo_clean \
    --policy /root/pr294-bench/run_starvla_robotwin.sh \
    --checkpoint /dev/shm/starvla-robotwin \
    --runtime /root/pr294-bench/robotwin-rt \
    --episodes 10 --concurrency 8 --replicas 1 \
    --hosts h1 --output-dir ./out-rt500-1h

# 2 hosts (250 + 250 shards, automatic merge)
roboscope eval robotwin demo_clean \
    --policy /root/pr294-bench/run_starvla_robotwin.sh \
    --checkpoint /dev/shm/starvla-robotwin \
    --runtime /root/pr294-bench/robotwin-rt \
    --episodes 10 --concurrency 8 --replicas 1 \
    --hosts h1,h2 --output-dir ./out-rt500-2h

# Same-driver control on h2 (verifies shard-1 bit-exactness on driver 595.71.05)
roboscope eval robotwin demo_clean \
    --policy /root/pr294-bench/run_starvla_robotwin.sh \
    --checkpoint /dev/shm/starvla-robotwin \
    --runtime /root/pr294-bench/robotwin-rt \
    --tasks beat_block_hammer --episodes 10 --concurrency 8 --replicas 1 \
    --hosts h2 --output-dir ./out-rt-bbh-h2
```

### Summary

| Benchmark | Configuration | Hosts | Success | Total steps | Wall-clock (`wall_s`) | Eval time | Agg. throughput | Speedup (wall / eval) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LIBERO-Long (`libero_10`, 500 ep.) | `K16/g4 --cuda-mps` | 1 (`h1`) | 450/500 (90.0%) | 136,357 | 600.8 s (10.0 min) | 519.6 s (8.7 min) | 262.4 steps/s | 1.00× |
| LIBERO-Long (`libero_10`, 500 ep.) | 250 + 250 (`merged: true`) | 2 (`h1,h2`) | 446/500 (89.2%) | 137,727 | 370.0 s (6.2 min) | 285.0 s (4.8 min) | 483.3 steps/s | **1.62×** / **1.82×** |
| RoboTwin Easy (`demo_clean`, partial 500/5,000 ep.) | `K8/g1` | 1 (`h1`) | 236/500 (47.2%) | 210,414 | 2,062.0 s (34.4 min) | 2,009.1 s (33.5 min) | 104.7 steps/s | 1.00× |
| RoboTwin Easy (`demo_clean`, partial 500/5,000 ep.) | 250 + 250 (`merged: true`) | 2 (`h1,h2`) | 235/500 (47.0%) | 211,613 | 1,132.9 s (18.9 min) | 1,075.7 s (17.9 min) | 196.7 steps/s | **1.82×** / **1.87×** |

Wall-clock time (`wall_s` in `hosts.json`) is the end-to-end `roboscope eval --hosts` job after preflight,
including model loading (57–79 s for LIBERO, 14–15 s for RoboTwin), remote shard copy, and `roboscope merge`
(7–9 s combined). Eval time is `max(shard evaluation_s)` across shards, and aggregate throughput is
`total_steps / eval_time` (merged `result.json` `max(shard elapsed_s)` gives `527.5 s → 292.6 s`, `1.80×` on
LIBERO and `2,011.1 s → 1,077.9 s`, `1.87×` on RoboTwin).

### Per-shard breakdown

| Run | Shard | Host | Episodes | Successes | Steps | `evaluation_s` | `policy_load_s` | Mean GPU util |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LIBERO-Long (2 hosts) | `shard-0` | `h1` | 250 | 214 | 74,311 | 285.0 s | 57.2 s | 96.5% |
| LIBERO-Long (2 hosts) | `shard-1` | `h2` | 250 | 232 | 63,416 | 225.3 s | 79.2 s | 92.7% |
| RoboTwin Easy (2 hosts) | `shard-0` | `h1` | 250 | 121 | 114,935 | 1,075.7 s | 14.4 s | 53.5% |
| RoboTwin Easy (2 hosts) | `shard-1` | `h2` | 250 | 114 | 96,678 | 955.1 s | 15.1 s | 48.3% |

### Parity and recovery checks

- **RoboTwin exact parity (same driver):** all 500 seeds and instructions matched with 0 errors. On `h1`
  (driver `620.73.04`), `shard-0` matched the 1-host run on **250/250 outcomes and 250/250 terminal steps**
  (`114,935` vs. `114,935`). On `h2` (driver `595.71.05`), the standalone `beat_block_hammer` run matched
  `shard-1` on **10/10 outcomes and 10/10 terminal steps** (`2,560` vs. `2,560`).
- **RoboTwin cross-driver parity:** `h1` (`620.73.04`) and `h2` (`595.71.05`) differed only in host NVIDIA
  driver major version (SAPIEN Vulkan ray-tracing), giving 221/250 same outcomes and 159/250 same steps on
  `shard-1` while keeping aggregate success statistically identical (47.2% vs. 47.0%, `only_1h = 15`,
  `only_2h = 14`, exact two-sided McNemar *p* = `1.000`).
- **LIBERO-Long parity:** paired agreement was 468/500 (93.6%, `only_1h = 18`, `only_2h = 14`, McNemar
  *p* = `0.597`), within LIBERO's known `K > 1` worker-history global NumPy RNG variance.
- **Detached resume:** during the 1-host RoboTwin run, the controller restarted at 446/500 episodes; remote
  `shard-0` continued uninterrupted, and re-running the identical `roboscope eval --hosts` command re-attached
  before `shard-0` finished and completed all 500/500 episodes with 0 errors (without stalling `wall_s`).

### Multi-host runtime builds (`roboscope build --hosts`)

Verified on a separate two-host lab testbed: a macOS controller (`MacBook`) against two 24 GiB RTX 4090 Linux
hosts (`nodec` and `noded`, 30 CPUs each; `nodec` behind a local proxy with a standalone `micromamba` binary
outside default non-interactive `PATH`, `noded` direct China network with automatic mirror detection):

```bash
# Register both hosts from a local wheel
roboscope hosts add nodec <host-c> --wheel ./roboscope_kit-0.13.0.dev0-py3-none-any.whl \
    --index-url https://mirrors.cloud.tencent.com/pypi/simple --dir roboscope-build-test \
    --env http_proxy= --env https_proxy= --env HTTP_PROXY= --env HTTPS_PROXY=
roboscope hosts add noded <host-d> --wheel ./roboscope_kit-0.13.0.dev0-py3-none-any.whl \
    --index-url https://mirrors.cloud.tencent.com/pypi/simple --dir roboscope-build-test \
    --env http_proxy= --env https_proxy= --env HTTP_PROXY= --env HTTPS_PROXY=

# Parallel LIBERO runtime build (commit c70060e2, automatic mirrors)
roboscope build libero roboscope-build-test/libero-rt --hosts nodec,noded \
    --env nodec:PATH=<path-to-micromamba-dir>:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    --env noded:http_proxy= --env noded:https_proxy= \
    --env noded:HTTP_PROXY= --env noded:HTTPS_PROXY= \
    --env noded:GIT_CONFIG_GLOBAL=/dev/null

# Idempotent check after both hosts complete
roboscope build libero roboscope-build-test/libero-rt --hosts nodec,noded --json

# Parallel MetaWorld runtime build with host-scoped mirror overrides (commit a71a5efc)
roboscope build metaworld roboscope-pr294-test/mw-rt --hosts nodec,noded \
    --env nodec:UV_INDEX_URL=https://mirrors.cloud.tencent.com/pypi/simple \
    --env noded:http_proxy= --env noded:https_proxy= \
    --env noded:HTTP_PROXY= --env noded:HTTPS_PROXY= \
    --env noded:UV_PYTHON_INSTALL_MIRROR=https://registry.npmmirror.com/-/binary/python-build-standalone \
    --env noded:UV_INDEX_URL=https://mirrors.cloud.tencent.com/pypi/simple
```

| Benchmark | Commit | Host builds | Resume & idempotency | Post-build verification |
| --- | --- | --- | --- | --- |
| LIBERO | `c70060e2` | `nodec`: 7 min 18 s (3.2 GB, auto mirrors); `noded`: 7 min 46 s (3.2 GB, auto mirrors + `LIBERO_URL` on retry) | Resuming for `noded` skipped `nodec` (`already built`); rerun `--json` finished in 0.9 s (`already built` on both) | `roboscope check libero` passed on both hosts |
| MetaWorld | `a71a5efc` | `noded`: 67 s; `nodec`: resumed with `--env nodec:UV_INDEX_URL=...` | Resuming for `nodec` skipped `noded` (`already built`) | 2-host 12-ep GPU eval matched 1-host on 12/12 episodes |

## Known limits

- **Static modulo load balance:** `position % N` assigns even/odd items statically without accounting for task
  length or heterogeneous GPU speeds. In the 2-host measurements above, `shard-0` processed 17–19% more steps
  than `shard-1`, which accounts for the sub-linear eval speedup (`1.82×–1.87×`).
- **Bit-exact cross-host rendering:** benchmarks using GPU ray-tracing (such as RoboTwin/SAPIEN Vulkan)
  require matching NVIDIA driver versions across hosts for episode-by-episode bit-exactness; mismatched
  drivers preserve aggregate scores.
- **Pre-staged checkpoints and Policy scripts:** `hosts add --wheel` transfers `roboscope-kit` wheels, and
  `eval --hosts` transfers only merge inputs (`manifest.json`, `result.json`, `evaluation-config.json`,
  `queue/completed`). Model checkpoints and Policy code must exist on every host before running
  `roboscope eval --hosts`.

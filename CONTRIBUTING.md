# Contributing to RoboScope Kit

Contributions are very welcome! 🎉 Bug reports, documentation fixes, new `Policy` examples, new benchmarks, and
performance work all help, and questions are contributions too. If you are unsure where to start, open an
[Issue](https://github.com/MINT-SJTU/RoboScope-Kit/issues) or ask in [GitHub Discussions](https://github.com/MINT-SJTU/RoboScope-Kit/discussions).

## How to contribute

- **Report a bug** with the command you ran, the `roboscope-kit` version, the benchmark and suite, what you
  expected, and the relevant logs from `--output-dir`.
- **Contribute a new benchmark.** New benchmarks are very welcome! Add its adapter under
  `packages/roboscope-kit/`, and its `benchmark-manifest.json` and `build-runtime.sh` under
  `benchmarks/<benchmark>/`, following the existing benchmarks. Pick a benchmark whose source, assets,
  success checker and baseline checkpoints are all public
  ([acceptance §0](packages/roboscope-kit/BENCHMARK_ACCEPTANCE.md)). Keep its official rules and scoring
  unchanged, and show that results match its official evaluator.
- **Propose larger design changes first.** For a change to the runtime's design or the public API, open an
  Issue so we can agree on the approach before you invest the time.
- **Open a pull request** from a branch of your fork. Keep it to one problem, describe what changed, why, and
  how you checked it, and run the checks in [Development](#development) before you push.

[`AGENTS.md`](AGENTS.md) has the full repository rules. The ones contributors most often need:

- **Titles** follow `type(scope): description` ([Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/)),
  in English. The type is one of `feat`, `fix`, `perf`, `docs`, `refactor`, `test`, `build`, `ci`, or
  `chore`; the scope is a benchmark or component, such as `robodojo`, `libero`, `sdk`, or `autotune`, or
  `repo` for repository-wide work. For example: `perf(robodojo): improve RoboDojo evaluation throughput`.
- **User-visible code changes add a note under `## Unreleased`** in `packages/roboscope-kit/CHANGELOG.md`
  (grouped under `### Added`, `### Changed`, `### Performance`, or `### Fixed`). Keep the development version
  in `pyproject.toml` and `uv.lock` unchanged; maintainers bump the version when cutting a release, as
  described in [Releases](#releases). Documentation-only changes need no changelog entry.
- **Simulator environments change only through `benchmarks/<benchmark>/build-runtime.sh`** and its pin
  files, so a clean build reproduces them. Do not patch an installed environment by hand.
- **Benchmark rules and scoring stay unchanged.** Keep each manifest consistent with its build script, and do
  not change frozen protocol values (such as the RoboTwin seed protocol) without regenerating what depends on
  them.
- **Keep the documentation consistent** when user-facing evaluation behavior changes: the top-level
  README, the package README, the protocol documents, and the example READMEs.
- **Compress README images** so the README loads fast: under 1 MB per README, 200 KB per still image and
  1 MB per animation, at no more than twice the displayed width. [`AGENTS.md`](AGENTS.md#documentation) lists
  the formats, tools, and the side-by-side check.

## Pull request merges

- Target `main` for regular pull requests (`release/*` only for maintainer backports).
- Maintainers squash and merge pull requests once `SDK compatibility gate` passes, using the PR title as the
  squash commit title.
- Delete the head branch after its PR is merged. Contributors can delete branches in their own forks;
  automatic deletion for a fork depends on the fork's settings.
- Before merging, check whether another open PR uses the head branch as its base. Deleting the branch can
  retarget that PR, so check its base and diff afterwards. Keep long-lived branches such as `website-dist`
  and active `release/*` branches.

## Coding agents are welcome

You may use coding agents and AI assistants (Claude Code, Codex, Antigravity) to write code,
tests, or documentation; point them to [`AGENTS.md`](AGENTS.md) for the repository rules. We especially
recommend Claude Opus 5.5 at medium reasoning effort and Gemini 4 Neon at high to xhigh reasoning effort. You remain the
author of what you submit: read and understand the whole change, run the checks yourself, be ready to explain
it in review, and make sure every number and test result in the description comes from a run that actually
happened.

## Performance changes need experimental evidence

Speed is a core promise of RoboScope Kit, and performance work is especially welcome. Because performance is
easy to mismeasure, a `perf` pull request, or any change claiming faster or lighter evaluation, must include
experimental evidence; a claim without measurements cannot be merged. Please provide:

1. **A same-machine A/B comparison:** the baseline commit and your change, run back to back on the same
   machine with the same benchmark, suite, checkpoint, episode count, and Worker, replica, and CUDA MPS
   settings. Numbers from different machines or days are not comparable.
2. **The setup and exact commands:** CPU, GPU model and count, driver and CUDA version, and the commit of
   each side, so a reviewer can reproduce the runs.
3. **The results:** evaluation wall-clock time (excluding initialization, concurrency search, and cleanup,
   unless the change targets them), steps/s or episodes/s, and any resource metric you claim to improve.
   Repeat each side when you can (three runs is a good default) and report the median and spread.
4. **Evidence that the evaluation is unchanged:** success outcomes that match the baseline (per-episode
   outcomes and terminal steps where the benchmark is deterministic, otherwise equivalent success rates),
   with every episode finished exactly once and no missing or duplicate records.
5. **The raw data:** the run summaries and logs of both sides, attached or linked.

Without the hardware for a full run, open a draft pull request with what you could measure (a `--quick-test`
run or a profile, say) and tell us; we are glad to help. Negative results are useful too: an attempt that did
not help, with its measurements, saves others from repeating it.


## Development

### Repository layout

| Path | Contents |
| --- | --- |
| `packages/roboscope-kit/` | The `roboscope-kit` package: public `Policy` API, protocol client and server, benchmark runtime, and the evaluation protocol documents |
| `benchmarks/<benchmark>/` | For CALVIN, Evo-DexBench, LIBERO, LIBERO-Plus, LIBERO-Pro, ManiSkill, MetaWorld, RLBench, RoboCasa GR-1 Tabletop, RoboCasa365, RoboDojo, RoboInF, RoboTwin, robomimic, and SimplerEnv: the `benchmark-manifest.json` and `build-runtime.sh`, which builds the pinned simulator environment; RoboTwin also has its launcher and seed-cache tooling. `benchmarks/toy/` ships the built-in NumPy quick-start benchmark |
| `examples/starvla/` | The StarVLA `Policy` and one demo per benchmark, including the configurations behind the RoboScope Kit technical report |
| `examples/openvla/` | An OpenVLA `Policy` example for the four fine-tuned LIBERO suites, with an official native runner and episode-by-episode comparison |
| `examples/xvla/` | An X-VLA `Policy` example: a stateful Policy serving several benchmarks |
| `examples/xpolicylab/` | An XPolicyLab `Policy` example: serves any XPolicyLab policy on RoboDojo, validated with Simate-beta |
| `examples/peract/` | A PerAct `Policy` example for RLBench, with PerAct's native `eval.py` runner and an episode-by-episode comparison |
| `examples/robocasa365_diffusion/` | A RoboCasa365 multi-task Diffusion Policy example for `pretrain_human300`, with a native rollout comparison |
| `examples/evo_dexbench_dp/` | An Evo-DexBench DP-C / DP-T `Policy` example: one upstream checkpoint per task group, with per-task native comparisons |
| `examples/robomimic/` | A robomimic model-zoo `Policy` example: per-episode RNN and RNG state, with a native comparison script |
| `examples/maniskill/` | ManiSkill PPO and visual Policy examples, pinned checkpoint catalogs, and native comparisons |
| `examples/rt1/` | An RT-1-X `Policy` example for SimplerEnv, with a runner for SimplerEnv's official scripts and an episode-by-episode comparison |
| `examples/roboinf/` | RoboInF `Policy` wrappers (GR00T N1.7, OpenPI, OpenWAM) |
| `ci/` | Build, compatibility, and PyPI release scripts used by GitHub Actions |

### Setup and checks

Install from source and run the checks:

```bash
cd packages/roboscope-kit
python -m pip install . pytest ruff matplotlib
PYTHONPATH=src:../.. python -m pytest tests -q
python -m ruff check src tests ../../benchmarks/robotwin
```

To build a benchmark's simulator environment and check it against the kit:

```bash
benchmarks/libero/build-runtime.sh ./runtimes/libero
SELF_TEST_OUTPUT=$(mktemp -d "${TMPDIR:-/tmp}/libero-self-test.XXXXXX")
roboscope check libero ./runtimes/libero/benchmark-manifest.json \
    --output-dir "$SELF_TEST_OUTPUT"
```

To reproduce the CI compatibility check on the built wheel and sdist, run these with the interpreter you
want to test:

```bash
python -m pip install build twine
bash ci/build-sdk.sh
bash ci/check-sdk.sh
```

Supported Python versions follow the official CPython release lifecycle, with Python 3.11 as the minimum.
The list lives in `packages/roboscope-kit/pyproject.toml` under `tool.roboscope.python-support`; CI reads it
to build its test matrix and fails when it drifts from the official lifecycle.

## Releases

Releases are published by GitHub Actions (`.github/workflows/sdk-compatibility.yml`) from version tags
(`v<version>`). Pull requests and pushes to `main` or `release/*` run the full compatibility matrix without
publishing.

1. Open and merge a `chore(release): release <version>` PR that sets `<version>` in
   `packages/roboscope-kit/pyproject.toml` and `uv.lock`, and dates the section
   `## <version> - <YYYY-MM-DD>` in `packages/roboscope-kit/CHANGELOG.md`.
2. Push the matching `v<version>` tag on the merged release commit.
3. CI validates the tag, `uv.lock`, and changelog section, builds the wheel and sdist once, tests them on
   every supported Python version, uploads them to PyPI with the `PYPI_API_TOKEN` repository secret, verifies
   the published hashes and a clean install, and creates the GitHub Release with attached artifacts and
   changelog notes.
4. On `main`, follow the release by bumping `pyproject.toml` and `uv.lock` back to the next `.dev0` version.

A version already on PyPI is skipped on upload while hash verification, install verification, and GitHub
Release asset syncing still run. To retry a failed release, run the `SDK compatibility` workflow manually on
the `v<version>` tag.

For an urgent patch to an older minor release after `main` has moved on, maintainers branch `release/0.X` on
demand from `v0.X.Y`, cherry-pick the fix via PR, prepare the patch release commit, and tag `v0.X.(Y+1)`.

By contributing, you agree that your contributions are licensed under the project's
[Apache License 2.0](LICENSE).

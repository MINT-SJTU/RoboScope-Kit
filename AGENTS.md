# RoboScope Kit Agent Guide

## Scope

This repository owns the `roboscope-kit` Python package (import name `roboscope_kit`), the benchmark
adapters, the benchmark manifests and simulator build scripts, and their documentation. Do not put robot control,
training, dataset collection, or generic LeRobot engine code here.

A change is complete when it is committed, verified, and merged.

## Where things live

| Path | Owns |
| --- | --- |
| `packages/roboscope-kit/` | The public `Policy` API, protocol client and server, benchmark runtime, and the evaluation protocol documents |
| `benchmarks/<benchmark>/` | The benchmark's `benchmark-manifest.json`, the `build-runtime.sh` that builds its pinned simulator environment, and its pin files; RoboTwin also has its launcher and seed-cache tooling. The built-in `toy` ships complete: its manifest, reference checkpoint, example Policy and guide, with no build script |
| `examples/starvla/` | The StarVLA `Policy` and one demo per benchmark, including the configurations behind the RoboScope Kit technical report |
| `examples/xvla/` | The X-VLA `Policy` example: a stateful Policy serving several benchmarks |
| `examples/xpolicylab/` | An XPolicyLab `Policy` example: serves any XPolicyLab policy on RoboDojo, validated with Simate-beta |
| `examples/peract/` | A PerAct `Policy` example for RLBench, with PerAct's native `eval.py` runner and an episode-by-episode comparison |
| `examples/robomimic/` | A robomimic model-zoo `Policy` example: per-episode RNN and RNG state, with a native comparison script |
| `examples/maniskill/` | ManiSkill PPO and visual Policy examples, pinned checkpoint catalogs, native comparisons and task-specific model limitations |
| `examples/rt1/` | An RT-1-X `Policy` example for SimplerEnv, with a runner for SimplerEnv's official scripts and an episode-by-episode comparison |
| `examples/gr00t/` | A GR00T N1.7 `Policy` example for BEHAVIOR: forwards to the checkpoint's native Python 3.10 server, with a native runner and an episode-by-episode comparison |
| `examples/behavior2026vla/` | A BEHAVIOR2026VLA (?0.5) `Policy` example for BEHAVIOR's `challenge_2026_rgb224` suite: runs the solution's Python 3.11 evaluation code in process, with a native runner |
| `ci/` and `.github/workflows/` | Build, compatibility, and PyPI release automation |

When a path moves, update the source and every caller directly. Do not add compatibility wrappers or
aliases for old paths or names.

## Simulator environments

`benchmarks/<benchmark>/build-runtime.sh <install-dir>` is the only way a simulator environment is built or
changed. Put every source pin, package pin, checksum, and source patch in that script or its pin files, so a
clean build from the committed script reproduces the environment. Do not patch an installed environment by
hand.

## Benchmark manifests

`benchmarks/<benchmark>/benchmark-manifest.json` defines what runs in each benchmark: its suites, protocol,
runtime paths, and evaluation defaults. Runtime paths are relative to the manifest's directory; the build
script copies the manifest into `<install-dir>`, where those paths resolve. Keep the manifest and its build
script consistent, and never change frozen protocol values (such as the RoboTwin seed protocol and
generation digests) without regenerating what depends on them.

Benchmark integrations and new suites follow `packages/roboscope-kit/BENCHMARK_ACCEPTANCE.md`;
work through them with the `.agents/skills/benchmark-integration` skill.
Integrate only benchmarks that anyone can reproduce from public materials, including the success checker
for every upstream split and every baseline checkpoint (acceptance §0).
Inventory the complete requested upstream task scope and validate every task; label partial work as
partial and do not claim full acceptance while tasks or native comparisons are missing.

## Branches, versioning, and releases

`main` is the active development branch and keeps a `.dev0` development version (for example `0.12.0.dev0`)
in `packages/roboscope-kit/pyproject.toml` and `packages/roboscope-kit/uv.lock`. Regular pull requests keep
that version unchanged and record user-visible changes under `## Unreleased` in
`packages/roboscope-kit/CHANGELOG.md`, grouped under `### Added`, `### Changed`, `### Performance`, or
`### Fixed` (Keep a Changelog format).

Versioning follows Semantic Versioning (`0.x.y` during Beta):

- Minor (`0.X.0`): new benchmark integrations, CLI changes, or breaking public API changes.
- Patch (`0.X.Y`): bug fixes, non-breaking performance improvements, and `build-runtime.sh` or manifest fixes.
- Pre-release (`0.X.Yrc1`, `0.X.Yb1`): tagged explicitly when early downstream validation via
  `pip install --pre` is needed.

GitHub Actions (`.github/workflows/sdk-compatibility.yml`) is the sole publisher and publishes only from
version tags (`v<version>`). Pull requests and pushes to `main` or `release/*` run the full compatibility
matrix without publishing.

To cut a release:

1. Verify the release scope on real GPU hardware as needed (including `roboscope check toy` and any modified
   benchmarks).
2. Open and merge a `chore(release): release <version>` PR that sets `<version>` in
   `packages/roboscope-kit/pyproject.toml` and `packages/roboscope-kit/uv.lock`, and moves the released notes
   from `## Unreleased` in `packages/roboscope-kit/CHANGELOG.md` into one categorized
   `## <version> - <YYYY-MM-DD>` section (`### Added`, `### Changed`, `### Performance`, `### Fixed`),
   leaving older published sections unchanged.
3. Push the matching `v<version>` tag on the merged release commit. GitHub Actions validates the tag,
   `uv.lock`, and changelog section, builds the wheel and sdist, runs the full Python compatibility matrix,
   uploads to PyPI with `PYPI_API_TOKEN`, verifies hashes and a clean install, and creates the GitHub Release
   with the changelog notes and attached artifacts. To retry a failed release, run the `SDK compatibility`
   workflow manually on the same `v<version>` tag.
4. On `main`, follow a release by bumping `pyproject.toml` and `uv.lock` back to the next `.dev0` version.

To patch an earlier minor release after `main` has moved ahead, create an on-demand `release/0.X` branch
from `v0.X.Y`, cherry-pick the fix via PR, prepare the patch release commit, and tag `v0.X.(Y+1)`.

## Documentation

Write everything in the repository in English: code, comments, documentation, and commit messages.

Keep READMEs brief and put protocol detail in the protocol documents.

Keep the package README, the protocol documents, and the example READMEs consistent whenever
user-facing evaluation behavior changes. After a `--profile` run, add what it found (date, machine,
configuration, Kit version) to the benchmark's own documentation and link it from the Findings list in
`packages/roboscope-kit/docs/profiling.md`; update that file's coverage table when a benchmark is first
profiled. The package README is also the PyPI project page, so link to
other repository files with absolute GitHub URLs.

Compress every image a README shows, so the README loads fast. Keep the total for one README under 1 MB, each
still image under 200 KB, and each animation under 1 MB. Store an image at no more than twice its displayed
width; a full-width README image displays at up to about 1,000 px, so store it at 2,000 px or less. Save
diagrams and screenshots as 256-color palette PNGs: build a palette that keeps every accent color, map the
image onto it with dithering so gradients stay smooth (Pillow `pal = img.quantize(256,
method=Image.Quantize.MAXCOVERAGE, kmeans=3)`, then `img.quantize(palette=pal,
dither=Image.Dither.FLOYDSTEINBERG)`), and run a lossless PNG optimizer such as `oxipng` on the result. Encode
animations as GIFs with one global palette and transparent inter-frame deltas (ImageMagick `-layers
OptimizeTransparency`), keeping the frame count and timing. Before committing, compare zoomed crops of the new
image with the original, covering every accent color, gradient and photo region, and keep the image as RGB
wherever a color shifts or a gradient bands. In the pull request, show that comparison side by side and list
both file sizes.

## Issue and PR titles

Use `type(scope): description` for new Issues and PRs, following
[Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/). Write titles and descriptions in
English.

- type (lowercase): `feat`, `fix`, `perf`, `docs`, `refactor`, `test`, `build`, `ci`, or `chore`. Use
  `chore` for tracking Issues.
- scope (required, lowercase): a benchmark or component name, such as `robodojo`, `libero-pro`, `sdk`, or
  `autotune`; use `repo` for repository-wide work. Reuse existing scopes.
- description: a concise statement of the problem or intended outcome.

Examples:

- `feat(robodojo): integrate RoboDojo simulation evaluation with a correctness baseline`
- `perf(robodojo): improve RoboDojo evaluation throughput`

## Pull request merges

Squash and merge pull requests into `main` (or `release/*` for backports) once `SDK compatibility gate`
passes, using the PR title as the squash commit title. Delete the head branch after its PR is merged; fork
contributors can delete their own branches. Before merging, check for open PRs that use the head branch as
their base: deleting it can retarget them, so check their base and diff afterwards. Keep long-lived branches
such as `website-dist` and active `release/*` branches.

## Python compatibility

`tool.roboscope.python-support` in `packages/roboscope-kit/pyproject.toml` is the source of truth for
interpreter support. Supported versions follow the official CPython bugfix/security lifecycle, with
Python 3.11 as the minimum for installation and for the shared source and API baseline. Python 3.8–3.10
are unsupported, including pinned simulator and model environments that import the package. Do not add
legacy interpreter tiers or workarounds.

Keep the distribution metadata, dependency resolution, Ruff, and CI consistent. On every declared
interpreter, CI must build and install the sdist and wheel, import every module, and run the existing
regressions. Change an existing test's compatibility syntax only after reproducing its failure. Check the
policy against the official release-cycle API with `python ci/python_support.py check`
(Python 3.11+).

## Checks

Run after every change:

```bash
cd packages/roboscope-kit
python -m pip install . pytest ruff matplotlib
PYTHONPATH=src:../.. python -m pytest tests -q
python -m ruff check src tests ../../benchmarks/robotwin
```

For a build script change, run `bash -n` and `shellcheck` on it. Real builds, simulator episodes, and model
loading need Linux x86_64, a GPU, and network access; after a build, check it with
`roboscope check <benchmark> <install-dir>`.

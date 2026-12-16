# LIBERO-Max runtime

Build the pinned Linux x86_64 simulator runtime with `roboscope build libero_max` (installs into
`~/.roboscope/benchmarks/libero_max` by default, or pass an explicit directory to
`build-runtime.sh <install-dir>`). The builder checks out `liberomax/LIBERO-MAX` at pinned commit
`01625e290b1aa07511bdc820781e635e851353cc` and LIBERO-PRO at `2b910b5b5f53016bef9907632f6f840f1ce2229c` (the
revision LIBERO-MAX was released on), downloads the LIBERO-Pro task files, links or builds the `libero_plus` and
`libero_pro` runtimes for their interpreters, checks all 29 pinned upstream files against
`upstream-files.sha256` and all 670 task files against `pro-files.sha256`, and runs `roboscope check libero_max`,
which re-checks both lists, the substrate source revisions and the substrate imports.

`query_interval` is negotiated automatically from `PolicyCapabilities.supported_action_chunk_sizes`
(falling back to `defaults.query_interval` in `benchmark-manifest.json`, default 16, the frozen manifests'
value).

> **Upstream license note:** As of commit `01625e29`, `liberomax/LIBERO-MAX` does not ship a `LICENSE`
> file. RoboScope Kit does not vendor or redistribute upstream LIBERO-MAX source or manifests;
> `build-runtime.sh` clones the pinned commit directly from GitHub on the user's machine.

See the [LIBERO-Max evaluation protocol](../../packages/roboscope-kit/LIBERO_MAX_EVALUATION_PROTOCOL.md)
for the frozen `max8000` (8,000 pairs) and `lite` (800 pairs) tracks, the paired execution that reuses
upstream's runtime and pair checks, and complete-denominator scoring rules.

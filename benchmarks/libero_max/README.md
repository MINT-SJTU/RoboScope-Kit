# LIBERO-Max runtime

Build the pinned Linux x86_64 simulator runtime with `roboscope build libero_max` (installs into
`~/.roboscope/benchmarks/libero_max` by default, or pass an explicit directory to
`build-runtime.sh <install-dir>`). The builder checks out `liberomax/LIBERO-MAX` at pinned commit
`01625e290b1aa07511bdc820781e635e851353cc`, verifies the SHA-256 digests of both frozen track
manifests (`max8000` and `lite`), links or builds the isolated `libero_plus` and `libero_pro`
substrate runtimes, checks all 27 pinned upstream files against `upstream-files.sha256`, and runs
`roboscope check libero_max`, which re-checks those files and the substrate source revisions.

> **Upstream license status (Acceptance §0):** As of commit `01625e29` (and upstream `main`
> `90536fe4`), `liberomax/LIBERO-MAX` does not ship an explicit `LICENSE` file. Maintainer review
> of license terms is required before promoting this integration out of draft.

See the [LIBERO-Max evaluation protocol](../../packages/roboscope-kit/LIBERO_MAX_EVALUATION_PROTOCOL.md)
for the frozen `max8000` (8,000 pairs) and `lite` (800 pairs) tracks, paired Base/Dynamic execution
audits, and complete-denominator scoring rules.

# LIBERO-Pro2.0 runtime

Build the pinned Linux x86_64 simulator runtime with `roboscope build libero_pro_2` (installs into
`~/.roboscope/benchmarks/libero_pro_2` by default, or pass a directory with `build-runtime.sh <install-dir>`). The
builder fetches `LIBERO-Pro-Team/LIBERO-Pro2.0` at `4e77e76`, replaces its 76 Git LFS pointers with the objects
listed in [`lfs-files.sha256`](lfs-files.sha256), checks all 1,688 BDDL files against the pinned task manifest,
installs the CPython 3.11.18 lock, and runs `roboscope check`. A download that fails stops the build with a
message; running it again continues where it stopped.

```bash
roboscope eval libero_pro_2 libero_10 --runtime <install-dir> --checkpoint <ckpt> --policy <policy.py>
```

The four suites are the held-out test split of each LIBERO suite (339 task-perturbation instances, 30 episodes
each). See the
[LIBERO evaluation protocol](../../packages/roboscope-kit/LIBERO_EVALUATION_PROTOCOL.md#12-libero-pro20) for
the frozen `libero-pro-2-v1` scope and the correctness baseline, and
[`examples/xvla`](../../examples/xvla/README.md#libero-pro20) for the X-VLA Policy and the native comparison.

# RoboTwin fixed inputs v3

The fixed inputs use evaluation protocol `robotwin2-native-step-lim-v3`. The Policy observation/action contract remains `robotwin2-v1`.

Both suites contain the manifest's ordered 50 tasks, each with exactly 100 expert-valid episodes. The archive is committed here as `seed-cache-v3.tar.gz`. `build-runtime.sh` copies it into the install directory, verifies its SHA256 against `benchmark-manifest.json`, extracts it into `seed-cache/`, removes stale `seed-cache-v*.tar.gz` archives, and builds one generation per suite under `seed-generations/`, failing unless each generation's digest equals the manifest's. Formal runs validate the generation again before evaluating. No other cache selects the inputs. `--episodes N` runs the first `N` seeds of every task and `--tasks` selects tasks; both validate the complete generation and keep each seed's instruction.

| Input | SHA256 |
| --- | --- |
| `seed-cache-v3.tar.gz` | `fcf53b772ab56fb689d041a2ab67b1ad28c42b219fc241e370b72e440aa073bc` |
| v3 `demo_clean` generation | `19a8bf12194614fd5639ce9db87c02927a33b86869f2bd2d6cbfbd721349d6e9` |
| v3 `demo_randomized` generation | `3c5b56f12474b4e0fce07eea31a4fa1b5a2c2c0b109af0cf3e0ca84b35750492` |
| `roboscope_robotwin_seed_scan.py` | `65ede3c93dbffc04355c1070159683af3fb22ebb43ce7dfc980e387d0e570737` |

## `demo_clean`

The 50 `demo_clean` `.pkl` files are byte-for-byte identical to the v2 archive (recovered from the preserved 2026-09-07 native-input snapshot, bundle SHA256 `97cab15f340598ae2254c75e694f66743fcccb91558c10ec8a847a9d45fb1197`, candidate start `1000000`, 0 / 5,000 overlap with official training demonstrations). Only the v3 generation digest changes because the protocol identity and scanner SHA256 are included in generation metadata. `demo_clean` scores remain directly comparable across v2 and v3, though shards from different protocol identities cannot be merged.

## `demo_randomized` (v3 replacement; v2 retired)

The v2 `demo_randomized` generation (`6def2325fa12b2e932aab080ac5a218a38e5857b7ebf40c50aeab8811ce35892`, generated on 2026-10-13/14 from `candidate_start: 0`) overlapped 3,762 / 5,000 episodes (75.2%) with the official RoboTwin 2.0 training seeds (`aloha-agilex_randomized_500/seed.txt`, whose maximum seed across all 50 tasks is 7,748). That v2 generation is retired, and `RoboTwinBenchmarkFactory` refuses to run or pass self-test against any existing runtime whose manifest still references it.

The v3 `demo_randomized` entries were generated on 2026-12-01 on a clean `build-runtime.sh` installation (Python 3.8.20, PyTorch 2.4.1+cu121, SAPIEN 3.0.0b1, mplib 0.2.1, cuRobo v0.7.8 at `d64c4b005459db10c5dd867d8b30a87d5bda9bdb`, RTX 4090 Ada compute capability 8.9, headless NVIDIA Vulkan EGL ICD `libEGL_nvidia.so.0`), scanning ascending candidates from `100000` per task to match upstream `RoboTwin/script/eval_policy.py` (`st_seed = 100000 * (1 + seed)` with `seed = 0`) and keeping the first 100 expert-valid seeds (`100000..101268`, 0 / 5,000 overlap with official training demonstrations). No Policy success results were used to select seeds.

The v3 scanner (`roboscope_robotwin_seed_scan.py`) adds two cold-equivalence guards so warm-process scanning matches single-seed native expert checks:

- `PlannerStateSnapshot` captures cuRobo's post-warmup `HaltonGenerator` states after `Robot.set_planner` and resets them along with `graph_planner` buffers before each seed's `play_once()`.
- `install_cluttered_table_reset_patch()` passes fresh default `xlim`/`ylim`/`zlim` lists into `Base_Task.get_cluttered_table()`, preventing upstream in-place mutation of mutable defaults across seeds for tasks with non-zero `table_xy_bias` (`dump_bin_bigbin`, `put_bottles_dustbin`).

Report v3 `demo_randomized` scores separately from retired v2 (and historical v1) scores.

## Source identities and upgrading an existing runtime

Source identities remain pinned in `benchmark-manifest.json`: RoboTwin base `c3ddfa8b97d5519efa828b075999bd0006778e5e`, prepared runtime `0fe7d15a86ae19d9411a52520683039cfc81d9ff`. The frozen archive, rather than rerunning the scanner, is the source of future evaluation inputs.

Existing RoboTwin runtimes already at pinned runtime commit `0fe7d15a86ae19d9411a52520683039cfc81d9ff` can be refreshed in place with:

```bash
roboscope build robotwin <existing-install-dir>
```

The build script reuses the verified RoboTwin checkout, assets, conda environment, and cuRobo build, replaces the seed archive with `seed-cache-v3.tar.gz`, verifies both v3 generations, and runs `roboscope check robotwin`. If an older runtime has a mismatched RoboTwin commit, build into a new empty directory instead.

## Autotune budget

From SDK 0.7.0b52, one autotune candidate can use the full 1,800-second total autotune budget so a cold RTX 4090 randomized baseline completes all representative episodes within the candidate limit.

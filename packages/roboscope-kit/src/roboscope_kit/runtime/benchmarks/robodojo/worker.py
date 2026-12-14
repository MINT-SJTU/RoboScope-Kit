# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Run a RoboDojo layout shard in the pinned simulator environment."""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import math
import os
import re
import select
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Sequence
from pathlib import Path

from roboscope_kit.benchmark_specs import ROBODOJO_CAMERAS, BenchmarkName
from roboscope_kit.licenses import accept_environment, how_to_accept, pending_licenses
from roboscope_kit.runtime.benchmark import EvaluationRecord, WorkerLoop, WorkItem, WorkResult
from roboscope_kit.runtime.benchmark.kit_path import kit_import_root

LAYOUT_PASSES = 3
# Why a layout has no record: RoboDojo skips a layout it finds unstable at reset and abandons one whose
# physics breaks, so its own evaluation reports fewer episodes. Neither is a success nor a failure.
NOT_EVALUATED = "not_evaluated_by_robodojo"
# Isaac reports a Vulkan allocation failure or CUDA MPS context teardown with these markers and then hangs
# instead of exiting, so the Worker watches the native log for them.
OOM_MARKER = b"ERROR_OUT_OF_DEVICE_MEMORY"
FATAL_CUDA_MARKERS = (
    OOM_MARKER,
    b"Wait for external semaphore failed",
    b"CUDA libs are present, but no suitable CUDA GPU was found",
)
_FATAL_MARKER_OVERLAP = max(len(marker) for marker in FATAL_CUDA_MARKERS)
OOM_POLL_S = 5.0
# A simulator that takes its first camera frames while several others are still starting can render them
# with a colour cast. A start slot is held from the launch until this long after the first observation.
START_HOLD_S = 5.0
START_POLL_S = 0.5
START_MEMORY_POLL_S = 5.0
START_MEMORY_LOG_S = 60.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-id", type=int, required=True)
    parser.add_argument("--gpu-id", required=True)
    parser.add_argument("--policy-socket", type=Path, required=True)
    parser.add_argument(
        "--action-representation", required=True,
        choices=("robodojo.x5-joint-v1", "robodojo.x5-ee-compact-quat-v1"),
    )
    parser.add_argument("--benchmark-python", type=Path, required=True)
    parser.add_argument("--benchmark-root", type=Path, required=True)
    parser.add_argument("--queue-dir", type=Path, required=True)
    parser.add_argument("--worker-state-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--unpaced-render", action="store_true")
    parser.add_argument("--control-state-reuse", action="store_true")
    parser.add_argument("--physics-threads", type=int, choices=(1, 4, 8))
    parser.add_argument("--deferred-batch-planner", action="store_true")
    parser.add_argument("--compact-physx-buffers", action="store_true")
    parser.add_argument("--headless-experience", action="store_true")
    parser.add_argument("--simulator-start-slots", type=int, default=0)
    parser.add_argument("--simulator-start-free-gpu-mib", type=int, default=0)
    parser.add_argument("--envs-per-worker", type=int, default=1)
    parser.add_argument("--fast-reset", action="store_true")
    parser.add_argument("--fast-rigid-physics", action="store_true")
    parser.add_argument("--render-warmup-frames", type=int, default=-1)
    parser.add_argument("--max-batch-size", type=int, default=1)
    parser.add_argument("--persistent-simulator", action="store_true")
    parser.add_argument("--step-observation-updates", action="store_true")
    parser.add_argument("--interactive-policy", action="store_true")
    parser.add_argument("--observation-stride", type=int, default=1)
    parser.add_argument("--observation-queue-size", type=int, choices=range(0, 11), default=0)
    parser.add_argument(
        "--camera-size", action="append", type=_camera_size, default=[],
        help="render one camera at a negotiated size, as FEATURE=HEIGHTxWIDTH",
    )
    args = parser.parse_args()
    if args.observation_queue_size and not args.step_observation_updates:
        parser.error("observation overlap requires step observation updates")
    if args.interactive_policy and (args.envs_per_worker != 1 or args.observation_queue_size):
        parser.error("interactive policies require one environment and no observation overlap")
    if args.simulator_start_slots < 0 or args.simulator_start_free_gpu_mib < 0:
        parser.error("simulator start slots and free GPU memory must be nonnegative")
    if args.simulator_start_free_gpu_mib and not args.simulator_start_slots:
        parser.error("a free GPU memory requirement needs simulator start slots")
    if args.observation_stride < 1:
        parser.error("observation stride must be positive")
    if args.envs_per_worker < 1:
        parser.error("envs per worker must be positive")
    if args.render_warmup_frames < -1:
        parser.error("render warmup frames must be >= -1")
    if args.max_batch_size < 1:
        parser.error("max batch size must be positive")
    return args


def _descendants(pid: int) -> list[int]:
    children: dict[int, list[int]] = {}
    for stat in Path("/proc").glob("[0-9]*/stat"):
        try:
            parent = int(stat.read_text().rsplit(")", 1)[1].split()[1])
        except (OSError, IndexError, ValueError):
            continue
        children.setdefault(parent, []).append(int(stat.parent.name))
    found, stack = [], [pid]
    while stack:
        for child in children.get(stack.pop(), []):
            found.append(child)
            stack.append(child)
    return found


def gpu_free_mib(gpu_id: str) -> int | None:
    """Free memory of one GPU in MiB, or ``None`` when ``nvidia-smi`` does not report it."""

    try:
        output = subprocess.run(
            ["nvidia-smi", f"--id={gpu_id}", "--query-gpu=memory.total,memory.used",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=30, check=True,
        ).stdout
        total, used = (int(value) for value in output.strip().splitlines()[0].split(","))
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None
    return total - used


def _gpu_slot_dir(output_dir: Path, gpu_id: str) -> Path:
    """Per-GPU lock directory so multi-GPU runs do not share start slots or free-VRAM budgets across GPUs."""
    token = re.sub(r"[^A-Za-z0-9_.-]+", "_", gpu_id.strip()) or "0"
    return output_dir / "simulator-start-slots" / f"gpu-{token}"


class StartGate:
    """Let at most ``slots`` simulators on one GPU be starting at once; zero slots disables the gate.

    The Workers on a GPU share ``directory``. A slot is an exclusive lock on one of its files, so a Worker
    that dies releases its slot. With ``free_gpu_mib``, a simulator is also launched only when its GPU has
    that much free memory for it and for every simulator launched from another slot on that GPU, whose
    memory is still growing. The Workers decide this one at a time.
    """

    def __init__(self, directory: Path, slots: int, *, gpu_id: str = "0", free_gpu_mib: int = 0) -> None:
        self.directory, self.slots = directory, slots
        self.gpu_id, self.free_gpu_mib = gpu_id, free_gpu_mib
        self._held: int | None = None
        self._slot = -1

    @property
    def held(self) -> bool:
        return self._held is not None

    def _try_lock(self, slot: int) -> int | None:
        descriptor = os.open(self.directory / f"slot-{slot}", os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(descriptor)
            return None
        return descriptor

    def _others_launched(self) -> int:
        count = 0
        for slot in range(self.slots):
            if slot == self._slot:
                continue
            descriptor = self._try_lock(slot)
            if descriptor is not None:
                os.close(descriptor)
            elif (self.directory / f"slot-{slot}").read_bytes():
                count += 1
        return count

    def acquire(self, log=None) -> None:
        if not self.slots or self.held:
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        while not self.held:
            for slot in range(self.slots):
                descriptor = self._try_lock(slot)
                if descriptor is not None:
                    os.ftruncate(descriptor, 0)
                    self._held, self._slot = descriptor, slot
                    break
            else:
                time.sleep(START_POLL_S)
        next_log = time.monotonic()
        while self.free_gpu_mib:
            with open(self.directory / "launch", "a") as deciding:
                fcntl.flock(deciding, fcntl.LOCK_EX)
                free = gpu_free_mib(self.gpu_id)
                needed = self.free_gpu_mib * (1 + self._others_launched())
                if free is None or free >= needed:
                    os.pwrite(self._held, b"launched", 0)
                    return
            if log is not None and time.monotonic() >= next_log:
                next_log = time.monotonic() + START_MEMORY_LOG_S
                print(f"[roboscope] waiting to start the simulator: GPU {self.gpu_id} has {free} MiB free, "
                      f"{needed} MiB needed", file=log, flush=True)
            time.sleep(START_MEMORY_POLL_S)

    def release(self) -> None:
        if self._held is not None:
            os.ftruncate(self._held, 0)
            os.close(self._held)
            self._held, self._slot = None, -1


def _run_once(command: list[str], root: Path, env: dict, log, log_path: Path, gate: StartGate) -> int:
    first_observation = log_path.with_name(f"{log_path.stem}.first-observation-{uuid.uuid4().hex}")
    env = {**env, "ROBOSCOPE_ROBODOJO_FIRST_OBSERVATION": str(first_observation)}
    gate.acquire(log)
    try:
        log.flush()
        attempt_start = position = log_path.stat().st_size
        process = subprocess.Popen(command, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT)
        release_at = next_scan = None
        while True:
            try:
                return process.wait(timeout=START_POLL_S if gate.held else OOM_POLL_S)
            except subprocess.TimeoutExpired:
                pass
            now = time.monotonic()
            if gate.held:
                if release_at is None and first_observation.exists():
                    release_at = now + START_HOLD_S
                if release_at is not None and now >= release_at:
                    gate.release()
                if next_scan is not None and now < next_scan:
                    continue
            next_scan = now + OOM_POLL_S
            with log_path.open("rb") as handle:
                handle.seek(max(attempt_start, position - _FATAL_MARKER_OVERLAP))
                chunk = handle.read()
                position = handle.tell()
            matched = next((marker for marker in FATAL_CUDA_MARKERS if marker in chunk), None)
            if matched is not None:
                for pid in [*_descendants(process.pid), process.pid]:
                    with contextlib.suppress(ProcessLookupError):
                        os.kill(pid, signal.SIGKILL)
                process.wait()
                # The marker text makes the Kit classify this Worker failure as an OOM, which lowers the GPU's
                # concurrency and requeues the shard instead of retrying it at the same concurrency.
                raise RuntimeError(
                    "CUDA out of memory: RoboDojo simulator ran out of GPU memory "
                    f"({matched.decode()}); see {log_path}"
                )
    finally:
        gate.release()
        first_observation.unlink(missing_ok=True)


def _run_evaluator(
    command: list[str], root: Path, env: dict, log, log_path: Path, gate: StartGate, gpu_id: str,
) -> None:
    # RoboDojo's resume manifest is keyed by run_id; preserve it across bounded
    # restarts for the upstream PhysX fatal-restart exit codes.
    for attempt in range(4):
        log.flush()
        attempt_start = log_path.stat().st_size
        returncode = _run_once(command, root, env, log, log_path, gate)
        if returncode == 0:
            return
        log.flush()
        with log_path.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            handle.seek(max(attempt_start, handle.tell() - 8192))
            tail = handle.read().decode("utf-8", errors="replace")
        if "librtx.scenedb" in tail and (incompatible := _detect_blackwell_595_gpu(gpu_id)):
            gpu_name, cap, driver = incompatible
            raise RuntimeError(
                f"RoboDojo crashed in Isaac Sim's RTX renderer (librtx.scenedb.plugin.so) on "
                f"{gpu_name} (compute capability {cap}) with NVIDIA driver {driver}. "
                "Isaac Sim 5.1 has a known ABI incompatibility with 595.x drivers on Blackwell "
                "GPUs (NVIDIA issue #677); use NVIDIA driver 580.xx or a non-Blackwell RTX GPU. "
                f"See {log_path}"
            )
        if returncode not in (99, 134, 139, -6, -11) or attempt == 3:
            raise RuntimeError(f"RoboDojo evaluator exited {returncode}; see {log_path}\n{tail}")


def _layout_rows(result_path: Path, layouts: list[int]) -> dict[int, dict]:
    """Rows of one evaluator pass by layout; each must be one of the requested layouts, at most once."""

    payload = json.loads(result_path.read_text(encoding="utf-8"))
    details = payload.get("details")
    if not isinstance(details, dict) or payload.get("eval_time") != len(details):
        raise RuntimeError(f"RoboDojo returned an inconsistent result; see {result_path}")
    rows = list(details.values())
    ids = [row.get("layout_id") if isinstance(row, dict) else None for row in rows]
    if len(set(ids)) != len(ids) or not set(ids) <= set(layouts):
        raise RuntimeError(
            f"RoboDojo returned incorrect layout IDs; expected a subset of {layouts}, got {ids}"
        )
    return {int(row["layout_id"]): row for row in rows}


_CAMERA_NAMES = dict(ROBODOJO_CAMERAS)


def _camera_size(value: str) -> tuple[str, int, int]:
    feature, separator, size = value.partition("=")
    if not separator or feature not in _CAMERA_NAMES:
        raise argparse.ArgumentTypeError(
            f"expected one of {', '.join(_CAMERA_NAMES)}=HEIGHTxWIDTH, got {value!r}"
        )
    try:
        height, width = (int(part) for part in size.lower().split("x"))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected FEATURE=HEIGHTxWIDTH, got {value!r}") from exc
    if height < 1 or width < 1:
        raise argparse.ArgumentTypeError(f"image size must be positive, got {value!r}")
    return feature, height, width


def camera_resolutions(sizes: list[tuple[str, int, int]]) -> dict[str, list[int]]:
    """RoboDojo camera name -> [width, height], the order of its camera templates."""

    resolutions: dict[str, list[int]] = {}
    for feature, height, width in sizes:
        camera = _CAMERA_NAMES[feature]
        if camera in resolutions:
            raise ValueError(f"camera size for {feature} is given twice")
        resolutions[camera] = [width, height]
    return resolutions


_PROXY_ENV_VARS = ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY")
_OMNIVERSE_REGISTRY_PROBE_URL = "https://ovextensionsprod.blob.core.windows.net/"
_OV_FIRST_LAUNCH_NOTIFIED = False


def _url_reachable(url: str, *, proxies: dict[str, str], timeout_s: float = 3.0) -> bool:
    """Return True when ``url`` answers any HTTP status (even 400/404) within ``timeout_s``."""

    opener = urllib.request.build_opener(urllib.request.ProxyHandler(proxies))
    request = urllib.request.Request(url, method="HEAD")
    try:
        with opener.open(request, timeout=timeout_s):
            return True
    except urllib.error.HTTPError:
        return True  # Reached the remote server over HTTPS.
    except OSError:
        return False


def _omniverse_proxy_env(env: dict[str, str], probe=_url_reachable) -> dict[str, str]:
    """Drop selective HTTP proxies that block NVIDIA's Omniverse CDN when direct HTTPS works."""

    scheme_keys = (("http", ("http_proxy", "HTTP_PROXY")), ("https", ("https_proxy", "HTTPS_PROXY")))
    proxies = {
        scheme: value
        for scheme, keys in scheme_keys
        if (value := next((env.get(key) for key in keys if env.get(key)), None))
    }
    if not proxies and not any(env.get(name) for name in ("all_proxy", "ALL_PROXY")):
        return env
    if proxies and probe(_OMNIVERSE_REGISTRY_PROBE_URL, proxies=proxies):
        return env
    if not probe(_OMNIVERSE_REGISTRY_PROBE_URL, proxies={}):
        return env
    cleaned = {key: value for key, value in env.items() if key not in _PROXY_ENV_VARS}
    print(
        "RoboDojo: configured HTTP proxy cannot reach NVIDIA's Omniverse extension registry while direct "
        "HTTPS works; bypassing proxy for the Isaac Sim subprocess.",
        file=sys.stderr,
        flush=True,
    )
    return cleaned


def _detect_blackwell_595_gpu(gpu_id: str) -> tuple[str, str, str] | None:
    """Return ``(gpu_name, compute_cap, driver_version)`` when ``gpu_id`` is Blackwell on driver 595+."""

    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,compute_cap,driver_version", "--format=csv,noheader"],
            env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu_id},
            capture_output=True, text=True, timeout=5.0, check=False,
        )
    except OSError:
        return None
    if result.returncode != 0:
        return None
    for line in result.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 3:
            continue
        name, cap, driver = parts[0], parts[1], parts[2]
        try:
            cap_major = int(cap.split(".", 1)[0])
            driver_major = int(driver.split(".", 1)[0])
        except ValueError:
            continue
        if cap_major >= 12 and driver_major >= 595:
            return name, cap, driver
    return None


def _note_first_ov_launch() -> None:
    """Tell users on a fresh account why the first Isaac Sim startup sits silent while fetching extensions."""

    global _OV_FIRST_LAUNCH_NOTIFIED
    if _OV_FIRST_LAUNCH_NOTIFIED:
        return
    exts = Path.home() / ".local" / "share" / "ov" / "data" / "exts" / "v2"
    try:
        cached = exts.is_dir() and any(exts.iterdir())
    except OSError:
        cached = True
    if not cached:
        print(
            f"RoboDojo: first Isaac Sim launch on this account downloads Omniverse extensions into "
            f"{Path.home() / '.local' / 'share' / 'ov'} and may take several minutes.",
            file=sys.stderr,
            flush=True,
        )
    _OV_FIRST_LAUNCH_NOTIFIED = True


def _isaac_shader_cache_dir(benchmark_python: Path) -> Path | None:
    """Locate Isaac Sim's portable ``nv_shadercache`` directory inside the benchmark environment."""
    env_root = benchmark_python.resolve().parent.parent
    for candidate in sorted(env_root.glob("lib/python*/site-packages/isaacsim/kit/cache")):
        if candidate.is_dir():
            return candidate / "nv_shadercache"
    return None


def _prepare_worker_shader_cache(benchmark_python: Path, worker_id: int) -> Path | None:
    """Give each concurrent simulator worker its own seeded NVIDIA Vulkan/GL shader cache.

    NVIDIA's ``GLCache`` holds an exclusive lock on its ``<hash>.toc`` / ``<hash>.bin`` pair for the
    entire lifetime of a Vulkan process. When multiple Isaac Sim workers share one
    ``driverShaderCachePath``, each concurrent worker misses the locked warm cache, creates a brand-new
    empty cache file, and recompiles ~180 MB of RTX shaders from scratch across all CPU cores.
    Isolating ``driverShaderCachePath`` per worker and seeding it once from the canonical warm cache
    eliminates cross-worker shader recompilation and CPU thrashing.
    """
    canonical = _isaac_shader_cache_dir(benchmark_python)
    if canonical is None:
        return None
    if worker_id == 0:
        canonical.mkdir(parents=True, exist_ok=True)
        return canonical
    worker_cache = canonical.parent / f"nv_shadercache-worker-{worker_id:03d}"
    worker_cache.mkdir(parents=True, exist_ok=True)
    lock_path = canonical.parent / ".nv_shadercache_seed.lock"
    with lock_path.open("a", encoding="utf-8") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        gl_root = canonical / "GLCache"
        if not gl_root.is_dir():
            return worker_cache
        bins = sorted(gl_root.rglob("*.bin"), key=lambda p: p.stat().st_size, reverse=True)
        if not bins or bins[0].stat().st_size < 1024 * 1024:
            return worker_cache
        src_bin = bins[0]
        src_toc = src_bin.with_suffix(".toc")
        if not src_toc.is_file():
            return worker_cache
        rel_dir = src_bin.parent.relative_to(canonical)
        dst_dir = worker_cache / rel_dir
        dst_dir.mkdir(parents=True, exist_ok=True)
        src_size = src_bin.stat().st_size
        dst_bin = dst_dir / src_bin.name
        dst_toc = dst_dir / src_toc.name
        if dst_bin.is_file() and dst_toc.is_file() and dst_bin.stat().st_size >= int(src_size * 0.95):
            return worker_cache
        for stale in dst_dir.glob("*"):
            if stale.is_file():
                stale.unlink(missing_ok=True)
        for src, dst in ((src_bin, dst_bin), (src_toc, dst_toc)):
            tmp = dst.with_suffix(dst.suffix + f".tmp-{os.getpid()}")
            shutil.copy2(src, tmp)
            tmp.replace(dst)
    return worker_cache


class PersistentSimulator:
    """Keep one Isaac Sim process alive across tasks on a Unix control socket."""

    def __init__(self, worker_id: int, state_dir: Path, log_path: Path, gate: StartGate) -> None:
        self.worker_id = worker_id
        self.state_dir = state_dir
        self.log_path = log_path
        self.gate = gate
        self._process: subprocess.Popen | None = None
        self._log_file = None
        self._log_pos = 0
        self._server_sock: socket.socket | None = None
        self._client_sock: socket.socket | None = None
        self._sock_path: Path | None = None
        self._sock_tmpdir: Path | None = None
        self._recv_buf = b""

    def _scan_fatal_markers(self) -> None:
        if self._process is None or not self.log_path.is_file():
            return
        with self.log_path.open("rb") as handle:
            handle.seek(max(0, self._log_pos - _FATAL_MARKER_OVERLAP))
            chunk = handle.read()
            self._log_pos = handle.tell()
        matched = next((marker for marker in FATAL_CUDA_MARKERS if marker in chunk), None)
        if matched is not None:
            self._kill_process()
            raise RuntimeError(
                "CUDA out of memory: RoboDojo simulator ran out of GPU memory "
                f"({matched.decode()}); see {self.log_path}"
            )

    def _kill_process(self) -> None:
        proc = self._process
        if proc is not None and proc.poll() is None:
            for pid in [*_descendants(proc.pid), proc.pid]:
                with contextlib.suppress(ProcessLookupError):
                    os.kill(pid, signal.SIGKILL)
            with contextlib.suppress(OSError):
                proc.wait(timeout=10)
        self._cleanup_handles()

    def _cleanup_handles(self) -> None:
        self.gate.release()
        for handle in (self._client_sock, self._server_sock, self._log_file):
            if handle is not None:
                with contextlib.suppress(OSError):
                    handle.close()
        self._client_sock = None
        self._server_sock = None
        self._log_file = None
        self._process = None
        self._recv_buf = b""
        if self._sock_path is not None:
            with contextlib.suppress(OSError):
                self._sock_path.unlink(missing_ok=True)
            self._sock_path = None
        if self._sock_tmpdir is not None:
            shutil.rmtree(self._sock_tmpdir, ignore_errors=True)
            self._sock_tmpdir = None

    def _make_socket_path(self) -> Path:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        candidate = self.state_dir / f"sim-{self.worker_id:03d}-{uuid.uuid4().hex[:8]}.sock"
        if len(str(candidate).encode("utf-8")) < 96:
            return candidate
        tmpdir = Path(tempfile.mkdtemp(prefix=f"rs-sim-{self.worker_id}-"))
        self._sock_tmpdir = tmpdir
        return tmpdir / "c.sock"

    def _read_line(self, *, first_observation: Path | None = None) -> tuple[dict | None, int | None]:
        """Wait for one JSON line from the simulator while monitoring gate and OOM markers."""
        release_at = None
        next_scan = time.monotonic() + OOM_POLL_S
        while True:
            if b"\n" in self._recv_buf:
                raw_line, self._recv_buf = self._recv_buf.split(b"\n", 1)
                return json.loads(raw_line.decode("utf-8")), None
            timeout = START_POLL_S if self.gate.held else OOM_POLL_S
            ready, _, _ = select.select([self._client_sock], [], [], timeout)
            if ready:
                data = self._client_sock.recv(65536)
                if not data:
                    rc = self._process.wait() if self._process is not None else 1
                    self._cleanup_handles()
                    return None, rc
                self._recv_buf += data
                continue
            now = time.monotonic()
            if self.gate.held:
                if release_at is None and first_observation is not None and first_observation.exists():
                    release_at = now + START_HOLD_S
                if release_at is not None and now >= release_at:
                    self.gate.release()
            if self._process is not None and self._process.poll() is not None:
                rc = self._process.returncode
                self._cleanup_handles()
                return None, rc
            if now >= next_scan:
                next_scan = now + OOM_POLL_S
                self._scan_fatal_markers()

    def _ensure_started(self, command_base: list[str], root: Path, env: dict) -> int:
        if self._process is not None and self._process.poll() is None and self._client_sock is not None:
            return 0
        self._cleanup_handles()
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_file = self.log_path.open("a", encoding="utf-8")
        self._log_pos = self.log_path.stat().st_size
        self._sock_path = self._make_socket_path()
        self._server_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._server_sock.bind(str(self._sock_path))
        self._server_sock.listen(1)
        self.gate.acquire(self._log_file)
        cmd = [*command_base, "--control_socket", str(self._sock_path)]
        self._log_file.flush()
        self._process = subprocess.Popen(
            cmd, cwd=root, env=env, stdout=self._log_file, stderr=subprocess.STDOUT,
        )
        next_scan = time.monotonic() + OOM_POLL_S
        while True:
            ready, _, _ = select.select([self._server_sock], [], [], START_POLL_S)
            if ready:
                self._client_sock, _ = self._server_sock.accept()
                break
            if self._process.poll() is not None:
                rc = self._process.returncode
                self._cleanup_handles()
                return rc
            now = time.monotonic()
            if now >= next_scan:
                next_scan = now + OOM_POLL_S
                self._scan_fatal_markers()
        msg, rc = self._read_line()
        if rc is not None:
            return rc
        if not isinstance(msg, dict) or msg.get("status") != "ready":
            self._kill_process()
            return 1
        return 0

    def run_pass(
        self, command_base: list[str], root: Path, env: dict, request: dict, gpu_id: str,
    ) -> None:
        first_obs = self.log_path.with_name(f"{self.log_path.stem}.first-observation-{uuid.uuid4().hex}")
        request = {**request, "first_observation": str(first_obs)}
        try:
            for attempt in range(4):
                attempt_start = self.log_path.stat().st_size if self.log_path.is_file() else 0
                rc = self._ensure_started(command_base, root, env)
                if rc == 0:
                    payload = (json.dumps(request) + "\n").encode("utf-8")
                    try:
                        self._client_sock.sendall(payload)
                        msg, rc = self._read_line(first_observation=first_obs)
                    except OSError:
                        rc = self._process.wait() if self._process is not None else 1
                        self._cleanup_handles()
                        msg = None
                    if rc is None:
                        if isinstance(msg, dict) and msg.get("status") == "ok":
                            return
                        error_text = msg.get("error") if isinstance(msg, dict) else repr(msg)
                        if isinstance(msg, dict) and msg.get("fatal"):
                            self._kill_process()
                            rc = 99
                        else:
                            raise RuntimeError(
                                f"RoboDojo persistent evaluator failed: {error_text}; see {self.log_path}"
                            )
                if self._log_file is not None:
                    self._log_file.flush()
                tail = ""
                if self.log_path.is_file():
                    with self.log_path.open("rb") as handle:
                        handle.seek(0, os.SEEK_END)
                        handle.seek(max(attempt_start, handle.tell() - 8192))
                        tail = handle.read().decode("utf-8", errors="replace")
                if "librtx.scenedb" in tail and (incompatible := _detect_blackwell_595_gpu(gpu_id)):
                    gpu_name, cap, driver = incompatible
                    raise RuntimeError(
                        f"RoboDojo crashed in Isaac Sim's RTX renderer (librtx.scenedb.plugin.so) on "
                        f"{gpu_name} (compute capability {cap}) with NVIDIA driver {driver}. "
                        "Isaac Sim 5.1 has a known ABI incompatibility with 595.x drivers on Blackwell "
                        "GPUs (NVIDIA issue #677); use NVIDIA driver 580.xx or a non-Blackwell RTX GPU. "
                        f"See {self.log_path}"
                    )
                if rc not in (99, 134, 139, -6, -11) or attempt == 3:
                    raise RuntimeError(f"RoboDojo evaluator exited {rc}; see {self.log_path}\n{tail}")
        finally:
            first_obs.unlink(missing_ok=True)

    def close(self) -> None:
        if self._client_sock is not None and self._process is not None and self._process.poll() is None:
            with contextlib.suppress(OSError):
                self._client_sock.sendall(b'{"cmd":"shutdown"}\n')
            with contextlib.suppress(subprocess.TimeoutExpired, OSError):
                self._process.wait(timeout=15)
        self._kill_process()


def run_item(
    args: argparse.Namespace, item: WorkItem, *, persistent_sim: PersistentSimulator | None = None,
) -> WorkResult:
    return run_batch(args, [item], persistent_sim=persistent_sim)[0]


def run_batch(
    args: argparse.Namespace, items: Sequence[WorkItem], *, persistent_sim: PersistentSimulator | None = None,
) -> list[WorkResult]:
    if not items:
        return []
    task = str(items[0].payload["task"])
    seed = int(items[0].payload["seed"])
    item_layouts: list[tuple[WorkItem, list[int]]] = []
    expected: list[int] = []
    seen_layouts: set[int] = set()
    for item in items:
        if str(item.payload["task"]) != task or int(item.payload["seed"]) != seed:
            raise ValueError("RoboDojo batch items must share task and seed")
        start, count = int(item.payload["start"]), int(item.payload["count"])
        if start < 0 or count < 1 or count != item.expected_results:
            raise ValueError("invalid RoboDojo layout shard")
        layouts = list(range(start, start + count))
        if any(layout in seen_layouts for layout in layouts):
            raise ValueError("duplicate layout in RoboDojo batch")
        seen_layouts.update(layouts)
        item_layouts.append((item, layouts))
        expected.extend(layouts)
    root = args.benchmark_root.resolve()
    if pending := pending_licenses(BenchmarkName.ROBODOJO, root.parent):
        raise RuntimeError(
            "RoboDojo requires accepting third-party license terms before evaluation.\n"
            + how_to_accept(pending, "roboscope build robodojo", root.parent)
        )

    logs = args.output_dir / "native-logs"
    logs.mkdir(parents=True, exist_ok=True)
    log_path = logs / f"worker-{args.worker_id:03d}-{items[0].item_id}.log"
    env = {
        **os.environ,
        # The Kit sets the Worker's CUDA_VISIBLE_DEVICES to its GPU, or to the GPU's slot in the run's
        # CUDA MPS session, whose client environment (CUDA_MPS_*) the simulator inherits here.
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", args.gpu_id),
        "PYTHONPATH": os.pathsep.join((str(root), str(root / "XPolicyLab"), str(kit_import_root()))),
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "ROBOSCOPE_INFERENCE_SOCKET": str(args.policy_socket.resolve()),
        # Camera frames go every control step; MessagePack avoids JSON/base64 encoding them.
        "ROBOSCOPE_POLICY_ENCODING": "msgpack",
        "ROBOSCOPE_ROBODOJO_ACTION_REPRESENTATION": args.action_representation,
        "ROBOSCOPE_ROBODOJO_STEP_UPDATES": "1" if args.step_observation_updates else "0",
        "ROBOSCOPE_ROBODOJO_INTERACTIVE": "1" if getattr(args, "interactive_policy", False) else "0",
        "ROBOSCOPE_ROBODOJO_SKIP_VIDEO": "1",
        "ROBOSCOPE_ROBODOJO_OBSERVATION_QUEUE_SIZE": str(args.observation_queue_size),
        "ROBOSCOPE_ROBODOJO_OBSERVATION_STRIDE": str(args.observation_stride),
        # The user accepted these terms, as checked above.
        **accept_environment(BenchmarkName.ROBODOJO),
        "ACCEPT_EULA": "Y",
    }
    # The build installs the tools the host lacks, such as ffmpeg, beside the simulator.
    tools = root.parent / "tools" / "bin"
    if tools.is_dir():
        env["PATH"] = os.pathsep.join((str(tools), env.get("PATH", os.defpath)))
    for name in (
        "ROBODOJO_UNPACED_RENDER", "ROBODOJO_CONTROL_STATE_REUSE",
        "ROBODOJO_PHYSICS_THREADS", "ROBODOJO_CAMERA_RESOLUTIONS",
        "ROBODOJO_DEFERRED_BATCH_PLANNER", "ROBODOJO_COMPACT_PHYSX_BUFFERS",
        "ROBODOJO_FAST_RESET", "ROBODOJO_FAST_RIGID_PHYSICS", "ROBODOJO_EVAL_BATCH",
        "ROBOSCOPE_ROBODOJO_RENDER_WARMUP_FRAMES",
    ):
        env.pop(name, None)
    if args.camera_size:
        env["ROBODOJO_CAMERA_RESOLUTIONS"] = json.dumps(camera_resolutions(args.camera_size), sort_keys=True)
    if args.unpaced_render:
        env["ROBODOJO_UNPACED_RENDER"] = "1"
    if args.control_state_reuse:
        env["ROBODOJO_CONTROL_STATE_REUSE"] = "1"
    if args.physics_threads is not None:
        env["ROBODOJO_PHYSICS_THREADS"] = str(args.physics_threads)
    if getattr(args, "deferred_batch_planner", False):
        env["ROBODOJO_DEFERRED_BATCH_PLANNER"] = "1"
    if getattr(args, "compact_physx_buffers", False):
        env["ROBODOJO_COMPACT_PHYSX_BUFFERS"] = "1"
    if getattr(args, "fast_reset", False):
        env["ROBODOJO_FAST_RESET"] = "1"
    if getattr(args, "fast_rigid_physics", False):
        env["ROBODOJO_FAST_RIGID_PHYSICS"] = "1"
    warmup_frames = getattr(args, "render_warmup_frames", -1)
    if warmup_frames >= 0:
        env["ROBOSCOPE_ROBODOJO_RENDER_WARMUP_FRAMES"] = str(warmup_frames)
    gate = StartGate(
        _gpu_slot_dir(args.output_dir, args.gpu_id), getattr(args, "simulator_start_slots", 0),
        gpu_id=args.gpu_id, free_gpu_mib=getattr(args, "simulator_start_free_gpu_mib", 0),
    )
    env = _omniverse_proxy_env(env)
    _note_first_ov_launch()
    headless_experience = root / "third_party/IsaacLab/apps/roboscope.headless.exact.kit"
    use_headless_experience = (
        getattr(args, "headless_experience", False) and headless_experience.is_file()
    )
    shader_cache = _prepare_worker_shader_cache(args.benchmark_python, args.worker_id)
    kit_args = "--enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera"
    if shader_cache is not None:
        kit_args += f" --/rtx/shaderDb/driverShaderCachePath={shader_cache}"
    base_command = [
        str(args.benchmark_python), "-u", str(root / "src/eval_client/main.py"),
        "--task_name", task, "--env_cfg_type", "arx_x5",
        "--enable_cameras", "--kit_args",
        kit_args,
        "--device_id", "0", "--policy_name", "RoboScopeKit", "--port", "1",
        "--protocol", "ws", "--policy_server_url", "ws://localhost:1",
        "--additional_info", "roboscope", "--seed", str(seed), "--host", "localhost", "--headless",
        *(("--experience", str(headless_experience)) if use_headless_experience else ()),
    ]
    configured_envs = max(1, int(getattr(args, "envs_per_worker", 1)))
    # RoboDojo skips a layout it finds unstable at reset and abandons one whose physics breaks; with no
    # spare seeds in a fixed shard, it returns without them. Evaluate the missing layouts again, which
    # recovers transient cases; a layout still missing after the last pass is excluded, as RoboDojo's
    # own evaluation leaves it out.
    rows: dict[int, dict] = {}
    result_paths = []
    if persistent_sim is not None:
        log_path = persistent_sim.log_path
        for attempt in range(LAYOUT_PASSES):
            missing = [layout for layout in expected if layout not in rows]
            num_envs = min(configured_envs, len(missing)) if attempt == 0 else 1
            run_id = f"roboscope-{uuid.uuid4().hex}"
            result_path = (
                root / "eval_result/RoboDojo" / task / "RoboScopeKit/arx_x5" / f"{seed}_roboscope" / run_id
                / "_result.json"
            )
            persistent_sim.run_pass(
                base_command,
                root,
                env,
                {
                    "cmd": "run",
                    "task_name": task,
                    "seed": seed,
                    "num_envs": num_envs,
                    "layout_ids": missing,
                    "eval_num": len(missing),
                    "run_id": run_id,
                    "eval_batch": num_envs > 1,
                },
                args.gpu_id,
            )
            new_rows = {}
            if result_path.is_file():
                result_paths.append(str(result_path))
                new_rows = _layout_rows(result_path, missing)
            for layout in missing:
                if layout in new_rows:
                    rows[layout] = new_rows[layout]
            if len(rows) == len(expected):
                break
    else:
        # Append, so a Worker that retries this item keeps the failed attempt's log.
        with log_path.open("a", encoding="utf-8") as log:
            for attempt in range(LAYOUT_PASSES):
                missing = [layout for layout in expected if layout not in rows]
                # Retry any layouts missed by a batched pass one-by-one so transient batch instability
                # falls back cleanly to single-env evaluation.
                num_envs = min(configured_envs, len(missing)) if attempt == 0 else 1
                command = [*base_command, "--num_envs", str(num_envs)]
                run_id = f"roboscope-{uuid.uuid4().hex}"
                result_path = (
                    root / "eval_result/RoboDojo" / task / "RoboScopeKit/arx_x5"
                    / f"{seed}_roboscope" / run_id / "_result.json"
                )
                env.update({
                    "ROBODOJO_RUN_ID": run_id,
                    "ROBODOJO_LAYOUT_IDS": json.dumps(missing),
                    "EVAL_NUM": str(len(missing)),
                })
                if num_envs > 1:
                    env["ROBODOJO_EVAL_BATCH"] = "1"
                else:
                    env.pop("ROBODOJO_EVAL_BATCH", None)
                _run_evaluator(command, root, env, log, log_path, gate, args.gpu_id)
                # RoboDojo exits 0 without a result file when it evaluated none of the requested layouts.
                new_rows = {}
                if result_path.is_file():
                    result_paths.append(str(result_path))
                    new_rows = _layout_rows(result_path, missing)
                for layout in missing:
                    if layout in new_rows:
                        rows[layout] = new_rows[layout]
                if len(rows) == len(expected):
                    break
    results: list[WorkResult] = []
    for item, layouts in item_layouts:
        excluded = [layout for layout in layouts if layout not in rows]
        records = []
        for layout in sorted(layouts):
            if layout not in rows:
                continue
            row = rows[layout]
            success, steps = row.get("success"), row.get("roboscope_steps")
            score, elapsed = row.get("score"), row.get("roboscope_elapsed_s")
            error = row.get("error")
            if error is not None and success is False:
                # RoboDojo records an episode that raised as a failed episode, without the Kit's step fields.
                steps = steps if type(steps) is int else 0
                elapsed = elapsed if isinstance(elapsed, (int, float)) else 0.0
            if (type(success) is not bool or type(steps) is not int or steps < 0
                    or not isinstance(score, (int, float)) or not math.isfinite(score) or not 0 <= score <= 1
                    or not isinstance(elapsed, (int, float)) or not math.isfinite(elapsed) or elapsed < 0):
                raise RuntimeError(f"invalid RoboDojo result for {task} layout {layout}: {row!r}")
            records.append(EvaluationRecord(
                record_id=f"{task}-{seed}-{layout:04d}",
                success=success,
                steps=steps,
                elapsed_s=float(elapsed),
                metadata={"task": task, "layout_id": layout, "score": float(score),
                          **({"error": str(error)} if error is not None else {})},
            ))
        results.append(WorkResult(
            item_id=item.item_id,
            group_id=item.group_id,
            worker_id=args.worker_id,
            records=tuple(records),
            metadata={"task": task, "result_paths": result_paths, "log_path": str(log_path),
                      **({"excluded_layouts": excluded} if excluded else {})},
            excluded=tuple(
                {"record_id": f"{task}-{seed}-{layout:04d}", "task": task, "layout_id": layout,
                 "reason": NOT_EVALUATED}
                for layout in excluded
            ),
        ))
    return results


def main() -> None:
    args = parse_args()
    persistent_sim: PersistentSimulator | None = None
    if getattr(args, "persistent_simulator", False):
        gate = StartGate(
            _gpu_slot_dir(args.output_dir, args.gpu_id),
            getattr(args, "simulator_start_slots", 0),
            gpu_id=args.gpu_id,
            free_gpu_mib=getattr(args, "simulator_start_free_gpu_mib", 0),
        )
        persistent_log = args.output_dir / "native-logs" / f"worker-{args.worker_id:03d}-persistent.log"
        persistent_sim = PersistentSimulator(args.worker_id, args.worker_state_dir, persistent_log, gate)
    try:
        if args.max_batch_size > 1:
            WorkerLoop(
                worker_id=args.worker_id,
                queue_dir=args.queue_dir,
                state_dir=args.worker_state_dir,
                prefer_previous_group=False,
            ).run_batch(
                lambda items: run_batch(args, items, persistent_sim=persistent_sim),
                max_batch_size=args.max_batch_size,
                align_to=args.envs_per_worker,
                spread_groups=True,
            )
        else:
            WorkerLoop(
                worker_id=args.worker_id,
                queue_dir=args.queue_dir,
                state_dir=args.worker_state_dir,
            ).run(lambda item: run_item(args, item, persistent_sim=persistent_sim))
    finally:
        if persistent_sim is not None:
            persistent_sim.close()


if __name__ == "__main__":
    main()

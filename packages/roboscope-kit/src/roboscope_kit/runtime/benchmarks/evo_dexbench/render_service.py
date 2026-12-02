# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Evo-DexBench render services for ``render_mode: central``: shared Vulkan renderers per GPU."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from roboscope_kit.runtime.benchmark.vulkan import nvidia_vulkan_icd_env


class EvoDexBenchRenderServices:
    """Start, restart and stop the central render services shared by Evo-DexBench Workers on a GPU."""

    def __init__(
        self,
        *,
        python: Path,
        benchmark_root: Path,
        asset_env: dict[str, str],
        allocator_env: dict[str, str],
        services_per_gpu: int,
        log_dir: Path,
        ready_timeout_s: float = 300.0,
    ) -> None:
        if services_per_gpu < 1:
            raise ValueError("Evo-DexBench render_services_per_gpu must be positive")
        self.python = python
        self.benchmark_root = benchmark_root
        self.asset_env = dict(asset_env)
        self.allocator_env = dict(allocator_env)
        self.services_per_gpu = services_per_gpu
        self.log_dir = log_dir
        self.ready_timeout_s = ready_timeout_s
        self.processes: dict[tuple[int, int], subprocess.Popen] = {}
        self.starts: dict[tuple[int, int], int] = {}
        self.assignments: dict[tuple[int, int], int] = {}
        self.socket_dir: Path | None = None

    def socket_for(self, gpu_device: str, gpu_slot: int, worker_id: int) -> Path:
        """Return the Unix socket of this Worker's service, starting or restarting it if needed."""
        assigned = sum(1 for slot, _ in self.assignments if slot == gpu_slot)
        index = self.assignments.setdefault((gpu_slot, worker_id), assigned % self.services_per_gpu)
        key = (gpu_slot, index)
        process = self.processes.get(key)
        if process is None or process.poll() is not None or not self._socket(key).exists():
            if process is not None:
                self._stop(process)
            self._start(key, gpu_device)
        return self._socket(key)

    def _socket(self, key: tuple[int, int]) -> Path:
        if self.socket_dir is None:
            self.socket_dir = Path(tempfile.mkdtemp(prefix="roboscope-evodex-render-"))
        gpu_slot, index = key
        return self.socket_dir / f"gpu{gpu_slot}-{index}.sock"

    def _start(self, key: tuple[int, int], gpu_device: str) -> None:
        socket_path = self._socket(key)
        socket_path.unlink(missing_ok=True)
        gpu_slot, index = key
        attempt = self.starts.get(key, 0)
        self.starts[key] = attempt + 1
        self.log_dir.mkdir(parents=True, exist_ok=True)
        log_path = self.log_dir / f"gpu{gpu_slot}-service-{index}-attempt-{attempt:03d}.log"
        env = {
            **os.environ,
            "PYTHONPATH": os.pathsep.join(
                filter(None, (str(self.benchmark_root), os.environ.get("PYTHONPATH")))
            ),
            "CUDA_VISIBLE_DEVICES": gpu_device,
            **nvidia_vulkan_icd_env(os.environ, benchmark="Evo-DexBench"),
            **self.asset_env,
            **self.allocator_env,
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        with log_path.open("w", encoding="utf-8") as log:
            process = subprocess.Popen(
                (
                    str(self.python),
                    "-m",
                    "dex_benchmark.evaluation.central_render",
                    "--socket",
                    str(socket_path),
                    "--parent-pid",
                    str(os.getpid()),
                ),
                cwd=self.benchmark_root,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        self.processes[key] = process
        deadline = time.monotonic() + self.ready_timeout_s
        while not socket_path.exists():
            if process.poll() is not None or time.monotonic() > deadline:
                self._stop(process)
                tail = log_path.read_text(encoding="utf-8", errors="replace")[-4000:]
                raise RuntimeError(
                    f"Evo-DexBench render service on GPU {gpu_device} did not start:\n{tail}"
                )
            time.sleep(0.1)

    @staticmethod
    def _stop(process: subprocess.Popen) -> None:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()

    def close(self) -> None:
        processes, self.processes = self.processes, {}
        for process in processes.values():
            self._stop(process)
        if self.socket_dir is not None:
            shutil.rmtree(self.socket_dir, ignore_errors=True)
            self.socket_dir = None


__all__ = ["EvoDexBenchRenderServices"]

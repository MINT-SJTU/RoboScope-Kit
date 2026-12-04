# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Run a RoboDojo layout shard in the pinned simulator environment."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import urllib.error
import urllib.request
import uuid
from pathlib import Path

from roboscope_kit.benchmark_specs import ROBODOJO_CAMERAS, BenchmarkName
from roboscope_kit.licenses import accept_environment, how_to_accept, pending_licenses
from roboscope_kit.runtime.benchmark import EvaluationRecord, WorkerLoop, WorkItem, WorkResult
from roboscope_kit.runtime.benchmark.kit_path import kit_import_root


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
    parser.add_argument("--async-video", action="store_true")
    parser.add_argument("--unpaced-render", action="store_true")
    parser.add_argument("--control-state-reuse", action="store_true")
    parser.add_argument("--physics-threads", type=int, choices=(1, 4, 8))
    parser.add_argument("--step-observation-updates", action="store_true")
    parser.add_argument("--observation-queue-size", type=int, choices=range(0, 11), default=0)
    parser.add_argument(
        "--camera-size", action="append", type=_camera_size, default=[],
        help="render one camera at a negotiated size, as FEATURE=HEIGHTxWIDTH",
    )
    args = parser.parse_args()
    if args.observation_queue_size and not args.step_observation_updates:
        parser.error("observation overlap requires step observation updates")
    return args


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


def run_item(args: argparse.Namespace, item: WorkItem) -> WorkResult:
    task = str(item.payload["task"])
    seed = int(item.payload["seed"])
    start, count = int(item.payload["start"]), int(item.payload["count"])
    layout_ids = item.payload.get("layout_ids", list(range(start, start + count)))
    if (
        start < 0 or count < 1 or count != item.expected_results
        or not isinstance(layout_ids, list) or len(layout_ids) != count
        or any(type(index) is not int or index < 0 for index in layout_ids)
        or len(set(layout_ids)) != count
    ):
        raise ValueError("invalid RoboDojo layout shard")
    root = args.benchmark_root.resolve()
    if pending := pending_licenses(BenchmarkName.ROBODOJO, root.parent):
        raise RuntimeError(
            "RoboDojo requires accepting third-party license terms before evaluation.\n"
            + how_to_accept(pending, "roboscope build robodojo", root.parent)
        )

    run_id = f"roboscope-{uuid.uuid4().hex}"
    output = root / "eval_result/RoboDojo" / task / "RoboScopeKit/arx_x5" / f"{seed}_roboscope" / run_id
    result_path = output / "_result.json"
    logs = args.output_dir / "native-logs"
    logs.mkdir(parents=True, exist_ok=True)
    log_path = logs / f"worker-{args.worker_id:03d}-{item.item_id}.log"
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": args.gpu_id,
        "PYTHONPATH": os.pathsep.join((str(root), str(root / "XPolicyLab"), str(kit_import_root()))),
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "ROBOSCOPE_INFERENCE_SOCKET": str(args.policy_socket.resolve()),
        # Camera frames go every control step; MessagePack avoids JSON/base64 encoding them.
        "ROBOSCOPE_POLICY_ENCODING": "msgpack",
        "ROBOSCOPE_ROBODOJO_ACTION_REPRESENTATION": args.action_representation,
        "ROBOSCOPE_ROBODOJO_STEP_UPDATES": "1" if args.step_observation_updates else "0",
        "ROBOSCOPE_ROBODOJO_OBSERVATION_QUEUE_SIZE": str(args.observation_queue_size),
        "ROBODOJO_RUN_ID": run_id,
        "ROBODOJO_LAYOUT_IDS": json.dumps(layout_ids),
        "EVAL_NUM": str(count),
        # The user accepted these terms, as checked above.
        **accept_environment(BenchmarkName.ROBODOJO),
        "ACCEPT_EULA": "Y",
    }
    # The build installs the tools the host lacks, such as ffmpeg, beside the simulator.
    tools = root.parent / "tools" / "bin"
    if tools.is_dir():
        env["PATH"] = os.pathsep.join((str(tools), env.get("PATH", os.defpath)))
    for name in (
        "ROBODOJO_ASYNC_VIDEO", "ROBODOJO_UNPACED_RENDER", "ROBODOJO_CONTROL_STATE_REUSE",
        "ROBODOJO_PHYSICS_THREADS", "ROBODOJO_CAMERA_RESOLUTIONS",
    ):
        env.pop(name, None)
    if args.camera_size:
        env["ROBODOJO_CAMERA_RESOLUTIONS"] = json.dumps(camera_resolutions(args.camera_size), sort_keys=True)
    if args.async_video:
        env["ROBODOJO_ASYNC_VIDEO"] = "1"
    if args.unpaced_render:
        env["ROBODOJO_UNPACED_RENDER"] = "1"
    if args.control_state_reuse:
        env["ROBODOJO_CONTROL_STATE_REUSE"] = "1"
    if args.physics_threads is not None:
        env["ROBODOJO_PHYSICS_THREADS"] = str(args.physics_threads)
    env = _omniverse_proxy_env(env)
    _note_first_ov_launch()
    command = [
        str(args.benchmark_python), "-u", str(root / "src/eval_client/main.py"),
        "--task_name", task, "--env_cfg_type", "arx_x5", "--num_envs", "1",
        "--enable_cameras", "--kit_args",
        "--enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera",
        "--device_id", "0", "--policy_name", "RoboScopeKit", "--port", "1",
        "--protocol", "ws", "--policy_server_url", "ws://localhost:1",
        "--additional_info", "roboscope", "--seed", str(seed), "--host", "localhost", "--headless",
    ]
    # RoboDojo's resume manifest is keyed by run_id; preserve it across bounded
    # restarts for the upstream PhysX fatal-restart exit codes.
    with log_path.open("w", encoding="utf-8") as log:
        for attempt in range(4):
            completed = subprocess.run(command, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT)
            if completed.returncode == 0:
                break
            log.flush()
            with log_path.open("rb") as handle:
                handle.seek(0, os.SEEK_END)
                handle.seek(max(0, handle.tell() - 8192))
                tail = handle.read().decode("utf-8", errors="replace")
            if "librtx.scenedb" in tail and (incompatible := _detect_blackwell_595_gpu(args.gpu_id)):
                gpu_name, cap, driver = incompatible
                raise RuntimeError(
                    f"RoboDojo crashed in Isaac Sim's RTX renderer (librtx.scenedb.plugin.so) on "
                    f"{gpu_name} (compute capability {cap}) with NVIDIA driver {driver}. "
                    "Isaac Sim 5.1 has a known ABI incompatibility with 595.x drivers on Blackwell "
                    "GPUs (NVIDIA issue #677); use NVIDIA driver 580.xx or a non-Blackwell RTX GPU. "
                    f"See {log_path}"
                )
            if completed.returncode not in (99, 134, 139, -6, -11) or attempt == 3:
                raise RuntimeError(
                    f"RoboDojo evaluator exited {completed.returncode}; see {log_path}\n{tail}"
                )

    if not result_path.is_file():
        raise RuntimeError(f"RoboDojo did not write results; see {log_path}")
    payload = json.loads(result_path.read_text(encoding="utf-8"))
    details = payload.get("details")
    if not isinstance(details, dict) or payload.get("eval_time") != count:
        raise RuntimeError(f"RoboDojo returned an incomplete shard; see {result_path}")
    rows = list(details.values())
    ids = [row.get("layout_id") for row in rows if isinstance(row, dict)]
    expected = sorted(layout_ids)
    if len(rows) != count or len(set(ids)) != count or sorted(ids) != expected:
        raise RuntimeError(f"RoboDojo returned incorrect layout IDs; expected {expected}, got {ids}")
    records = []
    for row in rows:
        layout = int(row["layout_id"])
        success, steps = row.get("success"), row.get("roboscope_steps")
        score, elapsed = row.get("score"), row.get("roboscope_elapsed_s")
        if (type(success) is not bool or type(steps) is not int or steps < 0
                or not isinstance(score, (int, float)) or not math.isfinite(score) or not 0 <= score <= 1
                or not isinstance(elapsed, (int, float)) or not math.isfinite(elapsed) or elapsed < 0):
            raise RuntimeError(f"invalid RoboDojo result for {task} layout {layout}: {row!r}")
        records.append(EvaluationRecord(
            record_id=f"{task}-{seed}-{layout:04d}",
            success=success,
            steps=steps,
            elapsed_s=float(elapsed),
            metadata={"task": task, "layout_id": layout, "score": float(score)},
        ))
    return WorkResult(
        item_id=item.item_id,
        group_id=item.group_id,
        worker_id=args.worker_id,
        records=tuple(records),
        metadata={"task": task, "result_path": str(result_path), "log_path": str(log_path)},
    )


def main() -> None:
    args = parse_args()
    WorkerLoop(
        worker_id=args.worker_id,
        queue_dir=args.queue_dir,
        state_dir=args.worker_state_dir,
    ).run(lambda item: run_item(args, item))


if __name__ == "__main__":
    main()

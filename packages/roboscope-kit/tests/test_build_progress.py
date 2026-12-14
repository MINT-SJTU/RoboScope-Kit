# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Tests for roboscope build progress UI, concurrent resumable downloads, and CLI flags."""

from __future__ import annotations

import hashlib
import io
import json
import os
import pty
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from roboscope_kit import build_fetch, build_hosts, build_ui, cli

REPO_ROOT = Path(__file__).resolve().parents[3]


class _ConcurrentRangeServer:
    """Threaded RFC 9110 HTTP server tracking concurrent Range downloads, drops, and errors."""

    def __init__(
        self,
        files: dict[str, bytes],
        *,
        ignore_range: bool = False,
        drop_first_after: int | None = None,
        delay_s: float = 0.0,
        fail_paths: dict[str, int] | None = None,
    ) -> None:
        self.files = files
        self.ignore_range = ignore_range
        self.drop_first_after = drop_first_after
        self.delay_s = delay_s
        self.fail_paths = dict(fail_paths or {})
        self.requests: list[tuple[str, str | None]] = []
        self.max_inflight = 0
        self._inflight = 0
        self._lock = threading.Lock()
        server_self = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                range_hdr = self.headers.get("Range")
                with server_self._lock:
                    server_self.requests.append((self.path, range_hdr))
                    req_num = len(server_self.requests)
                    server_self._inflight += 1
                    server_self.max_inflight = max(server_self.max_inflight, server_self._inflight)
                try:
                    if server_self.delay_s > 0:
                        time.sleep(server_self.delay_s)
                    if self.path in server_self.fail_paths:
                        code = server_self.fail_paths[self.path]
                        self.send_response(code)
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return
                    data = server_self.files.get(self.path)
                    if data is None:
                        self.send_response(404)
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return
                    if range_hdr and range_hdr.startswith("bytes=") and not server_self.ignore_range:
                        spec = range_hdr.split("=", 1)[1]
                        start_s, _, end_s = spec.partition("-")
                        start = int(start_s)
                        end = int(end_s) if end_s else len(data) - 1
                        end = min(end, len(data) - 1)
                        if start >= len(data) or start > end:
                            self.send_response(416)
                            self.send_header("Content-Range", f"bytes */{len(data)}")
                            self.send_header("Content-Length", "0")
                            self.end_headers()
                            return
                        chunk = data[start : end + 1]
                        self.send_response(206)
                        self.send_header("Accept-Ranges", "bytes")
                        self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
                        self.send_header("Content-Length", str(len(chunk)))
                        self.end_headers()
                        self.wfile.write(chunk)
                        return

                    self.send_response(200)
                    if not server_self.ignore_range:
                        self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    if server_self.drop_first_after is not None and req_num == 1:
                        self.wfile.write(data[: server_self.drop_first_after])
                        self.wfile.flush()
                        return
                    self.wfile.write(data)
                finally:
                    with server_self._lock:
                        server_self._inflight -= 1

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self._httpd.server_address[1]
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    def url(self, path: str) -> str:
        return f"http://127.0.0.1:{self.port}{path}"

    def __enter__(self) -> _ConcurrentRangeServer:
        self._thread.start()
        return self

    def __exit__(self, *args: object) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()


def test_chunked_concurrent_download_and_cached_skip(tmp_path: Path) -> None:
    payload = os.urandom(5 * 1024 * 1024)  # 5 MiB (> MIN_SPLIT_BYTES)
    digest = hashlib.sha256(payload).hexdigest()
    events_path = tmp_path / "events.jsonl"

    with _ConcurrentRangeServer({"/big.bin": payload}, delay_s=0.02) as srv:
        target = tmp_path / "downloads" / "big.bin"
        out = build_fetch.download_file(
            srv.url("/big.bin"),
            target,
            sha256=digest,
            expected_bytes=len(payload),
            connections=4,
            min_split_bytes=1024 * 1024,
            events_path=events_path,
        )
        assert out == target
        assert target.read_bytes() == payload
        assert not target.with_name("big.bin.part").exists()
        assert not target.with_name("big.bin.part.meta.json").exists()
        assert srv.max_inflight >= 2
        range_requests = [r for _, r in srv.requests if r is not None]
        assert len(range_requests) >= 4

        # Second call verifies cached file with zero HTTP requests.
        before = len(srv.requests)
        build_fetch.download_file(
            srv.url("/big.bin"),
            target,
            sha256=digest,
            expected_bytes=len(payload),
            connections=4,
            events_path=events_path,
        )
        assert len(srv.requests) == before

    events = [json.loads(line) for line in events_path.read_text(encoding="utf-8").splitlines()]
    states = [ev["state"] for ev in events if ev.get("type") == "download"]
    assert "downloading" in states
    assert "verifying" in states
    assert "done" in states
    assert "cached" in states


def test_chunked_resume_skips_completed_chunks(tmp_path: Path) -> None:
    payload = (b"RoboScope chunked resume block! " * 65536)  # 2 MiB
    digest = hashlib.sha256(payload).hexdigest()
    chunk_size = 512 * 1024  # 4 chunks of 512 KiB
    target = tmp_path / "archive.zip"
    part = tmp_path / "archive.zip.part"
    meta = tmp_path / "archive.zip.part.meta.json"

    # Pre-populate chunks 0 and 2 on disk and mark them completed in meta.
    buf = bytearray(len(payload))
    buf[0:chunk_size] = payload[0:chunk_size]
    buf[2 * chunk_size : 3 * chunk_size] = payload[2 * chunk_size : 3 * chunk_size]
    part.write_bytes(bytes(buf))
    meta.write_text(
        json.dumps({
            "schema_version": build_fetch.META_SCHEMA_VERSION,
            "total_bytes": len(payload),
            "chunk_size": chunk_size,
            "sha256": digest,
            "completed": [0, 2],
        }),
        encoding="utf-8",
    )

    seen_events: list[dict[str, object]] = []
    with _ConcurrentRangeServer({"/archive.zip": payload}) as srv:
        build_fetch.download_file(
            srv.url("/archive.zip"),
            target,
            sha256=digest,
            expected_bytes=len(payload),
            connections=2,
            min_split_bytes=chunk_size,
            progress_cb=seen_events.append,
        )
        assert target.read_bytes() == payload
        # Probe (0-0) + only the 2 missing chunks (chunks 1 and 3) should have been fetched.
        assert len(srv.requests) == 3
        fetched_ranges = {r for _, r in srv.requests}
        assert f"bytes={chunk_size}-{2 * chunk_size - 1}" in fetched_ranges
        assert f"bytes={3 * chunk_size}-{len(payload) - 1}" in fetched_ranges
        assert any(int(ev.get("resumed", 0)) == 2 * chunk_size for ev in seen_events)


def test_single_stream_resume_and_mirror_fallback(tmp_path: Path) -> None:
    payload = b"single-stream-payload-0123456789" * 4096
    digest = hashlib.sha256(payload).hexdigest()

    # 1. Server drops first transfer mid-stream -> resumes via Range.
    with _ConcurrentRangeServer({"/f.bin": payload}, drop_first_after=len(payload) // 3) as srv:
        target = tmp_path / "f1.bin"
        build_fetch.download_file(
            srv.url("/f.bin"),
            target,
            sha256=digest,
            expected_bytes=len(payload),
            connections=1,
        )
        assert target.read_bytes() == payload
        assert any(r is not None for _, r in srv.requests)

    # 2. Server ignores Range -> falls back to full 200 OK cleanly.
    with _ConcurrentRangeServer({"/f.bin": payload}, ignore_range=True) as srv:
        target = tmp_path / "f2.bin"
        build_fetch.download_file(
            srv.url("/f.bin"),
            target,
            sha256=digest,
            connections=4,
            min_split_bytes=1024,
        )
        assert target.read_bytes() == payload
        assert len(srv.requests) == 1  # Reuses initial 200 response directly!

    # 3. Primary URL 404 -> falls back to mirror URL.
    with _ConcurrentRangeServer({"/ok.bin": payload}, fail_paths={"/bad.bin": 404}) as srv:
        target = tmp_path / "f3.bin"
        build_fetch.download_file(
            [srv.url("/bad.bin"), srv.url("/ok.bin")],
            target,
            sha256=digest,
            connections=1,
        )
        assert target.read_bytes() == payload


def test_batch_concurrent_downloads_small_and_aggregate(tmp_path: Path) -> None:
    files = {f"/file_{i}.dat": f"payload-{i}-".encode() * 2048 for i in range(12)}
    events_path = tmp_path / "batch.jsonl"

    with _ConcurrentRangeServer(files, delay_s=0.01) as srv:
        specs = [
            build_fetch.DownloadSpec(
                urls=(srv.url(path),),
                target=tmp_path / "out" / path.lstrip("/"),
                sha256=hashlib.sha256(data).hexdigest(),
                expected_bytes=len(data),
                label=path.lstrip("/"),
            )
            for path, data in files.items()
        ]
        paths = build_fetch.download_batch(
            specs, jobs=4, connections=4, batch_label="Test batch", events_path=events_path,
        )
        assert len(paths) == 12
        assert srv.max_inflight >= 2
        for (_path, data), out_path in zip(files.items(), paths, strict=True):
            assert out_path.read_bytes() == data

    events = [json.loads(line) for line in events_path.read_text(encoding="utf-8").splitlines()]
    assert any(
        ev.get("unit") == "files" and ev.get("downloaded") == 12 and ev.get("state") == "done"
        for ev in events
    )


def test_build_dashboard_rendering_and_width_bounds(tmp_path: Path) -> None:
    buf = io.StringIO()
    dash = build_ui.BuildDashboard(
        "robotwin",
        tmp_path / "robotwin",
        mirrors_summary="pypi=tencent, hf=hf-mirror",
        concurrency_summary="8 streams",
        stream=buf,
        rich=True,
        width=84,
    )
    dash.set_stage("preflight", "done", "Preflight & mirrors")
    dash.set_stage("assets", "running", "Download & verify assets")
    dash.apply_event({
        "type": "download",
        "id": "objects.zip",
        "label": "objects.zip",
        "state": "downloading",
        "downloaded": 2_000_000_000,
        "total": 4_000_000_000,
        "resumed": 500_000_000,
        "speed_bps": 45_000_000.0,
        "streams": 8,
    })
    dash.apply_event({
        "type": "download",
        "id": "embodiments.zip",
        "label": "embodiments.zip",
        "state": "verifying",
        "downloaded": 100_000_000,
        "total": 200_000_000,
    })
    dash.apply_event({
        "type": "download",
        "id": "bg.zip",
        "label": "bg.zip",
        "state": "cached",
        "downloaded": 1_000_000,
        "total": 1_000_000,
    })
    dash.ingest_log_line("Fetching pinned assets...")

    lines = dash.render_frame_lines()
    assert lines[0].startswith("\x1b[38;5;240m╭")
    assert lines[-1].endswith("╯\x1b[0m")
    plain_text = "\n".join(build_ui._strip_ansi(line) for line in lines)
    assert "roboscope build" in plain_text
    assert "robotwin" in plain_text
    assert "objects.zip" in plain_text
    assert "50.0%" in plain_text
    assert "SHA-256" in plain_text
    assert "cached" in plain_text
    for line in lines:
        assert build_ui._display_width(line) == 84

    # Multi-host dashboard also aligns cleanly.
    mh = build_ui.MultiHostBuildDashboard(
        "libero",
        [
            {"host": "gpu1", "state": "built", "line": "done"},
            {
                "host": "gpu2",
                "state": "building",
                "started_at": time.time() - 35,
                "line": "Downloading assets",
            },
            {"host": "gpu3", "state": "skipped", "error": "unreachable"},
        ],
        stream=buf,
        rich=True,
        width=80,
    )
    mh_lines = mh.render_lines()
    for line in mh_lines:
        assert build_ui._display_width(line) == 80


def test_is_rich_tty_respects_env_and_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeTTY:
        def isatty(self) -> bool:
            return True

    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    assert build_ui.is_rich_tty(FakeTTY()) is True  # type: ignore[arg-type]
    assert build_ui.is_rich_tty(FakeTTY(), verbose=True) is False  # type: ignore[arg-type]
    assert build_ui.is_rich_tty(FakeTTY(), plain=True) is False  # type: ignore[arg-type]
    monkeypatch.setenv("NO_COLOR", "1")
    assert build_ui.is_rich_tty(FakeTTY()) is False  # type: ignore[arg-type]
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "dumb")
    assert build_ui.is_rich_tty(FakeTTY()) is False  # type: ignore[arg-type]


def test_run_build_command_live_pty_with_fetch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    payload = b"pty-build-test-payload!" * 4096
    digest = hashlib.sha256(payload).hexdigest()
    install_dir = tmp_path / "demo-rt"
    install_dir.mkdir()

    with _ConcurrentRangeServer({"/asset.bin": payload}) as srv:
        script = tmp_path / "fake-build.sh"
        script.write_text(
            f"""#!/usr/bin/env bash
set -euo pipefail
"{sys.executable}" -m roboscope_kit.build_fetch stage assets running "Download test asset"
"{sys.executable}" -m roboscope_kit.build_fetch get \\
  --url "{srv.url('/asset.bin')}" --sha256 "{digest}" \\
  --output "{install_dir}/asset.bin" --label "asset.bin"
echo "Finished fake build"
""",
            encoding="utf-8",
        )
        script.chmod(0o755)

        master_fd, slave_fd = pty.openpty()
        captured = bytearray()

        def reader() -> None:
            while True:
                try:
                    chunk = os.read(master_fd, 4096)
                except OSError:
                    break
                if not chunk:
                    break
                captured.extend(chunk)

        reader_thread = threading.Thread(target=reader, daemon=True)
        reader_thread.start()
        monkeypatch.delenv("NO_COLOR", raising=False)
        monkeypatch.setenv("TERM", "xterm-256color")
        try:
            with os.fdopen(slave_fd, "w", encoding="utf-8") as pty_stream:
                rc, log_path, _ = build_ui.run_build_command(
                    ["bash", str(script)],
                    env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "packages/roboscope-kit/src")},
                    benchmark="demo",
                    install_dir=install_dir,
                    mirrors_summary="pypi=tencent",
                    concurrency_summary="8 streams",
                    stream=pty_stream,
                )
            reader_thread.join(timeout=2.0)
        finally:
            os.close(master_fd)
            reader_thread.join(timeout=2.0)

        assert rc == 0
        assert (install_dir / "asset.bin").read_bytes() == payload
        assert log_path == install_dir / ".roboscope-build.log"
        assert "Finished fake build" in log_path.read_text(encoding="utf-8")
        rendered = captured.decode("utf-8", errors="replace")
        assert "roboscope build" in rendered
        assert "\x1b[?25h" in rendered  # cursor restored cleanly


def test_cli_build_jobs_validation_and_forwarding(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert cli.main(["build", "libero", "--jobs", "0"]) == cli.EXIT_USAGE
    assert cli.main(["build", "libero", "--jobs", "32"]) == cli.EXIT_USAGE

    seen_env: dict[str, str] = {}

    def fake_run(
        cmd: list[str], env: dict[str, str], check: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        seen_env.update(env)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setenv("ROBOSCOPE_HOME", str(tmp_path / "home"))
    args = cli.build_parser().parse_args(
        ["build", "libero", str(tmp_path / "rt"), "--no-mirror", "--jobs", "6", "--verbose"]
    )
    assert cli.command_build(args, run=fake_run) == cli.EXIT_OK
    assert seen_env[build_fetch.JOBS_ENV] == "6"
    assert seen_env[build_fetch.CONNECTIONS_ENV] == "6"

    # Multi-host make_builds records --jobs for remote forwarding.
    monkeypatch.setattr(
        build_hosts.hosts,
        "resolve_hosts",
        lambda _s: [{"name": "h1", "destination": "u@h1", "roboscope": ["roboscope"], "dir": "runs"}],
    )
    host_args = cli.build_parser().parse_args(["build", "libero", "--hosts", "h1", "-j", "4"])
    builds = build_hosts.make_builds(host_args)
    assert builds[0]["jobs"] == 4


@pytest.mark.parametrize(
    "relative",
    [
        "benchmarks/robotwin/build-runtime.sh",
        "benchmarks/libero_plus/build-runtime.sh",
        "benchmarks/libero_pro/build-runtime.sh",
        "benchmarks/rlbench/build-runtime.sh",
        "benchmarks/roboinf/build-runtime.sh",
        "benchmarks/maniskill/build-runtime.sh",
        "benchmarks/robodojo/build-runtime.sh",
        "benchmarks/robocasa365/build-runtime.sh",
    ],
)
def test_modified_build_scripts_bash_syntax(relative: str) -> None:
    script = REPO_ROOT / relative
    result = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


def test_concurrent_download_same_target_serialized(tmp_path: Path) -> None:
    payload = os.urandom(3 * 1024 * 1024)
    digest = hashlib.sha256(payload).hexdigest()
    target = tmp_path / "shared.bin"

    with _ConcurrentRangeServer({"/shared.bin": payload}, delay_s=0.015) as srv:
        url = srv.url("/shared.bin")
        # Launch two independent child processes racing for the exact same output path.
        cmd = [
            sys.executable,
            "-m",
            "roboscope_kit.build_fetch",
            "get",
            "--url",
            url,
            "--sha256",
            digest,
            "--output",
            str(target),
            "--connections",
            "2",
        ]
        env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "packages/roboscope-kit/src")}
        p1 = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        p2 = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        out1, err1 = p1.communicate(timeout=30)
        out2, err2 = p2.communicate(timeout=30)
        assert p1.returncode == 0, f"p1 failed: {out1}\n{err1}"
        assert p2.returncode == 0, f"p2 failed: {out2}\n{err2}"
        assert target.read_bytes() == payload
        assert not target.with_name(f"{target.name}.part").exists()


def test_run_build_command_interrupt_reaps_grandchild_process_group(tmp_path: Path) -> None:
    import signal

    pid_file = tmp_path / "grandchild.pid"
    install_dir = tmp_path / "rt"
    install_dir.mkdir()
    script = tmp_path / "spawn-grandchild.sh"
    script.write_text(
        f"""#!/usr/bin/env bash
set -euo pipefail
sleep 60 &
echo $! > "{pid_file}"
echo "grandchild-started"
wait
""",
        encoding="utf-8",
    )
    script.chmod(0o755)

    runner_code = f"""
import os, pty, sys
from pathlib import Path
from roboscope_kit import build_ui

master_fd, slave_fd = pty.openpty()
os.environ.pop("NO_COLOR", None)
os.environ["TERM"] = "xterm-256color"
try:
    with os.fdopen(slave_fd, "w", encoding="utf-8") as stream:
        build_ui.run_build_command(
            ["bash", {str(script)!r}],
            env=dict(os.environ),
            benchmark="demo",
            install_dir=Path({str(install_dir)!r}),
            stream=stream,
        )
finally:
    os.close(master_fd)
"""
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "packages/roboscope-kit/src")}
    proc = subprocess.Popen([sys.executable, "-c", runner_code], env=env, start_new_session=True)
    try:
        deadline = time.monotonic() + 10.0
        while not pid_file.is_file() or not pid_file.read_text(encoding="utf-8").strip():
            assert time.monotonic() < deadline, "grandchild did not start in time"
            time.sleep(0.05)
        grandchild_pid = int(pid_file.read_text(encoding="utf-8").strip())
        os.kill(proc.pid, signal.SIGINT)
        proc.wait(timeout=15)

        # Grandchild must already be dead (no orphan surviving SIGINT).
        alive = True
        for _ in range(20):
            try:
                os.kill(grandchild_pid, 0)
            except ProcessLookupError:
                alive = False
                break
            time.sleep(0.05)
        assert not alive, f"orphan grandchild PID {grandchild_pid} survived SIGINT"
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()


def test_build_dashboard_sanitizes_backspaces_and_respects_explicit_stages(tmp_path: Path) -> None:
    dash = build_ui.BuildDashboard("robodojo", tmp_path, rich=True, width=78)
    dash.set_stage("build", "running", "Build robodojo runtime", placeholder=True)
    dash.apply_event({"type": "stage", "id": "env", "state": "running", "title": "Create Python environment"})
    dash.apply_event({
        "type": "download", "id": "robodojo-assets", "label": "Assets", "state": "downloading",
        "unit": "bytes", "downloaded": 22_500_000_000, "total": 41_312_024_836,
        "resumed": 0, "speed_bps": 210_000_000, "streams": 32,
    })
    # Conda spinner backspaces and download log hints must not trigger regex stages
    # or break box borders.
    dash.ingest_log_line("Downloading and Extracting Packages: |\b/\b-\b\\ done\rFetching\x07 ok\b\bOK")
    frames = dash.render_frame_lines()
    assert all(build_ui._display_width(line) == 78 for line in frames)
    plain = "\n".join(build_ui._strip_ansi(line) for line in frames)
    assert "Build robodojo runtime" not in plain
    assert "Create Python environment" in plain
    assert "Download & verify assets" not in plain
    assert "ETA " in plain
    assert "Fetching OK" in plain

"""Tests for resumable asset downloads and staging safety in benchmark build scripts."""

from __future__ import annotations

import hashlib
import importlib.util
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from roboscope_kit import mirrors

REPO_ROOT = Path(__file__).resolve().parents[3]


def _extract_fetch_archive(script_path: Path) -> str:
    """Extract fetch_archive() from a build-runtime.sh script."""

    text = script_path.read_text(encoding="utf-8")
    start = text.index("fetch_archive()")
    end = text.index("\n}\n", start) + 3
    return text[start:end]


class _RangeDropServer:
    """RFC 9110 local HTTP server supporting Range, 416, mid-stream drops, and transient errors."""

    def __init__(
        self,
        payload: bytes,
        *,
        drop_first_after: int | None = None,
        ignore_range: bool = False,
        transient_status_once: int | None = None,
    ) -> None:
        self.payload = payload
        self.drop_first_after = drop_first_after
        self.ignore_range = ignore_range
        self.transient_status_once = transient_status_once
        self.requests: list[tuple[str, str | None]] = []
        server_self = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                range_header = self.headers.get("Range")
                req_num = len(server_self.requests) + 1
                server_self.requests.append((self.path, range_header))
                if server_self.transient_status_once is not None and req_num == 1:
                    self.send_response(server_self.transient_status_once)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return

                data = server_self.payload
                if range_header and range_header.startswith("bytes=") and not server_self.ignore_range:
                    start = int(range_header.split("=", 1)[1].split("-", 1)[0])
                    if start >= len(data):
                        self.send_response(416)
                        self.send_header("Content-Range", f"bytes */{len(data)}")
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return
                    chunk = data[start:]
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {start}-{len(data) - 1}/{len(data)}")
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
                    # Abruptly close socket mid-body to simulate unexpected EOF.
                    return
                self.wfile.write(data)

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

        self._httpd = HTTPServer(("127.0.0.1", 0), Handler)
        self.port = self._httpd.server_address[1]
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    def __enter__(self) -> _RangeDropServer:
        self._thread.start()
        return self

    def __exit__(self, *args: object) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()


@pytest.mark.parametrize(
    "relative",
    [
        "benchmarks/robotwin/build-runtime.sh",
        "benchmarks/libero_plus/build-runtime.sh",
        "benchmarks/robocasa/build-runtime.sh",
    ],
)
def test_build_scripts_bash_syntax(relative: str) -> None:
    script = REPO_ROOT / relative
    result = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


def test_robotwin_clones_curobo_before_asset_downloads_and_avoids_staging_downloads() -> None:
    text = (REPO_ROOT / "benchmarks/robotwin/build-runtime.sh").read_text(encoding="utf-8")
    curobo_clone = text.index('git clone --quiet --no-checkout "${CUROBO_URL}"')
    assets_loop = text.index("for relative in assets/background_texture")
    fetch_call = text.index('fetch_archive "${ASSETS_URL_BASE}/${archive}.zip"')
    assert curobo_clone < fetch_call < assets_loop
    assert 'DOWNLOADS_DIR="${INSTALL_DIR}/downloads"' in text
    assert "${STAGING}/RoboTwin/assets/${archive}.zip" not in text


def test_libero_plus_and_robocasa_use_persistent_downloads_dir() -> None:
    lp_text = (REPO_ROOT / "benchmarks/libero_plus/build-runtime.sh").read_text(encoding="utf-8")
    assert 'ASSETS_ZIP="${INSTALL_DIR}/downloads/assets.zip"' in lp_text
    assert 'ASSETS_ZIP="${STAGING}/assets.zip"' not in lp_text

    rc_text = (REPO_ROOT / "benchmarks/robocasa/build-runtime.sh").read_text(encoding="utf-8")
    assert 'ROBOCASA_DOWNLOAD_CACHE="${ROBOSCOPE_ROBOCASA_ASSETS_DIR:-${INSTALL_DIR}/downloads}"' in rc_text
    assert "${STAGING}/assets" not in rc_text


@pytest.mark.parametrize(
    "relative",
    [
        "benchmarks/robotwin/build-runtime.sh",
        "benchmarks/libero_plus/build-runtime.sh",
    ],
)
def test_fetch_archive_resumes_partial_and_recovers_from_corrupt_and_range_errors(
    tmp_path: Path, relative: str,
) -> None:
    helper = _extract_fetch_archive(REPO_ROOT / relative)
    payload = b"RoboScope resumable download test payload!\n" * 4096
    digest = hashlib.sha256(payload).hexdigest()

    def run_fetch(url: str, target: Path) -> subprocess.CompletedProcess[str]:
        driver = (
            "set -Eeuo pipefail\nsleep() { :; }\n"
            + helper
            + f'\nfetch_archive "{url}" "{digest}" "{target}"\n'
        )
        return subprocess.run(["bash", "-c", driver], capture_output=True, text=True, check=False)

    # 1. Server drops halfway on first request; fetch_archive resumes via Range and succeeds.
    with _RangeDropServer(payload, drop_first_after=len(payload) // 3) as srv:
        target = tmp_path / "d1" / "archive.zip"
        result = run_fetch(f"http://127.0.0.1:{srv.port}/archive.zip", target)
        assert result.returncode == 0, result.stderr
        assert target.read_bytes() == payload
        assert not target.with_name("archive.zip.part").exists()
        assert any(rng is not None for _, rng in srv.requests)

        # 2. Re-running fetch_archive when target already matches skips HTTP entirely.
        before = len(srv.requests)
        result2 = run_fetch(f"http://127.0.0.1:{srv.port}/archive.zip", target)
        assert result2.returncode == 0, result2.stderr
        assert len(srv.requests) == before

    # 3. Pre-existing short corrupt .part is discarded after digest mismatch and re-fetched cleanly.
    with _RangeDropServer(payload) as srv:
        target = tmp_path / "d2" / "archive.zip"
        target.parent.mkdir(parents=True)
        target.with_name("archive.zip.part").write_bytes(b"corrupt-prefix" * 10)
        result = run_fetch(f"http://127.0.0.1:{srv.port}/archive.zip", target)
        assert result.returncode == 0, result.stderr
        assert target.read_bytes() == payload

    # 4. Pre-existing full-size or oversized corrupt .part triggers HTTP 416; fetch_archive
    #    discards it and recovers cleanly on the next attempt.
    for case_name, bad_bytes in (
        ("fullcorrupt", b"Z" * len(payload)),
        ("oversize", b"X" * (len(payload) + 128)),
    ):
        with _RangeDropServer(payload) as srv:
            target = tmp_path / f"d4_{case_name}" / "archive.zip"
            target.parent.mkdir(parents=True)
            target.with_name("archive.zip.part").write_bytes(bad_bytes)
            result = run_fetch(f"http://127.0.0.1:{srv.port}/archive.zip", target)
            assert result.returncode == 0, f"{case_name}: {result.stderr}"
            assert target.read_bytes() == payload
            assert len(srv.requests) == 2

    # 5. Server that ignores Range (curl exit 33) recovers cleanly by discarding .part and restarting.
    with _RangeDropServer(payload, ignore_range=True) as srv:
        target = tmp_path / "d5" / "archive.zip"
        target.parent.mkdir(parents=True)
        target.with_name("archive.zip.part").write_bytes(payload[:512])
        result = run_fetch(f"http://127.0.0.1:{srv.port}/archive.zip", target)
        assert result.returncode == 0, result.stderr
        assert target.read_bytes() == payload
        assert len(srv.requests) == 2

    # 6. Transient HTTP 503 preserves existing .part so the next attempt resumes with Range.
    with _RangeDropServer(payload, transient_status_once=503) as srv:
        target = tmp_path / "d6" / "archive.zip"
        target.parent.mkdir(parents=True)
        prefix_len = len(payload) // 2
        target.with_name("archive.zip.part").write_bytes(payload[:prefix_len])
        result = run_fetch(f"http://127.0.0.1:{srv.port}/archive.zip", target)
        assert result.returncode == 0, result.stderr
        assert target.read_bytes() == payload
        assert srv.requests == [
            ("/archive.zip", f"bytes={prefix_len}-"),
            ("/archive.zip", f"bytes={prefix_len}-"),
        ]


def test_robocasa_download_file_preserves_partial_and_recovers_416_and_range_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    script = REPO_ROOT / "benchmarks/robocasa/build-robocasa-assets.py"
    spec = importlib.util.spec_from_file_location("build_robocasa_assets_resume", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    payload = b"RoboCasa asset zip bytes\n" * 2048
    digest = hashlib.sha256(payload).hexdigest()
    cache = tmp_path / "downloads"
    cache.mkdir()

    # 1. Transient curl error preserves .partial so a subsequent run can resume.
    partial = cache / "textures.zip.partial"
    partial.write_bytes(payload[:1024])

    def fake_fail(*args: object, **kwargs: object) -> None:
        raise subprocess.CalledProcessError(56, ["curl"])

    monkeypatch.setattr(module.subprocess, "run", fake_fail)
    monkeypatch.setattr(module.time, "sleep", lambda _s: None)
    item = {"url": "http://127.0.0.1:9/t.zip", "bytes": len(payload), "sha256": digest}
    with pytest.raises(subprocess.CalledProcessError):
        module.download_file(cache, "textures.zip", item)
    assert partial.exists() and partial.read_bytes() == payload[:1024]

    # 2. Mid-transfer drop resumes via HTTP Range without re-downloading prefix.
    monkeypatch.undo()
    monkeypatch.setattr(module.time, "sleep", lambda _s: None)
    partial.unlink(missing_ok=True)
    with _RangeDropServer(payload, drop_first_after=len(payload) // 3) as srv:
        out = module.download_file(
            cache,
            "textures.zip",
            {
                "url": f"http://127.0.0.1:{srv.port}/textures.zip",
                "bytes": len(payload),
                "sha256": digest,
            },
        )
        assert out == cache / "textures.zip"
        assert out.read_bytes() == payload
        assert not partial.exists()
        assert any(rng is not None for _, rng in srv.requests)

    # 3. Already-complete valid .partial (e.g. killed before replace()) is promoted locally
    #    with zero HTTP requests rather than failing on HTTP 416.
    (cache / "textures.zip").unlink()
    partial.write_bytes(payload)
    with _RangeDropServer(payload) as srv:
        out = module.download_file(
            cache,
            "textures.zip",
            {
                "url": f"http://127.0.0.1:{srv.port}/textures.zip",
                "bytes": len(payload),
                "sha256": digest,
            },
        )
        assert out == cache / "textures.zip"
        assert out.read_bytes() == payload
        assert not partial.exists()
        assert srv.requests == []

    # 4. Corrupt short, full-size, and oversized .partial all recover cleanly on retry.
    for bad_bytes in (b"bad-bytes" * 20, b"B" * len(payload), b"O" * (len(payload) + 128)):
        (cache / "textures.zip").unlink(missing_ok=True)
        partial.write_bytes(bad_bytes)
        with _RangeDropServer(payload) as srv:
            out = module.download_file(
                cache,
                "textures.zip",
                {
                    "url": f"http://127.0.0.1:{srv.port}/textures.zip",
                    "bytes": len(payload),
                    "sha256": digest,
                },
            )
            assert out == cache / "textures.zip"
            assert out.read_bytes() == payload
            assert not partial.exists()

    # 5. Server ignoring Range (curl exit 33) recovers by discarding .partial and restarting.
    (cache / "textures.zip").unlink()
    partial.write_bytes(payload[:512])
    with _RangeDropServer(payload, ignore_range=True) as srv:
        out = module.download_file(
            cache,
            "textures.zip",
            {
                "url": f"http://127.0.0.1:{srv.port}/textures.zip",
                "bytes": len(payload),
                "sha256": digest,
            },
        )
        assert out == cache / "textures.zip"
        assert out.read_bytes() == payload
        assert len(srv.requests) == 2

    # 6. Transient HTTP 503 preserves existing .partial so the next attempt resumes with Range.
    (cache / "textures.zip").unlink()
    prefix_len = len(payload) // 2
    partial.write_bytes(payload[:prefix_len])
    with _RangeDropServer(payload, transient_status_once=503) as srv:
        out = module.download_file(
            cache,
            "textures.zip",
            {
                "url": f"http://127.0.0.1:{srv.port}/textures.zip",
                "bytes": len(payload),
                "sha256": digest,
            },
        )
        assert out == cache / "textures.zip"
        assert out.read_bytes() == payload
        assert srv.requests == [
            ("/textures.zip", f"bytes={prefix_len}-"),
            ("/textures.zip", f"bytes={prefix_len}-"),
        ]


def test_github_mirrors_exclude_unreliable_gh_proxy_com() -> None:
    labels = [ep.label for ep in mirrors.MIRROR_CANDIDATES["github"]]
    assert "gh-proxy.com" not in labels
    assert "edgeone.gh-proxy.org" in labels
    assert "hk.gh-proxy.org" in labels

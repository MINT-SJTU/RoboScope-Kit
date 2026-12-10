# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Concurrent, resumable HTTP file downloader and progress-event helper for ``roboscope build``.

Every ``build-runtime.sh`` runs with ``KIT_PYTHON`` importing ``roboscope_kit``. Calling
``python -m roboscope_kit.build_fetch`` gives every benchmark build:

- Multi-connection HTTP ``Range`` segmented downloads (with automatic fallback to single-stream resume when
  a server does not advertise byte ranges or for small files).
- Chunk-level persistence in ``<target>.part`` + ``<target>.part.meta.json`` so Ctrl-C, dropped connections,
  or transient 5xx responses resume from the bytes already written without re-downloading.
- Batch parallel downloads for multi-file benchmarks (RLBench, LIBERO-Pro, RoboTwin, RoboInF, RoboCasa365).
- Structured JSONL progress events written to ``$ROBOSCOPE_BUILD_EVENTS`` so ``roboscope build`` renders
  live progress bars, transfer speed, ETA, and resume indicators.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

EVENTS_ENV = "ROBOSCOPE_BUILD_EVENTS"
JOBS_ENV = "ROBOSCOPE_BUILD_JOBS"
CONNECTIONS_ENV = "ROBOSCOPE_BUILD_CONNECTIONS"

USER_AGENT = "roboscope-kit"
DEFAULT_CONNECTIONS = 8
DEFAULT_BATCH_JOBS = 4
MIN_SPLIT_BYTES = 4 * 1024 * 1024  # 4 MiB
DEFAULT_CHUNK_BYTES = 8 * 1024 * 1024  # 8 MiB
MIN_CHUNK_BYTES = 1 * 1024 * 1024  # 1 MiB
READ_BLOCK_BYTES = 64 * 1024  # 64 KiB
HASH_BLOCK_BYTES = 4 * 1024 * 1024  # 4 MiB
PROGRESS_INTERVAL_S = 0.1
META_SCHEMA_VERSION = 1

_EVENT_LOCK = threading.Lock()
_TARGET_LOCKS_GUARD = threading.Lock()
_TARGET_LOCKS: dict[str, threading.Lock] = {}


@contextlib.contextmanager
def _target_lock(target: Path) -> Iterator[None]:
    """Serialize concurrent downloads targeting the same output file across threads and processes."""

    key = str(target.resolve())
    with _TARGET_LOCKS_GUARD:
        tlock = _TARGET_LOCKS.get(key)
        if tlock is None:
            tlock = threading.Lock()
            _TARGET_LOCKS[key] = tlock

    with tlock:
        if fcntl is None:
            yield
            return
        uid_suffix = f"-{os.getuid()}" if hasattr(os, "getuid") else ""
        lock_dir = Path(tempfile.gettempdir()) / f"roboscope-fetch-locks{uid_suffix}"
        try:
            lock_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            lock_path = lock_dir / f"{hashlib.sha256(key.encode('utf-8')).hexdigest()[:32]}.lock"
            lock_fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
        except OSError:
            lock_fd = -1
        if lock_fd < 0:
            yield
            return
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
            yield
        finally:
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_UN)
            finally:
                os.close(lock_fd)


class FetchError(RuntimeError):
    """Raised when a download cannot be completed and verified across all candidate URLs."""


@dataclass(frozen=True)
class DownloadSpec:
    """One file to download and optionally verify."""

    urls: tuple[str, ...]
    target: Path
    sha256: str | None = None
    expected_bytes: int | None = None
    label: str | None = None


def emit_event(event: dict[str, Any], *, events_path: Path | None = None) -> None:
    """Append one compact JSON event line to ``$ROBOSCOPE_BUILD_EVENTS`` when configured."""

    raw_path = str(events_path) if events_path is not None else os.environ.get(EVENTS_ENV, "").strip()
    if not raw_path:
        return
    payload = {"ts": time.time(), **event}
    line = (json.dumps(payload, separators=(",", ":"), ensure_ascii=False) + "\n").encode("utf-8")
    with _EVENT_LOCK:
        try:
            fd = os.open(raw_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
            try:
                os.write(fd, line)
            finally:
                os.close(fd)
        except OSError:
            pass


def emit_stage(
    stage_id: str,
    state: str,
    title: str | None = None,
    *,
    detail: str | None = None,
    events_path: Path | None = None,
) -> None:
    """Record a build stage transition for ``build_ui``."""

    event: dict[str, Any] = {"type": "stage", "id": stage_id, "state": state}
    if title is not None:
        event["title"] = title
    if detail is not None:
        event["detail"] = detail
    emit_event(event, events_path=events_path)


def default_jobs() -> int:
    raw = os.environ.get(JOBS_ENV, "").strip()
    if raw.isdigit():
        return max(1, min(16, int(raw)))
    return DEFAULT_BATCH_JOBS


def default_connections() -> int:
    raw = os.environ.get(CONNECTIONS_ENV, "").strip() or os.environ.get(JOBS_ENV, "").strip()
    if raw.isdigit():
        return max(1, min(16, int(raw)))
    return DEFAULT_CONNECTIONS


def _sha256_file(
    path: Path,
    *,
    on_progress: Callable[[int, int], None] | None = None,
) -> str:
    total = path.stat().st_size
    digest = hashlib.sha256()
    seen = 0
    last_emit = 0.0
    with path.open("rb") as handle:
        while True:
            block = handle.read(HASH_BLOCK_BYTES)
            if not block:
                break
            digest.update(block)
            seen += len(block)
            if on_progress is not None:
                now = time.monotonic()
                if now - last_emit >= PROGRESS_INTERVAL_S or seen >= total:
                    on_progress(seen, total)
                    last_emit = now
    return digest.hexdigest()


def _matches_expected(
    path: Path,
    *,
    sha256: str | None,
    expected_bytes: int | None,
    on_verify: Callable[[int, int], None] | None = None,
) -> bool:
    if not path.is_file():
        return False
    size = path.stat().st_size
    if expected_bytes is not None and size != expected_bytes:
        return False
    if sha256 is not None:
        return _sha256_file(path, on_progress=on_verify).lower() == sha256.lower()
    return True


def _parse_content_range_total(header: str | None) -> int | None:
    if not header:
        return None
    # RFC 9110: "bytes 0-0/12345" or "bytes */12345"
    _, _, tail = header.partition("/")
    tail = tail.strip()
    if tail.isdigit():
        return int(tail)
    return None


def _parse_content_length(header: str | None) -> int | None:
    if header and header.strip().isdigit():
        return int(header.strip())
    return None


def _open_url(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    timeout_s: float = 45.0,
) -> Any:
    req_headers = {"User-Agent": USER_AGENT, **(headers or {})}
    request = urllib.request.Request(url, headers=req_headers)
    return urllib.request.urlopen(request, timeout=timeout_s)


def _plan_chunks(
    total_bytes: int, connections: int, max_chunk_bytes: int,
) -> tuple[int, list[tuple[int, int]]]:
    """Choose a balanced chunk size and return ``(chunk_size, [(start, end), ...])``."""

    target_chunks = max(connections * 4, 1)
    adaptive = math.ceil(total_bytes / target_chunks)
    # Round up to 256 KiB boundary for clean I/O alignment.
    align = 256 * 1024
    adaptive = ((adaptive + align - 1) // align) * align
    chunk_size = max(MIN_CHUNK_BYTES, min(max_chunk_bytes, adaptive))
    chunks: list[tuple[int, int]] = []
    offset = 0
    while offset < total_bytes:
        end = min(total_bytes - 1, offset + chunk_size - 1)
        chunks.append((offset, end))
        offset = end + 1
    return chunk_size, chunks


def _load_chunk_meta(
    meta_path: Path,
    *,
    total_bytes: int,
    sha256: str | None,
) -> tuple[int, set[int]] | None:
    if not meta_path.is_file():
        return None
    try:
        data = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if (
        not isinstance(data, dict)
        or data.get("schema_version") != META_SCHEMA_VERSION
        or data.get("total_bytes") != total_bytes
        or data.get("sha256") != sha256
        or not isinstance(data.get("chunk_size"), int)
        or data["chunk_size"] <= 0
        or not isinstance(data.get("completed"), list)
    ):
        return None
    completed = {int(idx) for idx in data["completed"] if isinstance(idx, int) and idx >= 0}
    return int(data["chunk_size"]), completed


def _save_chunk_meta(
    meta_path: Path,
    *,
    total_bytes: int,
    chunk_size: int,
    sha256: str | None,
    completed: set[int],
) -> None:
    payload = {
        "schema_version": META_SCHEMA_VERSION,
        "total_bytes": total_bytes,
        "chunk_size": chunk_size,
        "sha256": sha256,
        "completed": sorted(completed),
    }
    tmp = meta_path.with_name(f".{meta_path.name}.{os.getpid()}.{threading.get_ident()}")
    tmp.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    os.replace(tmp, meta_path)


class _SpeedMeter:
    """Smoothed transfer speed estimator (EWMA over recent samples)."""

    def __init__(self) -> None:
        self._last_time = time.monotonic()
        self._last_bytes = 0
        self._ewma = 0.0

    def update(self, session_bytes: int) -> float:
        now = time.monotonic()
        dt = now - self._last_time
        if dt >= 0.08:
            instant = max(0, session_bytes - self._last_bytes) / dt
            self._ewma = instant if self._ewma == 0.0 else (0.35 * instant + 0.65 * self._ewma)
            self._last_time = now
            self._last_bytes = session_bytes
        return self._ewma


def _cleanup_partial(part_path: Path, meta_path: Path) -> None:
    part_path.unlink(missing_ok=True)
    meta_path.unlink(missing_ok=True)


def _download_chunked(
    url: str,
    part_path: Path,
    meta_path: Path,
    total_bytes: int,
    *,
    sha256: str | None,
    connections: int,
    max_chunk_bytes: int,
    max_attempts: int,
    timeout_s: float,
    report: Callable[..., None],
) -> None:
    loaded = _load_chunk_meta(meta_path, total_bytes=total_bytes, sha256=sha256)
    if loaded is not None and part_path.is_file() and part_path.stat().st_size == total_bytes:
        chunk_size, completed = loaded
        chunks: list[tuple[int, int]] = []
        offset = 0
        while offset < total_bytes:
            end = min(total_bytes - 1, offset + chunk_size - 1)
            chunks.append((offset, end))
            offset = end + 1
    else:
        chunk_size, chunks = _plan_chunks(total_bytes, connections, max_chunk_bytes)
        completed = set()
        meta_path.unlink(missing_ok=True)
        fd_init = os.open(part_path, os.O_WRONLY | os.O_CREAT, 0o644)
        try:
            os.ftruncate(fd_init, total_bytes)
        finally:
            os.close(fd_init)
        _save_chunk_meta(
            meta_path, total_bytes=total_bytes, chunk_size=chunk_size, sha256=sha256, completed=completed,
        )

    pending = [idx for idx in range(len(chunks)) if idx not in completed]
    resumed_bytes = sum(chunks[idx][1] - chunks[idx][0] + 1 for idx in completed if idx < len(chunks))
    if not pending:
        report(
            state="downloading", downloaded=total_bytes, total=total_bytes,
            resumed=resumed_bytes, speed_bps=0.0, streams=0,
        )
        return

    lock = threading.Lock()
    meta_lock = threading.Lock()
    meter = _SpeedMeter()
    downloaded_total = resumed_bytes
    session_bytes = 0
    last_emit = 0.0
    active_streams = min(connections, len(pending))
    cancel_event = threading.Event()
    range_unsupported = threading.Event()

    report(
        state="downloading", downloaded=downloaded_total, total=total_bytes,
        resumed=resumed_bytes, speed_bps=0.0, streams=active_streams,
    )

    fd = os.open(part_path, os.O_RDWR)
    try:
        def fetch_one(chunk_idx: int) -> None:
            nonlocal downloaded_total, session_bytes, last_emit
            start, end = chunks[chunk_idx]
            expected_len = end - start + 1
            last_exc: Exception | None = None

            for attempt in range(1, max_attempts + 1):
                if cancel_event.is_set():
                    return
                written = 0
                try:
                    with _open_url(
                        url, headers={"Range": f"bytes={start}-{end}"}, timeout_s=timeout_s,
                    ) as resp:
                        status = getattr(resp, "status", 200)
                        if status != 206:
                            range_unsupported.set()
                            cancel_event.set()
                            raise FetchError(f"Server returned HTTP {status} instead of 206 for Range")
                        pos = start
                        while written < expected_len:
                            if cancel_event.is_set():
                                return
                            to_read = min(READ_BLOCK_BYTES, expected_len - written)
                            block = resp.read(to_read)
                            if not block:
                                break
                            os.pwrite(fd, block, pos)
                            n = len(block)
                            pos += n
                            written += n
                            with lock:
                                downloaded_total += n
                                session_bytes += n
                                now = time.monotonic()
                                if now - last_emit >= PROGRESS_INTERVAL_S:
                                    speed = meter.update(session_bytes)
                                    report(
                                        state="downloading",
                                        downloaded=min(downloaded_total, total_bytes),
                                        total=total_bytes,
                                        resumed=resumed_bytes,
                                        speed_bps=speed,
                                        streams=active_streams,
                                    )
                                    last_emit = now
                    if written != expected_len:
                        raise EOFError(f"Short read on chunk {chunk_idx}: {written}/{expected_len} bytes")
                    with meta_lock:
                        completed.add(chunk_idx)
                        _save_chunk_meta(
                            meta_path,
                            total_bytes=total_bytes,
                            chunk_size=chunk_size,
                            sha256=sha256,
                            completed=completed,
                        )
                    return
                except urllib.error.HTTPError as exc:
                    if written:
                        with lock:
                            downloaded_total = max(resumed_bytes, downloaded_total - written)
                    if exc.code == 416:
                        range_unsupported.set()
                        cancel_event.set()
                        raise
                    last_exc = exc
                except Exception as exc:
                    if written:
                        with lock:
                            downloaded_total = max(resumed_bytes, downloaded_total - written)
                    last_exc = exc
                if attempt < max_attempts and not cancel_event.is_set():
                    time.sleep(min(10.0, 0.5 * (2 ** min(attempt - 1, 4))))
            cancel_event.set()
            raise FetchError(
                f"Chunk {chunk_idx} failed after {max_attempts} attempts: {last_exc}"
            ) from last_exc

        with ThreadPoolExecutor(max_workers=active_streams) as pool:
            futures = [pool.submit(fetch_one, idx) for idx in pending]
            for future in as_completed(futures):
                future.result()
    except Exception:
        cancel_event.set()
        if range_unsupported.is_set():
            _cleanup_partial(part_path, meta_path)
            raise _RangeUnsupportedError("Server did not honor byte range during chunked download") from None
        raise
    finally:
        os.close(fd)

    report(
        state="downloading", downloaded=total_bytes, total=total_bytes,
        resumed=resumed_bytes, speed_bps=meter.update(session_bytes), streams=0,
    )


class _RangeUnsupportedError(Exception):
    """Internal signal to fall back from chunked to single-stream download."""


def _stream_into_file(
    response: Any,
    part_path: Path,
    *,
    mode: str,
    initial_bytes: int,
    total_bytes: int | None,
    resumed_bytes: int,
    report: Callable[..., None],
) -> int:
    meter = _SpeedMeter()
    downloaded = initial_bytes
    session_bytes = 0
    last_emit = 0.0
    report(
        state="downloading", downloaded=downloaded, total=total_bytes,
        resumed=resumed_bytes, speed_bps=0.0, streams=1,
    )
    with part_path.open(mode) as handle:
        while True:
            block = response.read(READ_BLOCK_BYTES)
            if not block:
                break
            handle.write(block)
            n = len(block)
            downloaded += n
            session_bytes += n
            now = time.monotonic()
            if now - last_emit >= PROGRESS_INTERVAL_S:
                speed = meter.update(session_bytes)
                report(
                    state="downloading", downloaded=downloaded, total=total_bytes,
                    resumed=resumed_bytes, speed_bps=speed, streams=1,
                )
                last_emit = now
    report(
        state="downloading", downloaded=downloaded, total=total_bytes,
        resumed=resumed_bytes, speed_bps=meter.update(session_bytes), streams=0,
    )
    return downloaded


def _download_single_stream(
    url: str,
    part_path: Path,
    meta_path: Path,
    *,
    expected_bytes: int | None,
    max_attempts: int,
    timeout_s: float,
    report: Callable[..., None],
    initial_response: Any | None = None,
) -> None:
    # A leftover chunk meta file cannot be appended to sequentially; reset if present.
    if meta_path.is_file():
        _cleanup_partial(part_path, meta_path)

    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            if initial_response is not None and attempt == 1:
                resp = initial_response
                initial_response = None
                try:
                    total = expected_bytes or _parse_content_length(resp.headers.get("Content-Length"))
                    downloaded = _stream_into_file(
                        resp, part_path, mode="wb", initial_bytes=0,
                        total_bytes=total, resumed_bytes=0, report=report,
                    )
                finally:
                    resp.close()
                if total is not None and downloaded < total:
                    raise EOFError(f"Short read: {downloaded}/{total} bytes")
                return

            existing = part_path.stat().st_size if part_path.is_file() else 0
            if expected_bytes is not None and existing > expected_bytes:
                part_path.unlink(missing_ok=True)
                existing = 0

            headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}
            with _open_url(url, headers=headers, timeout_s=timeout_s) as resp:
                status = getattr(resp, "status", 200)
                if existing > 0 and status == 206:
                    total = (
                        expected_bytes
                        or _parse_content_range_total(resp.headers.get("Content-Range"))
                        or (existing + (_parse_content_length(resp.headers.get("Content-Length")) or 0))
                    )
                    downloaded = _stream_into_file(
                        resp, part_path, mode="ab", initial_bytes=existing,
                        total_bytes=total or None, resumed_bytes=existing, report=report,
                    )
                else:
                    # Server returned 200 OK (ignored Range) or fresh download from byte 0.
                    content_len = _parse_content_length(resp.headers.get("Content-Length"))
                    total = expected_bytes or content_len
                    downloaded = _stream_into_file(
                        resp, part_path, mode="wb", initial_bytes=0,
                        total_bytes=total, resumed_bytes=0, report=report,
                    )
            if total is not None and downloaded < total:
                raise EOFError(f"Short read: {downloaded}/{total} bytes")
            return
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if exc.code == 416:
                part_path.unlink(missing_ok=True)
            elif exc.code in (400, 401, 403, 404):
                raise FetchError(f"HTTP {exc.code} downloading {url}") from exc
        except Exception as exc:
            last_exc = exc
        if attempt < max_attempts:
            time.sleep(min(10.0, 0.5 * (2 ** min(attempt - 1, 4))))
    raise FetchError(f"Failed downloading {url} after {max_attempts} attempts: {last_exc}") from last_exc


def download_file(
    urls: Sequence[str] | str,
    target: Path,
    *,
    sha256: str | None = None,
    expected_bytes: int | None = None,
    label: str | None = None,
    connections: int | None = None,
    chunk_size: int = DEFAULT_CHUNK_BYTES,
    max_attempts: int = 8,
    timeout_s: float = 45.0,
    min_split_bytes: int = MIN_SPLIT_BYTES,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
    event_id: str | None = None,
    batch_state: dict[str, int] | None = None,
    events_path: Path | None = None,
) -> Path:
    """Download ``urls`` (with mirror fallback) into ``target``, resuming and verifying SHA-256."""

    url_list = (urls,) if isinstance(urls, str) else tuple(u for u in urls if u)
    if not url_list:
        raise FetchError("No download URLs provided")

    target = Path(target)
    display = label or target.name
    eid = event_id or display
    conn_count = max(1, min(16, connections if connections is not None else default_connections()))
    part_path = target.with_name(f"{target.name}.part")
    meta_path = target.with_name(f"{target.name}.part.meta.json")

    def report(**fields: Any) -> None:
        event: dict[str, Any] = {"type": "download", "id": eid, "label": display, **fields}
        if batch_state is not None:
            event["batch_done"] = batch_state.get("done", 0)
            event["batch_total"] = batch_state.get("total", 0)
            if "batch_label" in batch_state:
                event["batch_label"] = batch_state["batch_label"]
        if progress_cb is not None:
            progress_cb(event)
        emit_event(event, events_path=events_path)

    def on_verify(seen: int, total: int) -> None:
        report(state="verifying", downloaded=seen, total=total, resumed=0, speed_bps=0.0, streams=0)

    with _target_lock(target):
        return _download_file_locked(
            url_list=url_list,
            target=target,
            part_path=part_path,
            meta_path=meta_path,
            display=display,
            conn_count=conn_count,
            sha256=sha256,
            expected_bytes=expected_bytes,
            chunk_size=chunk_size,
            max_attempts=max_attempts,
            timeout_s=timeout_s,
            min_split_bytes=min_split_bytes,
            report=report,
            on_verify=on_verify,
        )


def _download_file_locked(
    *,
    url_list: tuple[str, ...],
    target: Path,
    part_path: Path,
    meta_path: Path,
    display: str,
    conn_count: int,
    sha256: str | None,
    expected_bytes: int | None,
    chunk_size: int,
    max_attempts: int,
    timeout_s: float,
    min_split_bytes: int,
    report: Callable[..., None],
    on_verify: Callable[[int, int], None],
) -> Path:
    # 1. Fast path: already verified at target.
    if _matches_expected(target, sha256=sha256, expected_bytes=expected_bytes, on_verify=on_verify):
        size = target.stat().st_size
        report(state="cached", downloaded=size, total=size, resumed=size, speed_bps=0.0, streams=0)
        return target

    target.parent.mkdir(parents=True, exist_ok=True)

    # 2. If a single-stream partial file is already complete and verified, promote without HTTP.
    if part_path.is_file() and not meta_path.is_file():
        part_size = part_path.stat().st_size
        if expected_bytes is None or part_size >= expected_bytes:
            if sha256 is not None and _matches_expected(
                part_path, sha256=sha256, expected_bytes=expected_bytes, on_verify=on_verify,
            ):
                os.replace(part_path, target)
                size = target.stat().st_size
                report(state="done", downloaded=size, total=size, resumed=size, speed_bps=0.0, streams=0)
                return target
            if expected_bytes is not None and part_size >= expected_bytes:
                part_path.unlink(missing_ok=True)

    last_error: Exception | None = None
    for url_idx, url in enumerate(url_list):
        if url_idx > 0 and sha256 is None:
            # Switching candidate URL: keep chunked meta only if sha256 pins exact bytes; otherwise restart.
            _cleanup_partial(part_path, meta_path)

        for fresh_pass in range(2):
            had_partial = part_path.is_file() or meta_path.is_file()
            try:
                use_chunked = (
                    conn_count > 1
                    and (expected_bytes is None or expected_bytes >= min_split_bytes)
                )
                initial_resp = None
                total_for_chunked: int | None = None

                if use_chunked:
                    # Probe with 1-byte Range GET (never HEAD: Box rejects HEAD).
                    probe_ok = False
                    try:
                        resp = _open_url(url, headers={"Range": "bytes=0-0"}, timeout_s=timeout_s)
                        status = getattr(resp, "status", 200)
                        if status == 206:
                            total = _parse_content_range_total(resp.headers.get("Content-Range"))
                            resp.read()
                            resp.close()
                            if (
                                total is not None
                                and total >= min_split_bytes
                                and (expected_bytes is None or total == expected_bytes)
                            ):
                                total_for_chunked = total
                                probe_ok = True
                        elif status == 200:
                            # Server ignored Range; stream this open response directly.
                            initial_resp = resp
                        else:
                            resp.close()
                    except urllib.error.HTTPError as exc:
                        if exc.code in (400, 401, 403, 404):
                            raise FetchError(f"HTTP {exc.code} downloading {url}") from exc
                        probe_ok = False
                    except Exception:
                        probe_ok = False

                    if probe_ok and total_for_chunked is not None:
                        try:
                            _download_chunked(
                                url,
                                part_path,
                                meta_path,
                                total_for_chunked,
                                sha256=sha256,
                                connections=conn_count,
                                max_chunk_bytes=chunk_size,
                                max_attempts=max_attempts,
                                timeout_s=timeout_s,
                                report=report,
                            )
                        except _RangeUnsupportedError:
                            _download_single_stream(
                                url,
                                part_path,
                                meta_path,
                                expected_bytes=expected_bytes,
                                max_attempts=max_attempts,
                                timeout_s=timeout_s,
                                report=report,
                            )
                    else:
                        _download_single_stream(
                            url,
                            part_path,
                            meta_path,
                            expected_bytes=expected_bytes,
                            max_attempts=max_attempts,
                            timeout_s=timeout_s,
                            report=report,
                            initial_response=initial_resp,
                        )
                else:
                    _download_single_stream(
                        url,
                        part_path,
                        meta_path,
                        expected_bytes=expected_bytes,
                        max_attempts=max_attempts,
                        timeout_s=timeout_s,
                        report=report,
                    )

                # Verify completed transfer before atomic promote.
                actual_size = part_path.stat().st_size
                if expected_bytes is not None and actual_size != expected_bytes:
                    raise FetchError(
                        f"Size mismatch for {display}: expected {expected_bytes} bytes, got {actual_size}"
                    )
                if sha256 is not None:
                    actual_sha = _sha256_file(part_path, on_progress=on_verify)
                    if actual_sha.lower() != sha256.lower():
                        raise FetchError(
                            f"SHA-256 mismatch for {display}: expected {sha256}, got {actual_sha}"
                        )
                os.replace(part_path, target)
                meta_path.unlink(missing_ok=True)
                report(
                    state="done", downloaded=actual_size, total=actual_size,
                    resumed=0, speed_bps=0.0, streams=0,
                )
                return target
            except FetchError as exc:
                last_error = exc
                # If a resumed partial failed digest/size verification, discard and retry cleanly once.
                if had_partial and fresh_pass == 0 and ("mismatch" in str(exc).lower()):
                    _cleanup_partial(part_path, meta_path)
                    continue
                break
            except Exception as exc:
                last_error = exc
                break

    report(state="failed", downloaded=0, total=expected_bytes, resumed=0, speed_bps=0.0, streams=0)
    raise FetchError(f"Could not download {display}: {last_error}") from last_error


def download_batch(
    items: Sequence[DownloadSpec],
    *,
    jobs: int | None = None,
    connections: int | None = None,
    batch_label: str | None = None,
    max_attempts: int = 8,
    timeout_s: float = 45.0,
    events_path: Path | None = None,
) -> list[Path]:
    """Download multiple files concurrently with shared connection budget and progress reporting."""

    if not items:
        return []
    file_jobs = max(1, min(16, jobs if jobs is not None else default_jobs(), len(items)))
    total_conns = max(1, min(16, connections if connections is not None else default_connections()))
    # Balance total active TCP streams across concurrent files.
    per_file_conns = max(1, total_conns // file_jobs)
    # When all items are small (e.g. LIBERO-Pro's 320 task files), run with higher file parallelism.
    aggregate_mode = len(items) > 8

    lock = threading.Lock()
    batch_state: dict[str, Any] = {"done": 0, "total": len(items)}
    if batch_label:
        batch_state["batch_label"] = batch_label

    if aggregate_mode:
        emit_event(
            {
                "type": "download",
                "id": f"batch:{batch_label or 'files'}",
                "label": batch_label or f"Downloading {len(items)} files",
                "state": "downloading",
                "downloaded": 0,
                "total": len(items),
                "unit": "files",
                "resumed": 0,
                "speed_bps": 0.0,
                "streams": file_jobs,
            },
            events_path=events_path,
        )

    results: list[Path | None] = [None] * len(items)
    cached_count = 0

    def _run_one(index: int, spec: DownloadSpec) -> None:
        nonlocal cached_count
        if aggregate_mode:
            # Suppress per-file progress spam; report aggregate file count instead.
            path = download_file(
                spec.urls,
                spec.target,
                sha256=spec.sha256,
                expected_bytes=spec.expected_bytes,
                label=spec.label,
                connections=1,
                max_attempts=max_attempts,
                timeout_s=timeout_s,
                events_path=Path(os.devnull),
            )
            with lock:
                batch_state["done"] += 1
                results[index] = path
                done_now = batch_state["done"]
                emit_event(
                    {
                        "type": "download",
                        "id": f"batch:{batch_label or 'files'}",
                        "label": batch_label or f"Downloading {len(items)} files",
                        "state": "done" if done_now >= len(items) else "downloading",
                        "downloaded": done_now,
                        "total": len(items),
                        "unit": "files",
                        "resumed": cached_count,
                        "speed_bps": 0.0,
                        "streams": 0 if done_now >= len(items) else file_jobs,
                    },
                    events_path=events_path,
                )
        else:
            path = download_file(
                spec.urls,
                spec.target,
                sha256=spec.sha256,
                expected_bytes=spec.expected_bytes,
                label=spec.label,
                connections=per_file_conns,
                max_attempts=max_attempts,
                timeout_s=timeout_s,
                batch_state=batch_state,
                events_path=events_path,
            )
            with lock:
                batch_state["done"] += 1
                results[index] = path

    with ThreadPoolExecutor(max_workers=file_jobs) as pool:
        futures = [pool.submit(_run_one, idx, item) for idx, item in enumerate(items)]
        for future in as_completed(futures):
            future.result()

    return [path for path in results if path is not None]


def _cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m roboscope_kit.build_fetch")
    sub = parser.add_subparsers(dest="action", required=True)

    get_p = sub.add_parser("get", help="Download a single file with concurrent Range resume")
    get_p.add_argument("--url", action="append", required=True, help="Candidate URL (repeat for fallbacks)")
    get_p.add_argument("--output", required=True, type=Path, help="Destination file path")
    get_p.add_argument("--sha256", default=None, help="Expected SHA-256 hex digest")
    get_p.add_argument("--size", type=int, default=None, help="Expected file size in bytes")
    get_p.add_argument("--label", default=None, help="Display label for progress UI")
    get_p.add_argument("--connections", type=int, default=None, help="Concurrent byte-range streams")
    get_p.add_argument("--attempts", type=int, default=8, help="Max retry attempts per chunk/stream")

    batch_p = sub.add_parser("batch", help="Download a JSON manifest of files concurrently")
    batch_p.add_argument("--manifest", required=True, type=Path, help="Path to JSON list of download specs")
    batch_p.add_argument("--jobs", type=int, default=None, help="Concurrent file downloads")
    batch_p.add_argument("--connections", type=int, default=None, help="Total concurrent stream budget")
    batch_p.add_argument("--label", default=None, help="Aggregate label for large batches")
    batch_p.add_argument("--attempts", type=int, default=8, help="Max retry attempts")

    stage_p = sub.add_parser("stage", help="Emit a build stage event")
    stage_p.add_argument("id", help="Stable stage identifier")
    stage_p.add_argument("state", choices=("running", "done", "skipped", "failed"))
    stage_p.add_argument("title", nargs="?", default=None, help="Human-readable stage title")
    stage_p.add_argument("--detail", default=None)

    args = parser.parse_args(argv)
    try:
        if args.action == "stage":
            emit_stage(args.id, args.state, args.title, detail=args.detail)
            return 0
        if args.action == "get":
            download_file(
                args.url,
                args.output,
                sha256=args.sha256,
                expected_bytes=args.size,
                label=args.label,
                connections=args.connections,
                max_attempts=args.attempts,
            )
            return 0
        raw = json.loads(args.manifest.read_text(encoding="utf-8"))
        specs = [
            DownloadSpec(
                urls=tuple(entry["urls"]) if isinstance(entry.get("urls"), list) else (entry["url"],),
                target=Path(entry["output"]),
                sha256=entry.get("sha256"),
                expected_bytes=entry.get("size"),
                label=entry.get("label"),
            )
            for entry in raw
        ]
        download_batch(
            specs,
            jobs=args.jobs,
            connections=args.connections,
            batch_label=args.label,
            max_attempts=args.attempts,
        )
        return 0
    except FetchError as exc:
        print(f"roboscope build fetch error: {exc}", file=sys.stderr)
        return 5


if __name__ == "__main__":
    raise SystemExit(_cli())

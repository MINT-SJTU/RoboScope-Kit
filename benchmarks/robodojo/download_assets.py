#!/usr/bin/env python3
# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Download and verify the pinned RoboDojo simulator assets."""

from __future__ import annotations

import argparse
import base64
import hashlib
import http.client
import json
import os
import shutil
import ssl
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path, PurePosixPath
from urllib.error import HTTPError, URLError
from urllib.parse import quote, unquote, urljoin, urlsplit
from urllib.request import Request, getproxies, proxy_bypass, urlopen

ASSET_INPUTS = json.loads(Path(__file__).with_name("asset-inputs.json").read_text(encoding="utf-8"))
REPOSITORY = ASSET_INPUTS["repository"]
REVISION = ASSET_INPUTS["revision"]
INVENTORY_SHA256 = ASSET_INPUTS["inventory_sha256"]
USER_AGENT = "roboscope-kit-robodojo/1"
MODELSCOPE = "https://www.modelscope.cn"
LFS_BATCH_SIZE = 100
# Signed object URLs from the LFS batch API expire; resolve a batch again after this long.
LFS_URL_LIFETIME_S = 15 * 60


class HTTPStatusError(Exception):
    def __init__(self, status: int, headers: http.client.HTTPMessage) -> None:
        super().__init__(f"HTTP {status}")
        self.code = status
        self.headers = headers


class Connections:
    """Keep-alive HTTP(S) connections, one set per thread, through the environment's proxy."""

    def __init__(self) -> None:
        self.local = threading.local()
        self.context = ssl.create_default_context()
        self.proxies = getproxies()

    def _connection(self, scheme: str, host: str, port: int) -> http.client.HTTPConnection:
        pool = self.local.__dict__.setdefault("pool", {})
        key = (scheme, host, port)
        connection = pool.get(key)
        if connection is None:
            proxy = self.proxies.get(scheme)
            if proxy and not proxy_bypass(host):
                parts = urlsplit(proxy if "://" in proxy else f"http://{proxy}")
                proxy_port = parts.port or 8080
                headers = {}
                if parts.username:
                    credentials = f"{unquote(parts.username)}:{unquote(parts.password or '')}"
                    token = base64.b64encode(credentials.encode()).decode()
                    headers["Proxy-Authorization"] = f"Basic {token}"
                if scheme == "https":
                    connection = http.client.HTTPSConnection(
                        parts.hostname, proxy_port, timeout=120, context=self.context)
                    connection.set_tunnel(host, port, headers=headers)
                else:
                    connection = http.client.HTTPConnection(parts.hostname, proxy_port, timeout=120)
                    connection.roboscope_proxy_headers = headers  # type: ignore[attr-defined]
            elif scheme == "https":
                connection = http.client.HTTPSConnection(host, port, timeout=120, context=self.context)
            else:
                connection = http.client.HTTPConnection(host, port, timeout=120)
            pool[key] = connection
        return connection

    def drop(self, url: str) -> None:
        parts = urlsplit(url)
        key = (parts.scheme, parts.hostname, parts.port or (443 if parts.scheme == "https" else 80))
        connection = self.local.__dict__.setdefault("pool", {}).pop(key, None)
        if connection is not None:
            connection.close()

    def request(self, method: str, url: str, headers: dict[str, str], body: bytes | None = None,
                follow: bool = True) -> tuple[http.client.HTTPResponse, str]:
        """Send one request on a reused connection; returns the open response and its final URL."""
        for _ in range(6):
            parts = urlsplit(url)
            port = parts.port or (443 if parts.scheme == "https" else 80)
            connection = self._connection(parts.scheme, parts.hostname or "", port)
            target = parts.path or "/"
            if parts.query:
                target += "?" + parts.query
            sent = dict(headers)
            if getattr(connection, "roboscope_proxy_headers", None) is not None:
                target = url
                sent.update(connection.roboscope_proxy_headers)  # type: ignore[attr-defined]
            try:
                connection.request(method, target, body=body, headers=sent)
                response = connection.getresponse()
            except (OSError, http.client.HTTPException):
                # A kept-alive connection the server has closed fails on first use: retry it once fresh.
                self.drop(url)
                connection = self._connection(parts.scheme, parts.hostname or "", port)
                connection.request(method, target, body=body, headers=sent)
                response = connection.getresponse()
            if follow and response.status in (301, 302, 303, 307, 308) and response.getheader("Location"):
                response.read()
                url = urljoin(url, response.getheader("Location"))
                headers = {key: value for key, value in headers.items() if key.lower() != "authorization"}
                if response.status == 303:
                    method, body = "GET", None
                continue
            return response, url
        raise HTTPStatusError(310, http.client.HTTPMessage())


class LfsBatch:
    """Object URLs from a Git LFS batch API, resolved 100 objects per request as downloads reach them."""

    def __init__(self, endpoint: str, connections: Connections, oids: list[tuple[str, int]]) -> None:
        self.url = f"{endpoint}/datasets/{REPOSITORY}.git/info/lfs/objects/batch"
        self.connections = connections
        self.chunks = [oids[start:start + LFS_BATCH_SIZE] for start in range(0, len(oids), LFS_BATCH_SIZE)]
        self.chunk_of = {oid: index for index, chunk in enumerate(self.chunks) for oid, _ in chunk}
        self.locks = [threading.Lock() for _ in self.chunks]
        self.resolved: list[tuple[float, dict[str, tuple[str, dict[str, str]]]] | None]
        self.resolved = [None] * len(self.chunks)
        self.available = True
        self.requests = 0
        self.notice = threading.Lock()

    def object(self, oid: str, refresh: bool = False) -> tuple[str, dict[str, str]] | None:
        """The download URL and headers for one object, or None when this server cannot give one."""
        if not self.available or oid not in self.chunk_of:
            return None
        index = self.chunk_of[oid]
        with self.locks[index]:
            cached = self.resolved[index]
            if refresh or cached is None or time.monotonic() - cached[0] > LFS_URL_LIFETIME_S:
                cached = (time.monotonic(), self._resolve(self.chunks[index]))
                self.resolved[index] = cached
        return cached[1].get(oid)

    def _resolve(self, chunk: list[tuple[str, int]]) -> dict[str, tuple[str, dict[str, str]]]:
        body = json.dumps({
            "operation": "download", "transfers": ["basic"], "hash_algo": "sha256",
            "objects": [{"oid": oid, "size": size} for oid, size in chunk],
        }).encode()
        headers = {
            "Accept": "application/vnd.git-lfs+json", "Content-Type": "application/vnd.git-lfs+json",
            "User-Agent": USER_AGENT,
        }
        for attempt in range(4):
            try:
                # A redirect means the server only forwards the API elsewhere (hf-mirror.com does);
                # downloads then use the server's per-file URLs instead.
                response, _ = self.connections.request("POST", self.url, headers, body, follow=False)
                payload = response.read()
                self.requests += 1
                if response.status == 429 or response.status >= 500:
                    raise HTTPStatusError(response.status, response.headers)
                if response.status != 200:
                    self._disable(f"HTTP {response.status}")
                    return {}
                objects = json.loads(payload)["objects"]
                downloads = {item["oid"]: item.get("actions", {}).get("download") for item in objects}
                return {
                    oid: (action["href"], action.get("header", {}))
                    for oid, action in downloads.items() if action
                }
            except (OSError, http.client.HTTPException, HTTPStatusError, ValueError, KeyError) as error:
                self.connections.drop(self.url)
                if attempt == 3:
                    self._disable(type(error).__name__)
                    return {}
                time.sleep(min(2**attempt, 30))
        return {}

    def _disable(self, reason: str) -> None:
        with self.notice:
            if self.available:
                self.available = False
                print(f"Git LFS batch API unavailable at {self.url} ({reason}); downloading file by file",
                      flush=True)


def inventory(endpoint: str, inventory_path: Path | None) -> list[dict]:
    if inventory_path is not None:
        files = json.loads(inventory_path.read_text(encoding="utf-8"))
    else:
        url = f"{endpoint}/api/datasets/{REPOSITORY}/revision/{REVISION}?blobs=true"
        for attempt in range(6):
            try:
                with urlopen(Request(url, headers={"User-Agent": USER_AGENT}), timeout=90) as response:
                    data = json.load(response)
                break
            except (HTTPError, URLError, TimeoutError, OSError):
                if attempt == 5:
                    raise
                time.sleep(min(2**attempt, 30))
        if data.get("sha") != REVISION:
            raise ValueError("RoboDojo asset metadata revision differs from the pinned revision")
        files = []
        for item in data["siblings"]:
            name = item["rfilename"]
            if not name.startswith("Assets/"):
                continue
            lfs = item.get("lfs")
            files.append({
                "path": name,
                "bytes": item["size"],
                "hash": lfs["sha256"] if lfs else item["blobId"],
                "algorithm": "sha256" if lfs else "git-blob-sha1",
            })
    if not isinstance(files, list) or not files:
        raise ValueError("RoboDojo asset inventory is empty")
    files.sort(key=lambda entry: entry["path"])
    digest = hashlib.sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if digest != INVENTORY_SHA256:
        raise ValueError("RoboDojo asset inventory differs from the pinned metadata")
    for entry in files:
        name = entry["path"]
        path = PurePosixPath(name)
        if not name.startswith("Assets/") or path.is_absolute() or ".." in path.parts or "\\" in name:
            raise ValueError(f"invalid asset path: {name!r}")
    return files


def valid_file(path: Path, entry: dict) -> bool:
    if not path.is_file() or path.stat().st_size != entry["bytes"]:
        return False
    digest = hashlib.sha256() if entry["algorithm"] == "sha256" else hashlib.sha1()
    if entry["algorithm"] == "git-blob-sha1":
        digest.update(f"blob {entry['bytes']}\0".encode())
    with path.open("rb") as stream:
        while block := stream.read(4 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest() == entry["hash"]


def fetch(
    entry: dict,
    root: Path,
    endpoint: str,
    sources: list[tuple[str, LfsBatch | None]],
    connections: Connections,
    on_bytes=None,
    stop: threading.Event | None = None,
) -> tuple[str, int]:
    target = root / entry["path"]
    if valid_file(target, entry):
        return "reused", 0
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".partial")
    refresh = False
    for attempt in range(8):
        if stop is not None and stop.is_set():
            return "cancelled", 0
        url = ""
        attempt_bytes = 0
        try:
            offset = partial.stat().st_size if partial.exists() else 0
            if offset >= entry["bytes"]:
                if valid_file(partial, entry):
                    partial.replace(target)
                    return "downloaded", 0
                partial.unlink(missing_ok=True)
                offset = 0
            server, batch = sources[attempt % len(sources)]
            headers = {"User-Agent": USER_AGENT}
            found = None
            if batch is not None and entry["algorithm"] == "sha256":
                found = batch.object(entry["hash"], refresh)
                refresh = False
            if found is not None:
                url, extra = found
                headers.update(extra)
            elif server == MODELSCOPE:
                url = f"{MODELSCOPE}/datasets/{REPOSITORY}/resolve/master/{quote(entry['path'])}"
            else:
                url = f"{endpoint}/datasets/{REPOSITORY}/resolve/{REVISION}/{quote(entry['path'])}"
            if offset:
                headers["Range"] = f"bytes={offset}-"
            response, _ = connections.request("GET", url, headers)
            if response.status not in (200, 206):
                response.read()
                raise HTTPStatusError(response.status, response.headers)
            append = offset > 0 and response.status == 206
            if append and not (response.getheader("Content-Range") or "").startswith(f"bytes {offset}-"):
                response.read()
                raise ValueError("asset server returned an incorrect content range")
            with partial.open("ab" if append else "wb") as stream:
                while block := response.read(1024 * 1024):
                    if stop is not None and stop.is_set():
                        connections.drop(url)
                        return "cancelled", attempt_bytes
                    stream.write(block)
                    attempt_bytes += len(block)
                    if on_bytes is not None:
                        on_bytes(len(block))
            if not valid_file(partial, entry):
                partial.unlink(missing_ok=True)
                raise ValueError(f"asset checksum or size mismatch: {entry['path']}")
            partial.replace(target)
            return "downloaded", attempt_bytes
        except (HTTPStatusError, OSError, http.client.HTTPException, ValueError) as error:
            if attempt_bytes and on_bytes is not None:
                on_bytes(-attempt_bytes)
            if url:
                connections.drop(url)
            if stop is not None and stop.is_set():
                return "cancelled", 0
            if attempt == 7:
                raise RuntimeError(
                    f"asset download failed: {entry['path']}: {type(error).__name__}: {error}"
                ) from error
            delay = min(2**attempt, 30)
            if isinstance(error, HTTPStatusError):
                # Expired or rejected signed URL: resolve its batch again on the next attempt.
                refresh = refresh or error.code in (401, 403, 404, 410)
                if error.code == 429:
                    retry_after = error.headers.get("Retry-After", "60")
                    delay = max(delay, min(int(retry_after) if retry_after.isdigit() else 60, 300))
            if stop is not None:
                if stop.wait(delay):
                    return "cancelled", 0
            else:
                time.sleep(delay)
    raise AssertionError("unreachable")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--inventory", type=Path, help="pre-fetched pinned asset metadata")
    parser.add_argument("--endpoint", default=os.environ.get("HF_ENDPOINT", "https://huggingface.co"))
    parser.add_argument("--transport", choices=("primary", "modelscope"), default="primary")
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()
    if not 1 <= args.workers <= 32:
        parser.error("workers must be between 1 and 32")
    endpoint = args.endpoint.rstrip("/")
    files = inventory(endpoint, args.inventory)
    root = args.root.resolve()
    total_bytes = sum(row["bytes"] for row in files)
    print(f"RoboDojo assets: {len(files)} files, {total_bytes} bytes", flush=True)
    events_env = os.environ.get("ROBOSCOPE_BUILD_EVENTS")
    events_path = Path(events_env) if events_env else None
    event_lock = threading.Lock()
    stop = threading.Event()
    transfer_started_at: float | None = None
    last_emit = 0.0
    verified_bytes = 0
    reused_bytes = 0
    transferred_bytes = 0
    in_flight_bytes = 0

    def _write_progress_locked(state: str, *, streams: int, force: bool = False) -> None:
        nonlocal last_emit
        if events_path is None:
            return
        now = time.monotonic()
        if not force and now - last_emit < 0.25:
            return
        last_emit = now
        live_transferred = max(0, transferred_bytes + in_flight_bytes)
        speed_bps = 0.0
        if transfer_started_at is not None and live_transferred > 0:
            speed_bps = live_transferred / max(0.001, now - transfer_started_at)
        payload = {
            "type": "download",
            "id": "robodojo-assets",
            "label": "Assets",
            "state": state,
            "unit": "bytes",
            "downloaded": min(total_bytes, max(0, verified_bytes + in_flight_bytes)),
            "total": total_bytes,
            "resumed": reused_bytes,
            "speed_bps": speed_bps,
            "streams": streams,
        }
        try:
            with events_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(payload, separators=(",", ":")) + "\n")
        except OSError:
            pass

    def on_chunk_bytes(delta: int) -> None:
        nonlocal in_flight_bytes, transfer_started_at
        with event_lock:
            if stop.is_set():
                return
            if delta > 0 and transfer_started_at is None:
                transfer_started_at = time.monotonic()
            in_flight_bytes = max(0, in_flight_bytes + delta)
            _write_progress_locked("downloading", streams=args.workers)

    oids = list(dict.fromkeys((row["hash"], row["bytes"]) for row in files if row["algorithm"] == "sha256"))
    connections = Connections()
    # Each server is tried through its Git LFS batch API, then through its per-file URLs.
    servers = [MODELSCOPE, endpoint] if args.transport == "modelscope" else [endpoint]
    sources: list[tuple[str, LfsBatch | None]] = []
    for server in servers:
        sources += [(server, LfsBatch(server, connections, oids)), (server, None)]
    locks = {(row["algorithm"], row["hash"], row["bytes"]): threading.Lock() for row in files}
    verified: dict[tuple, Path] = {}

    def download(entry: dict) -> tuple[str, int, int]:
        if stop.is_set():
            return "cancelled", 0, 0
        target = root / entry["path"]
        key = (entry["algorithm"], entry["hash"], entry["bytes"])
        with locks[key]:
            if stop.is_set():
                return "cancelled", 0, 0
            source = verified.get(key)
            if source is not None and not valid_file(target, entry):
                target.parent.mkdir(parents=True, exist_ok=True)
                partial = target.with_name(target.name + ".partial")
                shutil.copyfile(source, partial)
                if not valid_file(partial, entry):
                    raise ValueError(f"local asset copy failed validation: {entry['path']}")
                partial.replace(target)
                return "copied", entry["bytes"], 0
            outcome, streamed = fetch(
                entry, root, endpoint, sources, connections, on_bytes=on_chunk_bytes, stop=stop,
            )
            if outcome != "cancelled":
                verified[key] = target
            return outcome, entry["bytes"], streamed

    with event_lock:
        _write_progress_locked("downloading", streams=args.workers, force=True)
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(download, entry) for entry in files]
        try:
            for count, future in enumerate(as_completed(futures), 1):
                outcome, nbytes, streamed = future.result()
                with event_lock:
                    verified_bytes += nbytes
                    in_flight_bytes = max(0, in_flight_bytes - streamed)
                    if outcome == "reused":
                        reused_bytes += nbytes
                    elif outcome == "downloaded":
                        transferred_bytes += nbytes
                    _write_progress_locked("downloading", streams=args.workers)
                if count % 100 == 0 or count == len(files):
                    print(f"RoboDojo assets verified: {count}/{len(files)}", flush=True)
        except BaseException:
            with event_lock:
                stop.set()
                _write_progress_locked("failed", streams=0, force=True)
            for future in futures:
                future.cancel()
            raise
    final_state = "cached" if transferred_bytes == 0 and reused_bytes == total_bytes else "done"
    with event_lock:
        in_flight_bytes = 0
        _write_progress_locked(final_state, streams=0, force=True)
    batch_requests = sum(batch.requests for _, batch in sources if batch)
    print(f"RoboDojo assets downloaded and verified ({batch_requests} Git LFS batch requests)", flush=True)


if __name__ == "__main__":
    main()

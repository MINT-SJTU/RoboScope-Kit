#!/usr/bin/env python3
"""Download, verify and extract the fixed RoboCasa365 assets.

Normal operation rejects an incomplete checksum lock before downloading. For
maintainers bootstrapping a new upstream asset revision, --download-only with
--record-checksums FILE records candidate hashes without extracting anything or
marking the runtime ready. Review and commit those hashes before a normal build.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


_HF_ARCHIVE_FALLBACKS = {
    "textures": (
        "https://huggingface.co/datasets/robocasa/robocasa-assets/resolve/"
        "1b92c3d02ca4354984fec961357db0bff7b32166/textures.zip"
    ),
    "generative_textures": (
        "https://huggingface.co/datasets/robocasa/robocasa-assets/resolve/"
        "1b92c3d02ca4354984fec961357db0bff7b32166/generative_textures.zip"
    ),
    "objaverse": (
        "https://huggingface.co/datasets/robocasa/robocasa-assets/resolve/"
        "1b92c3d02ca4354984fec961357db0bff7b32166/objaverse.zip"
    ),
    "aigen_objs": (
        "https://huggingface.co/datasets/robocasa/robocasa-assets/resolve/"
        "1b92c3d02ca4354984fec961357db0bff7b32166/aigen_objs.zip"
    ),
    "fixtures_lightwheel": (
        "https://huggingface.co/datasets/IIFAN/robocasa365-lightwheel-fixtures/resolve/"
        "0cf51d45ab07fce13c4733ee1fe20bb01399768c/fixtures_lightwheel.zip"
    ),
    "objects_lightwheel": (
        "https://huggingface.co/datasets/IIFAN/robocasa365-lightwheel-objects/resolve/"
        "3f7f7aee8ef4367dfdc85a86778467cf8527f8fb/objects_lightwheel.zip"
    ),
}


def candidate_asset_urls(name: str, url: str) -> list[str]:
    hf_endpoint = os.environ.get("HF_ENDPOINT", "").strip().rstrip("/")
    fallback = _HF_ARCHIVE_FALLBACKS.get(name)
    if fallback is None:
        return [url]
    hf_url = (
        hf_endpoint + fallback[len("https://huggingface.co"):]
        if hf_endpoint and fallback.startswith("https://huggingface.co/")
        else fallback
    )
    if hf_endpoint:
        return [hf_url, url]
    return [url, hf_url]


def obtain_archive(name: str, spec: dict, cache: Path) -> tuple[Path, str]:
    archive = cache / f"{name}.zip"
    expected_bytes = spec["bytes"]
    expected_digest = spec["sha256"]
    if archive.exists() and archive.stat().st_size != expected_bytes:
        raise RuntimeError(f"Cached archive has wrong size: {archive}; remove it and retry")
    if not archive.exists():
        urls = candidate_asset_urls(name, spec["url"])
        try:
            from roboscope_kit.build_fetch import download_file as fetch_download
        except ImportError:
            fetch_download = None
        if fetch_download is not None:
            print(f"Downloading {name} ({expected_bytes:,} bytes)", flush=True)
            fetch_download(
                urls,
                archive,
                sha256=expected_digest,
                expected_bytes=expected_bytes,
                label=f"{name}.zip",
            )
        else:
            partial = archive.with_suffix(".zip.partial")
            last_error: Exception | None = None
            for url in urls:
                print(f"Downloading {name} ({expected_bytes:,} bytes) from {url}", flush=True)
                # Box rejects HEAD even when a GET works; do not preflight with HEAD.
                request = urllib.request.Request(url, headers={"User-Agent": "RoboScope-Kit"})
                try:
                    with urllib.request.urlopen(request, timeout=120) as response, partial.open("wb") as output:
                        shutil.copyfileobj(response, output, length=8 * 1024 * 1024)
                    if partial.stat().st_size != expected_bytes:
                        raise RuntimeError(f"Downloaded size mismatch for {name}: {partial.stat().st_size}")
                    partial.replace(archive)
                    last_error = None
                    break
                except Exception as exc:
                    partial.unlink(missing_ok=True)
                    last_error = exc
            if last_error is not None:
                raise last_error
    digest = sha256(archive)
    if expected_digest is not None and digest != expected_digest:
        raise RuntimeError(f"SHA256 mismatch for {archive}: expected {expected_digest}, got {digest}")
    print(f"Verified {name}: {digest}", flush=True)
    return archive, digest


def extract_archive(archive: Path, destination: Path, root: str, ignored_entries: list[str]) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    marker = destination / root / ".roboscope-asset-sha256"
    digest = sha256(archive)
    if marker.is_file() and marker.read_text(encoding="utf-8").strip() == digest:
        print(f"Reusing verified extracted assets: {destination / root}", flush=True)
        return
    # Validate the archive layout before writing any entries. The fixed ZIPs have
    # one runtime directory plus explicitly pinned attribution metadata. Reject
    # traversal and links even for ignored entries; never extract that metadata.
    with zipfile.ZipFile(archive) as bundle:
        members = []
        ignored = set(ignored_entries)
        seen_ignored = set()
        for entry in bundle.infolist():
            relative = PurePosixPath(entry.filename)
            if (
                relative.is_absolute()
                or ".." in relative.parts
                or not relative.parts
                or "\\" in entry.filename
                or stat.S_ISLNK(entry.external_attr >> 16)
            ):
                raise RuntimeError(f"Unexpected ZIP entry in {archive}: {entry.filename}")
            if entry.filename in ignored:
                if entry.is_dir() or stat.S_IFMT(entry.external_attr >> 16) not in (0, stat.S_IFREG):
                    raise RuntimeError(f"Ignored metadata must be a regular file: {entry.filename}")
                seen_ignored.add(entry.filename)
                continue
            if relative.parts[0] != root:
                raise RuntimeError(f"Unexpected ZIP entry in {archive}: {entry.filename}")
            members.append(entry)
        if seen_ignored != ignored:
            raise RuntimeError(
                f"Pinned metadata entries are missing from {archive}: {ignored - seen_ignored}"
            )
        print(f"Extracting {archive.name} to {destination}", flush=True)
        bundle.extractall(destination, members=members)
    marker.write_text(digest + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--cache-dir", required=True, type=Path)
    parser.add_argument("--inputs", type=Path, default=Path(__file__).with_name("asset-inputs.json"))
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--record-checksums", type=Path)
    args = parser.parse_args()
    lock = json.loads(args.inputs.read_text(encoding="utf-8"))
    if lock["schema_version"] != 1:
        raise ValueError("Unsupported asset input schema")
    bootstrap = args.download_only and args.record_checksums is not None
    if args.record_checksums is not None and not args.download_only:
        parser.error("--record-checksums requires --download-only; candidate assets cannot be extracted")
    if args.record_checksums is not None and args.record_checksums.resolve() == args.inputs.resolve():
        parser.error("Record candidate checksums to a separate file; do not overwrite the reviewed lock")
    for name, spec in lock["archives"].items():
        if not re.fullmatch(r"[a-z_]+", name) or not isinstance(spec["bytes"], int) or spec["bytes"] <= 0:
            raise ValueError(f"Invalid archive input: {name}")
        ignored = spec.get("ignored_entries", [])
        if not isinstance(ignored, list) or any(
            not isinstance(entry, str)
            or len(PurePosixPath(entry).parts) != 1
            or "\\" in entry
            or not entry.endswith(".md")
            for entry in ignored
        ):
            raise ValueError(f"Invalid explicit metadata exclusions for {name}")
        digest = spec.get("sha256")
        if digest is None and bootstrap:
            continue
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError(
                f"Missing reviewed SHA256 for {name}; complete asset-inputs.json before building"
            )
    asset_root = args.source_root / "robocasa" / "models" / "assets"
    if not asset_root.is_dir():
        raise FileNotFoundError(f"Pinned RoboCasa source is missing: {asset_root}")
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    archive_items = list(lock["archives"].items())
    raw_jobs = os.environ.get("ROBOSCOPE_BUILD_JOBS", "").strip()
    max_workers = max(1, min(4, int(raw_jobs) if raw_jobs.isdigit() else 3, len(archive_items) or 1))
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            name: pool.submit(obtain_archive, name, spec, args.cache_dir)
            for name, spec in archive_items
        }
        obtained = {name: futures[name].result() for name, _ in archive_items}
    for name, spec in archive_items:
        archive, digest = obtained[name]
        spec["sha256"] = digest
        if not args.download_only:
            extract_archive(
                archive, asset_root / spec["destination"], spec["root"], spec.get("ignored_entries", [])
            )
    if args.record_checksums is not None:
        args.record_checksums.parent.mkdir(parents=True, exist_ok=True)
        args.record_checksums.write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
        print(f"Candidate checksum record only: {args.record_checksums}; assets have not been extracted")
    if not args.download_only:
        record = args.source_root / "roboscope-assets-provenance.json"
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=record.parent, delete=False) as output:
            json.dump(lock, output, indent=2)
            output.write("\n")
            temporary = Path(output.name)
        os.replace(temporary, record)
        print(f"Verified all six asset archives: {record}")


if __name__ == "__main__":
    main()

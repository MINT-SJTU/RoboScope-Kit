# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Download and SHA-256 verify the pinned OpenVLA-OFT VLA-Arena checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import urllib.request
from pathlib import Path


def verify_file(path: Path, record: dict[str, object]) -> bool:
    expected_bytes = int(record["bytes"])
    expected_sha256 = str(record["sha256"])
    if not path.is_file() or path.stat().st_size != expected_bytes:
        return False
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest() == expected_sha256


def download_checkpoint(
    output_dir: Path,
    manifest: dict[str, object],
    *,
    hf_endpoint: str | None = None,
) -> Path:
    endpoint = (hf_endpoint or os.environ.get("HF_ENDPOINT") or "https://huggingface.co").rstrip("/")
    repository = str(manifest["repository"])
    revision = str(manifest["revision"])
    files = manifest["files"]
    if not isinstance(files, dict):
        raise ValueError("checkpoint-manifest.json must contain a files mapping")

    output = output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    for name, record in files.items():
        if not isinstance(record, dict):
            raise ValueError(f"Invalid manifest entry for {name}")
        target = output / name
        if verify_file(target, record):
            print(f"Verified {name}", flush=True)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + ".part")
        url = f"{endpoint}/{repository}/resolve/{revision}/{name}"
        size_mb = int(record["bytes"]) / 1e6
        print(f"Downloading {name} ({size_mb:.2f} MB) from {endpoint}", flush=True)
        with urllib.request.urlopen(url, timeout=300) as source, temporary.open("wb") as sink:
            shutil.copyfileobj(source, sink, length=1024 * 1024)
        if not verify_file(temporary, record):
            temporary.unlink(missing_ok=True)
            raise RuntimeError(f"Downloaded file differs from pinned bytes or SHA-256: {name}")
        temporary.replace(target)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path, help="Local directory to store the verified checkpoint")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(__file__).with_name("checkpoint-manifest.json"),
        help="Path to checkpoint-manifest.json",
    )
    parser.add_argument(
        "--hf-endpoint",
        default=None,
        help="Optional Hugging Face mirror base URL (defaults to $HF_ENDPOINT or https://huggingface.co)",
    )
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    output = download_checkpoint(args.output_dir, manifest, hf_endpoint=args.hf_endpoint)
    (output / "checkpoint-manifest.json").write_bytes(args.manifest.read_bytes())
    print(f"Verified OpenVLA-OFT VLA-Arena checkpoint at {output}", flush=True)


if __name__ == "__main__":
    main()

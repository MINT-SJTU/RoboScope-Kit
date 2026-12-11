"""Install checksum-pinned kitchen/GR1 assets using the upstream layouts."""

import hashlib
import importlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile


def verify_file(path, item):
    if path.stat().st_size != item["bytes"]:
        raise RuntimeError(f"Asset size mismatch: {path.name}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != item["sha256"]:
        raise RuntimeError(f"Asset SHA-256 mismatch: {path.name}")


_HF_BOX_FALLBACK_BASE = (
    "https://huggingface.co/datasets/gnrteehfffg/robocasa_assets/resolve/"
    "3dde32edadf14e2e53e8b8c8a41e0d90e01fedee"
)
_HF_BOX_FALLBACK_FILES = {
    "textures.zip": "textures.zip",
    "fixtures.zip": "fixtures.zip",
    "objaverse.zip": "objaverse_v8.zip",
    "generative_textures.zip": "generative_textures.zip",
}


def download_url_for(url):
    hf_endpoint = os.environ.get("HF_ENDPOINT", "").strip().rstrip("/")
    if hf_endpoint and url.startswith("https://huggingface.co/"):
        return hf_endpoint + url[len("https://huggingface.co"):]
    return url


def candidate_urls_for(name, url):
    primary = download_url_for(url)
    fallback_name = _HF_BOX_FALLBACK_FILES.get(name)
    if fallback_name and url.startswith("https://utexas.box.com/"):
        hf_url = download_url_for(f"{_HF_BOX_FALLBACK_BASE}/{fallback_name}")
        if os.environ.get("HF_ENDPOINT", "").strip():
            return [hf_url, primary]
        return [primary, hf_url]
    return [primary]


_ORIG_SUBPROCESS_RUN = subprocess.run


def download_file(cache, name, item):
    target = cache / name
    # When invoked under `roboscope build` with live progress events enabled, call
    # `KIT_PYTHON -m roboscope_kit.build_fetch` for multi-connection Range resume and live progress.
    kit_python = os.environ.get("KIT_PYTHON", "").strip()
    if (
        kit_python
        and os.environ.get("ROBOSCOPE_BUILD_EVENTS", "").strip()
        and subprocess.run is _ORIG_SUBPROCESS_RUN
    ):
        cmd = [
            kit_python, "-m", "roboscope_kit.build_fetch", "get",
            "--output", str(target),
            "--sha256", item["sha256"],
            "--size", str(item["bytes"]),
            "--label", name,
            "--connections", "2",
        ]
        for url in candidate_urls_for(name, item["url"]):
            cmd.extend(["--url", url])
        _ORIG_SUBPROCESS_RUN(cmd, check=True)
        verify_file(target, item)
        print(f"Asset verified: {name}", flush=True)
        return target
    if not target.exists():
        temporary = target.with_suffix(target.suffix + ".partial")
        # If a previous run finished writing `.partial` (or left an oversized corrupt
        # file) before `replace()`, handle it locally before calling `curl -C -`
        # so RFC 9110 servers do not loop on HTTP 416 Range Not Satisfiable.
        if temporary.exists() and temporary.stat().st_size >= item["bytes"]:
            try:
                verify_file(temporary, item)
                temporary.replace(target)
            except RuntimeError:
                temporary.unlink(missing_ok=True)
    if not target.exists():
        temporary = target.with_suffix(target.suffix + ".partial")
        last_error = None
        urls = candidate_urls_for(name, item["url"])
        for idx, url in enumerate(urls):
            if idx > 0:
                temporary.unlink(missing_ok=True)
            fresh_retries = 0
            for attempt in range(5):
                if temporary.exists() and temporary.stat().st_size >= item["bytes"]:
                    try:
                        verify_file(temporary, item)
                        temporary.replace(target)
                        last_error = None
                        break
                    except RuntimeError:
                        temporary.unlink(missing_ok=True)
                had_partial = temporary.exists()
                cmd = [
                    "curl", "--fail", "--location", "--silent", "--show-error",
                    "--connect-timeout", "20", "--speed-limit", "1024", "--speed-time", "120",
                    "-C", "-", "--write-out", "%{http_code}", "--output", str(temporary), url,
                ]
                try:
                    # Retry in Python rather than curl --retry so `-C -` always resumes from
                    # the bytes already written to `temporary`.
                    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
                    if result.returncode != 0:
                        if result.stderr:
                            sys.stderr.write(result.stderr)
                        http_code = result.stdout.strip()
                        if result.returncode in (33, 36) or (
                            result.returncode == 22 and http_code == "416"
                        ):
                            temporary.unlink(missing_ok=True)
                        raise subprocess.CalledProcessError(
                            result.returncode, cmd, output=result.stdout, stderr=result.stderr,
                        )
                    verify_file(temporary, item)
                    temporary.replace(target)
                    last_error = None
                    break
                except RuntimeError as exc:
                    # A completed download that fails size/SHA-256 verification cannot be
                    # resumed; discard it and retry once cleanly if it started from a partial.
                    temporary.unlink(missing_ok=True)
                    last_error = exc
                    if not had_partial or fresh_retries > 0:
                        break
                    fresh_retries += 1
                except subprocess.CalledProcessError as exc:
                    # Keep partial bytes on transient transfer failure (e.g. EOF, timeout,
                    # HTTP 503) so the next attempt resumes; range errors (33/36/416) were
                    # already unlinked above.
                    if exc.returncode in (33, 36):
                        temporary.unlink(missing_ok=True)
                    last_error = exc
                    if attempt < 4:
                        time.sleep(2)
            if last_error is None:
                break
        if last_error is not None:
            raise last_error
    verify_file(target, item)
    print(f"Asset verified: {name}", flush=True)
    return target


def extract_archive(archive, config):
    destination = Path(config["folder"]).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as handle:
        invalid = handle.testzip()
        if invalid is not None:
            raise RuntimeError(f"Invalid asset ZIP member: {invalid}")
        # The pinned upstream archives include their destination directory.
        handle.extractall(destination.parent)
    if not destination.is_dir():
        raise RuntimeError(f"Asset archive did not create {destination}")


def _hf_mirror_urlopen(orig_urlopen):
    def wrapped(url, *args, **kwargs):
        if isinstance(url, str):
            url = download_url_for(url)
        elif isinstance(url, urllib.request.Request):
            rewritten = download_url_for(url.full_url)
            if rewritten != url.full_url:
                url = urllib.request.Request(
                    rewritten,
                    data=url.data,
                    headers=dict(url.header_items()),
                    method=url.get_method(),
                )
        return orig_urlopen(url, *args, **kwargs)

    return wrapped


def main():
    source = Path(sys.argv[1]).resolve()
    cache = Path(sys.argv[2]).resolve()
    cache.mkdir(parents=True, exist_ok=True)
    inputs = json.loads(Path(__file__).with_name("asset-inputs.json").read_text())
    sys.path.insert(0, str(source / "robocasa/scripts"))
    kitchen = importlib.import_module("download_kitchen_assets")
    groot = importlib.import_module("download_groot_assets")
    registry = {name: kitchen.DOWNLOAD_ASSET_REGISTRY[name]
                for name in ("textures", "fixtures", "objaverse", "generative_textures")}
    orig_urlopen = urllib.request.urlopen
    urllib.request.urlopen = _hf_mirror_urlopen(orig_urlopen)
    try:
        gr1 = groot.get_groot_asset_registry(
            groot.DownloadConfig.from_args(), inputs["groot_revision"],
        )
    finally:
        urllib.request.urlopen = orig_urlopen
    if set(gr1) != {"lightwheel", "sketchfab"}:
        raise RuntimeError("The pinned GR1 asset registries are incomplete")
    registry.update(gr1)
    for name, config in registry.items():
        if config["url"] != inputs["archives"][name]["url"]:
            raise RuntimeError(f"Upstream asset URL differs from the lock: {name}")
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {name: pool.submit(download_file, cache, name + ".zip", item)
                   for name, item in inputs["archives"].items()}
        archives = {name: future.result() for name, future in futures.items()}
    for name, archive in archives.items():
        extract_archive(archive, registry[name])
    license_root = source / "robocasa/models/assets/objects/groot-attributions"
    license_root.mkdir(exist_ok=True)
    for name, item in inputs["licenses"].items():
        shutil.copyfile(download_file(cache, name, item), license_root / name)
    output = source / "roboscope-assets-provenance.json"
    output.write_text(json.dumps(inputs, indent=2) + "\n")
    print("RoboCasa kitchen and GR1 asset preparation passed", flush=True)


if __name__ == "__main__":
    main()

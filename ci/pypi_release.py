"""Validate release metadata, plan PyPI publication, and verify published artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
import tomllib
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYPROJECT_PATH = ROOT / "packages/roboscope-kit/pyproject.toml"
UV_LOCK_PATH = ROOT / "packages/roboscope-kit/uv.lock"
CHANGELOG_PATH = ROOT / "packages/roboscope-kit/CHANGELOG.md"

RELEASE_VERSION_RE = re.compile(r"^\d+\.\d+\.\d+(?P<pre>(?:a|b|rc)\d+)?$")
PRERELEASE_RE = re.compile(r"(?:a|b|rc)\d+$")
DATE_RE = r"\d{4}-\d{2}-\d{2}"


def read_version(pyproject_path: Path = PYPROJECT_PATH) -> str:
    with pyproject_path.open("rb") as handle:
        return tomllib.load(handle)["project"]["version"]


def read_uv_lock_version(uv_lock_path: Path = UV_LOCK_PATH) -> str:
    with uv_lock_path.open("rb") as handle:
        data = tomllib.load(handle)
    for package in data.get("package", ()):
        if package.get("name") == "roboscope-kit":
            version = package.get("version")
            if isinstance(version, str):
                return version
    raise ValueError(f"roboscope-kit package entry not found in {uv_lock_path}")


def is_prerelease(version: str) -> bool:
    return PRERELEASE_RE.search(version) is not None


def extract_changelog_section(version: str, changelog_path: Path = CHANGELOG_PATH) -> str:
    text = changelog_path.read_text(encoding="utf-8")
    heading_re = re.compile(
        rf"^## {re.escape(version)} - {DATE_RE}\s*$",
        re.MULTILINE,
    )
    match = heading_re.search(text)
    if match is None:
        raise ValueError(
            f"{changelog_path.name} is missing a dated release section "
            f"'## {version} - YYYY-MM-DD'"
        )
    start = match.end()
    next_heading = re.search(r"^## ", text[start:], re.MULTILINE)
    end = start + next_heading.start() if next_heading is not None else len(text)
    body = text[start:end].strip()
    if not body:
        raise ValueError(f"{changelog_path.name} section for {version} is empty")
    return body + "\n"


def check_metadata(
    tag: str | None = None,
    *,
    pyproject_path: Path = PYPROJECT_PATH,
    uv_lock_path: Path = UV_LOCK_PATH,
    changelog_path: Path = CHANGELOG_PATH,
) -> str:
    version = read_version(pyproject_path)
    lock_version = read_uv_lock_version(uv_lock_path)
    if lock_version != version:
        raise ValueError(
            f"uv.lock version ({lock_version}) does not match pyproject.toml version ({version})"
        )
    if tag:
        expected_tag = f"v{version}"
        if not RELEASE_VERSION_RE.fullmatch(version):
            raise ValueError(
                f"package version {version!r} is not a releasable version "
                "(expected X.Y.Z or X.Y.Z{a,b,rc}N)"
            )
        if tag != expected_tag:
            raise ValueError(
                f"release tag {tag!r} does not match pyproject.toml version {version!r} "
                f"(expected {expected_tag!r})"
            )
        extract_changelog_section(version, changelog_path)
    return version


def metadata(version: str) -> bytes:
    url = f"https://pypi.org/pypi/roboscope-kit/{version}/json"
    with urllib.request.urlopen(url, timeout=30) as response:
        return response.read()


def plan(version: str) -> None:
    try:
        metadata(version)
    except urllib.error.HTTPError as error:
        if error.code != 404:
            raise
        publish = True
    else:
        publish = False
    prerelease = is_prerelease(version)
    print(f"SDK {version}: {'publish new version' if publish else 'already on PyPI'}", file=sys.stderr)
    print(f"version={version}")
    print(f"publish={str(publish).lower()}")
    print(f"prerelease={str(prerelease).lower()}")


def verify(version: str, dist_dir: Path) -> None:
    attempts = 18
    for attempt in range(1, attempts + 1):
        try:
            remote = json.loads(metadata(version))
            break
        except urllib.error.HTTPError as error:
            if error.code != 404 or attempt == attempts:
                raise
            print(f"PyPI metadata not visible yet; retrying in 10s ({attempt}/{attempts})")
            time.sleep(10)
    artifacts = sorted([*dist_dir.glob("*.whl"), *dist_dir.glob("*.tar.gz")])
    if len(artifacts) != 2:
        raise ValueError("expected exactly one SDK wheel and one sdist")
    hashes = {item["filename"]: item["digests"]["sha256"] for item in remote["urls"]}
    for path in artifacts:
        if hashes.get(path.name) != hashlib.sha256(path.read_bytes()).hexdigest():
            raise RuntimeError(f"published hash mismatch for {path.name}")
    print(f"SDK {version}: published wheel and sdist hashes match the checked artifacts")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check-metadata", "plan", "notes", "verify"))
    parser.add_argument("--tag", default="", help="Git tag name (v<version>) for tag releases")
    parser.add_argument("--dist-dir", type=Path, default=ROOT / "sdk-dist")
    parser.add_argument("--output", type=Path, default=None, help="Output file path for release notes")
    args = parser.parse_args()

    tag = args.tag or None
    if args.command == "check-metadata":
        version = check_metadata(tag)
        print(f"SDK metadata OK: version={version}" + (f", tag={tag}" if tag else ""))
    elif args.command == "plan":
        version = check_metadata(tag)
        plan(version)
    elif args.command == "notes":
        if not tag:
            raise SystemExit("--tag is required for the notes command")
        version = check_metadata(tag)
        notes = extract_changelog_section(version)
        if args.output is not None:
            args.output.write_text(notes, encoding="utf-8")
        else:
            sys.stdout.write(notes)
    else:
        version = read_version()
        verify(version, args.dist_dir)


if __name__ == "__main__":
    main()

"""Tests for ci/pypi_release.py metadata validation and changelog extraction."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]


def _load_pypi_release():
    script = REPO_ROOT / "ci/pypi_release.py"
    spec = importlib.util.spec_from_file_location("ci_pypi_release", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_release_files(
    tmp_path: Path,
    *,
    pyproject_version: str,
    lock_version: str | None = None,
    changelog: str | None = None,
) -> tuple[Path, Path, Path]:
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text(
        f'[project]\nname = "roboscope-kit"\nversion = "{pyproject_version}"\n',
        encoding="utf-8",
    )
    uv_lock = tmp_path / "uv.lock"
    uv_lock.write_text(
        '[[package]]\nname = "roboscope-kit"\n'
        f'version = "{lock_version if lock_version is not None else pyproject_version}"\n',
        encoding="utf-8",
    )
    changelog_path = tmp_path / "CHANGELOG.md"
    changelog_path.write_text(
        changelog
        if changelog is not None
        else (
            "# Changelog\n\n"
            "## Unreleased\n\n"
            "- Pending work.\n\n"
            f"## {pyproject_version} - 2026-12-01\n\n"
            "- First bullet.\n"
            "- Second bullet.\n\n"
            "## 0.11.0 - 2026-12-01\n\n"
            "- Earlier release.\n"
        ),
        encoding="utf-8",
    )
    return pyproject, uv_lock, changelog_path


def test_repo_metadata_is_consistent() -> None:
    mod = _load_pypi_release()
    version = mod.check_metadata()
    assert version == mod.read_version()


def test_check_metadata_accepts_dev_without_tag(tmp_path: Path) -> None:
    mod = _load_pypi_release()
    pyproject, uv_lock, changelog = _write_release_files(tmp_path, pyproject_version="0.12.0.dev0")
    assert mod.check_metadata(
        pyproject_path=pyproject,
        uv_lock_path=uv_lock,
        changelog_path=changelog,
    ) == "0.12.0.dev0"


def test_check_metadata_rejects_lock_version_mismatch(tmp_path: Path) -> None:
    mod = _load_pypi_release()
    pyproject, uv_lock, changelog = _write_release_files(
        tmp_path, pyproject_version="0.12.0", lock_version="0.12.0.dev0"
    )
    with pytest.raises(ValueError, match="uv.lock version"):
        mod.check_metadata(
            pyproject_path=pyproject,
            uv_lock_path=uv_lock,
            changelog_path=changelog,
        )


def test_check_metadata_validates_stable_and_prerelease_tags(tmp_path: Path) -> None:
    mod = _load_pypi_release()
    for version, expected_pre in (("0.12.0", False), ("0.12.0rc1", True), ("0.12.0b2", True)):
        case_dir = tmp_path / version
        case_dir.mkdir()
        pyproject, uv_lock, changelog = _write_release_files(case_dir, pyproject_version=version)
        assert (
            mod.check_metadata(
                f"v{version}",
                pyproject_path=pyproject,
                uv_lock_path=uv_lock,
                changelog_path=changelog,
            )
            == version
        )
        assert mod.is_prerelease(version) is expected_pre


def test_check_metadata_rejects_dev_tag(tmp_path: Path) -> None:
    mod = _load_pypi_release()
    pyproject, uv_lock, changelog = _write_release_files(tmp_path, pyproject_version="0.12.0.dev0")
    with pytest.raises(ValueError, match="not a releasable version"):
        mod.check_metadata(
            "v0.12.0.dev0",
            pyproject_path=pyproject,
            uv_lock_path=uv_lock,
            changelog_path=changelog,
        )


def test_check_metadata_rejects_mismatched_tag(tmp_path: Path) -> None:
    mod = _load_pypi_release()
    pyproject, uv_lock, changelog = _write_release_files(tmp_path, pyproject_version="0.12.0")
    with pytest.raises(ValueError, match="does not match pyproject.toml version"):
        mod.check_metadata(
            "v0.12.1",
            pyproject_path=pyproject,
            uv_lock_path=uv_lock,
            changelog_path=changelog,
        )


def test_check_metadata_rejects_missing_or_empty_changelog_section(tmp_path: Path) -> None:
    mod = _load_pypi_release()
    pyproject, uv_lock, changelog = _write_release_files(
        tmp_path,
        pyproject_version="0.12.0",
        changelog="# Changelog\n\n## Unreleased\n\n- Work.\n",
    )
    with pytest.raises(ValueError, match="missing a dated release section"):
        mod.check_metadata(
            "v0.12.0",
            pyproject_path=pyproject,
            uv_lock_path=uv_lock,
            changelog_path=changelog,
        )

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    pyproject, uv_lock, changelog = _write_release_files(
        empty_dir,
        pyproject_version="0.12.0",
        changelog="# Changelog\n\n## 0.12.0 - 2026-12-01\n\n## 0.11.0 - 2026-12-01\n\n- Old.\n",
    )
    with pytest.raises(ValueError, match="is empty"):
        mod.check_metadata(
            "v0.12.0",
            pyproject_path=pyproject,
            uv_lock_path=uv_lock,
            changelog_path=changelog,
        )


def test_extract_changelog_section(tmp_path: Path) -> None:
    mod = _load_pypi_release()
    _, _, changelog = _write_release_files(tmp_path, pyproject_version="0.12.0")
    notes = mod.extract_changelog_section("0.12.0", changelog)
    assert notes == "- First bullet.\n- Second bullet.\n"

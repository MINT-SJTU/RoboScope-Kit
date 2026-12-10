"""Check that the native ManiSkill launcher only bypasses teardown after success."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

LAUNCHER = Path(__file__).resolve().parents[3] / "examples/maniskill/clean_exit.py"


@pytest.mark.parametrize(
    ("body", "expected_code", "expected_output"),
    [
        ("print('done')", 0, "done\n"),
        ("print('done'); raise SystemExit(0)", 0, "done\n"),
        ("raise RuntimeError('failed')", 1, ""),
        ("raise SystemExit(7)", 7, ""),
    ],
)
def test_clean_exit_preserves_result(
    tmp_path: Path, body: str, expected_code: int, expected_output: str,
) -> None:
    script = tmp_path / "upstream.py"
    script.write_text(body + "\n", encoding="utf-8")
    result = subprocess.run(
        [sys.executable, str(LAUNCHER), str(script)],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == expected_code
    assert result.stdout == expected_output
    if expected_code == 1:
        assert "RuntimeError: failed" in result.stderr


def test_clean_exit_preserves_script_imports_and_arguments(tmp_path: Path) -> None:
    (tmp_path / "neighbor.py").write_text("VALUE = 'ok'\n", encoding="utf-8")
    script = tmp_path / "upstream.py"
    script.write_text(
        "import sys\nfrom neighbor import VALUE\nprint(VALUE, sys.argv[0], sys.argv[1])\n",
        encoding="utf-8",
    )
    result = subprocess.run(
        [sys.executable, str(LAUNCHER), str(script), "episode"],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0
    assert result.stdout == f"ok {script} episode\n"


def test_clean_exit_skips_interpreter_teardown_after_success(tmp_path: Path) -> None:
    marker = tmp_path / "atexit-ran"
    script = tmp_path / "upstream.py"
    script.write_text(
        "import atexit\nfrom pathlib import Path\n"
        f"atexit.register(lambda: Path({str(marker)!r}).write_text('ran'))\n",
        encoding="utf-8",
    )
    result = subprocess.run(
        [sys.executable, str(LAUNCHER), str(script)],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0
    assert not marker.exists()

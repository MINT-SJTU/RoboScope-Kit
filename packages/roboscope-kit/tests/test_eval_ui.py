# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Tests for the live terminal progress UI of ``roboscope eval``."""

from __future__ import annotations

import io
import json
import os
import pty
import threading
import time
from pathlib import Path

import pytest

from roboscope_kit import cli, eval_ui


def test_eval_dashboard_renders_stages_progress_and_width(tmp_path: Path) -> None:
    buf = io.StringIO()
    dash = eval_ui.EvalDashboard(
        "libero",
        "libero_10",
        tmp_path / "run",
        suite_position=(2, 5),
        config_tags=("CUDA MPS", "strict"),
        stream=buf,
        rich=True,
        width=86,
    )
    dash.update_autotune(probing_k=8, probing_g=2, probe_episodes=6, probe_total=12)
    dash.update_autotune(selected_k=16, selected_g=4)
    dash.apply_event({"type": "inference-pool", "target_replicas": 4})
    dash.apply_event({"type": "phase", "phase": "workers-starting"})
    dash.apply_event({"type": "phase", "phase": "evaluation"})
    dash._eval_started_at = time.monotonic() - 120.0
    dash.apply_event({
        "type": "progress",
        "episodes": 342,
        "total_episodes": 500,
        "successes": 308,
        "failures": 34,
        "success_rate": 308 / 342,
        "total_steps": 93420,
    })

    lines = dash.render_frame_lines()
    assert lines[0].startswith("\x1b[38;5;240m╭")
    assert lines[-1].endswith("╯\x1b[0m")
    plain = "\n".join(eval_ui._strip_ansi(line) for line in lines)
    assert "roboscope eval" in plain
    assert "libero / libero_10 (2/5)" in plain
    assert "K=16 workers" in plain
    assert "68.4%" in plain
    assert "342/500 ep" in plain
    assert "308/342 (90.1%)" in plain
    assert "steps/s" in plain
    for line in lines:
        assert eval_ui._display_width(line) == 86


def test_eval_dashboard_resume_and_return_only_metrics(tmp_path: Path) -> None:
    dash = eval_ui.EvalDashboard("robodojo", "arx_x5", tmp_path / "run", rich=True, width=84)
    dash.apply_event({"type": "resume", "concurrency": 4, "replicas": 1, "completed_episodes": 120})
    dash.apply_event({
        "type": "progress",
        "episodes": 150,
        "total_episodes": 200,
        "successes": 0,
        "failures": 0,
        "success_rate": None,
        "total_steps": 15000,
    })
    lines = dash.render_frame_lines()
    plain = "\n".join(eval_ui._strip_ansi(line) for line in lines)
    assert "↺120" in plain
    assert "150/200 ep" in plain
    assert "Completed 150 ep" in plain
    for line in lines:
        assert eval_ui._display_width(line) == 84


def test_multi_host_eval_dashboard_alignment() -> None:
    shards = [
        {"index": 0, "host": "gpu1", "state": "running"},
        {"index": 1, "host": "gpu2", "state": "succeeded"},
        {"index": 2, "host": "gpu3", "state": "unreachable"},
    ]
    mh = eval_ui.MultiHostEvalDashboard("libero", "libero_10", shards, rich=True, width=86)
    mh.started_at = time.monotonic() - 95.0
    mh.update_shard(0, 170, 250, "170/250 ep (90.0%)", successes=153, failures=17, total_steps=46000)
    mh.update_shard(1, 250, 250, "succeeded", successes=225, failures=25, total_steps=68000)
    mh.update_shard(2, 50, 250, "unreachable", successes=44, failures=6, total_steps=13500)
    lines = mh.render_lines()
    plain = "\n".join(eval_ui._strip_ansi(line) for line in lines)
    assert "libero / libero_10 (3 hosts)" in plain
    assert "470/750 ep" in plain
    assert "Success 422/470 (89.8%)" in plain
    assert "shard 0" in plain
    assert "shard 1" in plain
    for line in lines:
        assert eval_ui._display_width(line) == 86


def test_eval_watcher_tails_live_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeTTY(io.StringIO):
        def isatty(self) -> bool:
            return True

    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    out_dir = tmp_path / "run"
    out_dir.mkdir()
    (out_dir / "autotune" / "candidate-k4-g1").mkdir(parents=True)
    (out_dir / "autotune" / "candidate-k4-g1" / "progress.json").write_text(
        json.dumps({"episodes": 4, "total_episodes": 8}), encoding="utf-8",
    )
    (out_dir / "manifest.json").write_text(
        json.dumps({"execution": {"concurrency": 4, "replicas": 1}}), encoding="utf-8",
    )
    (out_dir / "events.jsonl").write_text(
        json.dumps({"type": "phase", "phase": "evaluation"}) + "\n"
        + json.dumps({
            "type": "progress",
            "episodes": 8,
            "total_episodes": 10,
            "successes": 7,
            "failures": 1,
            "success_rate": 0.875,
            "total_steps": 800,
        }) + "\n",
        encoding="utf-8",
    )

    stream = FakeTTY()
    with eval_ui.EvalProgressWatcher("libero", "libero_10", out_dir, stream=stream) as watcher:
        watcher._poll_once()
        watcher.stop(ok=True)
    rendered = eval_ui._strip_ansi(stream.getvalue())
    assert "8/10 ep" in rendered
    assert "7/8 (87.5%)" in rendered
    assert "DONE" in rendered
    assert "\x1b[?25h" in stream.getvalue()


def test_eval_toy_in_real_pty(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = tmp_path / "home"
    toy_dir = tmp_path / "toy-rt"
    out_dir = tmp_path / "toy-eval"
    monkeypatch.setenv("ROBOSCOPE_HOME", str(home))
    assert cli.main(["build", "toy", str(toy_dir)]) == cli.EXIT_OK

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
            monkeypatch.setattr("sys.stderr", pty_stream)
            rc = cli.main([
                "eval", "toy", "reach",
                "--policy", str(toy_dir / "reach_policy.py"),
                "--runtime", str(toy_dir),
                "--output-dir", str(out_dir),
                "--concurrency", "1",
                "--replicas", "1",
                "--episodes", "2",
            ])
        reader_thread.join(timeout=2.0)
    finally:
        os.close(master_fd)
        reader_thread.join(timeout=2.0)

    assert rc == cli.EXIT_OK
    rendered = captured.decode("utf-8", errors="replace")
    plain = eval_ui._strip_ansi(rendered)
    assert "roboscope eval" in plain
    assert "toy / reach" in plain
    assert "DONE" in plain
    assert "\x1b[?25h" in rendered


def test_eval_watcher_completes_autotune_from_selection_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeTTY(io.StringIO):
        def isatty(self) -> bool:
            return True

    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    out_dir = tmp_path / "run"
    cand = out_dir / "autotune" / "candidate-k6-g3"
    cand.mkdir(parents=True)
    (cand / "progress.json").write_text(
        json.dumps({"episodes": 6, "total_episodes": 12}), encoding="utf-8",
    )
    # Runtime writes a pre-autotune manifest.json (without "execution") before autotune starts.
    (out_dir / "manifest.json").write_text(
        json.dumps({"sdk_version": 1, "request": {"benchmark": "robodojo"}}), encoding="utf-8",
    )
    (out_dir / "autotune" / "selection.json").write_text(
        json.dumps({"status": "running", "candidates": []}), encoding="utf-8",
    )

    stream = FakeTTY()
    watcher = eval_ui.EvalProgressWatcher("robodojo", "arx_x5", out_dir, stream=stream)
    watcher._poll_once()
    assert watcher._autotune_done is False
    assert watcher.dashboard._stage_map["autotune"].state == "running"

    # Runtime writes status=complete with top-level k/g, then starts formal evaluation
    # (including a formal-pass server-starting event that must not re-open server stage).
    (out_dir / "autotune" / "selection.json").write_text(
        json.dumps({"status": "complete", "k": 4, "g": 3}), encoding="utf-8",
    )
    (out_dir / "manifest.json").write_text(
        json.dumps({"execution": {"concurrency": 4, "replicas": 3}}), encoding="utf-8",
    )
    (out_dir / "events.jsonl").write_text(
        json.dumps({"type": "phase", "phase": "server-starting"}) + "\n"
        + json.dumps({"type": "phase", "phase": "evaluation"}) + "\n",
        encoding="utf-8",
    )
    watcher._poll_once()
    watcher._poll_once()
    assert watcher._autotune_done is True
    assert watcher.dashboard._stage_map["server"].state == "done"
    assert watcher.dashboard._stage_map["autotune"].state == "done"
    assert watcher.dashboard._stage_map["autotune"].detail == "selected K=4, g=3"
    assert watcher.dashboard._stage_map["eval"].state == "running"


def test_eval_dashboard_excluded_episodes_oom_scale_down_and_finished_eta(tmp_path: Path) -> None:
    dash = eval_ui.EvalDashboard(
        "robodojo", "arx_x5", tmp_path / "run", config_tags=("CUDA MPS", "fast"), rich=True, width=78,
    )
    dash.update_execution(4, 3)
    dash.apply_event({"type": "phase", "phase": "evaluation"})
    dash._eval_started_at = time.monotonic() - 100.0
    dash.apply_event({
        "type": "worker-oom-scale-down",
        "active_workers_before": 4,
        "active_workers_after": 3,
    })
    dash.apply_event({
        "type": "complete",
        "episodes": 419,
        "excluded_episodes": 1,
        "total_episodes": 420,
        "successes": 97,
        "failures": 322,
        "success_rate": 97 / 419,
        "total_steps": 280206,
    })
    dash.finish(ok=True)
    lines = dash.render_frame_lines()
    plain = "\n".join(eval_ui._strip_ansi(line) for line in lines)
    assert "K=3 (from 4, OOM) workers" in plain
    assert "100.0%" in plain
    assert "420/420 ep" in plain
    assert "97/419 (23.2%)" in plain
    assert "1 excl" in plain
    assert "ETA" not in plain
    assert all(eval_ui._display_width(line) == 78 for line in lines)


def test_eval_watcher_stderr_proxy_and_non_tty_periodic_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Rich TTY mode intercepts sys.stderr and clears the dashboard before printing notices.
    class FakeTTY(io.StringIO):
        def isatty(self) -> bool:
            return True

    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    out_dir = tmp_path / "tty-run"
    out_dir.mkdir()
    tty_buf = FakeTTY()
    monkeypatch.setattr("sys.stderr", tty_buf)
    with eval_ui.EvalProgressWatcher("robodojo", "arx_x5", out_dir) as watcher:
        cached_stderr = eval_ui.sys.stderr
        watcher.dashboard.draw()
        print("robodojo: reduced run notice", file=eval_ui.sys.stderr)
        watcher.stop(ok=True)
    assert eval_ui.sys.stderr is tty_buf
    before_late = tty_buf.getvalue()
    # Late write through a cached stderr reference must bypass clear-frame sequences.
    cached_stderr.write("late stderr line\n")
    after_late = tty_buf.getvalue()[len(before_late):]
    assert "\x1b[J" not in after_late
    assert after_late == "late stderr line\n"
    assert "\x1b[J" in before_late
    assert "robodojo: reduced run notice\n" in eval_ui._strip_ansi(before_late)

    # 2. Non-TTY mode emits compact periodic plain-text progress without ANSI codes.
    plain_dir = tmp_path / "plain-run"
    plain_dir.mkdir()
    (plain_dir / "events.jsonl").write_text(
        json.dumps({
            "type": "progress",
            "episodes": 63,
            "total_episodes": 126,
            "successes": 13,
            "failures": 50,
            "success_rate": 13 / 63,
            "total_steps": 45000,
        }) + "\n",
        encoding="utf-8",
    )
    plain_buf = io.StringIO()
    with eval_ui.EvalProgressWatcher(
        "robodojo", "arx_x5", plain_dir, stream=plain_buf, plain_interval_s=0.05,
    ):
        time.sleep(0.18)
    out = plain_buf.getvalue()
    assert "\x1b[" not in out
    assert "roboscope eval robodojo/arx_x5: 63/126 ep, 13/63 ok" in out


def test_multi_host_dashboard_suppresses_reattach_spike_and_finished_eta() -> None:
    shards = [
        {"index": 0, "host": "gpu1", "state": "running"},
        {"index": 1, "host": "gpu2", "state": "running"},
    ]
    mh = eval_ui.MultiHostEvalDashboard("robodojo", "arx_x5", shards, rich=True, width=78)
    mh.started_at = time.monotonic() - 10.0
    mh.update_shard(0, 40, 100, "40/100 ep", successes=10, failures=30, total_steps=20000)
    mh.update_shard(1, 40, 100, "40/100 ep", successes=12, failures=28, total_steps=20000)
    first_lines = mh.render_lines()
    first = "\n".join(eval_ui._strip_ansi(line) for line in first_lines)
    assert "steps/s" not in first
    assert "ETA" not in first
    assert all(eval_ui._display_width(line) == 78 for line in first_lines)

    shards[0]["state"] = "failed"
    shards[1]["state"] = "succeeded"
    mh.update_shard(
        0, 44, 100, "lost (its process ended without an exit status)",
        successes=11, failures=33, total_steps=21200,
    )
    finished_lines = mh.render_lines()
    finished = "\n".join(eval_ui._strip_ansi(line) for line in finished_lines)
    assert "ETA" not in finished
    assert all(eval_ui._display_width(line) == 78 for line in finished_lines)


def test_eval_dashboard_resume_replay_and_pre_manifest_multi_gpu_oom(tmp_path: Path) -> None:
    # 1. Real orchestrator resume replays old events before a resume event lacking completed_episodes.
    dash = eval_ui.EvalDashboard("robodojo", "arx_x5", tmp_path / "run", rich=True, width=78)
    dash.apply_event({"type": "worker-oom-scale-down", "active_workers_before": 4, "active_workers_after": 3})
    dash.apply_event({"type": "progress", "episodes": 100, "total_episodes": 420, "total_steps": 60000})
    dash.apply_event({"type": "resume", "concurrency": 4, "replicas": 3, "completed_items": 12})
    dash.apply_event({
        "type": "progress", "episodes": 120, "total_episodes": 420,
        "successes": 30, "failures": 90, "success_rate": 0.25, "total_steps": 80000,
    })
    dash._eval_started_at = time.monotonic() - 100.0
    dash.apply_event({
        "type": "progress", "episodes": 130, "total_episodes": 420,
        "successes": 33, "failures": 97, "success_rate": 33 / 130, "total_steps": 84000,
    })
    plain = "\n".join(eval_ui._strip_ansi(line) for line in dash.render_frame_lines())
    assert "K=4 workers" in plain
    assert "OOM" not in plain
    assert "↺120" in plain
    assert "40.0 steps/s" in plain

    # 2. Multi-GPU OOM event arriving before manifest.json still subtracts from total K.
    mgpu = eval_ui.EvalDashboard("robodojo", "arx_x5", tmp_path / "mgpu", rich=True, width=78)
    mgpu.apply_event({"type": "worker-oom-scale-down", "active_workers_before": 4, "active_workers_after": 3})
    mgpu.update_execution(8, 4)
    m_plain = "\n".join(eval_ui._strip_ansi(line) for line in mgpu.render_frame_lines())
    assert "K=7 (from 8, OOM) workers" in m_plain

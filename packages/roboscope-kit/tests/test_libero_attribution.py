# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for LIBERO privileged-state tracing and failure attribution."""

from __future__ import annotations

import argparse
import gzip
import importlib
import importlib.util
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from roboscope_kit.benchmark_specs import BenchmarkName
from roboscope_kit.policy import PolicyExecutionContract
from roboscope_kit.runtime.benchmark import WorkerContext, WorkItem
from roboscope_kit.runtime.benchmark.factories import BenchmarkRunRequest
from roboscope_kit.runtime.benchmark.manifest import BenchmarkManifest
from roboscope_kit.runtime.benchmarks.libero import attribution, report
from roboscope_kit.runtime.benchmarks.libero import camera as libero_camera
from roboscope_kit.runtime.benchmarks.libero.adapter import LiberoRuntimeConfig
from roboscope_kit.runtime.benchmarks.libero.factory import LiberoBenchmarkFactory
from roboscope_kit.runtime.benchmarks.libero.trace import (
    OBSERVATION_DIGEST_KEYS,
    TRACE_SCHEMA,
    action_digest,
    observation_digest,
)


def _worker(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    if importlib.util.find_spec("imageio") is None:
        monkeypatch.setitem(sys.modules, "imageio", types.ModuleType("imageio"))
    return importlib.import_module("roboscope_kit.runtime.benchmarks.libero.worker")


def _sample_obs(**overrides: np.ndarray) -> dict[str, np.ndarray]:
    obs = {
        "agentview_image": np.full((4, 4, 3), 10, dtype=np.uint8),
        "robot0_eye_in_hand_image": np.full((4, 4, 3), 20, dtype=np.uint8),
        "robot0_eef_pos": np.array([0.1, 0.2, 0.3], dtype=np.float64),
        "robot0_eef_quat": np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64),
        "robot0_gripper_qpos": np.array([0.04, -0.04], dtype=np.float64),
        "robot0_joint_pos": np.linspace(0.0, 0.6, 7, dtype=np.float64),
    }
    obs.update(overrides)
    return obs


def _make_trace(
    *,
    task_id: int = 0,
    episode_index: int = 0,
    attempt: int = 0,
    success: bool = False,
    task_description: str = "put the black bowl in the bottom drawer of the cabinet and close it",
    goal_state: list[list[str]] | None = None,
    goal_objects: list[str] | None = None,
    movable_objects: list[str] | None = None,
    goal_positions_final: dict[str, list[float]] | None = None,
    first_observation_digest: str = "obs0",
    initial_eef_pos: list[float] | None = None,
    initial_positions: dict[str, list[float]] | None = None,
    steps: list[dict] | None = None,
) -> dict:
    resolved_steps = [] if steps is None else steps
    return {
        "schema": TRACE_SCHEMA,
        "suite": "libero_10",
        "task_id": task_id,
        "task_description": task_description,
        "episode_index": episode_index,
        "attempt": attempt,
        "worker_id": 0,
        "success": success,
        "steps_taken": len(resolved_steps),
        "max_steps": 520,
        "goal_state": (
            goal_state
            if goal_state is not None
            else [["in", "akita_black_bowl_1", "drawer_region"]]
        ),
        "goal_objects": goal_objects if goal_objects is not None else ["akita_black_bowl_1"],
        "movable_objects": (
            movable_objects if movable_objects is not None else ["akita_black_bowl_1", "plate_1"]
        ),
        "goal_positions_final": (
            goal_positions_final
            if goal_positions_final is not None
            else {"drawer_region": [0.5, 0.5, 0.1]}
        ),
        "first_observation_digest": first_observation_digest,
        "initial_eef_pos": initial_eef_pos if initial_eef_pos is not None else [0.0, 0.0, 0.5],
        "initial_positions": (
            initial_positions
            if initial_positions is not None
            else {"akita_black_bowl_1": [0.0, 0.0, 0.1]}
        ),
        "steps": resolved_steps,
    }


def _step(
    index: int,
    *,
    action: list[float] | None = None,
    action_hash: str = "a0",
    obs_hash: str = "o1",
    eef_pos: list[float] | None = None,
    predicates: list[bool] | None = None,
    contact: list[str] | None = None,
    grasp: list[str] | None = None,
    positions: dict[str, list[float]] | None = None,
) -> dict:
    return {
        "step": index,
        "action": [0.0] * 7 if action is None else action,
        "action_digest": action_hash,
        "inferred": True,
        "observation_digest": obs_hash,
        "eef_pos": [0.0, 0.0, 0.5] if eef_pos is None else eef_pos,
        "gripper_qpos": [0.04, -0.04],
        "predicates": [False] if predicates is None else predicates,
        "contact": [] if contact is None else contact,
        "grasp": [] if grasp is None else grasp,
        "positions": {"akita_black_bowl_1": [0.0, 0.0, 0.1]} if positions is None else positions,
    }


def test_action_digest_preserves_float64_precision_and_dtype() -> None:
    a1 = np.array([0.1234567890123456, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float64)
    a2 = np.array([0.1234567890999999, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float64)
    assert np.array_equal(a1.astype(np.float32), a2.astype(np.float32))
    assert action_digest(a1) != action_digest(a2)
    assert action_digest(a1.astype(np.float32)) != action_digest(a1.astype(np.float32).astype(np.float64))


@pytest.mark.parametrize("key", OBSERVATION_DIGEST_KEYS)
def test_observation_digest_covers_every_policy_input_field(key: str) -> None:
    base = _sample_obs()
    changed = _sample_obs()
    changed[key] = changed[key].copy()
    changed[key].flat[0] = changed[key].flat[0] + 1
    assert observation_digest(base) != observation_digest(changed)


def test_attribute_episode_causes_and_instruction_order() -> None:
    # BDDL lists Close before In, while the instruction names the black bowl first.
    multi = _make_trace(
        goal_state=[
            ["close", "white_cabinet_1_bottom_region"],
            ["in", "akita_black_bowl_1", "white_cabinet_1_bottom_region"],
        ],
        goal_objects=["white_cabinet_1", "akita_black_bowl_1"],
        steps=[
            _step(0, predicates=[False, False], contact=["akita_black_bowl_1"]),
            _step(1, predicates=[False, False], contact=["white_cabinet_1"]),
        ],
    )
    out = attribution.attribute_episode(multi)
    assert out["cause"] == "grasp_failed"
    assert [goal["cause"] for goal in out["goals"]] == ["grasp_failed", "articulation_incomplete"]

    # wrong_object vs no_contact (including movable destination objects like basket_1 / plate_1)
    wrong = _make_trace(steps=[_step(0, contact=["plate_1"])])
    assert attribution.attribute_episode(wrong)["cause"] == "wrong_object"
    none = _make_trace(steps=[_step(0)])
    assert attribution.attribute_episode(none)["cause"] == "no_contact"
    touched_dest = _make_trace(
        goal_state=[["in", "alphabet_soup_1", "basket_1_contain_region"]],
        goal_objects=["alphabet_soup_1"],
        movable_objects=["alphabet_soup_1", "basket_1"],
        steps=[_step(0, contact=["basket_1"])],
    )
    assert attribution.attribute_episode(touched_dest)["cause"] == "no_contact"

    # holding_at_timeout
    holding = _make_trace(
        steps=[
            _step(0, contact=["akita_black_bowl_1"], grasp=["akita_black_bowl_1"]),
            _step(1, contact=["akita_black_bowl_1"], grasp=["akita_black_bowl_1"]),
        ]
    )
    assert attribution.attribute_episode(holding)["cause"] == "holding_at_timeout"

    # undone
    undone = _make_trace(steps=[_step(0, predicates=[True]), _step(1, predicates=[False])])
    undone_out = attribution.attribute_episode(undone)
    assert undone_out["cause"] == "undone"
    assert undone_out["goals"][0]["decisive_step"] == 1


def test_release_distance_uses_release_step_destination_position() -> None:
    # The bowl is released right on the drawer region at step 1, then the drawer moves away by step 2.
    tr = _make_trace(
        goal_positions_final={"drawer_region": [0.9, 0.9, 0.1]},
        steps=[
            _step(
                0,
                contact=["akita_black_bowl_1"],
                grasp=["akita_black_bowl_1"],
                positions={"akita_black_bowl_1": [0.49, 0.50, 0.1], "drawer_region": [0.50, 0.50, 0.1]},
            ),
            _step(
                1,
                positions={"akita_black_bowl_1": [0.51, 0.50, 0.1], "drawer_region": [0.50, 0.50, 0.1]},
            ),
            _step(
                2,
                positions={"akita_black_bowl_1": [0.51, 0.50, 0.1], "drawer_region": [0.90, 0.90, 0.1]},
            ),
        ],
    )
    out = attribution.attribute_episode(tr, near_target_m=0.10)
    assert out["cause"] == "placement_failed"
    assert out["goals"][0]["release_distance_m"] == 0.01

    # Legacy trace without per-step destination falls back to goal_positions_final.
    legacy = _make_trace(
        goal_positions_final={"drawer_region": [0.9, 0.9, 0.1]},
        steps=[
            _step(0, contact=["akita_black_bowl_1"], grasp=["akita_black_bowl_1"]),
            _step(1, positions={"akita_black_bowl_1": [0.0, 0.0, 0.1]}),
        ],
    )
    assert attribution.attribute_episode(legacy, near_target_m=0.10)["cause"] == "dropped_before_target"


def test_summarize_handles_empty_and_inconsistent_failed_traces() -> None:
    empty_fail = _make_trace(episode_index=0, success=False, steps=[])
    inconsistent_fail = _make_trace(episode_index=1, success=False, steps=[_step(0, predicates=[True])])
    summary = attribution.summarize([empty_fail, inconsistent_fail])
    assert summary["failures"] == 2
    assert summary["failure_causes"]["unknown"] == 2
    assert summary["failure_causes_by_task"]["0"]["unknown"] == 2
    markdown = attribution.render_markdown(summary)
    assert "`unknown` | 2" in markdown


def test_divergence_causal_origins_and_length_mismatch() -> None:
    base = _make_trace(
        attempt=0,
        success=True,
        first_observation_digest="init_a",
        initial_eef_pos=[0.0, 0.0, 0.5],
        initial_positions={"obj": [0.0, 0.0, 0.1]},
        steps=[
            _step(
                0,
                action=[0.0] * 7,
                action_hash="a0",
                obs_hash="o1",
                eef_pos=[0.0, 0.0, 0.5],
                predicates=[True],
            ),
            _step(
                1,
                action=[0.0] * 7,
                action_hash="a1",
                obs_hash="o2",
                eef_pos=[0.0, 0.0, 0.5],
                predicates=[True],
            ),
        ],
    )

    # 1. Visual-only initial_state diff -> policy reacts materially at step 0 -> origin is initial_state.
    init_visual = _make_trace(
        attempt=1,
        first_observation_digest="init_b",
        initial_eef_pos=[0.0, 0.0, 0.5],
        initial_positions={"obj": [0.0, 0.0, 0.1]},
        steps=[
            _step(0, action=[0.5] + [0.0] * 6, action_hash="a0b", obs_hash="o1b", eef_pos=[0.0, 0.0, 0.5]),
        ],
    )
    assert attribution.divergence(base, init_visual) == {
        "bitwise": {"origin": "initial_state", "step": 0},
        "material": {"origin": "initial_state", "step": 0},
    }

    # 2. Initial pose differs materially (> 1 mm).
    init_pose = _make_trace(
        attempt=1,
        first_observation_digest="init_b",
        initial_eef_pos=[0.0, 0.0, 0.5],
        initial_positions={"obj": [0.005, 0.0, 0.1]},
        steps=base["steps"],
    )
    assert attribution.divergence(base, init_pose) == {
        "bitwise": {"origin": "initial_state", "step": 0},
        "material": {"origin": "initial_state", "step": 0},
    }

    # 3. Tiny simulator diff at step 0 causes material action diff at step 1 -> origin is simulator.
    sim_amplified = _make_trace(
        attempt=1,
        first_observation_digest="init_a",
        initial_eef_pos=[0.0, 0.0, 0.5],
        initial_positions={"obj": [0.0, 0.0, 0.1]},
        steps=[
            _step(0, action=[0.0] * 7, action_hash="a0", obs_hash="o1_diff", eef_pos=[0.0001, 0.0, 0.5]),
            _step(
                1,
                action=[0.2] + [0.0] * 6,
                action_hash="a1_diff",
                obs_hash="o2_diff",
                eef_pos=[0.0002, 0.0, 0.5],
            ),
        ],
    )
    assert attribution.divergence(base, sim_amplified) == {
        "bitwise": {"origin": "simulator", "step": 0},
        "material": {"origin": "simulator", "step": 1},
    }

    # 4. Genuine policy divergence on identical observations.
    policy_diff = _make_trace(
        attempt=1,
        first_observation_digest="init_a",
        initial_eef_pos=[0.0, 0.0, 0.5],
        initial_positions={"obj": [0.0, 0.0, 0.1]},
        steps=[
            _step(0, action=[0.0] * 7, action_hash="a0", obs_hash="o1", eef_pos=[0.0, 0.0, 0.5]),
            _step(
                1,
                action=[0.05] + [0.0] * 6,
                action_hash="a1_diff",
                obs_hash="o2_diff",
                eef_pos=[0.0, 0.0, 0.5],
            ),
        ],
    )
    assert attribution.divergence(base, policy_diff) == {
        "bitwise": {"origin": "policy", "step": 1},
        "material": {"origin": "policy", "step": 1},
    }

    # 5. Identical prefix but different length -> both bitwise and material report length.
    shorter = _make_trace(
        attempt=1,
        first_observation_digest="init_a",
        initial_eef_pos=[0.0, 0.0, 0.5],
        initial_positions={"obj": [0.0, 0.0, 0.1]},
        steps=base["steps"][:1],
    )
    assert attribution.divergence(base, shorter) == {
        "bitwise": {"origin": "length", "step": 1},
        "material": {"origin": "length", "step": 1},
    }


def test_attribution_cli_writes_json_and_markdown(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    trace_dir = tmp_path / "trace"
    trace_dir.mkdir()
    for attempt, success in ((0, False), (1, True)):
        doc = _make_trace(
            attempt=attempt,
            success=success,
            first_observation_digest=f"init_{attempt}",
            steps=[_step(0, predicates=[success], contact=["akita_black_bowl_1"])],
        )
        path = trace_dir / f"task-0000-episode-0000-attempt-{attempt:02d}.json.gz"
        with gzip.open(path, "wt", encoding="utf-8") as fh:
            json.dump(doc, fh)
    out_json = tmp_path / "attribution.json"
    attribution.main([str(trace_dir), "--output", str(out_json)])
    written = json.loads(out_json.read_text(encoding="utf-8"))
    assert written["episodes"] == 1
    assert written["failures"] == 1
    assert written["stability"]["verdicts"] == {"flaky": 1}
    stdout = capsys.readouterr().out
    assert "`grasp_failed`" in stdout
    assert "`flaky` | 1" in stdout


def _write_flaky_traces(trace_dir: Path) -> None:
    trace_dir.mkdir(parents=True)
    for attempt, success in ((0, False), (1, True)):
        doc = _make_trace(
            attempt=attempt,
            success=success,
            first_observation_digest=f"init_{attempt}",
            steps=[
                _step(0, predicates=[False], contact=["akita_black_bowl_1"]),
                _step(1, predicates=[success], contact=["akita_black_bowl_1"]),
            ],
        )
        path = trace_dir / f"task-0000-episode-0000-attempt-{attempt:02d}.json.gz"
        with gzip.open(path, "wt", encoding="utf-8") as fh:
            json.dump(doc, fh)


def _embedded_report_data(page: str) -> dict:
    start = page.index('<script id="report-data" type="application/json">')
    start = page.index(">", start) + 1
    return json.loads(page[start : page.index("</script>", start)])


def test_find_videos_matches_record_and_legacy_names(tmp_path: Path) -> None:
    for name in (
        "task-0000-episode-0003-attempt-01--libero_10--failure.mp4",
        "task-0002-episode-0004--libero_10-t2-e4--success.mp4",
        "task-01-episode-07-failure.mp4",
        "task-0002-episode-0004-success.mp4",
        "task-0001-episode-0007-attempt-00--failure.mp4",
        "notes.mp4",
        "task-0000-episode-0003-attempt-01--failure.txt",
    ):
        (tmp_path / name).write_bytes(b"")
    videos = report.find_videos(tmp_path)
    assert {key: path.name for key, path in videos.items()} == {
        (0, 3, 1): "task-0000-episode-0003-attempt-01--libero_10--failure.mp4",
        (2, 4, 0): "task-0002-episode-0004--libero_10-t2-e4--success.mp4",
        # The record naming wins over the legacy naming of the same attempt.
        (1, 7, 0): "task-0001-episode-0007-attempt-00--failure.mp4",
    }
    assert report.find_videos(tmp_path / "missing") == {}
    assert report.find_videos(None) == {}


def test_default_video_dir_prefers_videos_then_video(tmp_path: Path) -> None:
    trace_dir = tmp_path / "trace"
    trace_dir.mkdir()
    assert report.default_video_dir(trace_dir) is None
    (tmp_path / "video").mkdir()
    assert report.default_video_dir(trace_dir) == tmp_path / "video"
    (tmp_path / "videos").mkdir()
    assert report.default_video_dir(trace_dir) == tmp_path / "videos"


def test_keyframe_steps_bracket_the_decisive_step() -> None:
    assert report.keyframe_steps(100, 520) == [(85, "before"), (100, "decisive"), (519, "last frame")]
    assert report.keyframe_steps(4, 10) == [(0, "before"), (4, "decisive"), (9, "last frame")]
    assert report.keyframe_steps(None, 11) == [(0, "start"), (5, "middle"), (10, "last frame")]


def test_attribution_cli_html_without_videos(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    trace_dir = tmp_path / "run" / "trace"
    _write_flaky_traces(trace_dir)
    monkeypatch.setattr(
        report, "find_ffmpeg", lambda: pytest.fail("ffmpeg must not be needed without videos")
    )
    out_html = tmp_path / "report" / "attribution.html"
    attribution.main([str(trace_dir), "--html", str(out_html)])
    page = out_html.read_text(encoding="utf-8")
    assert page.startswith("<!doctype html>")
    assert page.rstrip().endswith("</html>")
    assert "fonts.googleapis.com" not in page
    assert "<link" not in page
    assert '"Lato"' in page and '"Ubuntu Mono"' in page
    assert "grid-template-columns: 205px minmax(0, 1fr) 96px" in page
    assert "break-inside: avoid" in page
    data = _embedded_report_data(page)
    assert data["summary"]["failures"] == 1
    assert data["attempt_success"] == [0, 1]
    # Both attempts of the flaky episode are inspectable; neither has a video.
    assert [(row["att"], row["success"]) for row in data["episodes"]] == [(0, False), (1, True)]
    assert all("video" not in row for row in data["episodes"])
    assert data["bitwise"] == [["flaky", "initial_state", 1]]
    # The initial poses match, so the attempts never differ materially.
    assert data["material"] == [["flaky", "identical", 1]]
    failed = data["episodes"][0]
    assert failed["cause"] == "grasp_failed"
    assert failed["goals"][0][1:3] == ["grasp_failed", 0]
    assert [row[:3] for row in failed["series"]] == [[0, 0, 1], [1, 0, 1]]


def test_attribution_cli_html_links_videos_and_keyframes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trace_dir = tmp_path / "run" / "trace"
    _write_flaky_traces(trace_dir)
    videos = tmp_path / "run" / "videos"
    videos.mkdir()
    (videos / "task-0000-episode-0000-attempt-00--libero_10--failure.mp4").write_bytes(b"mp4")
    (videos / "task-00-episode-00-success.mp4").write_bytes(b"legacy")
    calls: list[float] = []

    def fake_extract(ffmpeg: str, video: Path, seconds: float, width: int = 0) -> bytes:
        assert ffmpeg == "ffmpeg-bin"
        calls.append(seconds)
        return b"\xff\xd8jpeg"

    monkeypatch.setattr(report, "find_ffmpeg", lambda: "ffmpeg-bin")
    monkeypatch.setattr(report, "extract_frame", fake_extract)
    out_html = tmp_path / "run" / "attribution.html"
    attribution.main([str(trace_dir), "--html", str(out_html), "--video-fps", "20"])
    page = out_html.read_text(encoding="utf-8")
    data = _embedded_report_data(page)
    failed = data["episodes"][0]
    assert failed["video"]["src"] == "videos/task-0000-episode-0000-attempt-00--libero_10--failure.mp4"
    assert [frame["label"] for frame in failed["video"]["frames"]] == ["before", "decisive", "last frame"]
    assert failed["video"]["frames"][0]["src"].startswith("data:image/jpeg;base64,")
    assert calls == [0.0, 0.0, 0.05]
    # The legacy name is attempt 0 only, so the successful attempt 1 has no video.
    assert "video" not in data["episodes"][1]
    assert data["meta"]["fps"] == 20.0
    assert '<video controls preload="metadata"' in page
    assert "Jump to decisive step" in page
    assert "Math.max(0, ds - 15)" in page
    assert "video.currentTime = Math.max(0, step) / fps" in page
    assert 'svg.addEventListener("click"' in page


def test_attribution_cli_html_explicit_video_dir_overrides_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trace_dir = tmp_path / "run" / "trace"
    _write_flaky_traces(trace_dir)
    (tmp_path / "run" / "videos").mkdir()
    (tmp_path / "run" / "videos" / "task-00-episode-00-failure.mp4").write_bytes(b"")
    other = tmp_path / "elsewhere"
    other.mkdir()
    monkeypatch.setattr(report, "find_ffmpeg", lambda: None)
    out_html = tmp_path / "out.html"
    attribution.main([str(trace_dir), "--html", str(out_html), "--video-dir", str(other)])
    data = _embedded_report_data(out_html.read_text(encoding="utf-8"))
    assert all("video" not in row for row in data["episodes"])


def test_render_html_escapes_script_terminators() -> None:
    page = report.render_html(
        {
            "meta": {"title": "<b>x</b>"},
            "summary": {},
            "tasks": {"0": "</script><script>alert(1)"},
            "episodes": [],
        }
    )
    assert "<title>&lt;b&gt;x&lt;/b&gt;</title>" in page
    data = _embedded_report_data(page)
    assert data["tasks"]["0"] == "</script><script>alert(1)"


class _FakeSimData:
    def __init__(self) -> None:
        self.body_xpos = [np.array([0.1, 0.2, 0.3], dtype=np.float64)]
        self.site_pos = {"drawer_region": np.array([0.5, 0.6, 0.1], dtype=np.float64)}

    def get_site_xpos(self, name: str) -> np.ndarray:
        return self.site_pos[name]


class _FakeTraceableEnv:
    def __init__(self, *, done_on_settle_calls: set[int] | None = None) -> None:
        self._done_on_settle_calls = done_on_settle_calls or set()
        self._episode_calls = 0
        self._step_counter = 0
        self.controller = SimpleNamespace(use_delta=True)
        self.camera_renders = 0

        def _make_cam(base: int) -> SimpleNamespace:
            def sensor(_cache: dict) -> np.ndarray:
                self.camera_renders += 1
                return np.full((4, 4, 3), (base + self.camera_renders) % 255, dtype=np.uint8)

            return SimpleNamespace(
                _active=True,
                _sensor=sensor,
                _corruptor=None,
                _filter=None,
                _delay=0,
                modality="image",
            )

        bowl_model = object()
        cabinet_model = object()
        sim_data = _FakeSimData()
        self.env = SimpleNamespace(
            robots=[SimpleNamespace(controller=self.controller, gripper=object())],
            done=False,
            _observables={
                "agentview_image": _make_cam(10),
                "robot0_eye_in_hand_image": _make_cam(50),
            },
            parsed_problem={"goal_state": [["in", "akita_black_bowl_1", "drawer_region"]]},
            objects_dict={"akita_black_bowl_1": bowl_model},
            object_states_dict={
                "akita_black_bowl_1": SimpleNamespace(object_state_type="object"),
                "drawer_region": SimpleNamespace(object_state_type="site", parent_name="white_cabinet_1"),
            },
            obj_body_id={"akita_black_bowl_1": 0},
            sim=SimpleNamespace(data=sim_data),
            get_object=lambda name: bowl_model if name == "akita_black_bowl_1" else cabinet_model,
            check_contact=lambda _g, _m: True,
            _check_grasp=lambda _g, _m: False,
            _eval_predicate=lambda _state: False,
        )

    def _obs(self) -> dict[str, np.ndarray]:
        return _sample_obs(
            agentview_image=self.env._observables["agentview_image"]._sensor({}),
            robot0_eye_in_hand_image=self.env._observables["robot0_eye_in_hand_image"]._sensor({}),
        )

    def reset(self) -> None:
        self.env.done = False
        self._episode_calls += 1

    def set_init_state(self, _state: np.ndarray) -> dict[str, np.ndarray]:
        return self._obs()

    def close(self) -> None:
        pass

    def step(self, _action: np.ndarray) -> tuple[dict[str, np.ndarray], float, bool, dict]:
        self._step_counter += 1
        if self._episode_calls in self._done_on_settle_calls:
            self.env.done = True
            return self._obs(), 0.0, False, {}
        return self._obs(), 0.0, False, {}


class _FakePolicy:
    def __init__(self, chunk_size: int = 2) -> None:
        self.chunk_size = chunk_size
        self.actions = np.empty((0, 7), dtype=np.float32)
        self.inference_wait_s = 0.0
        self.encoding = "msgpack"
        self.last_inferred = False
        self.seen_episode_ids: list[str] = []

    def reset(self, context: object) -> None:
        self.actions = np.empty((0, 7), dtype=np.float32)
        self.last_inferred = False
        self.seen_episode_ids.append(getattr(context, "episode_id", ""))

    def step(self, _observation: dict, _task_description: str, _step: int) -> np.ndarray:
        self.last_inferred = not self.actions.size
        if not self.actions.size:
            self.actions = np.ones((self.chunk_size, 7), dtype=np.float32)
        action = self.actions[0].copy()
        self.actions = self.actions[1:]
        return action

    def end_episode(self) -> None:
        self.actions = np.empty((0, 7), dtype=np.float32)
        self.last_inferred = False


def test_worker_trace_resets_on_settle_termination_and_disables_camera_gate(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    worker = _worker(monkeypatch)
    monkeypatch.setattr(libero_camera, "_verify_robosuite_version", lambda: None)
    # Episode call 1 runs 2 action steps; call 2 (attempt 1) terminates during settle_steps.
    env = _FakeTraceableEnv(done_on_settle_calls={2})
    runtime = worker.TaskRuntime(
        task_id=0,
        task_description="put the black bowl in the drawer",
        initial_states=np.zeros((1, 1)),
        env=env,
        # Attempt 1 starts over from a rebuilt environment; this fake keeps counting its calls.
        make_env=lambda: env,
    )
    args = argparse.Namespace(
        worker_id=0,
        suite="libero_10",
        max_steps=2,
        settle_steps=1,
        video_dir=None,
        trace_dir=tmp_path / "trace",
        repeats=2,
        action_representation=worker.LIBERO_DELTA_ACTION,
        chunk_camera_rendering=True,
    )
    item = WorkItem(
        ordinal=0,
        item_id="task-0000-episodes-0000-0001",
        group_id="task-0000",
        payload={"task_id": 0, "start_episode": 0, "num_trials": 1},
        expected_results=2,
    )
    policy = _FakePolicy(chunk_size=2)
    result = worker.run_chunk(args, item, runtime, policy)
    assert [record.record_id for record in result.records] == [
        "task-0000-episode-0000-attempt-00",
        "task-0000-episode-0000-attempt-01",
    ]
    # Policy receives the same episode_id across attempts so per-episode seeding stays identical.
    assert policy.seen_episode_ids == [
        "task-0000-episode-0000",
        "task-0000-episode-0000",
    ]
    assert [record.metadata["attempt"] for record in result.records] == [0, 1]
    # Tracing disables ChunkCameraGate so every step hashes a rendered frame.
    assert result.metadata["chunk_camera_rendering"] is False
    assert result.metadata["camera_renders_skipped"] == 0

    path0 = tmp_path / "trace" / "task-0000-episode-0000-attempt-00.json.gz"
    path1 = tmp_path / "trace" / "task-0000-episode-0000-attempt-01.json.gz"
    with gzip.open(path0, "rt", encoding="utf-8") as fh:
        trace0 = json.load(fh)
    with gzip.open(path1, "rt", encoding="utf-8") as fh:
        trace1 = json.load(fh)

    assert len(trace0["steps"]) == 2
    assert [row["inferred"] for row in trace0["steps"]] == [True, False]
    assert "drawer_region" in trace0["initial_positions"]
    assert "drawer_region" in trace0["steps"][0]["positions"]
    assert trace0["goal_destination_objects"] == ["white_cabinet_1"]
    # Attempt 1 terminated during settle: must NOT inherit attempt 0's steps.
    assert trace1["steps_taken"] == 0
    assert trace1["steps"] == []

    # Default repeats=1 preserves record_id and omits "attempt" from record metadata.
    default_args = argparse.Namespace(
        worker_id=0,
        suite="libero_10",
        max_steps=1,
        settle_steps=1,
        video_dir=None,
        trace_dir=None,
        repeats=1,
        action_representation=worker.LIBERO_DELTA_ACTION,
        chunk_camera_rendering=False,
    )
    default_item = WorkItem(
        ordinal=0,
        item_id="task-0000-episodes-0000-0001",
        group_id="task-0000",
        payload={"task_id": 0, "start_episode": 0, "num_trials": 1},
        expected_results=1,
    )
    runtime = worker.TaskRuntime(0, "task", np.zeros((1, 1)), _FakeTraceableEnv())
    default_result = worker.run_chunk(default_args, default_item, runtime, _FakePolicy(chunk_size=1))
    assert default_result.records[0].record_id == "task-0000-episode-0000"
    assert default_result.records[0].metadata == {"task_id": 0, "episode_index": 0}

    # stability() separates traces from different suites.
    suite_a = _make_trace(attempt=0, success=True, steps=[_step(0, predicates=[True])])
    suite_b = dict(
        _make_trace(attempt=1, success=False, steps=[_step(0, predicates=[False])]),
        suite="libero_goal",
    )
    assert attribution.stability([suite_a, suite_b]) == []


def test_adapter_and_factory_disable_diagnostics_for_probes_and_quick_test(tmp_path: Path) -> None:
    manifest = BenchmarkManifest(
        path=tmp_path / "benchmark-manifest.json",
        supported_benchmarks=(BenchmarkName.LIBERO,),
        protocol_versions={BenchmarkName.LIBERO: "libero-v1"},
        supported_suites={BenchmarkName.LIBERO: ("libero_10",)},
        runtime={
            "python": str(tmp_path / "python"),
            "benchmark_root": str(tmp_path / "libero"),
            "config_path": str(tmp_path / "config.yaml"),
        },
        defaults={"episodes": 4, "chunk_size": 2, "trace": True, "repeats": 3},
        benchmark_protocols={},
    )
    factory = LiberoBenchmarkFactory()

    formal_request = BenchmarkRunRequest(
        benchmark=BenchmarkName.LIBERO,
        suite="libero_10",
        checkpoint_path=tmp_path / "ckpt",
        output_dir=tmp_path / "out",
        episodes=None,
        quick_test=False,
    )
    formal_adapter = factory.create(formal_request, manifest)
    assert formal_adapter.config.trace is True
    assert formal_adapter.config.repeats == 3
    assert formal_adapter.work_items()[0].expected_results == 6
    assert formal_adapter.metadata()["trace"] is True
    assert formal_adapter.metadata()["repeats"] == 3
    spec = formal_adapter.worker_process(
        WorkerContext(
            worker_id=0,
            gpu_slot=0,
            gpu_device="0",
            replica_id=0,
            replica_port=0,
            replica_socket=tmp_path / "policy.sock",
            queue_dir=tmp_path / "queue",
            state_dir=tmp_path / "state",
            output_dir=tmp_path / "out",
            execution_contract=PolicyExecutionContract(
                benchmark="libero",
                action_representation="libero.delta-eef-v1",
            ),
        )
    )
    assert "--trace-dir" in spec.command
    assert "--repeats" in spec.command

    probe_adapter = factory.create_probe(formal_request, manifest, concurrency=2)
    assert probe_adapter.config.trace is False
    assert probe_adapter.config.repeats == 1

    quick_request = BenchmarkRunRequest(
        benchmark=BenchmarkName.LIBERO,
        suite="libero_10",
        checkpoint_path=tmp_path / "ckpt",
        output_dir=tmp_path / "quick",
        episodes=None,
        quick_test=True,
    )
    quick_adapter = factory.create(quick_request, manifest)
    assert quick_adapter.config.trace is False
    assert quick_adapter.config.repeats == 1

    with pytest.raises(ValueError, match="LIBERO trace must be a boolean"):
        LiberoRuntimeConfig(
            python=tmp_path / "python",
            libero_home=tmp_path / "libero",
            libero_config_path=tmp_path / "config.yaml",
            suite="libero_10",
            num_tasks=10,
            num_trials=1,
            trace="yes",  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="LIBERO repeats must be a positive integer"):
        LiberoRuntimeConfig(
            python=tmp_path / "python",
            libero_home=tmp_path / "libero",
            libero_config_path=tmp_path / "config.yaml",
            suite="libero_10",
            num_tasks=10,
            num_trials=1,
            repeats=True,  # type: ignore[arg-type]
        )


def test_experimental_trace_and_repeats_cli_flags(tmp_path: Path) -> None:
    from roboscope_kit import cli as top_cli
    from roboscope_kit import hosts
    from roboscope_kit.runtime.benchmark import cli as runtime_cli
    from roboscope_kit.runtime.benchmark.factories import check_trace_request

    parser = top_cli.build_parser()
    help_text = parser.format_help()
    assert help_text
    eval_args = parser.parse_args(
        [
            "eval", "libero", "libero_goal",
            "--checkpoint", str(tmp_path / "ckpt"),
            "--policy", "echo ok",
            "--trace", "--repeats", "2",
        ]
    )
    assert eval_args.trace is True
    assert eval_args.repeats == 2

    # Help explicitly marks both options experimental.
    eval_subparser = next(
        action.choices["eval"]
        for action in parser._actions
        if isinstance(action, argparse._SubParsersAction)
    )
    eval_help = eval_subparser.format_help()
    assert "--trace" in eval_help and "[experimental]" in eval_help
    assert "--repeats" in eval_help

    # Runtime parser parses and forwards both flags cleanly; default omits both.
    argv = top_cli.eval_runtime_argv(
        eval_args,
        BenchmarkName.LIBERO,
        "libero_goal",
        tmp_path / "manifest.json",
        tmp_path / "policy.json",
        tmp_path / "out",
    )
    assert "--trace" in argv
    assert argv[argv.index("--repeats") + 1] == "2"

    default_args = parser.parse_args(
        ["eval", "libero", "libero_goal", "--checkpoint", str(tmp_path / "ckpt"), "--policy", "echo ok"]
    )
    default_argv = top_cli.eval_runtime_argv(
        default_args,
        BenchmarkName.LIBERO,
        "libero_goal",
        tmp_path / "manifest.json",
        tmp_path / "policy.json",
        tmp_path / "out",
    )
    assert "--trace" not in default_argv
    assert "--repeats" not in default_argv

    # Multi-host forwarding accounts for both flags.
    assert ("--trace", "trace") in hosts.FORWARDED_FLAGS
    assert ("--repeats", "repeats") in hosts.FORWARDED_VALUES

    # Runtime parser accepts both options.
    rt_args = runtime_cli.parse_args(
        [
            "--benchmark", "libero",
            "--suite", "libero_goal",
            "--benchmark-manifest", str(tmp_path / "manifest.json"),
            "--output-dir", str(tmp_path / "out"),
            "--trace",
            "--repeats", "3",
        ]
    )
    assert rt_args.trace is True
    assert rt_args.repeats == 3

    # Non-LIBERO benchmarks refuse --trace / --repeats before Policy load.
    check_trace_request(BenchmarkName.LIBERO, True, 2)
    check_trace_request(BenchmarkName.TOY, False, None)
    unsupported_benchmarks = (
        BenchmarkName.TOY,
        BenchmarkName.METAWORLD,
        BenchmarkName.ROBOTWIN,
        BenchmarkName.LIBERO_PRO,
    )
    for unsupported in unsupported_benchmarks:
        with pytest.raises(ValueError, match="experimental and not supported"):
            check_trace_request(unsupported, True, None)
        with pytest.raises(ValueError, match="experimental and not supported"):
            check_trace_request(unsupported, False, 2)
    with pytest.raises(ValueError, match="positive integer"):
        check_trace_request(BenchmarkName.LIBERO, False, 0)

    # plan_evals refuses unsupported benchmark before touching policy/runtime.
    bad_args = parser.parse_args(
        ["eval", "toy", "reach", "--policy", "nonexistent-policy-cmd", "--trace"]
    )
    with pytest.raises(top_cli.UsageError, match="experimental and not supported"):
        top_cli.plan_evals(bad_args)

    # Explicit CLI --trace / --repeats work even on --quick-test, while autotune probes always stay off.
    manifest = BenchmarkManifest(
        path=tmp_path / "benchmark-manifest.json",
        supported_benchmarks=(BenchmarkName.LIBERO,),
        protocol_versions={BenchmarkName.LIBERO: "libero-v1"},
        supported_suites={BenchmarkName.LIBERO: ("libero_goal",)},
        runtime={
            "python": str(tmp_path / "python"),
            "benchmark_root": str(tmp_path / "libero"),
            "config_path": str(tmp_path / "config.yaml"),
        },
        defaults={"episodes": 4, "chunk_size": 2},
        benchmark_protocols={},
    )
    factory = LiberoBenchmarkFactory()
    explicit_quick = BenchmarkRunRequest(
        benchmark=BenchmarkName.LIBERO,
        suite="libero_goal",
        checkpoint_path=tmp_path / "ckpt",
        output_dir=tmp_path / "quick",
        episodes=None,
        quick_test=True,
        trace=True,
        repeats=2,
    )
    quick_adapter = factory.create(explicit_quick, manifest)
    assert quick_adapter.config.trace is True
    assert quick_adapter.config.repeats == 2
    probe_adapter = factory.create_probe(explicit_quick, manifest, concurrency=2)
    assert probe_adapter.config.trace is False
    assert probe_adapter.config.repeats == 1

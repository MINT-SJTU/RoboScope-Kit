# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""MetaWorld Workers publish every finished episode and continue a task after the kept ones."""

from __future__ import annotations

import json
import pickle
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from roboscope_kit.runtime.benchmark import WorkItem, WorkQueue, WorkResult
from roboscope_kit.runtime.benchmark.queue import item_filename
from roboscope_kit.runtime.benchmarks.metaworld import worker
from roboscope_kit.runtime.benchmarks.metaworld.adapter import MetaworldBenchmarkAdapter

SLUG = "reach-v3"
GOALS = 6
EPISODES = 4
STEPS = 2


def _tasks(slug: str = SLUG) -> tuple:
    return tuple(
        SimpleNamespace(env_name=slug, data=pickle.dumps({"rand_vec": np.array([float(goal), 0.5])}))
        for goal in range(GOALS)
    )


class FakeEnv:
    """One MetaWorld env whose resets walk a goal order fixed when it is built and seeded."""

    def __init__(self, tasks: tuple, order: list[int]) -> None:
        self.tasks = tasks
        self.order = order
        self.resets = 0
        self._last_rand_vec = None

    @property
    def unwrapped(self) -> FakeEnv:
        return self

    def reset(self) -> int:
        goal = self.order[self.resets % len(self.order)]
        self.resets += 1
        self._last_rand_vec = pickle.loads(self.tasks[goal].data)["rand_vec"]
        return goal


class FakeVector:
    """A SAME_STEP vector of one env: every episode lasts ``STEPS`` steps, even goals succeed."""

    def __init__(self, env: FakeEnv, log: list[str]) -> None:
        self.envs = [env]
        self.log = log
        self.goal = -1
        self.steps = 0
        self.closed = False

    def reset(self):
        self.log.append("reset")
        self.goal = self.envs[0].reset()
        self.steps = 0
        return np.array([[float(self.goal)]]), {}

    def step(self, actions):
        self.log.append("step")
        self.steps += 1
        done = self.steps == STEPS
        infos = {}
        if done:
            infos["final_info"] = {
                "success": np.array([self.goal % 2 == 0]),
                "episode": {"l": np.array([STEPS]), "r": np.array([1.0])},
            }
            self.goal = self.envs[0].reset()
            self.steps = 0
        return (
            np.array([[float(self.goal)]]), np.zeros(1), np.array([False]), np.array([done]), infos,
        )

    def close(self) -> None:
        self.closed = True


def _evaluation(agent, eval_envs, num_episodes: int = 50):
    """The upstream ``metaworld.evaluation.evaluation`` loop for one environment."""

    obs, _ = eval_envs.reset()
    agent.reset(np.ones(1, dtype=np.bool_))
    finished = successes = 0
    while finished < num_episodes:
        obs, _, terminations, truncations, infos = eval_envs.step(agent.eval_action(obs))
        dones = np.logical_or(terminations, truncations)
        agent.reset(dones)
        if dones[0]:
            finished += 1
            successes += int(infos["final_info"]["success"][0])
    return 0.0, 0.0, {SLUG: successes / num_episodes}, {}


class Harness:
    """Runs ``_run_task`` against fake MetaWorld envs and a counting stand-in for the Policy agent."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, queue_dir: Path) -> None:
        self.queue_dir = queue_dir
        self.tasks = _tasks()
        self.orders = [list(np.random.default_rng(42).permutation(GOALS))]
        self.builds = 0
        self.log: list[str] = []
        self.vectors: list[FakeVector] = []
        self.agent_calls = 0
        self.agent_created_after: list[list[str]] = []
        self.agent_episode_indices: list[int] = []
        self.first_observations: list[float] = []
        self.published: list[int] = []
        self.discarded = 0

        harness = self

        class Agent:
            def __init__(self, *, episode_index: int = 0, **_) -> None:
                harness.agent_created_after.append(list(harness.log))
                harness.agent_episode_indices.append(episode_index)
                self.new_episode = False

            def reset(self, mask) -> None:
                self.new_episode = bool(mask[0])

            def eval_action(self, observations):
                if self.new_episode:
                    harness.first_observations.append(float(observations[0, 0]))
                    self.new_episode = False
                harness.agent_calls += 1
                return np.zeros((1, 4), dtype=np.float32)

            def close(self) -> None:
                pass

        def build_env(env_cls, tasks, camera):
            order = self.orders[min(self.builds, len(self.orders) - 1)]
            self.builds += 1
            return FakeEnv(tasks, order)

        def build_vector(env):
            vector = FakeVector(env, self.log)
            self.vectors.append(vector)
            return vector

        metaworld = types.ModuleType("metaworld")
        evaluation = types.ModuleType("metaworld.evaluation")
        evaluation.evaluation = _evaluation
        metaworld.evaluation = evaluation
        monkeypatch.setitem(sys.modules, "metaworld", metaworld)
        monkeypatch.setitem(sys.modules, "metaworld.evaluation", evaluation)
        monkeypatch.setattr(worker, "_build_env", build_env)
        monkeypatch.setattr(worker, "_build_vector", build_vector)
        monkeypatch.setattr(worker, "MetaworldAgent", Agent)

        publish_partial = WorkQueue.publish_partial
        discard_partial = WorkQueue.discard_partial

        def publish(queue, item, result) -> None:
            self.published.append(len(result.records))
            publish_partial(queue, item, result)

        def discard(queue, item) -> None:
            self.discarded += 1
            discard_partial(queue, item)

        monkeypatch.setattr(WorkQueue, "publish_partial", publish)
        monkeypatch.setattr(WorkQueue, "discard_partial", discard)

        self.item = WorkItem(0, f"mt50-{SLUG}", SLUG, {"task": SLUG, "episodes": EPISODES}, EPISODES)
        self.queue = WorkQueue(queue_dir)
        self.queue.initialize([self.item])

    def run(self):
        return worker._run_task(
            self.item,
            worker_id=3,
            client=None,
            queue_dir=self.queue_dir,
            tasks_by_env={SLUG: self.tasks},
            env_dict={SLUG: object},
            cameras=({"camera_name": "corner"},),
        )

    def keep(self, records) -> None:
        """Leave ``records`` as the partial result an interrupted run kept for ``--resume``."""

        self.queue.initialize([self.item])
        result = WorkResult(self.item.item_id, SLUG, 3, tuple(records), {"task": SLUG})
        (self.queue.partial_dir / item_filename(self.item)).write_text(
            json.dumps(result.to_dict()), encoding="utf-8",
        )
        self.published.clear()
        self.discarded = 0
        self.agent_calls = 0
        self.first_observations.clear()
        self.agent_created_after.clear()
        self.agent_episode_indices.clear()
        self.log.clear()
        self.builds = 0


@pytest.fixture
def uninterrupted(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    harness = Harness(monkeypatch, tmp_path / "queue")
    return harness, harness.run(), list(harness.first_observations)


def test_metaworld_resumes_within_a_task() -> None:
    assert MetaworldBenchmarkAdapter.resumes_within_item is True


def test_every_finished_episode_is_published(uninterrupted) -> None:
    harness, result, _ = uninterrupted
    assert harness.published == [1, 2, 3, 4]
    assert harness.queue.kept_partial(harness.item).records == result.records
    assert len(result.records) == EPISODES
    assert result.metadata["resumed_episodes"] == 0
    assert harness.agent_calls == EPISODES * STEPS
    expected = harness.orders[0][:EPISODES]
    assert [record.metadata["goal_id"] for record in result.records] == expected
    assert result.metadata["upstream_task_success_rate"] == sum(goal % 2 == 0 for goal in expected) / EPISODES


@pytest.mark.parametrize("kept", [1, 2, 3])
def test_resume_replays_kept_resets_without_the_policy(uninterrupted, kept: int) -> None:
    harness, full, full_first_observations = uninterrupted
    harness.keep(full.records[:kept])

    result = harness.run()

    assert harness.builds == 1
    assert harness.discarded == 0
    # The replay only resets the environment, once per kept episode, before the Policy exists.
    assert harness.agent_created_after == [["reset"] * kept]
    assert harness.agent_episode_indices == [kept]
    assert harness.agent_calls == (EPISODES - kept) * STEPS
    assert harness.first_observations == full_first_observations[kept:]
    assert harness.published == list(range(kept + 1, EPISODES + 1))
    assert result.records[:kept] == full.records[:kept]
    assert [record.record_id for record in result.records] == [record.record_id for record in full.records]
    assert [record.success for record in result.records] == [record.success for record in full.records]
    assert result.metadata["upstream_task_success_rate"] == full.metadata["upstream_task_success_rate"]
    assert result.metadata["resumed_episodes"] == kept
    assert harness.vectors[-1].closed


def test_a_goal_the_replay_does_not_reproduce_starts_the_task_over(uninterrupted) -> None:
    harness, full, _ = uninterrupted
    # Valid records of this task's frozen goals, but the seeded environment draws another second goal.
    harness.keep([full.records[0], full.records[2]])

    result = harness.run()

    assert harness.discarded == 1
    assert harness.builds == 2
    # The replay stops at the second reset, before any Policy exists; a fresh env runs every episode.
    assert harness.agent_created_after == [["reset", "reset"]]
    assert harness.published == [1, 2, 3, 4]
    assert result.metadata["resumed_episodes"] == 0
    assert [record.record_id for record in result.records] == [record.record_id for record in full.records]
    assert harness.agent_calls == EPISODES * STEPS


@pytest.mark.parametrize(
    "mutate",
    [
        lambda records: records,  # every episode: nothing left to continue
        lambda records: [records[0], records[0]],
        lambda records: [
            type(records[0])(
                record_id="pick-place-v3-goal-00", success=True, steps=STEPS, elapsed_s=0.0,
                metadata={**records[0].metadata, "task": "pick-place-v3", "goal_id": 0},
            )
        ],
        lambda records: [
            type(records[0])(
                record_id=records[0].record_id, success=True, steps=STEPS, elapsed_s=0.0,
                metadata={**records[0].metadata, "goal_sha256": "0" * 64},
            )
        ],
    ],
    ids=["complete", "duplicate-goal", "other-task", "other-goal-digest"],
)
def test_an_unusable_partial_is_discarded(uninterrupted, mutate) -> None:
    harness, full, _ = uninterrupted
    harness.keep(mutate(list(full.records)))

    result = harness.run()

    assert harness.discarded == 1
    assert harness.builds == 1
    assert harness.agent_created_after == [[]]
    assert harness.published == [1, 2, 3, 4]
    assert [record.record_id for record in result.records] == [record.record_id for record in full.records]
    assert result.metadata["resumed_episodes"] == 0

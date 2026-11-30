"""Collect a second judgment inside a joint-action rollout (simulator side only)."""

import hashlib
from pathlib import Path

from roboinf_benchmark.checker import judgment_record
from roboinf_benchmark.checker.replay import RECORDERS
from roboinf_benchmark.checker.spec import PROTOCOL, TASKS, task_name
from roboinf_benchmark.contracts import JOINT
from roboinf_benchmark.runner import run_case


class _RecordingEpisode:
    """Delegate native simulation; mark the passive interval before its first step."""

    def __init__(self, episode, case, domain):
        self.episode = episode
        self.case = case
        self.domain = domain
        self.receipt = None
        if episode.physics_steps != 0 or episode.clock.on_step is not None:
            raise ValueError("Expected an unused episode clock at reset")
        self.recorder = RECORDERS[case["task"]](episode, case["instruction"])
        episode.clock.on_step = self.recorder.capture

    def __getattr__(self, name):
        return getattr(self.episode, name)

    def settle(self, steps):
        if steps != 250 or self.receipt is not None:
            raise ValueError("Expected one native 250-step passive interval")
        before = self.episode.physics_steps
        self.recorder.passive = True
        self.episode.settle(steps)
        count = self.episode.physics_steps
        if count != before + steps or len(self.recorder.samples) != count + 1:
            raise ValueError("Incomplete rollout physics evidence")
        task = self.case["task"]
        metric_hash = hashlib.sha256(
            Path(TASKS[task_name(task)].__file__).read_bytes()
        ).hexdigest()
        decision = judgment_record(
            {
                **self.recorder.finish(),
                "case_id": self.case["case_id"],
                "domain": self.domain,
                "task": task,
                "protocol": PROTOCOL,
                "metric_spec_hash": metric_hash,
            }
        )
        self.receipt = {
            **decision,
            "protocol": PROTOCOL,
            "metric_spec_hash": metric_hash,
            "task": task,
            "action_count": self.episode.action_steps,
            "physics_steps": count,
            "samples": len(self.recorder.samples),
            "passive_steps": steps,
        }

    def close(self):
        self.episode.clock.on_step = None
        self.episode.close()


def run_with_recorder(case, scene, domain, factory, policy, seed=0):
    """Use the ordinary run_case loop; never pass a recorder or a result to the policy."""
    recorded = None

    def open_episode(scene, case, domain):
        nonlocal recorded
        episode = factory(scene, case, domain)
        try:
            recorded = _RecordingEpisode(episode, case, domain)
        except BaseException:
            episode.close()
            raise
        return recorded

    row = run_case(case, scene, domain, open_episode, policy, seed=seed)
    if (
        row["action_spec"] != JOINT.name
        or recorded.receipt["action_count"] != row["action_count"]
    ):
        raise ValueError("Unexpected recorded prediction")
    return row, recorded.receipt

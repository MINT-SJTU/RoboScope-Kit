# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Connect RoboDojo's evaluation lifecycle to a RoboScope Policy replica."""

from __future__ import annotations

import os
import uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor, wait

from roboscope_kit import ActionChunk, EpisodeContext, PolicyClient


class WsModelClient:
    """RoboDojo client interface backed by the kit's local Policy protocol."""

    def __init__(self, **_kwargs):
        self.socket_path = os.environ["ROBOSCOPE_INFERENCE_SOCKET"]
        self.episode_id = ""
        self.episode_ids: dict[int, str] = {}
        self.queue_size = int(os.environ.get("ROBOSCOPE_ROBODOJO_OBSERVATION_QUEUE_SIZE", "0"))
        if not 0 <= self.queue_size <= 10:
            raise ValueError("RoboDojo observation queue size must be between 0 and 10")
        self.pending = deque()
        self.executor = ThreadPoolExecutor(max_workers=1) if self.queue_size else None
        self._batch_executor: ThreadPoolExecutor | None = None
        self._client: PolicyClient | None = None
        # The Worker holds a simulator start slot until this simulator has rendered its first observation.
        self.first_observation = os.environ.get("ROBOSCOPE_ROBODOJO_FIRST_OBSERVATION")

    def _get_client(self) -> PolicyClient:
        if self._client is None:
            client = PolicyClient(self.socket_path, timeout_s=900)
            client.connect()
            self._client = client
        return self._client

    def _close_client(self) -> None:
        client, self._client = self._client, None
        if client is not None:
            client.close()

    def _mark_first_observation(self):
        if self.first_observation:
            with open(self.first_observation, "w", encoding="utf-8"):
                pass
            self.first_observation = None

    def call(self, func_name=None, obs=None, **_kwargs):
        if func_name != "reset" or obs is not None:
            raise ValueError(f"unsupported RoboDojo model operation: {func_name!r}")
        self.end_all_episodes()

    def _call(self, operation):
        try:
            return operation(self._get_client())
        except BaseException:
            self._close_client()
            raise

    def _reset_episode(self, task, layout_id) -> str:
        episode_id = f"robodojo-{uuid.uuid4()}"
        metadata = {"layout_id": int(layout_id)}
        if run_id := os.environ.get("ROBODOJO_RUN_ID"):
            metadata["robodojo_run_id"] = run_id
        context = EpisodeContext(episode_id=episode_id, task_id=task, metadata=metadata)
        self._call(lambda client: client.reset(context))
        return episode_id

    def begin_episode(self, task, layout_id):
        self.end_episode()
        episode_id = self._reset_episode(task, layout_id)
        self.episode_id = episode_id
        return episode_id

    def begin_episode_for_env(self, env_idx: int, task, layout_id) -> str:
        self.end_episode_for_env(env_idx)
        episode_id = self._reset_episode(task, layout_id)
        self.episode_ids[env_idx] = episode_id
        return episode_id

    def act(self, observation):
        self._mark_first_observation()
        self._flush()
        answer = self._call(lambda client: client.act(observation))
        if isinstance(answer, ActionChunk) and answer.observe_images:
            return answer.actions
        return answer

    def poll(self, episode_id):
        answer = self._call(lambda client: client.poll(episode_id))
        if isinstance(answer, ActionChunk) and answer.observe_images:
            return answer.actions
        return answer

    def episode_outcome(self, episode_id, outcome):
        self._call(lambda client: client.episode_outcome(episode_id, outcome))

    def act_many(self, observations: list):
        self._mark_first_observation()
        self._flush()
        if len(observations) <= 1:
            return [self.act(obs) for obs in observations]
        if self._batch_executor is None:
            self._batch_executor = ThreadPoolExecutor(max_workers=max(2, len(observations)))

        def _call_one(obs):
            with PolicyClient(self.socket_path, timeout_s=900) as client:
                return client.act(obs).actions

        futures = [self._batch_executor.submit(_call_one, obs) for obs in observations]
        wait(futures)
        return [future.result() for future in futures]

    def _observe_after(self, previous, observation):
        if previous is not None:
            previous.result()
        with PolicyClient(self.socket_path, timeout_s=900) as client:
            client.observe(observation)

    def observe(self, observation):
        if self.executor is None:
            self._observe_after(None, observation)
            return
        while len(self.pending) >= self.queue_size:
            self.pending.popleft().result()
        previous = self.pending[-1] if self.pending else None
        self.pending.append(self.executor.submit(self._observe_after, previous, observation))

    def _flush(self):
        while self.pending:
            self.pending.popleft().result()

    def _send_end_episode(self, episode_id: str):
        self._call(lambda client: client.end_episode(episode_id))

    def end_episode(self, episode_id: str | None = None):
        target = episode_id or self.episode_id
        if target:
            if target == self.episode_id:
                self.episode_id = ""
            try:
                self._flush()
            except BaseException as primary:
                try:
                    self._send_end_episode(target)
                except BaseException as cleanup:
                    raise primary from cleanup
                raise
            self._send_end_episode(target)

    def end_episode_for_env(self, env_idx: int):
        episode_id = self.episode_ids.pop(env_idx, "")
        if episode_id:
            try:
                self._flush()
            except BaseException as primary:
                try:
                    self._send_end_episode(episode_id)
                except BaseException as cleanup:
                    raise primary from cleanup
                raise
            self._send_end_episode(episode_id)

    def end_all_episodes(self):
        primary: BaseException | None = None
        try:
            self.end_episode()
        except BaseException as exc:
            primary = exc
        for env_idx in list(self.episode_ids):
            try:
                self.end_episode_for_env(env_idx)
            except BaseException as exc:
                if primary is None:
                    primary = exc
        if primary is not None:
            raise primary

    def close(self):
        try:
            self.end_all_episodes()
        finally:
            self._close_client()
            if self.executor is not None:
                self.executor.shutdown(wait=True, cancel_futures=True)
            if self._batch_executor is not None:
                self._batch_executor.shutdown(wait=True, cancel_futures=True)

# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Unix socket server that exposes a user Policy to the simulation runtime."""

from __future__ import annotations

import logging
import os
import socket
import threading
import traceback
import uuid
from collections.abc import Callable
from concurrent.futures import Future
from contextlib import suppress
from dataclasses import replace
from enum import Enum
from pathlib import Path
from queue import Empty, Queue
from typing import Any, TypeVar

from roboscope_kit.image_sizes import IMAGE_SIZE_FEATURES, apply_image_sizes, camera_support_from_dict
from roboscope_kit.policy import (
    ActionChunk,
    EpisodeContext,
    EpisodeControl,
    Observation,
    Policy,
    PolicyCapabilities,
    SessionContext,
    negotiate_policy_action_contract,
    validate_action_chunk,
    validate_observation,
    validate_policy_capabilities,
)
from roboscope_kit.protocol import (
    ENCODINGS,
    PROTOCOL_VERSION,
    Encoding,
    ProtocolError,
    receive_frame,
    send_message,
    validate_version,
)

DEFAULT_SOCKET_PATH = "/tmp/roboscope-inference.sock"
_T = TypeVar("_T")
SHUTDOWN_TIMEOUT_S = 2
LOGGER = logging.getLogger(__name__)


class PolicyState(str, Enum):  # noqa: UP042 -- benchmark environments include Python 3.10
    CREATED = "created"
    LOADING = "loading"
    READY = "ready"
    FAILED = "failed"
    UNLOADING = "unloading"
    CLOSED = "closed"


class PolicyServer:
    def __init__(self, policy: Policy, socket_path: str | Path) -> None:
        self.policy = policy
        self.socket_path = Path(socket_path)
        self.state = PolicyState.CREATED
        self._failure: str | None = None
        self.context: SessionContext | None = None
        self.capabilities: PolicyCapabilities | None = None
        self._request_lock = threading.Lock()
        self._cleanup_started = threading.Event()
        self._batch_lock = threading.Lock()
        self._batch_queue: Queue[tuple[dict[str, Any], Future] | None] = Queue()
        self._batch_thread: threading.Thread | None = None
        self._batch_stopping = False
        self._readers: set[socket.socket] = set()
        self._policy_queue: Queue[Callable[[], None] | None] | None = None

    def _policy_loop(self) -> None:
        assert self._policy_queue is not None
        while (task := self._policy_queue.get()) is not None:
            task()
            del task  # Do not hold the last observation while waiting for the next request.
        # Even if serve() timed out, finish cleanup after the in-flight call returns.
        with self._request_lock:
            try:
                self._close_policy()
            except Exception:
                LOGGER.exception("Policy cleanup failed during server shutdown")

    def _on_policy_thread(self, fn: Callable[..., _T], *args: Any) -> _T:
        # Callers hold _request_lock, preserving order across batched and ordinary requests.
        if self._policy_queue is None:  # A standalone connection has no server loop.
            return fn(*args)
        future: Future[_T] = Future()

        def run() -> None:
            try:
                future.set_result(fn(*args))
            except BaseException as exc:
                future.set_exception(exc)

        with self._batch_lock:
            if self._batch_stopping:
                raise ProtocolError("policy server is shutting down")
            self._policy_queue.put(run)
        return future.result()

    def serve(self) -> None:
        with self._batch_lock:
            if self._policy_queue is not None:
                raise RuntimeError("PolicyServer can only be started once")
            self._policy_queue = Queue()
        self.socket_path.parent.mkdir(parents=True, exist_ok=True)
        self.socket_path.unlink(missing_ok=True)
        # Keep I/O on connection threads, but reuse thread-local CUDA resources across clients.
        worker = threading.Thread(target=self._policy_loop, name="policy-inference", daemon=True)
        worker.start()
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
                listener.bind(str(self.socket_path))
                self.socket_path.chmod(0o600)
                listener.listen(64)
                listener.settimeout(0.2)
                while self.state is not PolicyState.CLOSED:
                    try:
                        connection, _ = listener.accept()
                    except TimeoutError:
                        continue
                    threading.Thread(
                        target=self._serve_client,
                        args=(connection,),
                        daemon=True,
                    ).start()
        finally:
            self._stop_batching()
            # _stop_batching closes admission under the same lock as queue submission.
            self._policy_queue.put(None)
            # Bound only the active request. Once unload starts (including via a
            # client request), keep the process alive until the worker finishes.
            if self._cleanup_started.wait(SHUTDOWN_TIMEOUT_S):
                worker.join()
                if self._batch_thread is not None:
                    self._batch_thread.join(timeout=SHUTDOWN_TIMEOUT_S)
            else:
                LOGGER.warning("Policy shutdown timed out; cleanup will follow the active request")
            self.socket_path.unlink(missing_ok=True)

    def _serve_client(self, connection: socket.socket) -> None:
        with connection:
            self._serve_connection(connection)

    def _serve_connection(self, connection: socket.socket) -> None:
        while self.state is not PolicyState.CLOSED:
            request: dict[str, Any] | None = None
            encoding: Encoding = "json"
            try:
                with self._batch_lock:
                    if self._batch_stopping:
                        return
                    self._readers.add(connection)
                try:
                    received = receive_frame(connection)
                finally:
                    with self._batch_lock:
                        self._readers.remove(connection)
                if received is None:
                    return
                request, encoding = received
                if (
                    request.get("operation") == "act"
                    and self.context is not None
                    and self.context.eval_mode == "fast"
                    and self.capabilities is not None
                    and self.capabilities.coalesce_action_requests
                ):
                    response = self._submit_action(request)
                else:
                    with self._request_lock:
                        response = self._on_policy_thread(self._handle, request)
            except Exception as exc:
                request_id = str(request.get("request_id") or "") if request is not None else ""
                response = self._error_response(exc, request_id=request_id)
            send_message(connection, response, encoding)

    def _submit_action(self, request: dict[str, Any]) -> dict[str, Any]:
        future: Future = Future()
        with self._batch_lock:
            if not self._batch_stopping:
                self._batch_queue.put((request, future))
                if self._batch_thread is None:
                    self._batch_thread = threading.Thread(target=self._batch_actions, daemon=True)
                    self._batch_thread.start()
            else:
                raise ProtocolError("policy server is shutting down")
        return future.result()

    def _batch_actions(self) -> None:
        deferred = None
        while True:
            first = deferred if deferred is not None else self._batch_queue.get()
            deferred = None
            if first is None:
                return
            pending = [first]
            stopping = False
            # Never batch two observations from the same episode, or pass a
            # duplicate to a later request. No collection delay is introduced.
            episodes: set[str] = set()
            maximum = self.capabilities.max_batch_size if self.capabilities is not None else 1
            while len(pending) <= maximum:
                request = pending[-1][0]
                payload = request.get("payload")
                observation = payload.get("observation") if isinstance(payload, dict) else None
                episode = observation.get("episode_id") if isinstance(observation, dict) else None
                if not isinstance(episode, str) or episode in episodes:
                    if len(pending) > 1:
                        deferred = pending.pop()
                    break
                episodes.add(episode)
                if len(pending) == maximum:
                    break
                try:
                    item = self._batch_queue.get_nowait()
                except Empty:
                    break
                if item is None:
                    stopping = True
                    break
                pending.append(item)
            with self._request_lock:
                try:
                    self._on_policy_thread(self._handle_action_batch, pending)
                except BaseException as exc:
                    # A worker failure must resolve every waiting connection.
                    if not isinstance(exc, ProtocolError) and self.state not in {
                        PolicyState.CLOSED,
                        PolicyState.UNLOADING,
                    }:
                        self._mark_failed("act", exc)
                    for request, future in pending:
                        if not future.done():
                            future.set_result(
                                self._error_response(
                                    exc, request_id=str(request.get("request_id") or ""), operation="act"
                                )
                            )
            if stopping:
                return

    def _handle_action_batch(self, pending: list[tuple[dict[str, Any], Future]]) -> None:
        valid: list[tuple[str, Observation, Future]] = []
        for request, future in pending:
            request_id = str(request.get("request_id") or uuid.uuid4())
            try:
                validate_version(request)
                self._require_state("act", PolicyState.READY)
                context, capabilities = self._loaded_contract()
                observation = Observation.from_dict(request["payload"]["observation"])
                validate_observation(observation, context.benchmark, capabilities)
            except Exception as exc:
                future.set_result(self._error_response(exc, request_id=request_id, operation="act"))
            else:
                valid.append((request_id, observation, future))
        if valid:
            actions = self._predict_batch(tuple(observation for _, observation, _ in valid))
            for (request_id, _, future), action in zip(valid, actions, strict=True):
                future.set_result(self._success_response(request_id, {"action_chunk": action.to_dict()}))

    def _handle(self, request: dict[str, Any]) -> dict[str, Any]:
        request_id = str(request.get("request_id") or uuid.uuid4())
        operation = str(request.get("operation") or "")
        try:
            validate_version(request)
            result = self._dispatch(operation, request.get("payload") or {})
            return self._success_response(request_id, result)
        except Exception as exc:
            if (
                operation
                in {"load", "reset", "act", "act_batch", "observe", "poll", "episode_outcome", "end_episode"}
                and not isinstance(exc, ProtocolError)
                and self.state is not PolicyState.CLOSED
            ):
                self._mark_failed(operation, exc)
            return self._error_response(exc, request_id=request_id, operation=operation)

    def _dispatch(self, operation: str, payload: dict[str, Any]) -> Any:
        if operation == "health":
            # A client offering encodings learns which ones this server can receive.
            if "encodings" in payload:
                return {
                    "state": self.state.value,
                    "encodings": list(ENCODINGS),
                    "image_size_features": list(IMAGE_SIZE_FEATURES),
                }
            return {"state": self.state.value, "image_size_features": list(IMAGE_SIZE_FEATURES)}
        if operation == "load":
            self._require_state(operation, PolicyState.CREATED)
            self.state = PolicyState.LOADING
            context = SessionContext.from_dict(payload["context"])
            camera_support = (
                camera_support_from_dict(payload["camera_support"])
                if payload.get("camera_support") is not None
                else None
            )
            capabilities = self.policy.load(context)
            if not isinstance(capabilities, PolicyCapabilities):
                raise TypeError("Policy.load() must return PolicyCapabilities")
            validate_policy_capabilities(context.benchmark, capabilities, camera_support=camera_support)
            contract = negotiate_policy_action_contract(
                context.benchmark,
                capabilities,
                eval_mode=context.eval_mode,
                camera_support=camera_support,
            )
            # Observations are checked against the negotiated camera sizes.
            context = replace(
                context,
                benchmark=apply_image_sizes(context.benchmark, contract.image_sizes, camera_support),
            )
            if capabilities.step_observation_updates and type(self.policy).observe is Policy.observe:
                raise TypeError("Policy must implement observe() when it declares step observation updates")
            if capabilities.interactive_benchmarks and (
                type(self.policy).poll is Policy.poll
                or type(self.policy).episode_outcome is Policy.episode_outcome
            ):
                raise TypeError("interactive Policy must implement poll() and episode_outcome()")
            self.context = context
            self.capabilities = capabilities
            with self._batch_lock:
                if self._batch_stopping:
                    raise ProtocolError("policy server is shutting down")
                self.state = PolicyState.READY
            return {"state": self.state.value, "capabilities": capabilities.to_dict()}
        if operation == "reset":
            self._require_state(operation, PolicyState.READY)
            self.policy.reset(EpisodeContext.from_dict(payload["context"]))
            return {"state": self.state.value}
        if operation == "act":
            self._require_state(operation, PolicyState.READY)
            context, capabilities = self._loaded_contract()
            observation = Observation.from_dict(payload["observation"])
            validate_observation(observation, context.benchmark, capabilities)
            action = self.policy.act(observation)
            return self._action_response(action, context, capabilities)
        if operation == "poll":
            self._require_state(operation, PolicyState.READY)
            context, capabilities = self._loaded_contract()
            if context.benchmark.name not in capabilities.interactive_benchmarks:
                raise ProtocolError("policy did not declare interactive episode support")
            episode_id = str(payload.get("episode_id") or "")
            if not episode_id:
                raise ValueError("episode_id cannot be empty")
            return self._action_response(self.policy.poll(episode_id), context, capabilities)
        if operation == "episode_outcome":
            self._require_state(operation, PolicyState.READY)
            context, capabilities = self._loaded_contract()
            if context.benchmark.name not in capabilities.interactive_benchmarks:
                raise ProtocolError("policy did not declare interactive episode support")
            episode_id, outcome = str(payload.get("episode_id") or ""), payload.get("outcome")
            if not episode_id or not isinstance(outcome, dict) or type(outcome.get("success")) is not bool:
                raise ValueError("episode outcome requires an episode ID and a boolean success")
            self.policy.episode_outcome(episode_id, outcome)
            return {"state": self.state.value}
        if operation == "observe":
            self._require_state(operation, PolicyState.READY)
            context, capabilities = self._loaded_contract()
            if context.benchmark.name not in capabilities.step_observation_updates:
                raise ProtocolError("policy did not declare step observation updates for this benchmark")
            observation = Observation.from_dict(payload["observation"])
            validate_observation(observation, context.benchmark, capabilities)
            self.policy.observe(observation)
            return {"state": self.state.value}
        if operation == "act_batch":
            self._require_state(operation, PolicyState.READY)
            context, capabilities = self._loaded_contract()
            if context.benchmark.name in capabilities.interactive_benchmarks:
                raise ProtocolError("interactive policies do not support act_batch")
            observations = tuple(Observation.from_dict(item) for item in payload["observations"])
            if not observations:
                raise ValueError("observation batch cannot be empty")
            if len(observations) > capabilities.max_batch_size:
                raise ValueError(
                    f"observation batch size {len(observations)} exceeds policy maximum "
                    f"{capabilities.max_batch_size}"
                )
            for observation in observations:
                validate_observation(observation, context.benchmark, capabilities)
            actions = self._predict_batch(observations)
            return {"action_chunks": [action.to_dict() for action in actions]}
        if operation == "end_episode":
            self._require_state(operation, PolicyState.READY)
            episode_id = str(payload.get("episode_id") or "")
            if not episode_id:
                raise ValueError("episode_id cannot be empty")
            self.policy.end_episode(episode_id)
            return {"state": self.state.value}
        if operation == "unload":
            self._require_state(operation, PolicyState.CREATED, PolicyState.READY, PolicyState.FAILED)
            self._close_policy()
            return {"state": self.state.value}
        raise ProtocolError(f"unknown operation {operation!r}")

    def _predict_batch(self, observations: tuple[Observation, ...]) -> tuple[ActionChunk, ...]:
        context, capabilities = self._loaded_contract()
        actions = self.policy.act_batch(observations)
        if len(actions) != len(observations):
            raise ValueError("Policy.act_batch() must return one ActionChunk per observation")
        for action in actions:
            if not isinstance(action, ActionChunk):
                raise TypeError("Policy.act_batch() must return ActionChunk values")
            validate_action_chunk(action, context.benchmark)
            self._validate_action_chunk_size(action, capabilities)
        return actions

    def _stop_batching(self) -> None:
        with self._batch_lock:
            if not self._batch_stopping:
                self._batch_stopping = True
                # Wake idle connections without interrupting replies to in-flight calls.
                for connection in self._readers:
                    with suppress(OSError):
                        connection.shutdown(socket.SHUT_RD)
                if self._batch_thread is not None:
                    # Reject queued requests even if the current batch is blocked.
                    while True:
                        try:
                            item = self._batch_queue.get_nowait()
                        except Empty:
                            break
                        if item is not None:
                            _, future = item
                            future.set_exception(ProtocolError("policy server is shutting down"))
                    self._batch_queue.put(None)

    def _close_policy(self) -> None:
        self._cleanup_started.set()
        self._stop_batching()
        if self.state in {PolicyState.UNLOADING, PolicyState.CLOSED}:
            return
        should_unload = self.state is not PolicyState.CREATED
        self.state = PolicyState.UNLOADING
        try:
            if should_unload:
                self.policy.unload()
        finally:
            self.state = PolicyState.CLOSED

    def _mark_failed(self, operation: str, exc: BaseException) -> None:
        """Enter the failed state and keep the first failure for the requests refused after it."""

        if self.state is not PolicyState.FAILED:
            self._failure = f"{operation} raised {type(exc).__name__}: {exc}"
        self.state = PolicyState.FAILED

    def _require_state(self, operation: str, *allowed: PolicyState) -> None:
        if self.state not in allowed:
            expected = ", ".join(state.value for state in allowed)
            cause = ""
            if self.state is PolicyState.FAILED and self._failure:
                cause = f". The Policy failed earlier: {self._failure}"
            raise ProtocolError(
                f"operation {operation!r} is invalid in state {self.state.value!r}; expected {expected}"
                f"{cause}"
            )

    def _loaded_contract(self) -> tuple[SessionContext, PolicyCapabilities]:
        if self.context is None or self.capabilities is None:
            raise RuntimeError("policy contract is unavailable before load")
        return self.context, self.capabilities

    def _action_response(
        self,
        action: ActionChunk | EpisodeControl,
        context: SessionContext,
        capabilities: PolicyCapabilities,
    ) -> dict[str, Any]:
        if isinstance(action, EpisodeControl):
            if context.benchmark.name not in capabilities.interactive_benchmarks:
                raise ProtocolError("policy returned episode control without declaring support")
            return {"episode_control": action.to_dict()}
        if not isinstance(action, ActionChunk):
            raise TypeError("Policy must return an ActionChunk or declared EpisodeControl")
        if not action.observe_images and context.benchmark.name not in capabilities.interactive_benchmarks:
            raise ProtocolError("state-only observations require interactive episode support")
        validate_action_chunk(action, context.benchmark)
        self._validate_action_chunk_size(action, capabilities)
        return {"action_chunk": action.to_dict()}

    @staticmethod
    def _validate_action_chunk_size(
        action: ActionChunk,
        capabilities: PolicyCapabilities,
    ) -> None:
        chunk_size = 1 if action.actions.ndim == 1 else action.actions.shape[0]
        if chunk_size not in capabilities.supported_action_chunk_sizes:
            raise ValueError(
                f"policy returned action chunk size {chunk_size}; supported sizes are "
                f"{capabilities.supported_action_chunk_sizes}"
            )

    def _success_response(self, request_id: str, result: Any) -> dict[str, Any]:
        return {
            "version": PROTOCOL_VERSION,
            "request_id": request_id,
            "ok": True,
            "result": result,
        }

    def _error_response(
        self,
        exc: BaseException,
        *,
        request_id: str,
        operation: str = "protocol",
    ) -> dict[str, Any]:
        return {
            "version": PROTOCOL_VERSION,
            "request_id": request_id,
            "ok": False,
            "error": {
                "operation": operation,
                "type": type(exc).__name__,
                "message": str(exc),
                "traceback": "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)),
                "state": self.state.value,
            },
        }


def run(policy: Policy) -> None:
    """Run a policy at the socket path injected by the RoboScope runtime."""

    socket_path = os.environ.get("ROBOSCOPE_INFERENCE_SOCKET", DEFAULT_SOCKET_PATH)
    PolicyServer(policy, socket_path).serve()

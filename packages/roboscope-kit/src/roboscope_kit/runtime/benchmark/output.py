# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Exclusive output-directory ownership for benchmark CLI invocations."""

from __future__ import annotations

import fcntl
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

LOCK_NAME = ".run.lock"


class RunInProgressError(FileExistsError):
    """Another process of a run, or one of its Workers or Policy replicas, holds the directory."""


def _acquire(lock_path: Path) -> int:
    """Open and lock ``lock_path`` without waiting; the file a racing owner unlinked does not count."""

    while True:
        descriptor = os.open(lock_path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o644)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(descriptor)
            raise
        try:
            if os.path.samestat(os.fstat(descriptor), os.stat(lock_path)):
                return descriptor
        except FileNotFoundError:
            pass
        os.close(descriptor)


def lock_held(output_dir: Path) -> bool:
    """Whether a live process holds the run lock of ``output_dir``; a lock a killed run left is free."""

    lock_path = output_dir / LOCK_NAME
    if not lock_path.exists():
        return False
    try:
        descriptor = os.open(lock_path, os.O_RDONLY | os.O_CLOEXEC)
    except FileNotFoundError:
        return False
    try:
        fcntl.flock(descriptor, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    finally:
        os.close(descriptor)
    return False


@contextmanager
def reserve_output_directory(output_dir: Path, *, resume: bool = False) -> Iterator[int]:
    """Own ``output_dir`` for one run and yield the descriptor that holds its lock.

    Without ``resume`` the directory must be empty or hold only ``errors.jsonl`` (an error-only retry),
    preserving all previous artifacts. With ``resume`` its artifacts stay for the run to continue.
    The lock is an ``flock`` on ``.run.lock``: it is free again when every process holding it ends, also
    when the run was killed, so a stale lock file never blocks a resume.
    """

    output_dir.mkdir(parents=True, exist_ok=True)
    lock_path = output_dir / LOCK_NAME
    try:
        descriptor = _acquire(lock_path)
    except BlockingIOError as exc:
        raise RunInProgressError(
            f"output directory is in use by a running evaluation: {output_dir}. Wait for it to finish or "
            "stop it; its Workers and Policy replicas hold the lock until they exit"
        ) from exc
    try:
        if not resume:
            for path in output_dir.iterdir():
                if path.name == LOCK_NAME:
                    continue
                if path.name == "errors.jsonl" and path.is_file() and not path.is_symlink():
                    continue
                raise FileExistsError(
                    f"output directory contains run artifacts: {output_dir}. Choose a new --output-dir, or "
                    "continue an interrupted run in it with --resume; only directories containing "
                    "errors.jsonl alone can be retried"
                )
        yield descriptor
    finally:
        lock_path.unlink(missing_ok=True)
        os.close(descriptor)

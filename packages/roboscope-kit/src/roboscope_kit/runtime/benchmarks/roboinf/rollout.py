"""Bridge the simulator owned by one worker to its Kit PolicyClient."""

import socket
import subprocess
from contextlib import contextmanager
from multiprocessing.connection import Connection
from uuid import uuid4

import msgpack
import numpy as np

from roboscope_kit import EpisodeContext, Observation


@contextmanager
def simulator(command):
    parent, child = socket.socketpair()
    with parent, child:
        proc = subprocess.Popen([*command, "--serve-fd", str(child.fileno())], pass_fds=(child.fileno(),))
        child.close()
        completed = False
        try:
            with Connection(parent.detach()) as channel:
                yield channel
            completed = True
        finally:
            try:
                rc = proc.wait(timeout=12)
            except subprocess.TimeoutExpired:
                proc.kill()
                rc = proc.wait()
                if completed:
                    raise
            if completed and rc:
                raise RuntimeError(f"Simulator exited with status {rc}")


def run_case(client, channel, args, task):
    handle = uuid4().hex
    active = False
    channel.send_bytes(msgpack.packb(args))
    try:
        while True:
            message = msgpack.unpackb(channel.recv_bytes(), raw=False)
            if message[0] == "reset" and not active:
                _, instruction, seed = message
                client.reset(EpisodeContext(handle, task, {"seed": seed}))
                active = True
                channel.send_bytes(b"ok")
            elif message[0] == "act" and active:
                _, step, timestamp, images, joints, _reserved = message
                features = {
                    f"images.{key}": np.frombuffer(data, dtype=np.uint8).reshape(shape)
                    for key, (shape, data) in images.items()
                }
                features.update(
                    {
                        "state.joints": np.asarray(joints, dtype=np.float32),
                        "language.instruction": instruction,
                    }
                )
                chunk = client.act(Observation(handle, step, features, timestamp))
                channel.send_bytes(msgpack.packb(np.asarray(chunk.actions).tolist()))
            elif message[0] == "done" and active:
                return message[1]
            else:
                raise ValueError("Unexpected simulator message")
    finally:
        if active:
            client.end_episode(handle)

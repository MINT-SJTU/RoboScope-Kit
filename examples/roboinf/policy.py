"""Serve managed GR00T, a released RoboInF client, or a historical method."""

import argparse
import json
from pathlib import Path

from roboinf_benchmark.contracts import CAMERAS, JOINT, EpisodeContext, Observation
from roboinf_benchmark.policies import load_policy

from roboscope_kit import ActionChunk, Policy, PolicyCapabilities, run


class RoboInFPolicy(Policy):
    def __init__(self, model, client_config, method, chunk):
        self.model, self.config, self.method, self.chunk = model, client_config, method, chunk
        self.sessions = {}

    def load(self, context):
        if self.method:
            # Import this dependency only in the original experiment environment.
            from benchmarking.methods import create_policy, load_method

            method = load_method(self.method)
            if method["kind"] != "python" or not Path(method["config"]["checkpoint"]).samefile(
                context.checkpoint_path
            ):
                raise ValueError("The supplied checkpoint must match the original local method")
            if method["description"]["input_mode"] != "task_instruction":
                raise ValueError("Expected a task-instruction method")
            self.native = create_policy(method)
        elif self.model == "gr00t" and self.config is None:
            from managed_groot import load_groot

            self.native = load_groot(context.checkpoint_path)
        else:
            if self.config is None:
                raise ValueError(f"{self.model} requires --client-config or --method")
            if self.model == "openwam" and self.config.get("action_mode") != "qpos":
                raise ValueError("OpenWAM requires a joint checkpoint and explicit action_mode=qpos")
            self.native = load_policy(self.model, self.config)
        if self.native.describe().action_spec != JOINT.name:
            self.native.close()
            raise ValueError(f"The RoboInF checker requires {JOINT.name} actions")
        return PolicyCapabilities(
            ("roboinf",),
            (*("images." + key for key in CAMERAS), "state.joints", "language.instruction"),
            {"roboinf": ("test", "test_random")},
            supported_action_chunk_sizes=(self.chunk,),
            action_representations={"roboinf": "roboinf." + JOINT.name},
            policy_name=self.model,
        )

    def reset(self, context):
        if context.episode_id in self.sessions:
            raise ValueError("Duplicate episode reset")
        if hasattr(self.native, "new_session"):
            session = self.native.new_session()
        elif self.sessions:
            raise ValueError("Stateful model endpoint requires one active episode per replica")
        else:
            session = self.native
        self.sessions[context.episode_id] = (session, context.metadata["seed"])

    def act(self, obs):
        session, seed = self.sessions[obs.episode_id]
        f = obs.features
        if seed is not None:
            session.reset(EpisodeContext(f["language.instruction"], seed))
            self.sessions[obs.episode_id] = (session, None)
        observation = Observation(
            {k: f["images." + k] for k in CAMERAS},
            f["state.joints"],
            None,
            obs.step,
            obs.timestamp_s,
        )
        return ActionChunk(session.predict(observation).checked(JOINT.name))

    def end_episode(self, episode_id):
        session, _ = self.sessions.pop(episode_id)
        if session is not self.native:
            session.close()

    def unload(self):
        for episode_id in list(self.sessions):
            self.end_episode(episode_id)
        self.native.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("pi_05", "gr00t", "openwam"))
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--method", type=Path, help="Original trusted local benchmarking method manifest")
    group.add_argument("--client-config", type=Path, help="Upstream model server client configuration JSON")
    parser.add_argument("--chunk", type=int, help="Exact prediction horizon for the selected checkpoint")
    args = parser.parse_args()
    horizons = {
        "pi_05": 50,
        "openwam": 32 if args.method else 1,
        "gr00t": 40,
    }
    config = json.loads(args.client_config.read_text()) if args.client_config else None
    if args.client_config and not isinstance(config, dict):
        parser.error("--client-config must contain a JSON object")
    run(
        RoboInFPolicy(
            args.model, config, args.method, horizons[args.model] if args.chunk is None else args.chunk,
        )
    )

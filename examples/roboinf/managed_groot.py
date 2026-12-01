"""Use the released GR00T adapter with an in-process, singleton endpoint."""

from roboinf_benchmark.policies.adapters import SharedGr00t


class LocalClient:
    def __init__(self, endpoint):
        self.endpoint = endpoint

    def reset(self, options=None):
        return self.endpoint.reset(options)

    def get_action(self, observation, options=None):
        return self.endpoint.get_action(observation, options)

    def call_endpoint(self, name, payload):
        if name != "end_episode":
            raise ValueError(f"Unsupported local GR00T operation: {name}")
        return self.endpoint.end_episode(payload["episode"])

    def close(self):
        self.endpoint = None


def load_groot(checkpoint_path):
    from examples.groot.serve import SharedEndpoint
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.policy.gr00t_policy import Gr00tPolicy

    # Kit masks each replica to one physical GPU before launching the Policy.
    device = "cuda:0"
    model = Gr00tPolicy(EmbodimentTag.NEW_EMBODIMENT, checkpoint_path, device=device, strict=True)
    if not getattr(model.model.action_head, "supports_episode_generators", False):
        raise ValueError("Apply RoboInF's episode-generators.patch to the pinned Isaac-GR00T source")
    return SharedGr00t(LocalClient(SharedEndpoint(model, seed=0, max_batch_size=1, device=device)))

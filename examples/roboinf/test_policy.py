"""Run with the pinned RoboInF checkout on PYTHONPATH; no model service required."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
from policy import RoboInFPolicy
from roboinf_benchmark.contracts import CAMERAS, EEF, JOINT
from roboinf_benchmark.policies.adapters import Gr00t, OpenWAM, Pi05

from roboscope_kit import EpisodeContext, Observation


@pytest.mark.parametrize("name,horizon", [("pi_05", 50), ("gr00t", 40), ("openwam", 1)])
def test_kit_to_native_policy(name, horizon):
    features = {"images." + k: np.zeros((4, 5, 3), np.uint8) for k in CAMERAS}
    features.update({"state.joints": np.zeros(14, np.float32), "language.instruction": "open"})
    client = Mock()
    if name == "pi_05":
        client.infer.return_value = {"actions": np.zeros((50, 14))}
        native = Pi05(client)
    elif name == "gr00t":
        client.reset.return_value = {"policy_seed": 0}
        client.get_action.return_value = ({k: np.zeros((1, 40, 7)) for k in ("left_arm", "right_arm")}, {})
        native = Gr00t(client)
    else:
        client.step.return_value = np.zeros(14)
        native = OpenWAM(client, JOINT, None)
    wrapper = RoboInFPolicy(name, {"action_mode": "qpos"} if name == "openwam" else {}, None, horizon)
    with patch("policy.load_policy", return_value=native):
        caps = wrapper.load(SimpleNamespace())
    assert caps.action_representations == {"roboinf": "roboinf." + JOINT.name}
    assert caps.supported_suites["roboinf"] == ("test", "test_random")
    wrapper.reset(EpisodeContext("one", "task", {"seed": 0}))
    with pytest.raises(ValueError, match="one active episode"):
        wrapper.reset(EpisodeContext("two", "task", {"seed": 0}))
    action = wrapper.act(Observation("one", 0, features, 0.0))
    assert action.actions.shape == (horizon, 14)
    wrapper.end_episode("one")
    wrapper.reset(EpisodeContext("two", "task", {"seed": 0}))
    wrapper.unload()


@pytest.mark.parametrize("config", [{}, {"action_mode": "ee"}])
def test_openwam_requires_qpos_before_connecting(config):
    with patch("policy.load_policy") as load, pytest.raises(ValueError, match="action_mode=qpos"):
        RoboInFPolicy("openwam", config, None, 1).load(SimpleNamespace())
    load.assert_not_called()


def test_unsupported_native_description_is_rejected_at_load():
    native = Mock()
    native.describe.return_value.action_spec = EEF.name
    with patch("policy.load_policy", return_value=native), pytest.raises(ValueError, match=JOINT.name):
        RoboInFPolicy("openwam", {"action_mode": "qpos"}, None, 1).load(SimpleNamespace())
    native.close.assert_called_once()

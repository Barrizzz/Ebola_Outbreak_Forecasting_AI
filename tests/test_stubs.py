import pytest

from outbreak.policy.dqn import DQNPolicy
from outbreak.rewards import reward_a, reward_b


def test_dqn_constructor_is_a_stub():
    with pytest.raises(NotImplementedError):
        DQNPolicy(seed=0)


def test_dqn_methods_are_stubs():
    policy = object.__new__(DQNPolicy)
    with pytest.raises(NotImplementedError):
        policy.act(None)
    with pytest.raises(NotImplementedError):
        policy.update(None, True, 0.0, None)


@pytest.mark.parametrize("reward", [reward_a, reward_b])
def test_rewards_are_stubs(reward):
    with pytest.raises(NotImplementedError):
        reward(0.0, 0.0, False)

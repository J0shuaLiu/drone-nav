"""The drone must stay stable at speed without changing how long one env step lasts.

Run from the repo root:  python -m pytest tests
"""
import numpy as np
import pytest

from envs.obstacle_room import ObstacleRoomEnv


@pytest.fixture
def env():
    e = ObstacleRoomEnv(max_speed=1.0)
    yield e
    e.close()


def test_drone_recovers_within_a_second_of_reversing_at_full_speed(env):
    """Leaning hard to brake is fine. Still wobbling, drifting or sinking a second later is not."""
    env.reset(seed=0)
    for leg in range(6):
        side = 1.0 if leg % 2 == 0 else -1.0
        for _ in range(24):                               # 1 second per leg
            obs, _, terminated, _, info = env.step([0.0, side, 0.0, 1.0, 0.0])
            assert not terminated, f"flight ended on leg {leg}: {info}"
        pos, _, rpy, _ = env._drone_pose()
        assert np.degrees(np.abs(rpy[:2]).max()) < 10, f"still tilted after leg {leg}"
        assert obs["state"][1] == pytest.approx(side, abs=0.15), f"wrong speed after leg {leg}"
        assert pos[2] == pytest.approx(1.0, abs=0.1), f"lost altitude after leg {leg}"


def test_one_env_step_lasts_one_24th_of_a_second(env):
    env.reset(seed=0)
    before = env.aviary.step_counter                      # counts 240 Hz physics steps
    env.step([1.0, 0.0, 0.0, 0.0, 0.0])
    assert env.aviary.step_counter - before == 10

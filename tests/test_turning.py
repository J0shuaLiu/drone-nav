"""The drone can turn, and it sees and steers relative to where it is facing.

Action: [forward, left, up, speed, turn]. Turn is positive to the left.
Run from the repo root:  python -m pytest tests
"""
import numpy as np
import pytest

from envs.obstacle_room import ObstacleRoomEnv
from experts.astar import AStarExpert

HOVER_TURN_LEFT = [0, 0, 0, -1, 1]
FLY_FORWARD = [1, 0, 0, 1, 0]


@pytest.fixture
def env():
    e = ObstacleRoomEnv(max_speed=0.5, max_turn_rate=np.pi / 2)    # 90 degrees per second
    e.reset(seed=0)
    yield e
    e.close()


def heading(env):
    return np.degrees(env._drone_pose()[2][2])


def turn_left_90(env):
    for _ in range(24):
        env.step(HOVER_TURN_LEFT)
    for _ in range(12):                                   # let it settle
        obs, *_ = env.step([0, 0, 0, -1, 0])
    return obs


def test_full_turn_on_the_spot(env):
    start = env._drone_pose()[0].copy()
    turned, last = 0.0, heading(env)
    for _ in range(96):                                   # 4 s at 90 degrees per second
        env.step(HOVER_TURN_LEFT)
        turned += (heading(env) - last + 180) % 360 - 180
        last = heading(env)
    assert turned == pytest.approx(360, abs=15)
    assert np.linalg.norm(env._drone_pose()[0] - start) < 0.1


def test_forward_means_where_the_drone_is_facing(env):
    start_heading = np.radians(heading(env))
    turn_left_90(env)
    before = env._drone_pose()[0].copy()
    for _ in range(24):
        env.step(FLY_FORWARD)
    moved = env._drone_pose()[0] - before
    facing_at_start = np.array([np.cos(start_heading), np.sin(start_heading)])
    left_at_start = np.array([-np.sin(start_heading), np.cos(start_heading)])
    assert moved[:2] @ left_at_start > 0.3                # after a left turn, forward is the old left
    assert abs(moved[:2] @ facing_at_start) < 0.1


def test_goal_is_seen_from_the_drones_point_of_view(env):
    before = env._obs()["goal"]
    after = turn_left_90(env)["goal"]
    assert after[0] == pytest.approx(before[1], abs=0.8)  # what was on the left is now ahead
    assert after[1] == pytest.approx(-before[0], abs=0.8) # what was ahead is now on the right
    assert np.linalg.norm(after) == pytest.approx(np.linalg.norm(before), abs=0.1)


def test_velocity_is_seen_from_the_drones_point_of_view(env):
    turn_left_90(env)
    for _ in range(24):
        obs, *_ = env.step(FLY_FORWARD)
    assert obs["state"][0] == pytest.approx(0.5, abs=0.1)     # moving forward
    assert obs["state"][1] == pytest.approx(0.0, abs=0.1)     # not sideways


@pytest.mark.parametrize("seed", [4, 18, 26])             # starts facing away from the goal
def test_expert_only_flies_where_the_camera_can_see(env, seed):
    env.reset(seed=seed)
    expert = AStarExpert(env)
    expert.reset()
    done, worst = False, 0.0
    while not done:
        before = env._drone_pose()[0].copy()
        _, _, terminated, truncated, info = env.step(expert.act(before, env.goal))
        done = terminated or truncated
        moved = env._drone_pose()[0] - before
        if np.linalg.norm(moved[:2]) * 24 > 0.1:          # ignore drifting slower than 0.1 m/s
            travel = np.degrees(np.arctan2(moved[1], moved[0]))
            worst = max(worst, abs((travel - heading(env) + 180) % 360 - 180))
    assert info["result"] == "success"
    assert worst < env.fov / 2, f"flew {worst:.0f} degrees away from where the camera points"

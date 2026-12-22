"""Every room gets a random start, goal and starting direction, so flights aren't all alike.

Run from the repo root:  python -m pytest tests
"""
import numpy as np
import pytest

from envs.obstacle_room import ObstacleRoomEnv


@pytest.fixture(scope="module")
def flights():
    """Start, goal and starting heading for 200 rooms, read from the simulator."""
    env = ObstacleRoomEnv()
    rows = []
    for seed in range(200):
        env.reset(seed=seed)
        pos, _, rpy, _ = env._drone_pose()
        rows.append((*pos[:2], *env.goal[:2], rpy[2]))
    env.close()
    rows = np.array(rows)
    return rows[:, 0:2], rows[:, 2:4], rows[:, 4]


def test_start_and_goal_stay_apart_and_off_the_walls(flights):
    start, goal, _ = flights
    assert np.linalg.norm(goal - start, axis=1).min() >= 4.0
    for points in (start, goal):
        assert np.abs(points[:, 0]).max() <= 4.0 + 1e-6   # room is 10 x 6 m, keep 1 m from walls
        assert np.abs(points[:, 1]).max() <= 2.0 + 1e-6


def test_flights_start_all_over_the_room(flights):
    start, goal, _ = flights
    for points in (start, goal):
        for axis in (0, 1):
            assert 0.35 < (points[:, axis] > 0).mean() < 0.65


def test_goal_can_be_in_any_direction_from_where_the_drone_faces(flights):
    start, goal, heading = flights
    to_goal = goal - start
    angle = (np.arctan2(to_goal[:, 1], to_goal[:, 0]) - heading) % (2 * np.pi)
    ahead_left_behind_right = np.histogram((angle + np.pi / 4) % (2 * np.pi), 4, (0, 2 * np.pi))[0]
    assert ahead_left_behind_right.min() > 30             # about 50 each if it's even


def test_same_seed_gives_the_same_flight():
    env = ObstacleRoomEnv()
    first, _ = env.reset(seed=7)
    env.reset(seed=8)
    again, _ = env.reset(seed=7)
    env.close()
    for key in first:
        assert first[key] == pytest.approx(again[key]), key

"""Tests for the A* expert. Run from the repo root:  python -m pytest tests"""
import numpy as np
import pytest

from envs.obstacle_room import ObstacleRoomEnv
from experts.astar import AStarExpert, astar


@pytest.fixture
def env():
    e = ObstacleRoomEnv()
    yield e
    e.close()


def test_open_grid_takes_the_diagonal():
    path = astar(np.ones((5, 5), bool), (0, 0), (4, 4))
    assert path == [(0, 0), (1, 1), (2, 2), (3, 3), (4, 4)]


def test_backs_out_of_a_dead_end():
    # A cup that opens toward the start, with the goal behind it.
    free = np.array([[c == "." for c in row] for row in [".......",
                                                         "..###..",
                                                         "....#..",
                                                         "..###..",
                                                         "......."]])
    path = astar(free, (2, 2), (2, 6))
    assert path[0] == (2, 2) and path[-1] == (2, 6)
    assert all(free[c] for c in path)
    length = sum(np.hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(path, path[1:]))
    assert length == pytest.approx(2 + 4 * np.sqrt(2))    # 2 straight moves, 4 diagonal


def test_returns_none_when_the_goal_is_walled_off():
    free = np.ones((5, 5), bool)
    free[:, 2] = False
    assert astar(free, (2, 0), (2, 4)) is None


def test_squeezes_through_when_the_only_gap_is_tight(env):
    env.reset(seed=504)                                   # no route here keeps 25 cm from everything
    expert = AStarExpert(env)
    expert.reset()
    assert expert.path[-1] == pytest.approx(env.goal[:2])
    assert 0.12 < expert.distance_to_obstacles(expert.path).min() < 0.25


def test_planned_route_joins_start_to_goal_and_keeps_its_distance(env):
    for seed in range(10):
        env.reset(seed=seed)
        expert = AStarExpert(env)
        expert.reset()
        assert expert.path[0] == pytest.approx(env.start[:2])
        assert expert.path[-1] == pytest.approx(env.goal[:2])
        assert np.linalg.norm(np.diff(expert.path, axis=0), axis=1).max() < 0.05, "gap in route"
        assert expert.distance_to_obstacles(expert.path).min() > expert.clearance - 0.03


@pytest.mark.parametrize("seed", [2, 4, 17])              # rooms where the potential field gets stuck
def test_flies_to_the_goal_where_the_potential_field_gets_stuck(env, seed):
    env.reset(seed=seed)
    expert = AStarExpert(env)
    expert.reset()
    done = False
    while not done:
        action = expert.act(env._drone_pose()[0], env.goal)
        _, _, terminated, truncated, info = env.step(action)
        done = terminated or truncated
    assert info["result"] == "success"

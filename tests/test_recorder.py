"""Tests for the flight recorder. Run from the repo root:  python -m pytest tests"""
import numpy as np
import pytest

from envs.obstacle_room import ObstacleRoomEnv
from experts.astar import AStarExpert
from training.recorder import load_flights, record, record_room

ROOM = 1000


@pytest.fixture
def env():
    e = ObstacleRoomEnv()
    yield e
    e.close()


def test_replaying_a_saved_flight_shows_the_same_views_and_expert_answers(env, tmp_path):
    """Catches the classic mistake of pairing an action with the view from after it was taken."""
    assert record_room(env, AStarExpert(env), ROOM, tmp_path) == "success"
    saved = load_flights(tmp_path)

    obs, _ = env.reset(seed=ROOM)
    expert = AStarExpert(env)
    expert.reset()
    for i, action in enumerate(saved["action"]):
        for key in ("depth", "state", "goal"):
            np.testing.assert_allclose(saved[key][i], obs[key], atol=1e-3, err_msg=f"{key}, step {i}")
        np.testing.assert_allclose(action, expert.act(env._drone_pose()[0], env.goal), atol=1e-5)
        obs, _, terminated, _, info = env.step(action)
    assert terminated and info["result"] == "success"     # nothing cut off the end


def test_a_flight_that_misses_the_goal_is_not_saved(tmp_path):
    env = ObstacleRoomEnv(max_steps=5)                    # far too short to arrive
    assert record_room(env, AStarExpert(env), ROOM, tmp_path) == "timeout"
    env.close()
    assert list(tmp_path.iterdir()) == []


def test_records_many_rooms_and_every_step_knows_its_room(tmp_path):
    results = record([ROOM, ROOM + 1, ROOM + 2], tmp_path, workers=2)
    assert results == {ROOM: "success", ROOM + 1: "success", ROOM + 2: "success"}
    data = load_flights(tmp_path)
    assert set(data["room"]) == {ROOM, ROOM + 1, ROOM + 2}
    assert len({len(column) for column in data.values()}) == 1
    assert data["depth"].shape[1:] == (64, 64)
    assert data["action"].shape[1:] == (5,)


def test_refuses_to_record_the_rooms_kept_for_testing(tmp_path):
    with pytest.raises(ValueError, match="testing"):
        record([ROOM, 7], tmp_path)
    assert list(tmp_path.iterdir()) == []

"""Tests for DAgger: the student flies, the expert says what it would have done from there."""
import numpy as np
import pybullet as p
import pytest

from envs.obstacle_room import ObstacleRoomEnv
from experts.astar import AStarExpert
from policies.student import Student
from training.dagger import dagger
from training.recorder import load_flights, record_room

ROOM = 1000
FULL_SPEED_AHEAD = np.array([1, 0, 0, 1, 0], np.float32)


class Reckless:
    """A student that never steers, so it always ends up somewhere the expert wouldn't."""
    def act(self, obs):
        return FULL_SPEED_AHEAD


@pytest.fixture
def env():
    e = ObstacleRoomEnv()
    yield e
    e.close()


def move_drone(env, xy):
    _, quat, _, _ = env._drone_pose()
    p.resetBasePositionAndOrientation(env.aviary.DRONE_IDS[0], [*xy, 1.0], quat, physicsClientId=env.client)
    env.aviary._updateAndStoreKinematicInformation()


def test_expert_plans_again_when_the_drone_is_off_its_route(env):
    env.reset(seed=ROOM)
    expert = AStarExpert(env)
    expert.reset()
    spots = np.random.default_rng(0).uniform([-4.5, -2.5], [4.5, 2.5], (500, 2))
    far = np.array([np.linalg.norm(expert.path - s, axis=1).min() for s in spots]) > 1
    spot = spots[far & (expert.distance_to_obstacles(spots) > 0.4)][0]
    move_drone(env, spot)
    expert.act(env._drone_pose()[0], env.goal)
    assert expert.path[0] == pytest.approx(spot, abs=0.01)
    assert expert.path[-1] == pytest.approx(env.goal[:2])
    assert expert.distance_to_obstacles(expert.path).min() > expert.clearance - 0.03


def test_expert_backs_away_when_the_drone_is_almost_touching_something(env):
    tried = 0
    for room in range(ROOM, ROOM + 10):
        env.reset(seed=room)
        expert = AStarExpert(env)
        expert.reset()
        if len(expert.boxes) < 5:                         # the first four are the walls
            continue
        center, half = expert.boxes[4]
        inward = -np.sign(center[0]) or 1.0
        spot = center + [inward * (half[0] + 0.08), 0]
        if expert.distance_to_obstacles(spot) < 0.07:
            continue                                      # another obstacle is in the way
        move_drone(env, spot)
        expert.act(env._drone_pose()[0], env.goal)
        assert expert.path[0] == pytest.approx(spot, abs=0.01)
        gap = expert.distance_to_obstacles(expert.path)
        tried += 1
        assert gap.min() > 0.06                           # never cuts closer than where it started
        assert gap[15:].min() > 0.12                      # and gets clear within 30 cm
    assert tried >= 5


def test_student_flies_but_the_saved_answers_are_the_experts(env, tmp_path):
    result = record_room(env, AStarExpert(env), ROOM, tmp_path, student=Reckless())
    assert result == "collision"                          # crashes are kept, they're what we learn from
    saved = load_flights(tmp_path)

    obs, _ = env.reset(seed=ROOM)
    expert = AStarExpert(env)
    expert.reset()
    for i, answer in enumerate(saved["action"]):
        np.testing.assert_allclose(saved["depth"][i], obs["depth"], atol=1e-3, err_msg=f"step {i}")
        np.testing.assert_allclose(answer, expert.act(env._drone_pose()[0], env.goal), atol=1e-5)
        obs, _, terminated, _, _ = env.step(FULL_SPEED_AHEAD)
    assert terminated


def test_flights_from_several_folders_are_joined(env, tmp_path):
    for folder, room in (("a", ROOM), ("b", ROOM + 1)):
        (tmp_path / folder).mkdir()
        record_room(env, AStarExpert(env), room, tmp_path / folder)
    assert set(load_flights(tmp_path / "a", tmp_path / "b")["room"]) == {ROOM, ROOM + 1}


def test_every_round_adds_new_rooms_and_saves_a_new_student(env, tmp_path):
    (tmp_path / "expert").mkdir()
    for room in (ROOM, ROOM + 1):
        record_room(env, AStarExpert(env), room, tmp_path / "expert")
    Student().save(tmp_path / "first.pt")
    dagger(tmp_path / "first.pt", tmp_path / "expert", tmp_path / "data", tmp_path / "runs",
           rounds=2, rooms=2, first_room=1300, workers=2, epochs=1, device="cpu")
    assert set(load_flights(tmp_path / "data" / "round_1")["room"]) == {1300, 1301}
    assert set(load_flights(tmp_path / "data" / "round_2")["room"]) == {1302, 1303}
    for n in (1, 2):
        Student.load(tmp_path / "runs" / f"round_{n}.pt")

"""Tests for the student with memory. Run from the repo root:  python -m pytest tests"""
import numpy as np
import pytest
import torch

from envs.obstacle_room import ObstacleRoomEnv
from experts.astar import AStarExpert
from policies.student import MemoryStudent, Student
from training.flights import flight_batches, train
from training.recorder import load_flights, record_room

SENSES = ("depth", "state", "goal")


def remember_the_pillar(flights=120, steps=12, seed=0):
    """A pillar shows for the first two steps, then the view is empty. Turn away from it the whole time.

    From step 3 on, every picture is identical, so only a student with memory can get this right.
    """
    rng = np.random.default_rng(seed)
    n = flights * steps
    on_left = np.repeat(rng.random(flights) < 0.5, steps)
    visible = np.tile(np.arange(steps) < 2, flights)
    depth = np.ones((n, 64, 64), np.float16)
    depth[on_left & visible, 10:50, 8:24] = 0.2
    depth[~on_left & visible, 10:50, 40:56] = 0.2
    action = np.zeros((n, 5), np.float32)
    action[:, 0] = 1
    action[:, 4] = np.where(on_left, -1, 1)
    return {"depth": depth, "state": np.zeros((n, 6), np.float32), "goal": np.ones((n, 3), np.float32),
            "action": action, "room": np.repeat(np.arange(flights), steps)}


def random_flight(steps=10):
    rng = np.random.default_rng(0)
    return {"depth": rng.random((steps, 64, 64), np.float32), "state": rng.normal(size=(steps, 6)).astype(np.float32),
            "goal": rng.normal(size=(steps, 3)).astype(np.float32)}


def fly(student, flight):
    student.reset()
    return np.array([student.act({key: flight[key][i] for key in SENSES}) for i in range(len(flight["depth"]))])


def test_remembers_a_pillar_that_left_the_view():
    student, _ = train(remember_the_pillar(), epochs=40, device="cpu")
    fresh = remember_the_pillar(flights=20, seed=1)
    for room in range(20):
        steps = fresh["room"] == room
        actions = fly(student, {key: fresh[key][steps] for key in SENSES})
        assert (np.sign(actions[2:, 4]) == np.sign(fresh["action"][steps][2:, 4])).all(), f"flight {room}"


def test_reset_forgets_the_last_flight():
    student, flight = MemoryStudent().eval(), random_flight()
    first = fly(student, flight)
    np.testing.assert_array_equal(first, fly(student, flight))
    carried_on = student.act({key: flight[key][0] for key in SENSES})      # no reset this time
    assert not np.array_equal(first[0], carried_on)


def test_flying_step_by_step_matches_seeing_the_whole_flight():
    student, flight = MemoryStudent().eval(), random_flight()
    with torch.no_grad():
        scores, _ = student(*(torch.from_numpy(flight[key])[None] for key in SENSES))
        whole = student.to_action(scores)[0].clamp(-1, 1).numpy()
    np.testing.assert_allclose(fly(student, flight), whole, atol=1e-5)


def test_loading_gives_back_the_right_kind_of_student(tmp_path):
    for student in (Student().eval(), MemoryStudent().eval()):
        student.save(tmp_path / "student.pt")
        loaded = Student.load(tmp_path / "student.pt")
        assert type(loaded) is type(student)
        np.testing.assert_array_equal(fly(loaded, random_flight()), fly(student, random_flight()))


def test_batches_keep_flights_whole_and_cut_very_long_ones():
    room = np.repeat([5, 9, 7], [3, 10, 4])
    seen = {}
    for steps, real in flight_batches(room, np.ones(17, bool), size=2, longest=6, shuffle=np.random.default_rng(0)):
        for row, mask in zip(steps, real):
            row = row[mask]
            seen[int(room[row[0]])] = row.tolist()
    assert seen == {5: [0, 1, 2], 9: [3, 4, 5, 6, 7, 8], 7: [13, 14, 15, 16]}


def test_memory_starts_fresh_in_every_recorded_room(tmp_path):
    torch.manual_seed(0)
    student = MemoryStudent().eval()
    env = ObstacleRoomEnv(max_steps=30)
    for folder, rooms in (("both", (1000, 1001)), ("alone", (1001,))):
        (tmp_path / folder).mkdir()
        for room in rooms:
            record_room(env, AStarExpert(env), room, tmp_path / folder, student)
    env.close()
    both, alone = load_flights(tmp_path / "both"), load_flights(tmp_path / "alone")
    np.testing.assert_array_equal(both["state"][both["room"] == 1001], alone["state"])

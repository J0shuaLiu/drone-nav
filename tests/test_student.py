"""Tests for the student network, its training and its flight test. Run:  python -m pytest tests"""
import numpy as np
import pytest
import torch

from eval.fly import fly_rooms
from policies.student import Student
from training.clone import split_by_room, train


def pillar_data(n=1200, seed=0):
    """Fake flights where the right move can only be read from the picture: turn away from the pillar."""
    rng = np.random.default_rng(seed)
    pillar_on_left = rng.random(n) < 0.5
    depth = np.ones((n, 64, 64), np.float16)
    depth[pillar_on_left, 10:50, 8:24] = 0.2
    depth[~pillar_on_left, 10:50, 40:56] = 0.2
    action = np.zeros((n, 5), np.float32)
    action[:, 0] = 1
    action[:, 4] = np.where(pillar_on_left, -0.8, 0.8)
    return {"depth": depth, "state": rng.normal(size=(n, 6)).astype(np.float32),
            "goal": rng.normal(size=(n, 3)).astype(np.float32), "action": action,
            "room": np.repeat(np.arange(n // 60), 60)}


def test_no_room_is_in_both_training_and_validation():
    room = pillar_data()["room"]
    training, validation = split_by_room(room, share=0.2)
    assert not set(room[training]) & set(room[validation])
    assert len(set(room[validation])) == 4                # 20% of 20 rooms
    assert (training ^ validation).all()                  # every step is used exactly once


def test_learns_to_steer_from_the_picture():
    student, history = train(pillar_data(), epochs=5, device="cpu")
    assert history[-1]["validation"] < 0.1 * history[-1]["always_average"]
    fresh = pillar_data(n=60, seed=1)
    for i in range(20):
        obs = {key: fresh[key][i] for key in ("depth", "state", "goal")}
        assert student.act(obs)[4] == pytest.approx(fresh["action"][i][4], abs=0.3)


def test_keeps_the_final_weights_even_if_an_earlier_epoch_had_lower_error():
    """Weights from mid-training scored well on saved data but flew badly: 53 rooms in 100 against 95."""
    data = pillar_data(n=300)
    data["action"] = np.random.default_rng(0).uniform(-1, 1, (300, 5)).astype(np.float32)   # nothing to learn
    student, history = train(data, epochs=6, batch=32, device="cpu")
    errors = [epoch["validation"] for epoch in history]
    assert errors[-1] > min(errors)                       # so the two choices really differ
    _, held_out = split_by_room(data["room"], share=0.1)
    with torch.no_grad():
        answers = student(*(torch.from_numpy(data[key][held_out]).float() for key in ("depth", "state", "goal")))
    assert np.mean((answers.numpy() - data["action"][held_out]) ** 2) == pytest.approx(errors[-1], rel=1e-3)


def test_actions_stay_in_range_even_for_wild_inputs():
    obs = {"depth": np.ones((64, 64), np.float32), "state": np.full(6, 1e3, np.float32),
           "goal": np.full(3, -1e3, np.float32)}
    action = Student().act(obs)
    assert action.shape == (5,)
    assert np.abs(action).max() <= 1


def test_a_saved_student_flies_the_same_after_loading(tmp_path):
    data = pillar_data(n=120)
    student, _ = train(data, epochs=1, device="cpu")
    student.save(tmp_path / "student.pt")
    loaded = Student.load(tmp_path / "student.pt")
    obs = {key: data[key][0] for key in ("depth", "state", "goal")}
    np.testing.assert_array_equal(student.act(obs), loaded.act(obs))


def test_flight_test_scores_the_expert_perfectly_and_a_blind_pilot_worse():
    rooms = range(200, 212)
    expert = fly_rooms("expert", rooms)
    beeline = fly_rooms("beeline", rooms)
    assert list(expert) == list(rooms)
    assert [result for result, _ in expert.values()] == ["success"] * 12
    assert "collision" in [result for result, _ in beeline.values()]

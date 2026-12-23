"""Tests for our PPO, piece by piece. Run from the repo root:  python -m pytest tests"""
import numpy as np
import pytest
import torch

from envs.obstacle_room import ObstacleRoomEnv
from policies.student import MemoryStudent
from scripts.check_ppo import RememberTheSign, ToyActor
from training.ppo import PPO, Critic, Explorer, advantages
from training.simulators import Simulators


def small_env(seed):
    return ObstacleRoomEnv(seed=seed, max_steps=20)


# ---------- the math ----------
def test_advantage_is_what_you_got_minus_what_was_expected():
    rewards, expected = torch.tensor([[1.0, 0.0, 5.0]]), torch.tensor([[2.0, 3.0, 8.0]])
    ended = torch.tensor([[False, False, True]])
    result = advantages(rewards, expected, ended, after=torch.tensor([99.0]), discount=1.0, smoothing=1.0)
    assert result.tolist() == [[4.0, 2.0, -3.0]]          # 6-2, 5-3, 5-8. The 99 is a different flight


def test_advantage_looks_past_the_end_of_the_recording_if_the_flight_goes_on():
    result = advantages(torch.tensor([[1.0, 1.0]]), torch.tensor([[0.0, 0.0]]), torch.tensor([[False, False]]),
                        after=torch.tensor([10.0]), discount=0.5, smoothing=0.0)
    assert result.tolist() == [[1.0, 6.0]]                # 1 + 0.5 * 0, then 1 + 0.5 * 10


# ---------- the student ----------
def test_memory_is_wiped_where_a_new_flight_starts():
    torch.manual_seed(0)
    student = MemoryStudent().eval()
    senses = torch.rand(2, 7, 64, 64), torch.rand(2, 7, 6), torch.rand(2, 7, 3)
    starts = torch.zeros(2, 7, dtype=torch.bool)
    starts[0, 3] = starts[1, 5] = True
    with torch.no_grad():
        together, _ = student(*senses, None, starts)
        for row, new in ((0, 3), (1, 5)):
            for part in (slice(0, new), slice(new, 7)):
                alone, _ = student(*(s[row:row + 1, part] for s in senses))
                torch.testing.assert_close(together[row, part], alone[0], atol=1e-5, rtol=1e-4)


def test_explorer_tries_things_near_what_the_student_would_do():
    torch.manual_seed(0)
    explorer = Explorer(MemoryStudent(), noise=0.1)
    output = torch.zeros(4000, 15)
    output[:, 0], output[:, 4 + 7] = 0.5, 5.0             # forward 0.5, and strongly prefers turn number 7
    action = explorer.sample(output)
    assert action[:, 0].mean() == pytest.approx(0.5, abs=0.01)
    assert action[:, 0].std() == pytest.approx(0.1, abs=0.01)
    assert (action[:, 4] == 7).float().mean() == pytest.approx(np.exp(5) / (np.exp(5) + 10), abs=0.02)
    assert explorer.to_command(action)[action[:, 4] == 7][0, 4] == pytest.approx(0.4)
    assert explorer.difference(output, output).abs().max() < 1e-6


# ---------- the world ----------
def test_critic_sees_the_same_distance_straight_ahead_as_the_camera():
    env, checked = ObstacleRoomEnv(), 0
    for room in range(1000, 1100):
        obs, _ = env.reset(seed=room)
        ahead = env.truth()[0] * env.max_depth
        middle = obs["depth"][31:33, 31:33] * env.max_depth
        if ahead < 7 and np.ptp(middle) < 0.02:           # skip views that straddle an edge
            assert middle.mean() + 0.05 == pytest.approx(ahead, abs=0.05)
            checked += 1
    env.close()
    assert checked >= 15


def test_time_costs_points_only_when_asked():
    hover = [0, 0, 0, -1, 0]
    rewards = []
    for cost in (0.0, 0.01):
        env = ObstacleRoomEnv(time_cost=cost)
        env.reset(seed=1000)
        rewards.append(env.step(hover)[1])
        env.close()
    assert rewards[0] - rewards[1] == pytest.approx(0.01)


def test_many_simulators_match_one_and_start_new_flights_by_themselves():
    sims = Simulators(small_env, count=3, workers=2, first_seed=50)
    single = small_env(51)
    obs, (alone, _) = sims.reset(), single.reset()
    results = []
    for i in range(45):
        command = np.array([0.2, 0, 0, -0.5, 0.3], np.float32)
        np.testing.assert_array_equal(obs["depth"][1], alone["depth"])
        np.testing.assert_allclose(obs["truth"][1], single.truth(), atol=1e-6)
        obs, reward, ended, finished = sims.step(np.tile(command, (3, 1)))
        alone, r, terminated, truncated, _ = single.step(command)
        assert reward[1] == pytest.approx(r) and ended[1] == (terminated or truncated)
        if ended[1]:
            alone, _ = single.reset()
        results += finished
    sims.close()
    single.close()
    assert results.count("timeout") >= 6 - results.count("collision")


# ---------- learning ----------
def test_learns_a_task_that_needs_memory():
    torch.manual_seed(0)
    ppo = PPO(ToyActor(senses=1, choices=2), Critic(3), RememberTheSign(64), steps=32, student_lr=3e-3,
              critic_lr=3e-3, device="cpu")
    before = np.mean([ppo.round()["reward"] for _ in range(2)])
    for _ in range(40):
        after = ppo.round()["reward"]
    assert before < 0.6 / 4 and after > 0.95 / 4          # right answer pays 1, once every 4 steps


def test_critic_practices_alone_first_and_the_original_student_never_changes():
    torch.manual_seed(0)
    actor = ToyActor(senses=1, choices=2)
    ppo = PPO(actor, Critic(3), RememberTheSign(16), steps=16, critic_only_rounds=2, hold=1.0, hold_rounds=5,
              device="cpu")
    start = [w.clone() for w in actor.parameters()]
    ppo.round(), ppo.round()
    assert all(torch.equal(a, b) for a, b in zip(start, actor.parameters()))
    ppo.round()
    assert not all(torch.equal(a, b) for a, b in zip(start, actor.parameters()))
    assert all(torch.equal(a, b) for a, b in zip(start, ppo.original.parameters()))


def test_practice_on_the_drone_saves_a_student_that_can_fly(tmp_path):
    from policies.student import Student
    from training.rl import practice
    MemoryStudent().save(tmp_path / "before.pt")
    history = practice(tmp_path / "before.pt", tmp_path / "out", rounds=2, count=4, workers=2, save_every=1,
                       steps=16, critic_only_rounds=1, device="cpu")
    assert len(history) == 2 and history[0]["updates"] == 0 and history[1]["updates"] > 0
    after = Student.load(tmp_path / "out" / "round_0002.pt")
    env = ObstacleRoomEnv()
    obs, _ = env.reset(seed=1000)
    assert after.act(obs).shape == (5,)
    env.close()


def test_simulator_processes_do_not_load_pytorch():
    import subprocess
    import sys
    code = "import sys, training.rl; sys.exit('torch' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0

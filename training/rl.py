"""RL on the drone: start from the DAgger student and let it practice with PPO.

Run from the repo root:  python -m training.rl --rounds 600
Then score it with:      python -m eval.fly student --weights runs/rl/round_0600.pt
"""
import argparse
import time
from pathlib import Path

from envs.obstacle_room import ObstacleRoomEnv
from training.simulators import Simulators

# PyTorch is imported inside practice(), not here. Every simulator process loads this file, and 16 copies of
# PyTorch filled the G14's memory.

FIRST_PRACTICE_SEED = 1_000_000                   # far from every room used for recording or scoring


def practice_room(seed):
    """Shorter time limit than the real test (25 s), and every step costs a little, so hovering loses."""
    return ObstacleRoomEnv(seed=seed, max_steps=600, time_cost=0.01)


def practice(student, out, rounds, count=64, workers=16, save_every=100, seed=0, device="cuda", **settings):
    """Saves the student every few rounds. Returns the numbers from every round."""
    import torch
    from policies.student import Student
    from training.ppo import PPO, Critic, Explorer

    torch.manual_seed(seed)
    settings = {"steps": 128, "discount": 0.995, "critic_only_rounds": 10, "hold": 0.5, "hold_rounds": 200,
                "point_size": 0.1, "student_lr": 2e-5, **settings}
    sims = Simulators(practice_room, count, workers, FIRST_PRACTICE_SEED + seed * 1000)
    see = practice_room(0)
    see.reset()
    ppo = PPO(Explorer(Student.load(student)), Critic(len(see.truth())), sims, device=device, **settings)
    see.close()
    Path(out).mkdir(parents=True, exist_ok=True)
    history, began = [], time.time()
    for n in range(1, rounds + 1):
        report = ppo.round()
        history.append(report)
        flights = sum(report.get(key, 0) for key in ("success", "collision", "timeout"))
        print(f"round {n:4d}  steps {n * count * settings['steps']:>9,}  {time.time() - began:5.0f} s  "
              f"arrived {report.get('success', 0)}/{flights}  crashed {report.get('collision', 0)}  "
              f"stuck {report.get('timeout', 0)}  points/step {report['reward']:.4f}  "
              f"critic {report['critic_accuracy']:.2f}  drift {report['drift']:.4f}  "
              f"from original {report['from_original']:.3f}  noise {ppo.actor.log_noise.exp().mean().item():.3f}  "
              f"updates {report['updates']}", flush=True)
        if n % save_every == 0 or n == rounds:
            ppo.actor.student.save(Path(out) / f"round_{n:04d}.pt")
    sims.close()
    return history


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", default="runs/dagger_memory/round_3.pt")
    ap.add_argument("--out", default="runs/rl")
    ap.add_argument("--rounds", type=int, default=600, help="8,192 steps each with the usual 64 simulators")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    from training.flights import best_device
    practice(a.student, a.out, a.rounds, seed=a.seed, device=best_device())

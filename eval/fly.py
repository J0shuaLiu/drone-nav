"""Flight test: put a pilot in control and count how often it reaches the goal.

  student   the trained network, using only what the drone senses
  beeline   turns toward the goal and flies straight at it, ignoring the camera
  expert    A*, which knows where every obstacle is

Try ideas on the practice rooms. Save the test rooms (0 to 199) for the final score.
Run from the repo root:  python -m eval.fly student --rooms practice
"""
import argparse
from collections import Counter
from functools import partial
from multiprocessing import get_context

import numpy as np

from envs.obstacle_room import ObstacleRoomEnv
from experts.astar import AStarExpert
from training.recorder import TEST_ROOMS

PRACTICE_ROOMS = range(200, 600)


def beeline(obs):
    forward, left, _ = obs["goal"]
    off_center = np.arctan2(left, forward)
    speed = np.clip(2 * (1 - abs(off_center) / (np.pi / 4)), 0, 1)       # same turning rule as the expert
    return np.array([forward, left, 0, 2 * speed - 1, np.clip(4 * off_center / (np.pi / 2), -1, 1)])


def _fly_batch(rooms, pilot, weights):
    env = ObstacleRoomEnv()
    reset = lambda: None
    if pilot == "expert":
        expert = AStarExpert(env)
        reset, act = expert.reset, lambda obs: expert.act(env._drone_pose()[0], env.goal)
    elif pilot == "beeline":
        act = beeline
    else:
        import torch
        from policies.student import Student
        torch.set_num_threads(1)                            # the simulators already fill the cores
        student = Student.load(weights)
        reset, act = student.reset, student.act
    results = {}
    for room in rooms:
        obs, _ = env.reset(seed=room)
        reset()
        done = False
        while not done:
            obs, _, terminated, truncated, info = env.step(act(obs))
            done = terminated or truncated
        results[room] = info["result"], env.t
    env.close()
    return results


def fly_rooms(pilot, rooms, weights=None, workers=4):
    """Returns {room: (result, steps)}."""
    rooms = list(rooms)
    results = {}
    with get_context("spawn").Pool(workers) as pool:
        fly = partial(_fly_batch, pilot=pilot, weights=weights)
        for batch in pool.imap_unordered(fly, [rooms[i::workers] for i in range(workers)]):
            results.update(batch)
    return dict(sorted(results.items()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("pilot", choices=["student", "beeline", "expert"])
    ap.add_argument("--rooms", choices=["practice", "test"], default="practice")
    ap.add_argument("--weights", default="runs/memory/student.pt")
    ap.add_argument("--workers", type=int, default=4, help="simulators to run at once")
    a = ap.parse_args()
    results = fly_rooms(a.pilot, PRACTICE_ROOMS if a.rooms == "practice" else TEST_ROOMS, a.weights, a.workers)
    counts = Counter(result for result, _ in results.values())
    steps = [t for result, t in results.values() if result == "success"]
    print(f"{a.pilot} on {a.rooms} rooms: {counts['success']}/{len(results)} reached the goal, "
          f"{counts['collision']} crashed, {counts['timeout']} timed out, "
          f"median {np.median(steps) if steps else float('nan'):.0f} steps when it arrived")

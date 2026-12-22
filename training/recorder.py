"""Flight recorder: saves what the drone sees at every step, with what the expert would do there.

Normally the expert flies, and only flights that reach the goal are kept. For DAgger the student flies
and the expert just writes down its answers. Those flights are always kept, crashes included.
Each flight becomes one file, named after its room.

Run from the repo root:  python -m training.recorder --n 300
"""
import argparse
from collections import Counter
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from envs.obstacle_room import ObstacleRoomEnv
from experts.astar import AStarExpert, NoRoute

TEST_ROOMS = range(200)                           # never train on these, they grade the student
FIRST_TRAINING_ROOM = 1000


def record_room(env, expert, room, folder, student=None):
    """Fly one room and save it. Returns success, collision, timeout, or no route if a student gets
    somewhere the expert can't find a way out of. That flight is saved up to there.
    """
    steps = {"depth": [], "state": [], "goal": [], "action": []}
    obs, _ = env.reset(seed=room)
    expert.reset()
    if student:
        student.reset()
    done = False
    while not done:
        try:
            action = expert.act(env._drone_pose()[0], env.goal)
        except NoRoute:
            info = {"result": "no route"}
            break
        for key in obs:
            steps[key].append(obs[key])           # saved before moving: this view led to this action
        steps["action"].append(action)
        obs, _, terminated, truncated, info = env.step(student.act(obs) if student else action)
        done = terminated or truncated

    if student or info["result"] == "success":
        flight = {key: np.array(rows, np.float32) for key, rows in steps.items()}
        flight["depth"] = flight["depth"].astype(np.float16)     # half the size, still within 4 mm
        np.savez_compressed(Path(folder) / f"room_{room:06d}.npz", **flight)
    return info["result"]


def _record_batch(rooms, folder, weights):
    """What each worker process does: one simulator, many rooms."""
    env = ObstacleRoomEnv()
    expert = AStarExpert(env)
    student = None
    if weights:
        import torch                              # only needed when a student flies
        from policies.student import Student
        torch.set_num_threads(1)                  # the simulators already fill the cores
        student = Student.load(weights)
    results = {room: record_room(env, expert, room, folder, student) for room in rooms}
    env.close()
    return results


def record(rooms, folder, workers=4, weights=None):
    """Record many rooms, split across several simulators at once. Returns {room: result}.

    Give the weights of a student to let it fly while the expert labels.
    """
    rooms = list(rooms)
    reserved = [room for room in rooms if room in TEST_ROOMS]
    if reserved:
        raise ValueError(f"rooms {reserved} are kept for testing the student")
    Path(folder).mkdir(parents=True, exist_ok=True)
    batches = [rooms[i::workers] for i in range(workers)]
    results = {}
    with get_context("spawn").Pool(workers) as pool:
        for batch in pool.imap_unordered(partial(_record_batch, folder=folder, weights=weights), batches):
            results.update(batch)
    return dict(sorted(results.items()))


def load_flights(*folders):
    """Every saved step from these folders in one dict of arrays, plus which room each step came from."""
    files = [file for folder in folders for file in sorted(Path(folder).glob("room_*.npz"))]
    if not files:
        raise FileNotFoundError(f"no recorded flights in {[str(folder) for folder in folders]}")
    flights = []
    for file in files:
        with np.load(file) as saved:
            flight = dict(saved)
        flight["room"] = np.full(len(flight["action"]), int(file.stem.split("_")[1]))
        flights.append(flight)
    return {key: np.concatenate([flight[key] for flight in flights]) for key in flights[0]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300, help="how many rooms")
    ap.add_argument("--first", type=int, default=FIRST_TRAINING_ROOM, help="first room number")
    ap.add_argument("--out", default="data/expert")
    ap.add_argument("--workers", type=int, default=4, help="simulators to run at once")
    a = ap.parse_args()
    results = record(range(a.first, a.first + a.n), a.out, a.workers)
    print("results", dict(Counter(results.values())))
    print("failed rooms", [room for room, result in results.items() if result != "success"])
    data = load_flights(a.out)
    print(f"{a.out} now holds {len(data['action']):,} steps from {len(set(data['room']))} rooms")

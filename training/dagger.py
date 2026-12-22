"""DAgger: the student flies, the expert labels every step, the labels join the dataset, retrain, repeat.

Run from the repo root:  python -m training.dagger
"""
import argparse
from collections import Counter
from pathlib import Path

from training.flights import best_device, train
from training.recorder import load_flights, record


def dagger(student, start_data, data, runs, rounds=3, rooms=200, first_room=2000, workers=8,
           epochs=30, device="cuda", seed=0):
    """Each round flies rooms it hasn't used before. Saves round_1.pt, round_2.pt and so on in `runs`."""
    folders = [Path(folder) for folder in start_data]
    Path(runs).mkdir(parents=True, exist_ok=True)
    for n in range(1, rounds + 1):
        first = first_room + (n - 1) * rooms
        folders.append(Path(data) / f"round_{n}")
        results = record(range(first, first + rooms), folders[-1], workers, weights=student)
        flights = load_flights(*folders)
        print(f"round {n}: student flew {dict(Counter(results.values()))}, "
              f"dataset is now {len(flights['action']):,} steps", flush=True)
        trained, history = train(flights, epochs=epochs, device=device, seed=seed)
        student = Path(runs) / f"round_{n}.pt"
        trained.save(student)
        print(f"round {n}: validation error {history[-1]['validation']:.4f}, saved {student}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", default="runs/memory/student.pt", help="who flies the first round")
    ap.add_argument("--start-data", nargs="+", default=["data/expert"], help="flights to begin with")
    ap.add_argument("--data", default="data/dagger")
    ap.add_argument("--runs", default="runs/dagger")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--rooms", type=int, default=200, help="new rooms per round")
    ap.add_argument("--first-room", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    dagger(a.student, a.start_data, a.data, a.runs, a.rounds, a.rooms, a.first_room, a.workers,
           device=best_device(), seed=a.seed)

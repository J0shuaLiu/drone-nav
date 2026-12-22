"""Training for the student with memory: it sees each flight in order, from takeoff.

Shuffled single steps would teach it nothing about remembering. So a batch is a group of whole flights,
walked through 64 steps at a time, with the memory carried from one piece to the next as in real flying.

Run from the repo root:  python -m training.flights --data data/expert
"""
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from policies.student import MemoryStudent
from training.clone import INPUTS, split_by_room
from training.recorder import load_flights

PIECE = 64                                        # steps between weight updates


def flight_batches(room, use, size, longest, shuffle):
    """Yields (steps, real): row by row, where each flight's steps are in the data, and which are padding.

    Only rooms marked in `use` are included. Flights are cut at `longest` steps: past that the drone is
    almost always stuck, and hundreds of copies of the same picture would drown out everything else.
    """
    starts = np.flatnonzero(np.r_[True, room[1:] != room[:-1]])
    ends = np.r_[starts[1:], len(room)]
    flights = [np.arange(a, min(b, a + longest)) for a, b in zip(starts, ends) if use[a]]
    order = shuffle.permutation(len(flights))
    for i in range(0, len(order), size):
        group = [flights[j] for j in order[i:i + size]]
        steps = np.zeros((len(group), max(map(len, group))), np.int64)
        real = np.zeros(steps.shape, bool)
        for row, flight in enumerate(group):
            steps[row, :len(flight)], real[row, :len(flight)] = flight, True
        yield steps, real


def train(data, epochs=30, flights_per_batch=32, lr=1e-3, longest=500, validation_share=0.1,
          device="cuda", seed=0, log=False, make_student=MemoryStudent):
    """Returns the student with its final weights, and its errors after every epoch."""
    torch.manual_seed(seed)
    shuffle = np.random.default_rng(seed)
    training, validation = split_by_room(data["room"], validation_share, seed)
    tensors = {key: torch.from_numpy(data[key]).to(device) for key in (*INPUTS, "action")}
    student = make_student().to(device)
    optimizer = torch.optim.Adam(student.parameters(), lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)

    def pieces(use):
        """Walk through the flights, giving the student's output, the expert's answer and the real steps."""
        for steps, real in flight_batches(data["room"], use, flights_per_batch, longest, shuffle):
            steps, real = torch.as_tensor(steps, device=device), torch.as_tensor(real, device=device)
            remembered = None
            for s, r in zip(steps.split(PIECE, 1), real.split(PIECE, 1)):
                output, remembered = student(*(tensors[key][s].float() for key in INPUTS), remembered)
                remembered = remembered.detach()          # keep the memory, but learn within this piece
                yield output, tensors["action"][s], r

    average = tensors["action"][torch.as_tensor(training, device=device)].mean(0)
    history = []
    for epoch in range(epochs):
        for output, answer, real in pieces(training):
            movement = ((output[..., :4] - answer[..., :4]) ** 2).mean(-1)
            nearest = (answer[..., 4:] - student.turn_choices).abs().argmin(-1)
            turn = F.cross_entropy(output[..., 4:].flatten(0, 1), nearest.flatten(), reduction="none")
            loss = ((movement + 0.1 * turn.view_as(movement)) * real).sum() / real.numel()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            optimizer.step()
        schedule.step()
        with torch.no_grad():
            error = lazy = count = 0.0
            for output, answer, real in pieces(validation):
                error += (((student.to_action(output) - answer) ** 2).mean(-1) * real).sum()
                lazy += (((average - answer) ** 2).mean(-1) * real).sum()
                count += real.sum()
        history.append({"validation": float(error / count), "always_average": float(lazy / count)})
        if log:
            print(f"epoch {epoch + 1:2d}  " + "  ".join(f"{k} {v:.4f}" for k, v in history[-1].items()),
                  flush=True)
    return student.cpu().eval(), history


def best_device():
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", default=["data/expert"], help="one or more folders of flights")
    ap.add_argument("--out", default="runs/memory/student.pt")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    student, _ = train(load_flights(*a.data), epochs=a.epochs, seed=a.seed, device=best_device(), log=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    student.save(a.out)
    print("saved", a.out)

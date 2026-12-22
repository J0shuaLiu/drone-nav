"""Behavior cloning: train the student to give the expert's action for each recorded observation.

Run from the repo root:  python -m training.clone
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from policies.student import Student
from training.recorder import load_flights

INPUTS = ("depth", "state", "goal")


def split_by_room(room, share, seed=0):
    """Hold out whole rooms. Neighboring steps look alike, so splitting by step would be cheating."""
    rooms = np.unique(room)
    held_out = np.random.default_rng(seed).choice(rooms, max(1, round(share * len(rooms))), replace=False)
    validation = np.isin(room, held_out)
    return ~validation, validation


def train(data, epochs=20, batch=256, lr=1e-3, validation_share=0.1, device="mps", seed=0, log=False):
    """Returns the student and its errors after every epoch (mean squared).

    The learning rate shrinks to almost nothing by the last epoch, and we keep those final weights.
    Don't pick the epoch with the lowest validation error: mid-training weights can look just as good
    on saved flights and fly far worse.
    """
    torch.manual_seed(seed)
    shuffle = np.random.default_rng(seed)
    training, validation = (np.flatnonzero(m) for m in split_by_room(data["room"], validation_share, seed))
    tensors = {key: torch.from_numpy(data[key]).to(device) for key in (*INPUTS, "action")}

    def predict(steps):
        return student(*(tensors[key][steps].float() for key in INPUTS))

    @torch.no_grad()
    def errors(steps):
        chunks = [((predict(s) - tensors["action"][s]) ** 2).mean(1).cpu()
                  for s in torch.as_tensor(steps, device=device).split(1024)]
        return torch.cat(chunks).numpy()

    # The laziest possible student gives the expert's average action every time. We have to beat it.
    average = data["action"][training].mean(0)
    lazy = ((data["action"][validation] - average) ** 2).mean(1)
    turning = np.abs(data["action"][validation][:, 4]) > 0.05

    student = Student().to(device)
    optimizer = torch.optim.Adam(student.parameters(), lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    history = []
    for epoch in range(epochs):
        total = 0.0
        for steps in torch.as_tensor(shuffle.permutation(training), device=device).split(batch):
            loss = ((predict(steps) - tensors["action"][steps]) ** 2).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(steps)
        schedule.step()
        error = errors(validation)
        history.append({"training": float(total) / len(training), "validation": float(error.mean()),
                        "validation_turning": float(error[turning].mean()) if turning.any() else 0.0,
                        "always_average": float(lazy.mean()),
                        "always_average_turning": float(lazy[turning].mean()) if turning.any() else 0.0})
        if log:
            print(f"epoch {epoch + 1:2d}  " + "  ".join(f"{k} {v:.4f}" for k, v in history[-1].items()),
                  flush=True)
    return student.cpu().eval(), history


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/expert")
    ap.add_argument("--out", default="runs/clone/student.pt")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    student, _ = train(load_flights(a.data), epochs=a.epochs, seed=a.seed, device=device, log=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    student.save(a.out)
    print("saved", a.out)

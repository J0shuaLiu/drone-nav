"""The student: a small network that turns what the drone senses into an action.

The picture goes through convolution layers, which look for shapes such as pillar edges and gaps.
The result is joined with the drone's motion and the goal direction, and a few more layers decide.

Student judges every moment on its own. MemoryStudent also remembers the flight so far.
"""
import numpy as np
import torch
from torch import nn


def remember(memory, now, remembered, starts):
    """Run a GRU along each row, wiping its memory wherever `starts` is True."""
    if starts is None:
        return memory(now, remembered)
    if remembered is None:
        remembered = now.new_zeros(1, len(now), memory.hidden_size)
    cuts = sorted({0, now.shape[1], *starts.any(0).nonzero().flatten().tolist()})
    pieces = []
    for a, b in zip(cuts, cuts[1:]):
        remembered = remembered * ~starts[None, :, a, None]
        piece, remembered = memory(now[:, a:b], remembered)
        pieces.append(piece)
    return torch.cat(pieces, dim=1), remembered


class Student(nn.Module):
    def __init__(self):
        super().__init__()
        self.eyes = nn.Sequential(                          # 1 x 64 x 64 picture
            nn.Conv2d(1, 32, 5, stride=2, padding=2), nn.ReLU(),     # 32 x 32 x 32
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),    # 64 x 16 x 16
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.ReLU(),    # 64 x 8 x 8
            nn.Flatten(), nn.Linear(64 * 8 * 8, 256), nn.ReLU())
        self.brain = nn.Sequential(
            nn.Linear(256 + 6 + 3, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, 5))
        # Rough sizes of each input, so they all reach the network at a similar scale.
        # state: velocity (m/s) x3, roll, pitch (radians), turn rate (radians/s).  goal: meters.
        self.register_buffer("state_scale", torch.tensor([0.5, 0.5, 0.5, 0.2, 0.2, 1.5]))
        self.register_buffer("goal_scale", torch.tensor(5.0))

    def forward(self, depth, state, goal):
        seen = self.eyes(depth[:, None])
        return self.brain(torch.cat([seen, state / self.state_scale, goal / self.goal_scale], dim=1))

    def reset(self):
        """Call at the start of every flight. There's nothing to forget here, but MemoryStudent needs it."""

    def _batch_of_one(self, obs):
        device = self.goal_scale.device
        return [torch.as_tensor(np.asarray(obs[key], np.float32), device=device)[None]
                for key in ("depth", "state", "goal")]

    @torch.no_grad()
    def act(self, obs):
        """One observation from the environment in, one action out."""
        return self(*self._batch_of_one(obs))[0].clamp(-1, 1).cpu().numpy()

    def save(self, path):
        torch.save(self.state_dict(), path)

    @staticmethod
    def load(path):
        """Works for both kinds of student."""
        weights = torch.load(path, map_location="cpu", weights_only=True)
        student = MemoryStudent() if any(name.startswith("memory.") for name in weights) else Student()
        student.load_state_dict(weights)
        return student.eval()


class MemoryStudent(Student):
    """A student that carries a memory of 256 numbers from each step to the next (a GRU layer).

    It also picks its turn from a list, hard right to hard left, by scoring each choice. Predicting one
    number made it average "left" and "right" into "don't turn", and it hovered in front of obstacles.
    """

    def __init__(self):
        super().__init__()
        self.register_buffer("turn_choices", torch.linspace(-1, 1, 11))
        self.senses = nn.Sequential(nn.Linear(256 + 6 + 3, 256), nn.ReLU())
        self.memory = nn.GRU(256, 256, batch_first=True)
        self.brain = nn.Sequential(nn.Linear(256, 256), nn.ReLU(),
                                   nn.Linear(256, 4 + len(self.turn_choices)))
        self.reset()

    def reset(self):
        self.remembered = None

    def forward(self, depth, state, goal, remembered=None, starts=None):
        """Inputs are flights x steps x ... Returns forward, left, up, speed and a score per turn choice.

        `starts` marks steps (flights x steps) where a new flight begins, so the memory is wiped there.
        """
        flights, steps = depth.shape[:2]
        seen = self.eyes(depth.flatten(0, 1)[:, None]).unflatten(0, (flights, steps))
        now = self.senses(torch.cat([seen, state / self.state_scale, goal / self.goal_scale], dim=-1))
        with_past, remembered = remember(self.memory, now, remembered, starts)
        return self.brain(with_past), remembered

    def to_action(self, output):
        turn = self.turn_choices[output[..., 4:].argmax(-1)]
        return torch.cat([output[..., :4], turn[..., None]], dim=-1)

    @torch.no_grad()
    def act(self, obs):
        one_step = [value[None] for value in self._batch_of_one(obs)]
        output, self.remembered = self(*one_step, self.remembered)
        return self.to_action(output)[0, 0].clamp(-1, 1).cpu().numpy()

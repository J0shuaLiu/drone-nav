"""The student: a small network that turns what the drone senses into an action.

The picture goes through convolution layers, which look for shapes such as pillar edges and gaps.
The result is joined with the drone's motion and the goal direction, and a few more layers decide.
"""
import numpy as np
import torch
from torch import nn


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

    @torch.no_grad()
    def act(self, obs):
        """One observation from the environment in, one action out."""
        device = self.goal_scale.device
        batch = [torch.as_tensor(np.asarray(obs[key], np.float32), device=device)[None]
                 for key in ("depth", "state", "goal")]
        return self(*batch)[0].clamp(-1, 1).cpu().numpy()

    def save(self, path):
        torch.save(self.state_dict(), path)

    @classmethod
    def load(cls, path):
        student = cls()
        student.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        return student.eval()

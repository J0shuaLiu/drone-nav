"""Is our PPO correct? Race it against Stable-Baselines3 on cart-pole, where 500 is a perfect score.

The second problem hides the cart's and pole's speeds, so it can only be solved with memory.
Run from the repo root:  python -m scripts.check_ppo
"""
import argparse

import gymnasium as gym
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical, kl_divergence

from policies.student import remember
from training.ppo import PPO, Critic


class ToyActor(nn.Module):
    """The smallest thing our PPO can train: a little memory, and a pick between a few choices."""

    def __init__(self, senses, choices):
        super().__init__()
        self.senses = nn.Sequential(nn.Linear(senses, 64), nn.Tanh())
        self.memory = nn.GRU(64, 64, batch_first=True)
        self.brain = nn.Linear(64, choices)

    def forward(self, obs, remembered, starts):
        now, remembered = remember(self.memory, self.senses(obs["seen"]), remembered, starts)
        return self.brain(now), remembered

    def sample(self, output):
        return Categorical(logits=output).sample()

    def log_prob(self, output, action):
        return Categorical(logits=output).log_prob(action)

    def entropy(self, output):
        return Categorical(logits=output).entropy()

    def difference(self, before, now):
        return kl_divergence(Categorical(logits=before), Categorical(logits=now))

    def to_command(self, action):
        return action


class RememberTheSign:
    """See +1 or -1 on the first of 4 steps, then nothing. Repeat it at the last step to win a point."""

    def __init__(self, count, seed=0):
        self.count, self.rng = count, np.random.default_rng(seed)

    def reset(self):
        self.t, self.sign = 0, self.rng.integers(0, 2, self.count)
        return self._look()

    def _look(self):
        seen = (self.sign * 2 - 1) * (self.t == 0)
        truth = np.stack([self.sign, np.full(self.count, self.t / 3), seen], 1)
        return {"seen": seen[:, None].astype(np.float32), "truth": truth.astype(np.float32)}

    def step(self, commands):
        last = self.t == 3
        reward = ((commands == self.sign) & last).astype(np.float32)
        obs = self.reset() if last else self._next()
        return obs, reward, np.full(self.count, last), []

    def _next(self):
        self.t += 1
        return self._look()


class CartPoles:
    def __init__(self, count, hide_speeds, seed=0):
        self.count, self.see = count, [0, 2] if hide_speeds else [0, 1, 2, 3]
        self.envs = [gym.make("CartPole-v1") for _ in range(count)]
        self.seed, self.scores = seed, []

    def reset(self):
        self.now = np.array([env.reset(seed=self.seed + i)[0] for i, env in enumerate(self.envs)])
        self.length = np.zeros(self.count)
        return self._look()

    def _look(self):
        truth = np.column_stack([self.now, self.length / 500]).astype(np.float32)
        return {"seen": self.now[:, self.see].astype(np.float32), "truth": truth}

    def step(self, commands):
        ended = np.zeros(self.count, bool)
        self.length += 1
        for i, env in enumerate(self.envs):
            self.now[i], _, terminated, truncated, _ = env.step(int(commands[i]))
            if terminated or truncated:
                self.scores.append(self.length[i])
                self.now[i], self.length[i], ended[i] = env.reset()[0], 0, True
        return self._look(), np.full(self.count, 0.05, np.float32), ended, []


def ours(hide_speeds, budget, seed):
    torch.manual_seed(seed)
    sims = CartPoles(8, hide_speeds, seed * 1000)
    ppo = PPO(ToyActor(len(sims.see), 2), Critic(5), sims, steps=128, passes=10, student_lr=1e-3,
              critic_lr=1e-3, max_drift=0.05, device="cpu")
    while ppo.rounds * 8 * 128 < budget:
        ppo.round()
    return np.mean(sims.scores[-20:])


def library(budget, seed):
    from stable_baselines3 import PPO as LibraryPPO
    from stable_baselines3.common.env_util import make_vec_env
    model = LibraryPPO("MlpPolicy", make_vec_env("CartPole-v1", 8, seed=seed * 1000), n_steps=128, batch_size=256,
                       n_epochs=10, learning_rate=1e-3, seed=seed, device="cpu")
    model.learn(budget)
    return np.mean([episode["l"] for episode in list(model.ep_info_buffer)[-20:]])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("who", choices=["ours", "ours_hidden", "library"])
    ap.add_argument("--budget", type=int, default=100_000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.set_num_threads(1)
    score = library(a.budget, a.seed) if a.who == "library" else ours(a.who == "ours_hidden", a.budget, a.seed)
    print(f"{a.who} seed {a.seed}: last 20 games averaged {score:.0f} of 500")

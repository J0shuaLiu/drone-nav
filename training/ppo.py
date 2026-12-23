"""PPO: the student practices, and moves that beat the critic's expectation become more likely.

One round:
  1. Fly      every simulator flies for a while, with some randomness in the moves
  2. Compare  advantage = what a move led to, minus what the critic expected
  3. Adjust   good moves become more likely and bad ones less, but only by a limited amount
  4. Critic   it learns from what really happened, so its next expectations are better

Everything is stored as simulators x steps.
"""
import copy
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Categorical, Normal


def advantages(rewards, expected, ended, after, discount, smoothing):
    """How much better each move turned out than the critic expected.

    `after` is what the critic expects from here on, for flights still in the air when recording stopped.
    `smoothing` near 1 trusts what really happened, near 0 trusts the critic. This is known as GAE.
    """
    result = torch.zeros_like(rewards)
    next_expected, running = after, torch.zeros_like(after)
    for t in reversed(range(rewards.shape[1])):
        goes_on = (~ended[:, t]).float()                  # nothing counts across the end of a flight
        surprise = rewards[:, t] + discount * next_expected * goes_on - expected[:, t]
        running = surprise + discount * smoothing * goes_on * running
        result[:, t] = running
        next_expected = expected[:, t]
    return result


class Critic(nn.Module):
    """Guesses how many points the rest of the flight will bring. Only used in training."""

    def __init__(self, inputs):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(inputs, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(),
                                    nn.Linear(256, 1))

    def forward(self, truth):
        return self.layers(truth)[..., 0]


class Explorer(nn.Module):
    """A MemoryStudent that sometimes tries something a little different from what it would normally do.

    An action here is forward, left, up, speed, and the number of the chosen turn.
    """

    def __init__(self, student, noise=0.1):
        super().__init__()
        self.student = student
        self.log_noise = nn.Parameter(torch.full((4,), float(np.log(noise))))

    def forward(self, obs, remembered, starts):
        return self.student(obs["depth"].float(), obs["state"], obs["goal"], remembered, starts)

    def _choices(self, output):
        return Normal(output[..., :4], self.log_noise.exp()), Categorical(logits=output[..., 4:])

    def sample(self, output):
        move, turn = self._choices(output)
        return torch.cat([move.sample(), turn.sample()[..., None]], dim=-1)

    def log_prob(self, output, action):
        move, turn = self._choices(output)
        return move.log_prob(action[..., :4]).sum(-1) + turn.log_prob(action[..., 4])

    def entropy(self, output):
        move, turn = self._choices(output)
        return move.entropy().sum(-1) + turn.entropy()

    def difference(self, before, now):
        """How far the behavior has moved from `before` (KL divergence). 0 means identical."""
        (move_0, turn_0), (move_1, turn_1) = self._choices(before), self._choices(now)
        moved = ((move_0.mean - move_1.mean) ** 2 / (2 * move_1.variance.detach())).sum(-1)
        return moved + torch.distributions.kl_divergence(turn_0, turn_1)

    def to_command(self, action):
        return torch.cat([action[..., :4], self.student.turn_choices[action[..., 4].long()][..., None]], dim=-1)


class PPO:
    def __init__(self, actor, critic, sims, steps=128, passes=4, groups=4, limit=0.2, discount=0.99,
                 smoothing=0.95, student_lr=1e-4, critic_lr=5e-4, curiosity=0.0, max_drift=0.02,
                 critic_only_rounds=0, hold=0.0, hold_rounds=0, point_size=1.0, device="cuda"):
        """limit: how far a move's probability may shift per round, 0.2 is 20%.
        curiosity: reward for staying random.  max_drift: stop a round early if behavior shifts this much.
        critic_only_rounds: rounds where only the critic learns, because a new critic gives bad advice.
        hold: how strongly to stay near the original student, fading to nothing over hold_rounds.
        point_size: rewards are multiplied by this, so the critic works with small numbers.
        """
        self.actor, self.critic, self.sims = actor.to(device), critic.to(device), sims
        self.actor.train()                                # NVIDIA's GRU can't learn outside training mode
        self.original = copy.deepcopy(self.actor).requires_grad_(False)
        for layer in self.original.modules():
            if isinstance(layer, nn.GRU):
                layer.flatten_parameters()                # copying scatters its weights in memory
        self.steps, self.passes, self.groups, self.limit = steps, passes, groups, limit
        self.discount, self.smoothing, self.curiosity, self.max_drift = discount, smoothing, curiosity, max_drift
        self.critic_only_rounds, self.hold, self.hold_rounds = critic_only_rounds, hold, hold_rounds
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), student_lr, eps=1e-5)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), critic_lr, eps=1e-5)
        self.device, self.rounds, self.point_size = device, 0, point_size
        self.obs = self._tensors(sims.reset())
        self.starts = torch.ones(sims.count, dtype=torch.bool, device=device)
        self.remembered = self.original_remembered = None

    def _tensors(self, obs):
        return {key: torch.as_tensor(value, device=self.device) for key, value in obs.items()}

    def round(self):
        """Fly, then learn from it. Returns numbers worth watching."""
        flown, report = self._fly()
        report.update(self._learn(flown))
        self.rounds += 1
        return report

    @torch.no_grad()
    def _fly(self):
        rows, results, memory_at_start = [], Counter(), self.remembered
        for _ in range(self.steps):
            one_step = {key: value[:, None] for key, value in self.obs.items()}
            starts = self.starts[:, None]
            output, self.remembered = self.actor(one_step, self.remembered, starts)
            original, self.original_remembered = self.original(one_step, self.original_remembered, starts)
            action = self.actor.sample(output)
            obs, reward, ended, finished = self.sims.step(self.actor.to_command(action)[:, 0].cpu().numpy())
            rows.append({"obs": self.obs, "starts": self.starts, "action": action[:, 0], "original": original[:, 0],
                         "log_prob": self.actor.log_prob(output, action)[:, 0],
                         "expected": self.critic(self.obs["truth"]),
                         "reward": torch.as_tensor(reward, device=self.device) * self.point_size,
                         "ended": torch.as_tensor(ended, device=self.device)})
            self.obs, self.starts = self._tensors(obs), rows[-1]["ended"]
            results.update(finished)

        flown = {key: torch.stack([row[key] for row in rows], 1) for key in rows[0] if key != "obs"}
        flown["obs"] = {key: torch.stack([row["obs"][key] for row in rows], 1) for key in self.obs}
        flown["advantage"] = advantages(flown["reward"], flown["expected"], flown["ended"],
                                        self.critic(self.obs["truth"]), self.discount, self.smoothing)
        flown["target"] = flown["advantage"] + flown["expected"]
        flown["memory"] = memory_at_start
        missed = (flown["target"] - flown["expected"]).var() / flown["target"].var().clamp(min=1e-8)
        return flown, {"reward": float(flown["reward"].mean()) / self.point_size, "critic_accuracy": float(1 - missed), **results}

    def _learn(self, flown):
        student_learns = self.rounds >= self.critic_only_rounds
        learning_rounds = self.rounds - self.critic_only_rounds
        hold = self.hold * max(0.0, 1 - learning_rounds / self.hold_rounds) if self.hold_rounds else 0.0
        advantage = (flown["advantage"] - flown["advantage"].mean()) / (flown["advantage"].std() + 1e-8)
        drifts, entropies, away = [], [], []
        for _ in range(self.passes):
            # A group is some of the simulators with all their steps, because memory needs steps in order.
            for rows in torch.randperm(self.sims.count, device=self.device).chunk(self.groups):
                obs = {key: value[rows] for key, value in flown["obs"].items()}
                critic_loss = F.mse_loss(self.critic(obs["truth"]), flown["target"][rows])
                self._update(self.critic, self.critic_optimizer, critic_loss)
                if not student_learns:
                    continue
                memory = None if flown["memory"] is None else flown["memory"][:, rows].contiguous()
                output, _ = self.actor(obs, memory, flown["starts"][rows])
                change = self.actor.log_prob(output, flown["action"][rows]) - flown["log_prob"][rows]
                ratio = change.exp()                      # 1.2 means this move is now 20% more likely
                drift = float((ratio - 1 - change).mean().detach())
                drifts.append(drift)
                if drift > 1.5 * self.max_drift:
                    student_learns = False                # far enough for one round
                    continue
                limited = ratio.clamp(1 - self.limit, 1 + self.limit)
                gain = torch.min(ratio * advantage[rows], limited * advantage[rows]).mean()
                entropy = self.actor.entropy(output).mean()
                distance = self.actor.difference(flown["original"][rows], output).mean()
                self._update(self.actor, self.actor_optimizer, hold * distance - gain - self.curiosity * entropy)
                entropies.append(float(entropy.detach()))
                away.append(float(distance.detach()))
        return {"drift": max(drifts, default=0.0), "entropy": float(np.mean(entropies or [0])),
                "from_original": float(np.mean(away or [0])), "updates": len(entropies)}

    @staticmethod
    def _update(network, optimizer, loss):
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(network.parameters(), 0.5)
        optimizer.step()

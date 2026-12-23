"""Many simulators running at once, so RL can collect thousands of steps a second."""
from multiprocessing import get_context

import numpy as np


def _worker(pipe, make_env, seeds):
    envs = [make_env(seed) for seed in seeds]

    def look(env, obs):
        return {**obs, "truth": env.truth()}

    def stack(rows):
        return {key: np.stack([row[key] for row in rows]) for key in rows[0]}

    while (commands := pipe.recv()) is not None:
        if isinstance(commands, str):                     # "reset"
            pipe.send(stack([look(env, env.reset()[0]) for env in envs]))
            continue
        rows, rewards, ended, finished = [], [], [], []
        for env, command in zip(envs, commands):
            obs, reward, terminated, truncated, info = env.step(command)
            if terminated or truncated:
                finished.append(info["result"])
                obs, _ = env.reset()                      # straight into a new random room
            rows.append(look(env, obs))
            rewards.append(reward)
            ended.append(terminated or truncated)
        pipe.send((stack(rows), rewards, ended, finished))
    for env in envs:
        env.close()


class Simulators:
    """Behaves like one environment whose observations, commands and rewards have a row per simulator."""

    def __init__(self, make_env, count, workers, first_seed):
        self.count = count
        self.rows = np.array_split(np.arange(count), workers)
        context, self.pipes, self.processes = get_context("spawn"), [], []
        for rows in self.rows:
            ours, theirs = context.Pipe()
            process = context.Process(target=_worker, args=(theirs, make_env, (first_seed + rows).tolist()),
                                      daemon=True)
            process.start()
            self.pipes.append(ours)
            self.processes.append(process)

    def reset(self):
        for pipe in self.pipes:
            pipe.send("reset")
        return self._join([pipe.recv() for pipe in self.pipes])

    def step(self, commands):
        """Returns observations, rewards, which flights ended, and how the finished ones ended."""
        for pipe, rows in zip(self.pipes, self.rows):
            pipe.send(commands[rows])
        obs, rewards, ended, finished = zip(*(pipe.recv() for pipe in self.pipes))
        return (self._join(obs), np.concatenate(rewards).astype(np.float32), np.concatenate(ended).astype(bool),
                [result for part in finished for result in part])

    def close(self):
        for pipe in self.pipes:
            pipe.send(None)
        for process in self.processes:
            process.join()

    @staticmethod
    def _join(parts):
        return {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}

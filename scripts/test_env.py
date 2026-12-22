"""Smoke test for ObstacleRoomEnv.

Resets several seeded rooms, drifts the drone forward, and saves a grid of
depth images to assets/depth_samples.png so you can see that (a) rooms differ,
(b) the depth camera works, and (c) collisions/successes are detected.

Run from the repo root:  python -m scripts.test_env [--gui] [--seeds 10]
"""
import argparse
import os

import matplotlib
import numpy as np

from envs.obstacle_room import ObstacleRoomEnv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gui", action="store_true", help="show the PyBullet window")
    ap.add_argument("--seeds", type=int, default=10, help="number of rooms to sample")
    ap.add_argument("--steps", type=int, default=40, help="forward steps before snapshot")
    ap.add_argument("--out", default="assets/depth_samples.png")
    args = ap.parse_args()

    if not args.gui:
        matplotlib.use("Agg")           # headless-safe
    import matplotlib.pyplot as plt

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    env = ObstacleRoomEnv(gui=args.gui)

    cols = 5
    rows = int(np.ceil(args.seeds / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows))
    axes = np.atleast_1d(axes).flat

    results = []
    for seed, ax in zip(range(args.seeds), axes):
        obs, _ = env.reset(seed=seed)
        n_obstacles = len(env.obstacle_ids) - 4          # minus the 4 walls
        result, total_reward = "running", 0.0

        for _ in range(args.steps):
            obs, r, term, trunc, info = env.step([1.0, 0.0, 0.0, -0.2, 0.0])  # forward, ~40% speed
            total_reward += r
            if term or trunc:
                result = info.get("result", "ended")
                break

        d = obs["depth"]
        ax.imshow(d, cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"seed {seed} | {n_obstacles} obs | {result}", fontsize=8)
        ax.axis("off")
        results.append((seed, n_obstacles, result, total_reward, float(d.min()), float(d.mean())))

        # sanity checks printed per room
        assert d.shape == (env.img_res, env.img_res), f"bad depth shape {d.shape}"
        assert 0.0 <= d.min() <= d.max() <= 1.0, "depth not normalized to [0,1]"
        assert obs["state"].shape == (6,) and obs["goal"].shape == (3,)

    for ax in list(axes)[args.seeds:]:
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(args.out, dpi=120)
    print(f"\nsaved {args.out}\n")
    print(f"{'seed':>4} {'obstacles':>9} {'result':>10} {'reward':>8} {'min_d':>6} {'mean_d':>7}")
    for seed, n, res, rew, dmin, dmean in results:
        print(f"{seed:>4} {n:>9} {res:>10} {rew:>8.2f} {dmin:>6.2f} {dmean:>7.2f}")

    # one deliberate crash test: fly straight at full speed until something happens
    obs, _ = env.reset(seed=123)
    for t in range(env.max_steps):
        obs, r, term, trunc, info = env.step([1.0, 0.0, 0.0, 1.0, 0.0])
        if term or trunc:
            print(f"\ncrash test: ended after {t+1} steps with result = {info.get('result')}")
            break

    env.close()


if __name__ == "__main__":
    main()
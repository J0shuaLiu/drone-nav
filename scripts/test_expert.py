import argparse
import numpy as np
import pybullet as p
from envs.obstacle_room import ObstacleRoomEnv
from experts.astar import AStarExpert
from experts.potential_field import PotentialFieldExpert

EXPERTS = {"astar": AStarExpert, "potential": PotentialFieldExpert}


def run(seeds, gui=False, expert_name="astar"):
    env = ObstacleRoomEnv(gui=gui)
    expert = EXPERTS[expert_name](env)
    results = {}
    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        expert.reset()
        for t in range(env.max_steps):
            pos, _, _, _ = env._drone_pose()
            action = expert.act(pos, env.goal)
            obs, r, term, trunc, info = env.step(action)
            if term or trunc:
                if info.get("result") == "collision":
                    pos, _, _, vel = env._drone_pose()
                    pts = p.getContactPoints(bodyA=env.aviary.DRONE_IDS[0], physicsClientId=env.client)
                    hit = pts[0][2] if pts else None
                    kind = ("floor" if hit == env.aviary.PLANE_ID else
                            "wall" if hit in env.obstacle_ids[:4] else "obstacle")
                    print(f"   hit {kind}  speed {np.linalg.norm(vel):.2f} m/s  z {pos[2]:.2f}")
                break
        results[seed] = (info.get("result", "timeout"), t + 1)
        print(f"seed {seed:3d}: {results[seed][0]:9s} in {t+1:4d} steps")
    env.close()
    outcomes = [v[0] for v in results.values()]
    print(f"\nsuccess {outcomes.count('success')}/{len(seeds)}  "
          f"collision {outcomes.count('collision')}  timeout {outcomes.count('timeout')}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--gui", action="store_true")
    ap.add_argument("--expert", choices=EXPERTS, default="astar")
    a = ap.parse_args()
    run(range(a.n), gui=a.gui, expert_name=a.expert)

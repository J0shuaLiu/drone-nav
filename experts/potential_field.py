import numpy as np
import pybullet as p


class PotentialFieldExpert:
    """Privileged planner: reads true obstacle geometry from the sim."""

    def __init__(self, env, k_goal=1.0, k_obs=1.0, influence=1.2, safe=0.35,
                 slow_dist=0.8, cruise=0.8, min_speed=0.3, k_alt=1.5, smooth=0.3):
        self.env = env
        self.k_goal, self.k_obs = k_goal, k_obs
        self.influence, self.safe = influence, safe
        self.slow_dist = slow_dist
        self.cruise, self.min_speed = cruise, min_speed
        self.k_alt = k_alt
        self.smooth = smooth            # 0 = no smoothing, 1 = never change direction
        self.prev_dir = None
        self._cache_obstacles()

    def _cache_obstacles(self):
        """Store obstacle geometry. Pillars/boxes become disks inflated by the safety margin."""
        self.obs = []
        for oid in self.env.obstacle_ids:
            pos, _ = p.getBasePositionAndOrientation(oid, physicsClientId=self.env.client)
            aabb_min, aabb_max = p.getAABB(oid, physicsClientId=self.env.client)
            half = (np.array(aabb_max) - np.array(aabb_min)) / 2
            if half[0] > 3 or half[1] > 2:                      # wall
                self.obs.append(("wall", np.array(aabb_min), np.array(aabb_max)))
            else:
                r = float(np.hypot(half[0], half[1])) + self.safe
                self.obs.append(("disk", np.array(pos[:2]), r))

    def reset(self):
        self._cache_obstacles()
        self.prev_dir = None

    def act(self, pos, goal):
        pos2, goal2 = np.asarray(pos[:2]), np.asarray(goal[:2])
        to_goal = goal2 - pos2
        dist_goal = np.linalg.norm(to_goal) + 1e-6
        goal_dir = to_goal / dist_goal
        force = self.k_goal * goal_dir
        nearest = np.inf

        for kind, a, b in self.obs:
            if kind == "disk":
                diff = pos2 - a
                d = np.linalg.norm(diff) - b
            else:
                closest = np.clip(pos2, a[:2], b[:2])
                diff = pos2 - closest
                d = np.linalg.norm(diff) - self.safe
            nearest = min(nearest, d)
            if d < self.influence:
                d_eff = max(d, 0.05)
                n = diff / (np.linalg.norm(diff) + 1e-6)
                force += self.k_obs * (1.0 / d_eff - 1.0 / self.influence) / d_eff**2 * n

        if np.linalg.norm(force) < 0.05:                        # local minimum: slide sideways
            force = np.array([-goal_dir[1], goal_dir[0]])

        direction = force / (np.linalg.norm(force) + 1e-6)
        if self.prev_dir is not None:                           # low-pass filter on heading
            direction = self.smooth * self.prev_dir + (1 - self.smooth) * direction
            direction /= (np.linalg.norm(direction) + 1e-6)
        self.prev_dir = direction

        speed = np.clip(nearest / self.slow_dist, 0, 1) * self.cruise
        speed = max(speed, self.min_speed)
        if dist_goal < 1.0:
            speed = min(speed, self.min_speed + 0.3 * dist_goal)

        dz = np.clip(self.k_alt * (goal[2] - pos[2]), -1.0, 1.0)
        direction = self.env.room_to_drone([direction[0], direction[1], dz])
        return np.array([*direction, 2 * speed - 1, 0.0], dtype=np.float32)     # never turns

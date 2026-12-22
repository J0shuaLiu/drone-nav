import numpy as np
import pybullet as p
import gymnasium as gym
from gymnasium import spaces
from gym_pybullet_drones.envs.VelocityAviary import VelocityAviary
from gym_pybullet_drones.utils.enums import DroneModel, Physics


class ObstacleRoomEnv(gym.Env):
    """Randomized obstacle room with a forward-facing depth camera."""
    metadata = {"render_modes": ["human"]}

    def __init__(self, room_size=(10.0, 6.0), n_obstacles=(6, 14), img_res=64,
                 fov_deg=90.0, max_depth=8.0, max_steps=600, max_speed=1.5,
                 gui=False, seed=None):
        self.room_w, self.room_h = room_size
        self.n_obstacles = n_obstacles
        self.img_res, self.fov, self.max_depth = img_res, fov_deg, max_depth
        self.max_steps = max_steps
        self.gui = gui
        self.rng = np.random.default_rng(seed)

        self.aviary = VelocityAviary(drone_model=DroneModel.CF2X, num_drones=1,
                                     initial_xyzs=np.array([[0, 0, 1.0]]),
                                     physics=Physics.PYB, gui=gui,
                                     pyb_freq=240, ctrl_freq=24)
        self.max_speed = max_speed
        self.aviary.SPEED_LIMIT = max_speed
        self.client = self.aviary.CLIENT
        self.obstacle_ids = []
        self.goal = np.zeros(3)
        self.t = 0
        self.prev_dist = 0.0

        self.observation_space = spaces.Dict({
            "depth": spaces.Box(0, 1, (img_res, img_res), np.float32),
            "state": spaces.Box(-np.inf, np.inf, (6,), np.float32),
            "goal":  spaces.Box(-np.inf, np.inf, (3,), np.float32),
        })
        self.action_space = spaces.Box(-1, 1, (4,), np.float32)

    # ---------- world construction ----------
    def _clear_obstacles(self):
        for oid in self.obstacle_ids:
            p.removeBody(oid, physicsClientId=self.client)
        self.obstacle_ids = []

    def _spawn_room(self):
        hw, hh = self.room_w / 2, self.room_h / 2
        # walls (thin boxes)
        for pos, half in [((0,  hh, 1.5), (hw, 0.05, 1.5)), ((0, -hh, 1.5), (hw, 0.05, 1.5)),
                          (( hw, 0, 1.5), (0.05, hh, 1.5)), ((-hw, 0, 1.5), (0.05, hh, 1.5))]:
            self.obstacle_ids.append(self._box(pos, half, rgba=(0.8, 0.8, 0.8, 1)))
        # random pillars / boxes, keeping start and goal clear
        n = self.rng.integers(*self.n_obstacles)
        placed = 0
        while placed < n:
            x = self.rng.uniform(-hw + 0.5, hw - 0.5)
            y = self.rng.uniform(-hh + 0.5, hh - 0.5)
            if np.linalg.norm([x - self.start[0], y - self.start[1]]) < 1.5: continue
            if np.linalg.norm([x - self.goal[0],  y - self.goal[1]])  < 1.5: continue
            if self.rng.random() < 0.5:
                r, h = self.rng.uniform(0.15, 0.4), self.rng.uniform(1.5, 3.0)
                self.obstacle_ids.append(self._cylinder((x, y, h / 2), r, h))
            else:
                half = (self.rng.uniform(0.2, 0.6), self.rng.uniform(0.2, 0.6), self.rng.uniform(0.5, 1.5))
                self.obstacle_ids.append(self._box((x, y, half[2]), half))
            placed += 1

    def _box(self, pos, half, rgba=(0.6, 0.3, 0.2, 1)):
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=half, physicsClientId=self.client)
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=half, rgbaColor=rgba, physicsClientId=self.client)
        return p.createMultiBody(0, col, vis, pos, physicsClientId=self.client)

    def _cylinder(self, pos, r, h, rgba=(0.3, 0.4, 0.7, 1)):
        col = p.createCollisionShape(p.GEOM_CYLINDER, radius=r, height=h, physicsClientId=self.client)
        vis = p.createVisualShape(p.GEOM_CYLINDER, radius=r, length=h, rgbaColor=rgba, physicsClientId=self.client)
        return p.createMultiBody(0, col, vis, pos, physicsClientId=self.client)

    # ---------- sensing ----------
    def _drone_pose(self):
        s = self.aviary._getDroneStateVector(0)
        return s[0:3], s[3:7], s[7:10], s[10:13]   # pos, quat, rpy, vel

    def render_depth(self):
        pos, quat, _, _ = self._drone_pose()
        rot = np.array(p.getMatrixFromQuaternion(quat)).reshape(3, 3)
        forward, up = rot @ np.array([1, 0, 0]), rot @ np.array([0, 0, 1])
        eye = pos + 0.05 * forward
        view = p.computeViewMatrix(eye, eye + forward, up)
        proj = p.computeProjectionMatrixFOV(self.fov, 1.0, 0.05, self.max_depth)
        _, _, _, depth_buf, _ = p.getCameraImage(self.img_res, self.img_res, view, proj,
                                                 renderer=p.ER_TINY_RENDERER, physicsClientId=self.client)
        near, far = 0.05, self.max_depth
        depth = far * near / (far - (far - near) * np.asarray(depth_buf))   # buffer -> meters
        return np.clip(depth / self.max_depth, 0, 1).astype(np.float32)      # normalized 0..1

    def _obs(self):
        pos, _, rpy, vel = self._drone_pose()
        return {"depth": self.render_depth(),
                "state": np.concatenate([vel, rpy]).astype(np.float32),
                "goal": (self.goal - pos).astype(np.float32)}

    def _collided(self):
        pts = p.getContactPoints(bodyA=self.aviary.DRONE_IDS[0], physicsClientId=self.client)
        return len(pts) > 0

    # ---------- gym API ----------
    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        hw, hh = self.room_w / 2, self.room_h / 2
        self.start = np.array([-hw + 1.0, self.rng.uniform(-hh + 1, hh - 1), 1.0])
        self.goal  = np.array([ hw - 1.0, self.rng.uniform(-hh + 1, hh - 1), 1.0])
        self.aviary.INIT_XYZS = self.start.reshape(1, 3)
        self.aviary.reset()
        self.obstacle_ids = []
        self._spawn_room()
        self.t = 0
        self.prev_dist = np.linalg.norm(self.goal - self.start)
        return self._obs(), {}

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float32), -1, 1)
        direction, speed = action[:3], (action[3] + 1) / 2          # speed in [0,1]
        self.aviary.step(np.array([[*direction, speed]]))
        self.t += 1
        pos, _, _, _ = self._drone_pose()
        dist = np.linalg.norm(self.goal - pos)
        reward = 2.0 * (self.prev_dist - dist) - 0.01 * speed
        self.prev_dist = dist
        terminated, info = False, {}
        if self._collided():
            reward -= 10.0; terminated = True; info["result"] = "collision"
        elif dist < 0.5:
            reward += 10.0; terminated = True; info["result"] = "success"
        truncated = self.t >= self.max_steps
        if truncated and not terminated: info["result"] = "timeout"
        return self._obs(), float(reward), terminated, truncated, info

    def close(self):
        self.aviary.close()
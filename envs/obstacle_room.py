import numpy as np
import pybullet as p
import gymnasium as gym
from gymnasium import spaces
from gym_pybullet_drones.envs.VelocityAviary import VelocityAviary
from gym_pybullet_drones.utils.enums import DroneModel, Physics


SIM_FREQ = 240                                    # physics steps and motor corrections per second
DECISION_FREQ = 24                                # env.step() calls per second


class TurningDrone(VelocityAviary):
    """The library's velocity-controlled drone, plus turning. The original always holds its heading.

    Command: [[vx, vy, vz, turn_rate]] in room coordinates, meters and radians per second.
    """

    def _housekeeping(self):
        super()._housekeeping()
        self.target_yaw = self.INIT_RPYS[0, 2]

    def _preprocessAction(self, command):
        velocity, turn_rate = command[0, :3], command[0, 3]
        self.target_yaw += turn_rate * self.CTRL_TIMESTEP
        s = self._getDroneStateVector(0)
        rpm, _, _ = self.ctrl[0].computeControl(control_timestep=self.CTRL_TIMESTEP,
                                                cur_pos=s[0:3], cur_quat=s[3:7],
                                                cur_vel=s[10:13], cur_ang_vel=s[13:16],
                                                target_pos=s[0:3],        # only velocity matters
                                                target_rpy=np.array([0, 0, self.target_yaw]),
                                                target_vel=velocity,
                                                target_rpy_rates=np.array([0, 0, turn_rate]))
        return rpm.reshape(1, 4)


class ObstacleRoomEnv(gym.Env):
    """Randomized obstacle room with a forward-facing depth camera.

    Directions are relative to where the drone faces: x is forward, y is left, z is up.
    Action:  [forward, left, up, speed, turn], each -1 to 1. Turn is positive to the left.
    Observation:
      depth  what the camera sees, 0 (touching) to 1 (max_depth or further)
      state  velocity (forward, left, up), roll, pitch, turn rate
      goal   vector from the drone to the goal
    """
    metadata = {"render_modes": ["human"]}

    def __init__(self, room_size=(10.0, 6.0), n_obstacles=(6, 14), img_res=64,
                 fov_deg=90.0, max_depth=8.0, max_steps=1500, max_speed=0.5,
                 max_turn_rate=np.pi / 2, min_flight=4.0,
                 gui=False, seed=None):
        self.room_w, self.room_h = room_size
        self.n_obstacles = n_obstacles
        self.img_res, self.fov, self.max_depth = img_res, fov_deg, max_depth
        self.max_steps = max_steps
        self.max_speed = max_speed
        self.max_turn_rate = max_turn_rate        # radians per second
        self.min_flight = min_flight              # meters between start and goal, at least
        self.gui = gui
        self.rng = np.random.default_rng(seed)

        self.aviary = TurningDrone(drone_model=DroneModel.CF2X, num_drones=1,
                                   initial_xyzs=np.array([[0, 0, 1.0]]),
                                   physics=Physics.PYB, gui=gui,
                                   pyb_freq=SIM_FREQ, ctrl_freq=SIM_FREQ)
        self.client = self.aviary.CLIENT
        self.obstacle_ids = []
        self.goal = np.zeros(3)
        self.start = np.zeros(3)
        self.t = 0
        self.prev_dist = 0.0

        self.observation_space = spaces.Dict({
            "depth": spaces.Box(0, 1, (img_res, img_res), np.float32),
            "state": spaces.Box(-np.inf, np.inf, (6,), np.float32),
            "goal":  spaces.Box(-np.inf, np.inf, (3,), np.float32),
        })
        self.action_space = spaces.Box(-1, 1, (5,), np.float32)

    # ---------- world construction ----------
    def _random_spot(self):
        """A point 1 m off the ground and at least 1 m from every wall."""
        hw, hh = self.room_w / 2 - 1, self.room_h / 2 - 1
        return np.array([self.rng.uniform(-hw, hw), self.rng.uniform(-hh, hh), 1.0])

    def _spawn_room(self):
        hw, hh = self.room_w / 2, self.room_h / 2
        for pos, half in [((0,  hh, 1.5), (hw, 0.05, 1.5)), ((0, -hh, 1.5), (hw, 0.05, 1.5)),
                          (( hw, 0, 1.5), (0.05, hh, 1.5)), ((-hw, 0, 1.5), (0.05, hh, 1.5))]:
            self.obstacle_ids.append(self._box(pos, half, rgba=(0.8, 0.8, 0.8, 1)))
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
        depth_buf = np.reshape(depth_buf, (self.img_res, self.img_res))    # some PyBullet builds return a flat list
        depth = far * near / (far - (far - near) * depth_buf)
        return np.clip(depth / self.max_depth, 0, 1).astype(np.float32)

    def room_to_drone(self, vec):
        """Turn an (x, y, z) direction in the room into (forward, left, up) for the drone."""
        yaw = self._drone_pose()[2][2]
        c, s = np.cos(yaw), np.sin(yaw)
        return np.array([c * vec[0] + s * vec[1], -s * vec[0] + c * vec[1], vec[2]])

    def drone_to_room(self, vec):
        """The reverse of room_to_drone."""
        yaw = self._drone_pose()[2][2]
        c, s = np.cos(yaw), np.sin(yaw)
        return np.array([c * vec[0] - s * vec[1], s * vec[0] + c * vec[1], vec[2]])

    def _obs(self):
        pos, _, rpy, vel = self._drone_pose()
        turn_rate = self.aviary._getDroneStateVector(0)[15]
        return {"depth": self.render_depth(),
                "state": np.array([*self.room_to_drone(vel), rpy[0], rpy[1], turn_rate], np.float32),
                "goal": self.room_to_drone(self.goal - pos).astype(np.float32)}

    def _collided(self):
        pts = p.getContactPoints(bodyA=self.aviary.DRONE_IDS[0], physicsClientId=self.client)
        return len(pts) > 0

    # ---------- gym API ----------
    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.start, self.goal = self._random_spot(), self._random_spot()
        while np.linalg.norm(self.goal - self.start) < self.min_flight:
            self.start, self.goal = self._random_spot(), self._random_spot()
        heading = self.rng.uniform(-np.pi, np.pi)
        self.aviary.INIT_XYZS = self.start.reshape(1, 3)
        self.aviary.INIT_RPYS = np.array([[0, 0, heading]])
        self.aviary.reset()                       # wipes all bodies, incl. old obstacles
        self.obstacle_ids = []
        self._spawn_room()
        self.t = 0
        self.prev_dist = np.linalg.norm(self.goal - self.start)
        return self._obs(), {}

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float32), -1, 1)
        direction, speed = action[:3], (action[3] + 1) / 2
        length = np.linalg.norm(direction)
        if length > 0:
            direction = direction / length        # only the direction counts, speed is separate
        velocity = self.drone_to_room(direction) * speed * self.max_speed
        command = np.array([[*velocity, action[4] * self.max_turn_rate]])
        for _ in range(SIM_FREQ // DECISION_FREQ):  # hold the command, keep correcting the motors
            self.aviary.step(command)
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
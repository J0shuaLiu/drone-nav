import math

import numpy as np
import pybullet as p
import pybullet_data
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

    def fly(self, command, corrections):
        """Hold a command for this many physics steps, correcting the motors before each one.

        This is the library's CF2 controller (DSLPIDControl) with the position part left out, because only
        velocity matters here. Written with plain numbers it runs several times faster and flies the same.
        """
        (vx, vy, vz, turn_rate), = command.tolist()
        drone, client, ctrl, dt = self.DRONE_IDS[0], self.CLIENT, self.ctrl[0], self.CTRL_TIMESTEP
        d_x, d_y, d_z = ctrl.D_COEFF_FOR.tolist()
        p_torque, i_torque, d_torque = (c.tolist() for c in (ctrl.P_COEFF_TOR, ctrl.I_COEFF_TOR, ctrl.D_COEFF_TOR))
        mixer = ctrl.MIXER_MATRIX.tolist()
        last_rpy, drift = list(ctrl.last_rpy), list(ctrl.integral_rpy_e)
        for _ in range(corrections):
            self.target_yaw += turn_rate * dt
            _, quat = p.getBasePositionAndOrientation(drone, physicsClientId=client)
            (now_x, now_y, now_z), _ = p.getBaseVelocity(drone, physicsClientId=client)
            r = p.getMatrixFromQuaternion(quat)           # row by row: r[2], r[5], r[8] is the drone's up
            rpy = p.getEulerFromQuaternion(quat)

            # The push needed to fix the velocity error and hold the drone up.
            fx, fy, fz = d_x * (vx - now_x), d_y * (vy - now_y), d_z * (vz - now_z) + ctrl.GRAVITY
            lift = max(0.0, fx * r[2] + fy * r[5] + fz * r[8])
            thrust = (math.sqrt(lift / (4 * ctrl.KF)) - ctrl.PWM2RPM_CONST) / ctrl.PWM2RPM_SCALE

            # The attitude that points "up" along that push while facing target_yaw: axes x, y, z.
            size = math.sqrt(fx * fx + fy * fy + fz * fz)
            zx, zy, zz = fx / size, fy / size, fz / size
            c, s = math.cos(self.target_yaw), math.sin(self.target_yaw)
            yx, yy, yz = -zz * s, zz * c, zx * s - zy * c
            size = math.sqrt(yx * yx + yy * yy + yz * yz)
            yx, yy, yz = yx / size, yy / size, yz / size
            xx, xy, xz = yy * zz - yz * zy, yz * zx - yx * zz, yx * zy - yy * zx

            # How far the drone is tilted and turned away from that attitude.
            error = ((zx * r[1] + zy * r[4] + zz * r[7]) - (yx * r[2] + yy * r[5] + yz * r[8]),
                     (xx * r[2] + xy * r[5] + xz * r[8]) - (zx * r[0] + zy * r[3] + zz * r[6]),
                     (yx * r[0] + yy * r[3] + yz * r[6]) - (xx * r[1] + xy * r[4] + xz * r[7]))
            torque = []
            for k, target_rate, limit in ((0, 0.0, 1.0), (1, 0.0, 1.0), (2, turn_rate, 1500.0)):
                rate_error = target_rate - (rpy[k] - last_rpy[k]) / dt
                drift[k] = min(max(drift[k] - error[k] * dt, -limit), limit)
                push = -p_torque[k] * error[k] + d_torque[k] * rate_error + i_torque[k] * drift[k]
                torque.append(min(max(push, -3200.0), 3200.0))
            last_rpy = rpy

            rpm = [ctrl.PWM2RPM_SCALE * min(max(thrust + a * torque[0] + b * torque[1] + c * torque[2],
                                                ctrl.MIN_PWM), ctrl.MAX_PWM) + ctrl.PWM2RPM_CONST
                   for a, b, c in mixer]
            for motor in range(4):
                p.applyExternalForce(drone, motor, [0, 0, rpm[motor] ** 2 * self.KF], [0, 0, 0],
                                     p.LINK_FRAME, physicsClientId=client)
            spin = (-rpm[0] ** 2 + rpm[1] ** 2 - rpm[2] ** 2 + rpm[3] ** 2) * self.KM
            p.applyExternalTorque(drone, 4, [0, 0, spin], p.LINK_FRAME, physicsClientId=client)
            p.stepSimulation(physicsClientId=client)
        ctrl.last_rpy, ctrl.integral_rpy_e = np.array(last_rpy), np.array(drift)
        self.last_clipped_action = np.array([rpm])
        self.step_counter += corrections
        self._updateAndStoreKinematicInformation()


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
                 max_turn_rate=np.pi / 2, min_flight=4.0, time_cost=0.0,
                 gui=False, seed=None):
        self.room_w, self.room_h = room_size
        self.n_obstacles = n_obstacles
        self.img_res, self.fov, self.max_depth = img_res, fov_deg, max_depth
        self.max_steps = max_steps
        self.max_speed = max_speed
        self.max_turn_rate = max_turn_rate        # radians per second
        self.min_flight = min_flight              # meters between start and goal, at least
        self.time_cost = time_cost                # points lost per step, so hovering isn't free
        self.gui = gui
        self.rng = np.random.default_rng(seed)

        self.aviary = TurningDrone(drone_model=DroneModel.CF2X, num_drones=1,
                                   initial_xyzs=np.array([[0, 0, 1.0]]),
                                   physics=Physics.PYB, gui=gui,
                                   pyb_freq=SIM_FREQ, ctrl_freq=SIM_FREQ)
        self.client = self.aviary.CLIENT
        # The camera draws from a copy of the room with no drone in it. The drone never sees itself, and
        # its detailed 3D model took longer to draw than everything else together.
        self.camera_client = p.connect(p.DIRECT)
        self.obstacle_ids = []
        self.boxes, self.circles = [], []         # the same obstacles seen from above, for truth()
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
        p.resetSimulation(physicsClientId=self.camera_client)
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=self.camera_client)
        p.loadURDF("plane.urdf", physicsClientId=self.camera_client)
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
        self.boxes.append((*pos[:2], *half[:2]))
        return self._solid(pos, p.GEOM_BOX, {"halfExtents": half}, {"halfExtents": half}, rgba)

    def _cylinder(self, pos, r, h, rgba=(0.3, 0.4, 0.7, 1)):
        self.circles.append((*pos[:2], r))
        return self._solid(pos, p.GEOM_CYLINDER, {"radius": r, "height": h}, {"radius": r, "length": h}, rgba)

    def _solid(self, pos, kind, collision, visual, rgba):
        """Add an obstacle to the real room, and its looks to the camera's copy. Returns the real one's id."""
        looks = p.createVisualShape(kind, **visual, rgbaColor=rgba, physicsClientId=self.camera_client)
        p.createMultiBody(0, -1, looks, pos, physicsClientId=self.camera_client)
        body = p.createCollisionShape(kind, **collision, physicsClientId=self.client)
        looks = p.createVisualShape(kind, **visual, rgbaColor=rgba, physicsClientId=self.client)
        return p.createMultiBody(0, body, looks, pos, physicsClientId=self.client)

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
                                                 renderer=p.ER_TINY_RENDERER, physicsClientId=self.camera_client)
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

    def truth(self, rays=32):
        """What the critic may see in training and the student never does: distances all the way around.

        The first 32 numbers are distances to the nearest surface, starting straight ahead and going left,
        as a share of max_depth. Then the usual state and goal, the height, and how much time is used up.
        """
        pos, _, rpy, vel = self._drone_pose()
        angles = rpy[2] + np.arange(rays) * 2 * np.pi / rays
        ray = np.stack([np.cos(angles), np.sin(angles)])[:, :, None]                # xy x rays x 1
        ray = np.where(np.abs(ray) < 1e-9, 1e-9, ray)
        boxes = np.array(self.boxes).T
        away = (boxes[:2] - pos[:2, None])[:, None]                                 # xy x 1 x boxes
        near, far = (away - np.sign(ray) * boxes[2:, None]) / ray, (away + np.sign(ray) * boxes[2:, None]) / ray
        enter, leave = near.max(0), far.min(0)
        nearest = np.where((leave >= enter) & (enter > 0), enter, np.inf).min(1)
        if self.circles:
            circles = np.array(self.circles).T
            away = (circles[:2] - pos[:2, None])[:, None]
            along = (away * ray).sum(0)
            inside = circles[2] ** 2 - ((away ** 2).sum(0) - along ** 2)            # over 0 if the ray hits
            hit = along - np.sqrt(np.maximum(inside, 0))
            nearest = np.minimum(nearest, np.where((inside > 0) & (hit > 0), hit, np.inf).min(1))
        turn_rate = self.aviary._getDroneStateVector(0)[15]
        return np.array([*np.minimum(nearest / self.max_depth, 1), *self.room_to_drone(vel), rpy[0], rpy[1],
                         turn_rate, *self.room_to_drone(self.goal - pos) / 5, pos[2],
                         self.t / self.max_steps], np.float32)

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
        self.obstacle_ids, self.boxes, self.circles = [], [], []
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
        self.aviary.fly(command, SIM_FREQ // DECISION_FREQ)
        self.t += 1
        pos, _, _, _ = self._drone_pose()
        dist = np.linalg.norm(self.goal - pos)
        reward = 2.0 * (self.prev_dist - dist) - 0.01 * speed - self.time_cost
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
        p.disconnect(self.camera_client)
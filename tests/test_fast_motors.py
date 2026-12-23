"""Our motor corrections must fly exactly like the drone library's, just faster."""
import numpy as np
import pytest

from envs.obstacle_room import ObstacleRoomEnv, TurningDrone


class LibraryDrone(TurningDrone):
    """The same drone, flown by the library's own controller."""

    def fly(self, command, corrections):
        for _ in range(corrections):
            self.step(command)

    def _preprocessAction(self, command):
        velocity, turn_rate = command[0, :3], command[0, 3]
        self.target_yaw += turn_rate * self.CTRL_TIMESTEP
        s = self._getDroneStateVector(0)
        rpm, _, _ = self.ctrl[0].computeControl(control_timestep=self.CTRL_TIMESTEP, cur_pos=s[0:3],
                                                cur_quat=s[3:7], cur_vel=s[10:13], cur_ang_vel=s[13:16],
                                                target_pos=s[0:3],
                                                target_rpy=np.array([0, 0, self.target_yaw]),
                                                target_vel=velocity,
                                                target_rpy_rates=np.array([0, 0, turn_rate]))
        return rpm.reshape(1, 4)


def flown(drone_class, monkeypatch, actions, rooms=(1000, 1001)):
    monkeypatch.setattr("envs.obstacle_room.TurningDrone", drone_class)
    env = ObstacleRoomEnv()
    path = []
    for room in rooms:                                    # two in a row, in case something carries over
        env.reset(seed=room)
        for action in actions:
            _, _, terminated, _, _ = env.step(action)
            path.append(env.aviary._getDroneStateVector(0))
            if terminated:
                break
    env.close()
    return np.array(path)


def test_flies_the_same_as_the_library_controller(monkeypatch):
    rng = np.random.default_rng(0)
    actions = np.repeat(rng.uniform(-1, 1, (15, 5)), 8, axis=0)       # a new wild command every 1/3 second
    ours, library = flown(TurningDrone, monkeypatch, actions), flown(LibraryDrone, monkeypatch, actions)
    assert ours.shape == library.shape
    np.testing.assert_allclose(ours[:, :16], library[:, :16], atol=1e-6)      # position, attitude, speeds
    np.testing.assert_allclose(ours[:, 16:], library[:, 16:], rtol=1e-6)      # motor speeds

"""The camera draws from its own copy of the room, without the slow drone model in it."""
import numpy as np
import pybullet as p

from envs.obstacle_room import ObstacleRoomEnv


def test_camera_sees_exactly_what_the_real_room_shows():
    env = ObstacleRoomEnv()
    assert env.camera_client != env.client
    rng = np.random.default_rng(0)
    for room in range(1000, 1005):                        # several rooms, so old obstacles would show up
        env.reset(seed=room)
        for _ in range(15):
            env.step(rng.uniform(-1, 1, 5))
            picture = env.render_depth()
            camera, env.camera_client = env.camera_client, env.client
            np.testing.assert_array_equal(picture, env.render_depth())
            env.camera_client = camera
    env.close()


def test_closing_shuts_down_both_worlds():
    env = ObstacleRoomEnv()
    env.close()
    assert not p.isConnected(env.client) and not p.isConnected(env.camera_client)

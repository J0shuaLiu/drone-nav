"""Draw the student flying: the room from above on the left, what its camera sees on the right.

Run from the repo root:  python -m scripts.make_demo
"""
import argparse
from pathlib import Path

import numpy as np
import pybullet as p
from PIL import Image, ImageDraw, ImageFont

from envs.obstacle_room import ObstacleRoomEnv
from policies.student import Student

WIDTH, HEIGHT = 560, 380                          # the room picture
VIEW = 240                                        # the camera picture is square
COLORS = np.array([[255, 236, 160], [250, 150, 70], [150, 50, 110], [24, 20, 60]])      # from close to far
TRAIL, GOAL, DRONE = (255, 120, 40), (30, 160, 90), (200, 30, 40)


def room_picture(env):
    """One picture of the room from above, and a function that finds a room position in it."""
    # Far away and zoomed in, so tall obstacles don't lean over and hide the path.
    view = p.computeViewMatrix([0, -7, 32], [0, 0, 0.5], [0, 1, 0])
    lens = p.computeProjectionMatrixFOV(15.5, WIDTH / HEIGHT, 1, 60)
    _, _, rgb, _, _ = p.getCameraImage(2 * WIDTH, 2 * HEIGHT, view, lens, renderer=p.ER_TINY_RENDERER,
                                       lightDirection=[-3, -4, 9], physicsClientId=env.camera_client)
    picture = Image.fromarray(np.reshape(rgb, (2 * HEIGHT, 2 * WIDTH, 4)).astype(np.uint8)[:, :, :3])
    together = np.reshape(lens, (4, 4)).T @ np.reshape(view, (4, 4)).T

    def locate(position):
        x, y, _, w = together @ np.append(position, 1)
        return (x / w + 1) / 2 * WIDTH, (1 - y / w) / 2 * HEIGHT

    return picture.resize((WIDTH, HEIGHT), Image.LANCZOS), locate


def camera_picture(depth):
    shade = np.sqrt(depth) * (len(COLORS) - 1)    # square root spreads out the nearby distances
    colors = np.stack([np.interp(shade, range(len(COLORS)), channel) for channel in COLORS.T], axis=-1)
    return Image.fromarray(colors.astype(np.uint8)).resize((VIEW, VIEW), Image.NEAREST)


def fly(env, student, room, every):
    """Fly one room and return a picture for every few steps."""
    obs, _ = env.reset(seed=room)
    student.reset()
    background, locate = room_picture(env)
    font, small = ImageFont.load_default(17), ImageFont.load_default(13)
    trail, frames, done, info = [], [], False, {}
    while not done:
        position, _, rpy, _ = env._drone_pose()
        trail.append(locate(position))
        if env.t % every == 0:
            frames.append(draw(background, locate, trail, position, rpy[2], env, obs, font, small))
        obs, _, terminated, truncated, info = env.step(student.act(obs))
        done = terminated or truncated
    trail.append(locate(env._drone_pose()[0]))
    frames.append(draw(background, locate, trail, env._drone_pose()[0], env._drone_pose()[2][2], env, obs, font, small))
    return frames, info["result"]


def draw(background, locate, trail, position, heading, env, obs, font, small):
    frame = Image.new("RGB", (WIDTH + VIEW + 48, HEIGHT), "white")
    frame.paste(background, (0, 0))
    pen = ImageDraw.Draw(frame)
    gx, gy = locate(env.goal)
    pen.ellipse([gx - 13, gy - 13, gx + 13, gy + 13], outline=GOAL, width=4)
    pen.text((gx, gy - 24), "goal", fill=GOAL, font=font, anchor="mm")
    if len(trail) > 1:
        pen.line(trail, fill=TRAIL, width=4, joint="curve")
    ahead, left = np.array([np.cos(heading), np.sin(heading), 0]), np.array([-np.sin(heading), np.cos(heading), 0])
    arrow = [position + 0.3 * ahead, position - 0.18 * ahead + 0.17 * left, position - 0.18 * ahead - 0.17 * left]
    pen.polygon([locate(corner) for corner in arrow], fill=DRONE, outline="white")
    left_edge, top = WIDTH + 24, 58
    pen.text((left_edge, top - 26), "What the drone sees", fill="black", font=font)
    frame.paste(camera_picture(obs["depth"]), (left_edge, top))
    pen.text((left_edge, top + VIEW + 10), "bright = close, dark = far", fill=(90, 90, 90), font=small)
    pen.text((left_edge, top + VIEW + 30), f"{np.linalg.norm(obs['goal']):.1f} m to the goal", fill=(90, 90, 90), font=small)
    return frame


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rooms", type=int, nargs="+", default=[232, 292])
    ap.add_argument("--weights", default="models/student.pt")
    ap.add_argument("--out", default="assets/demo.gif", help="a name ending in .png saves only the last picture")
    ap.add_argument("--every", type=int, default=4, help="draw one picture per this many steps")
    a = ap.parse_args()
    env, student, frames, times = ObstacleRoomEnv(), Student.load(a.weights), [], []
    for room in a.rooms:
        flight, result = fly(env, student, room, a.every)
        print(f"room {room}: {result} in {env.t / 24:.0f} s")
        frames += flight
        times += [80] * (len(flight) - 1) + [900]         # about twice real speed, with a pause at the end
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    if a.out.endswith(".png"):
        frames[-1].save(a.out)
        raise SystemExit
    sample = frames[::max(1, len(frames) // 12)]              # colors chosen from the whole flight
    strip = Image.new("RGB", (frames[0].width, HEIGHT * len(sample)))
    for i, frame in enumerate(sample):
        strip.paste(frame, (0, HEIGHT * i))
    palette = strip.quantize(255)
    frames = [frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in frames]
    frames[0].save(a.out, save_all=True, append_images=frames[1:], duration=times, loop=0, optimize=True)

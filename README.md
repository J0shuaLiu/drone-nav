# drone-nav

A neural network that flies a simulated drone through cluttered rooms it has never seen, using only a depth camera. It reaches the goal in about 98% of new rooms.

![The drone flying two rooms, next to what its camera sees](assets/demo.gif)

*Two rooms it never trained on, at about twice real speed. In the second one it flies up to a wall of boxes, turns, and finds its way around. I picked these two because they show detours. Most rooms are easier.*

## The problem

Each room is 10 by 6 meters with 6 to 13 random boxes and pillars. The drone starts in a random spot, facing a random direction, and has about a minute to get within half a meter of a goal. Touching anything counts as a crash.

The network never gets a map or the positions of the obstacles. 24 times a second, it gets:

- a 64 by 64 depth image, where each pixel is a distance (up to 8 meters)
- the drone's own speed, tilt and turn rate
- the direction and distance to the goal

It answers with which way to fly, how fast (up to 0.5 m/s), and how hard to turn. A standard flight controller turns that into motor speeds.

## How it learned

1. **Watch an expert.** The expert plans a path with A\*, a classic route-finding algorithm. It cheats by reading every obstacle's position from the simulator. The network learns to copy its moves from the camera alone.
2. **Practice with the expert watching (DAgger).** The expert never makes mistakes, so copying it doesn't teach recovery. Here the network flies, the expert writes down what it would have done at every step, and the network trains on those answers too.
3. **Remember, then practice again.** That network only knew the current moment. Facing an obstacle, it would start left, change its mind, start right, and get stuck there. I added a small memory (a GRU), then ran more DAgger rounds with it.
4. **Practice alone (PPO).** Reinforcement learning, with no expert. Moves that turn out better than expected become more likely. The PPO code is written from scratch, and I checked it against Stable-Baselines3 on a standard problem.

## Results

Every pilot flew the same 1,000 new rooms.

| Pilot | Reached the goal | Crashed | Got stuck |
| --- | --- | --- | --- |
| Flies straight at the goal | 55.8% | 442 | 0 |
| Copies the expert | 94.8% | 52 | 0 |
| Copying + DAgger | 93.6% | 5 | 59 |
| Same training flights, with memory added | 94.6% | 42 | 12 |
| + 3 DAgger rounds flown with memory | 98.2% | 10 | 8 |
| **+ PPO (final)** | **98.5%** | 8 | 7 |
| Expert that knows where everything is | 100% | 0 | 0 |

**What helped:** DAgger and memory together. Neither was enough alone. DAgger nearly ended the crashes, but the drone started freezing in front of obstacles instead. Memory fixed most of the freezing, but it was learning from another network's flights, and the crashes came back. Once the network with memory flew its own practice rounds, both problems shrank and failures dropped from 5.4% to 1.8%. Those rounds also added 600 rooms of training data, so part of the gain could come from that.

**What didn't, yet:** PPO. 98.5% against 98.2% is a difference of 3 rooms, which could easily be luck. It flies about 3% faster, and that's all I can claim. These rooms leave very little to improve, so harder ones are next.

Each row is one training run. A different random seed would move these numbers a little.

### Where it fails

![A room where the drone got stuck](assets/stuck.png)

In about half its failures, the drone gets stuck. Here it flew into a pocket of obstacles. The way out is to turn its back on the goal and leave the way it came in, and it never does. The other half are crashes.

## Limits

- It has only flown in simulation, never on a real drone.
- The simulated camera and speed readings are perfect. Real ones are noisy.
- Obstacles don't move, and it flies slowly, at 0.5 m/s.
- It's told where the goal is. It can't look for an object yet.

## Try it

On a Mac:

```bash
conda env create -f environment-mac.yml
conda activate drone
```

On Linux, use a Python 3.12 or newer virtual environment instead. Then on either one:

```bash
pip install -r requirements.txt
pip install --no-deps "git+https://github.com/utiasDSL/gym-pybullet-drones.git@8d9fb0eeac092b600cd6c646f6301a4d3e31d47d"
```

The trained network is included, so you can fly it right away:

```bash
python -m eval.fly student          # 400 rooms, prints how many it reached
python -m scripts.make_demo         # redraws the animation above
python -m pytest tests
```

### Train your own

This needs an NVIDIA GPU to finish in reasonable time.

```bash
python -m training.recorder --n 300                  # the expert flies 300 rooms
python -m training.flights                           # the network copies it
python -m training.dagger --rounds 6                 # it flies, the expert corrects
python -m training.rl --student runs/dagger/round_6.pt
python -m eval.fly student --weights runs/rl/round_0600.pt
```

My own path was messier. I added memory partway through, so the first three DAgger rounds were flown by the network without it. The steps above use the same code in a cleaner order, but I haven't run them start to finish, so expect similar numbers and not identical ones.

## What's where

| Folder | What it does |
| --- | --- |
| [envs/](envs/obstacle_room.py) | The random rooms, the camera, the flight physics and the scoring |
| [experts/](experts/astar.py) | The A\* expert |
| [policies/](policies/student.py) | The network, with and without memory |
| [training/](training) | Recording flights, copying, DAgger and PPO |
| [eval/](eval/fly.py) | Flies a pilot through hundreds of rooms and counts |
| [scripts/](scripts) | The demo, and the check of PPO against Stable-Baselines3 |

## Next

1. Harder rooms and faster flight, where practice should beat copying
2. Flying to an object it has to find
3. The flight software real drones run (PX4 with Gazebo), then a real drone

The flight physics come from [gym-pybullet-drones](https://github.com/utiasDSL/gym-pybullet-drones).

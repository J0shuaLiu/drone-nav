"""A* expert: plan a whole route on a grid, then follow it.

1. Grid     mark every 5 cm square as free or too close to an obstacle
2. Search   A* finds the shortest chain of free squares from start to goal
3. Smooth   cut out the zigzags wherever a straight line is safe
4. Follow   every step, aim at a point slightly ahead on the route and turn to face it

If the drone ends up away from the route, it plans a new one from there. That only happens when someone
else is flying, such as the student during DAgger. The expert itself stays within a few centimeters.
"""
import heapq

import numpy as np
import pybullet as p

class NoRoute(RuntimeError):
    pass


NEIGHBORS = [(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1) if (i, j) != (0, 0)]


def astar(free, start, goal):
    """Shortest path over the True squares of a 2D grid, as a list of squares. None if there isn't one."""
    def distance_left(square):
        return np.hypot(square[0] - goal[0], square[1] - goal[1])

    travelled = {start: 0.0}                              # shortest known distance to each square
    came_from = {}
    finished = set()
    queue = [(distance_left(start), start)]
    while queue:
        _, square = heapq.heappop(queue)                  # lowest travelled + distance left
        if square == goal:
            path = [square]
            while square in came_from:                    # follow the links back to the start
                square = came_from[square]
                path.append(square)
            return path[::-1]
        if square in finished:
            continue
        finished.add(square)
        for di, dj in NEIGHBORS:
            nxt = (square[0] + di, square[1] + dj)
            if not (0 <= nxt[0] < free.shape[0] and 0 <= nxt[1] < free.shape[1]) or not free[nxt]:
                continue
            total = travelled[square] + np.hypot(di, dj)
            if total < travelled.get(nxt, np.inf):
                travelled[nxt] = total
                came_from[nxt] = square
                heapq.heappush(queue, (total + distance_left(nxt), nxt))
    return None


class AStarExpert:
    """Privileged planner: reads true obstacle geometry from the sim. Call reset() after each env.reset()."""

    def __init__(self, env, clearance=0.25, cell=0.05, lookahead=0.3, k_alt=1.5, k_turn=4.0,
                 replan_beyond=0.1):
        self.env = env
        self.clearance = clearance                        # meters kept between drone center and obstacles
        self.cell = cell
        self.lookahead = lookahead                        # how far ahead on the route to aim, in meters
        self.k_alt = k_alt
        self.k_turn = k_turn
        self.replan_beyond = replan_beyond                # meters off the route before planning a new one
        self.path = None

    def reset(self):
        self._read_obstacles()
        self._plan_from(self.env.start[:2])

    def _plan_from(self, spot):
        self.path = self._plan(np.array(spot), self.env.goal[:2])
        self.progress = 0                                 # index of the route point nearest the drone

    def act(self, pos, goal):
        pos = np.asarray(pos)
        # Only search a little way ahead, so the drone can't skip to a later part of the route.
        window = self.path[self.progress:self.progress + 50]
        off_route = np.linalg.norm(window - pos[:2], axis=1)
        self.progress += int(np.argmin(off_route))
        if off_route.min() > self.replan_beyond:
            self._plan_from(pos[:2])
        ahead = self.progress + round(self.lookahead / self.spacing)
        to_target = self.path[min(ahead, len(self.path) - 1)] - pos[:2]
        direction = to_target / (np.linalg.norm(to_target) + 1e-6)
        dz = np.clip(self.k_alt * (goal[2] - pos[2]), -1.0, 1.0)
        forward, left, up = self.env.room_to_drone([*direction, dz])

        off_center = np.arctan2(left, forward)            # angle from the camera's center to the target
        turn = np.clip(self.k_turn * off_center / self.env.max_turn_rate, -1.0, 1.0)
        # Full speed while the target is near the center of view, stopped once it's at the edge.
        edge = np.radians(self.env.fov / 2)
        speed = np.clip(2 * (1 - abs(off_center) / edge), 0.0, 1.0)
        return np.array([forward, left, up, 2 * speed - 1, turn], dtype=np.float32)

    # ---------- planning ----------
    def _read_obstacles(self):
        """Every obstacle is flat to us: a circle, or a rectangle (walls included)."""
        self.circles, self.boxes = [], []
        for oid in self.env.obstacle_ids:
            pos, _ = p.getBasePositionAndOrientation(oid, physicsClientId=self.env.client)
            shape = p.getCollisionShapeData(oid, -1, physicsClientId=self.env.client)[0]
            kind, size = shape[2], shape[3]
            if kind == p.GEOM_BOX:
                self.boxes.append((np.array(pos[:2]), np.array(size[:2]) / 2))
            else:
                self.circles.append((np.array(pos[:2]), size[1]))

    def distance_to_obstacles(self, points):
        """Distance from each (x, y) point to the nearest obstacle surface. 0 means inside a box."""
        points = np.asarray(points)
        nearest = np.full(points.shape[:-1], np.inf)
        for center, radius in self.circles:
            nearest = np.minimum(nearest, np.linalg.norm(points - center, axis=-1) - radius)
        for center, half in self.boxes:
            outside = np.maximum(np.abs(points - center) - half, 0)
            nearest = np.minimum(nearest, np.linalg.norm(outside, axis=-1))
        return nearest

    def _plan(self, start, goal):
        """Keep the full clearance if any route allows it, otherwise accept a tighter squeeze.

        The last two are only for rescuing a student. The drone itself reaches about 6 cm from its center.
        """
        for share in (1.0, 0.8, 0.6, 0.4, 0.3):
            clearance = share * self.clearance
            route = self._plan_with(clearance, start, goal)
            if route is not None:
                return route
        raise NoRoute(f"no route to the goal, even with {clearance:.2f} m of clearance")

    def _plan_with(self, clearance, start, goal):
        corner = -np.array([self.env.room_w, self.env.room_h]) / 2
        shape = np.round(-2 * corner / self.cell).astype(int) + 1
        centers = corner + self.cell * np.stack(np.indices(shape), axis=-1)
        free = self.distance_to_obstacles(centers) >= clearance

        def to_square(xy):
            return tuple(int(k) for k in np.round((xy - corner) / self.cell))

        first = to_square(start)
        too_close = not free[first]
        if too_close:                                     # get clear of the obstacle first
            gaps = np.where(free, np.linalg.norm(centers - start, axis=-1), np.inf)
            first = tuple(int(k) for k in np.unravel_index(np.argmin(gaps), gaps.shape))
        squares = astar(free, first, to_square(goal))
        if squares is None:
            return None
        middle = squares[:-1] if too_close else squares[1:-1]
        corners = np.array([start, *(centers[s] for s in middle), goal])
        return self._fill_in(self._smooth(corners, clearance))

    def _smooth(self, points, clearance):
        """From each point, jump to the furthest later point that a straight line can safely reach."""
        kept, i = [points[0]], 0
        while i < len(points) - 1:
            j = len(points) - 1
            while j > i + 1 and not self._line_is_safe(points[i], points[j], clearance):
                j -= 1
            kept.append(points[j])
            i = j
        return np.array(kept)

    def _line_is_safe(self, a, b, clearance):
        steps = int(np.ceil(np.linalg.norm(b - a) / 0.02)) + 1
        return self.distance_to_obstacles(np.linspace(a, b, steps)).min() >= clearance

    def _fill_in(self, points, spacing=0.02):
        """Put a point every couple of centimeters so the follower has something to aim at."""
        self.spacing = spacing
        pieces = [points[:1]]
        for a, b in zip(points, points[1:]):
            steps = max(1, round(np.linalg.norm(b - a) / spacing))
            pieces.append(np.linspace(a, b, steps + 1)[1:])
        return np.concatenate(pieces)

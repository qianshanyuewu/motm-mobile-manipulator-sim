"""Shared base-path search and TCP obstacle selection for the two-camera controller."""
from __future__ import annotations

from dataclasses import replace
import heapq
import math

import cv2
import numpy as np

from dual_cam_perception import (
    BEV_X_MIN, BEV_X_MAX, BEV_Y_MIN, BEV_Y_MAX, AvoidanceCommand, ReactiveAvoidanceController,
)
from motm_qp import TCP_INFLUENCE_M, wrap_angle


CELL = 0.10
ORIGIN = np.array([BEV_X_MIN, BEV_Y_MIN])
GRID_SHAPE = (int(round((BEV_Y_MAX - BEV_Y_MIN) / CELL)) + 1,
              int(round((BEV_X_MAX - BEV_X_MIN) / CELL)) + 1)
DIRECTIONS = ((1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1))


def _plan_route(start: np.ndarray, yaw: float, goal: np.ndarray, goal_heading: float,
                obs_xy: np.ndarray, place_standoff: np.ndarray | None = None,
                place_tangent: np.ndarray | None = None,
                previous_entry: np.ndarray | None = None) -> tuple[np.ndarray | None, bool]:
    """Heading-aware grid A*. Translation and rotation have separate time costs."""
    free = np.ones(GRID_SHAPE, dtype=np.uint8)
    xy = np.rint((obs_xy - ORIGIN) / CELL).astype(int)
    inside = (xy[:, 0] >= 0) & (xy[:, 0] < free.shape[1]) & (xy[:, 1] >= 0) & (xy[:, 1] < free.shape[0])
    xy = xy[inside]
    free[xy[:, 1], xy[:, 0]] = 0
    clearance = cv2.distanceTransform(free, cv2.DIST_L2, cv2.DIST_MASK_PRECISE) * CELL
    # Rounded chassis corner radius about the centre is 0.435 m. Inflate
    # the point map and penalize routes with little reserve for tracking error.
    valid = clearance >= 0.48
    if not valid.any():
        return None, False
    cells = np.argwhere(valid)[:, ::-1]
    start_grid = (start - ORIGIN) / CELL
    goal_grid = (goal - ORIGIN) / CELL
    def snap(grid):
        delta = cells - grid
        idx = int(np.argmin(np.sum(delta * delta, axis=1)))
        return tuple(map(int, cells[idx]))
    sx, sy = snap(start_grid)
    gx, gy = snap(goal_grid)
    if math.hypot(sx-start_grid[0], sy-start_grid[1]) * CELL > 0.30:
        return None, False
    # A box can cover the nominal entrance while leaving another part of the
    # same table edge accessible. Keep the substitute on the reachable lane.
    _, components = cv2.connectedComponents(valid.astype(np.uint8), connectivity=4)
    alternate = False
    nominal_reachable = (math.hypot(gx-goal_grid[0], gy-goal_grid[1]) * CELL <= 0.30
                         and components[gy, gx] == components[sy, sx])
    if not nominal_reachable or previous_entry is not None:
        if place_standoff is None or place_tangent is None:
            return None, False
        reachable = cells[components[cells[:, 1], cells[:, 0]] == components[sy, sx]]
        offsets = ORIGIN + CELL * reachable - place_standoff
        along = offsets @ place_tangent
        across = offsets @ np.array([-place_tangent[1], place_tangent[0]])
        lane = reachable[(abs(across) <= 0.12) & (along >= -0.28) & (along <= 0.30)]
        if previous_entry is not None and len(lane):
            # Keep the same entry across depth noise, but revalidate it on each map.
            matching = np.flatnonzero(np.linalg.norm(ORIGIN + CELL * lane - previous_entry, axis=1) < CELL / 2)
            if len(matching):
                gx, gy = lane[matching[0]]
                alternate = True
        if not alternate and not nominal_reachable:
            if not len(lane):
                return None, False
            gx, gy = lane[np.argmin(np.sum((lane - goal_grid) ** 2, axis=1))]
            alternate = True
    initial = (sx, sy, round(yaw / (math.pi / 4)) % 8)
    target_dir = round(goal_heading / (math.pi / 4)) % 8
    costs = {initial: 0.0}
    parent = {}
    opened = [(0.0, 0.0, initial)]
    while opened:
        _, cost, state = heapq.heappop(opened)
        if cost != costs[state]:
            continue
        x, y, heading = state
        if (x, y) == (gx, gy):
            route = [(x, y)]
            while state in parent:
                state = parent[state]
                route.append(state[:2])
            return ORIGIN + CELL * np.array(route[::-1]), alternate
        for h, (dx, dy) in enumerate(DIRECTIONS):
            nx, ny = x + dx, y + dy
            if not (0 <= nx < valid.shape[1] and 0 <= ny < valid.shape[0] and valid[ny, nx]):
                continue
            if dx and dy and not (valid[y, nx] and valid[ny, x]):
                continue
            steps_turn = min((heading - h) % 8, (h - heading) % 8)
            length = CELL * math.hypot(dx, dy)
            travel_time = length / 0.28
            turn_time = steps_turn * (math.pi / 4) / 0.85
            new_cost = cost + travel_time * (1 + 4 * max(0.0, 0.65-clearance[ny, nx])) + turn_time
            if (nx, ny) == (gx, gy):
                new_cost += min((target_dir-h) % 8, (h-target_dir) % 8) * (math.pi / 4) / 0.85
            nxt = (nx, ny, h)
            if new_cost < costs.get(nxt, math.inf):
                costs[nxt] = new_cost
                parent[nxt] = (x, y, heading)
                estimate = CELL * math.hypot(nx-gx, ny-gy) / 0.28
                heapq.heappush(opened, (new_cost + estimate, new_cost, nxt))
    return None, False


def _chord_min_clearance(start: np.ndarray, goal: np.ndarray, obs_xy: np.ndarray) -> float:
    """Minimum distance from the straight segment start->goal to obs_xy."""
    if obs_xy.shape[0] == 0:
        return 9.99
    diff = goal - start
    dist = float(np.linalg.norm(diff))
    if dist < 1e-4:
        return float(np.min(np.linalg.norm(obs_xy - start, axis=1)))
    n_steps = max(2, int(math.ceil(dist / 0.10)) + 1)
    ts = np.linspace(0.0, 1.0, n_steps)[:, None]
    pts = start[None, :] + ts * diff[None, :]
    dmat = np.linalg.norm(pts[:, None, :] - obs_xy[None, :, :], axis=2)
    return float(np.min(dmat))


def _smooth_route_los(route: np.ndarray, obs_xy: np.ndarray, min_clear: float = 0.50) -> np.ndarray:
    """Line-of-sight shortcutting + uniform 0.10 m resampling to remove 8-neighbor grid staircases."""
    if route is None or len(route) <= 2:
        return route
    anchors = [route[0]]
    idx = 0
    n = len(route)
    while idx < n - 1:
        far = n - 1
        while far > idx + 1:
            if _chord_min_clearance(route[idx], route[far], obs_xy) >= min_clear:
                break
            far -= 1
        anchors.append(route[far])
        idx = far
    # Resample smoothly at ~0.10 m spacing so lookahead indexing behaves consistently
    out = [anchors[0]]
    for a, b in zip(anchors[:-1], anchors[1:]):
        dist = float(np.linalg.norm(b - a))
        steps = max(1, int(math.ceil(dist / 0.10)))
        for k in range(1, steps + 1):
            out.append(a + (k / steps) * (b - a))
    return np.asarray(out, dtype=float)


def _route_length(route: np.ndarray) -> float:
    if route is None or len(route) < 2:
        return 0.0
    return float(np.sum(np.linalg.norm(np.diff(route, axis=0), axis=1)))


def _route_still_clear(route: np.ndarray, pos: np.ndarray, obs_xy: np.ndarray, min_clear: float = 0.47) -> bool:
    if route is None or len(route) < 2 or len(obs_xy) == 0:
        return route is not None and len(route) >= 2
    nearest = int(np.argmin(np.linalg.norm(route - pos, axis=1)))
    rem = route[nearest:]
    for a, b in zip(rem[:-1], rem[1:]):
        if _chord_min_clearance(a, b, obs_xy) < min_clear:
            return False
    return True


def search_route(start: np.ndarray, yaw: float, goal: np.ndarray, goal_heading: float,
                 obs_xy: np.ndarray) -> np.ndarray | None:
    route, _ = _plan_route(start, yaw, goal, goal_heading, obs_xy)
    return _smooth_route_los(route, obs_xy) if route is not None else None


class CoordinationController:
    """Compute the base reference and TCP obstacle from the same perceived scene."""

    def __init__(self, base_search: bool = True, tcp_damper: bool = True):
        self.base_search = base_search
        self.tcp_damper = tcp_damper
        self.reactive = ReactiveAvoidanceController()
        self.searches = self.no_path = self.route_steps = 0
        self.tcp_constraint_steps = 0
        self.invalidate_map()

    def invalidate_map(self) -> None:
        self.reactive.reset()
        self.route = None
        self.last_search_step = None
        self.search_state = "idle"
        self.alternate_entry = None
        self.aligning_entry = False
        self.entry_aligned = False
        self.closest_perceived = None
        self.tcp_distance = None
        self.tcp_active = False

    def compute(self, *, phase: str, step: int, odom: tuple[float, float, float],
                tcp: np.ndarray, goal: np.ndarray, pick: np.ndarray | None,
                place: np.ndarray | None, obs_xy: np.ndarray, speed: float,
                enable_avoidance: bool, place_standoff: np.ndarray | None = None,
                place_tangent: np.ndarray | None = None) -> tuple[AvoidanceCommand, np.ndarray | None]:
        pos = np.asarray(odom[:2], dtype=float)
        # During precision docking (FINAL/CLOSING/RELEASE), never let corridor bypass yank the base sideways;
        # during APPROACH_PICK/APPROACH_PLACE, drive straight whenever the direct chord is physically clear.
        docking_precision = phase in ("FINAL_PICK", "CLOSING_PICK", "FINAL_PLACE", "RELEASE_PLACE")
        approach_phase = phase in ("APPROACH_PICK", "APPROACH_PLACE")
        approach_blocked = False
        corridor_bypass = True
        if docking_precision:
            self.reactive.reset()
            corridor_bypass = False
        elif approach_phase and enable_avoidance:
            chord_clear = _chord_min_clearance(pos, goal, obs_xy)
            if chord_clear >= 0.43:
                self.reactive.reset()
                corridor_bypass = False
            else:
                approach_blocked = True

        command = self.reactive.compute(*odom, goal, obs_xy, speed, enable_avoidance, corridor_bypass=corridor_bypass)
        self.closest_perceived = None
        self.tcp_distance = None
        self.tcp_active = False
        axis = None
        if enable_avoidance and pick is not None and place is not None and len(obs_xy):
            direction = place[:2] - pick[:2]
            length = np.linalg.norm(direction)
            if length > 1e-6:
                axis = direction / length
                # The two work surfaces have separate height control; only
                # perceived cells in the intervening corridor are extruded.
                along = (obs_xy - pick[:2]) @ axis
                corridor = obs_xy[(along > 0.50) & (along < length - 0.50)]
                if len(corridor):
                    delta = corridor - tcp[:2]
                    self.closest_perceived = corridor[np.argmin(np.sum(delta * delta, axis=1))]
                    self.tcp_distance = float(np.linalg.norm(tcp[:2] - self.closest_perceived))
                    self.tcp_active = self.tcp_damper and 1e-8 < self.tcp_distance < TCP_INFLUENCE_M
                    self.tcp_constraint_steps += int(self.tcp_active)

        tcp_obstacle = self.closest_perceived if self.tcp_active else None
        use_transit_search = self.base_search and axis is not None and phase in ("LIFT_PICK", "TRANSIT_AVOID")
        use_approach_search = self.base_search and approach_blocked and len(obs_xy) > 0
        if not (use_transit_search or use_approach_search):
            self.search_state = "idle"
            self.route = None
            self.alternate_entry = None
            self.aligning_entry = self.entry_aligned = False
            self.last_search_step = None
            return command, tcp_obstacle

        if self.last_search_step is None or step - self.last_search_step >= 10:
            self.last_search_step = step
            self.searches += 1
            if use_transit_search:
                goal_heading = math.atan2(axis[1], axis[0])
                new_route, alternate = _plan_route(
                    pos, odom[2], goal, goal_heading,
                    obs_xy, place_standoff, place_tangent, self.alternate_entry,
                )
            else:
                to_goal = goal - pos
                goal_heading = math.atan2(to_goal[1], to_goal[0]) if float(np.linalg.norm(to_goal)) > 1e-4 else odom[2]
                new_route, alternate = _plan_route(pos, odom[2], goal, goal_heading, obs_xy)

            if new_route is not None:
                new_route = _smooth_route_los(new_route, obs_xy)
                # Replan hysteresis: keep existing smooth route if still clear and new route isn't >12% shorter
                keep_old = (
                    self.route is not None
                    and len(self.route) >= 2
                    and bool(self.alternate_entry is not None) == bool(alternate)
                    and float(np.linalg.norm(self.route[-1] - new_route[-1])) < 0.18
                    and _route_still_clear(self.route, pos, obs_xy, min_clear=0.47)
                    and _route_length(new_route) > 0.88 * _route_length(self.route[int(np.argmin(np.linalg.norm(self.route - pos, axis=1))):])
                )
                if not keep_old:
                    self.route = new_route
                    self.alternate_entry = self.route[-1] if (use_transit_search and alternate) else None
            else:
                self.route = None
                self.alternate_entry = None
                self.no_path += 1
        self.aligning_entry = self.entry_aligned = False
        if self.route is None:
            self.search_state = "no_path"
            if use_approach_search:
                # Fall back to reactive avoidance if tight approach grid A* finds no snapped cell
                return command, tcp_obstacle
            return replace(command, v_pref=0.0, omega_pref=0.0, active_waypoint=None), tcp_obstacle

        self.search_state = "tracking"
        self.route_steps += 1
        nearest = int(np.argmin(np.linalg.norm(self.route - pos, axis=1)))
        target = self.route[-1]
        for point in self.route[nearest:]:
            if np.linalg.norm(point - pos) >= 0.24:
                target = point
                break
        delta = target - pos
        angle = math.atan2(delta[1], delta[0])
        error = wrap_angle(angle - odom[2])
        if (self.alternate_entry is not None and phase == "TRANSIT_AVOID"
                and np.linalg.norm(pos - self.alternate_entry) < 0.34 and len(self.route) - nearest <= 5):
            # Arrive facing along the work surface before the arm starts reaching.
            self.aligning_entry = True
            angle = math.atan2(place_tangent[1], place_tangent[0])
            error = wrap_angle(angle - odom[2])
            self.entry_aligned = abs(error) < 0.45
            speed = 0.0
        command = replace(
            command,
            v_pref=speed * max(0.0, math.cos(error)) ** 2,
            omega_pref=float(np.clip(3.0 * error, -0.85, 0.85)),
            active_waypoint=target,
            desired_heading_vec=np.array([math.cos(angle), math.sin(angle)]),
        )
        return command, tcp_obstacle

    def reached_place_entry(self, pos: np.ndarray, nominal: np.ndarray) -> bool:
        if self.alternate_entry is not None:
            return self.entry_aligned and np.linalg.norm(pos - self.alternate_entry) < 0.35
        return self.search_state != "no_path" and np.linalg.norm(pos - nominal) < 0.38

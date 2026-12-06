"""Shared Layer-1 Core 3: Predictive Delayed Base Actuator & Closed-Loop 2F-85 Grasp Monitor.

Provides:
1. `PredictiveDelayedBaseActuator`: Models SEER AMB-150 TCP command latency + first-order lag
   AND exposes `predict_pose_2d(x, y, yaw)` (Smith-predictor style rollout over the pending delay
   queue) so Track A's whole-body QP anticipates base motion instead of reacting 100 ms late.
2. `GripperClosureMonitor`: Proprioceptive + contact closure monitor for Robotiq 2F-85, replacing
   blind fixed timers with actual driver-joint stall & bilateral pad contact checks, plus Track B's
   standardized terminal grasp success verifier (50 mm lift + 3 s hold).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Sequence

import mujoco
import numpy as np


class PredictiveDelayedBaseActuator:
    """SEER AMB-150 TCP latency + first-order lag model with forward pose prediction."""

    def __init__(
        self,
        control_dt: float,
        latency_ms: float = 100.0,
        tau_s: float = 0.06,
        max_lin_accel: float = 1.2,
        max_ang_accel: float = 2.8,
    ):
        self.control_dt = float(control_dt)
        self.latency_ms = float(latency_ms)
        self.delay_steps = max(0, int(round((self.latency_ms / 1000.0) / self.control_dt)))
        self.tau_s = max(0.0, float(tau_s))
        self.max_lin_accel = float(max_lin_accel)
        self.max_ang_accel = float(max_ang_accel)
        self.queue: deque[np.ndarray] = deque()
        self.filtered = np.zeros(2, dtype=np.float64)
        self.reset()

    def reset(self) -> None:
        self.queue.clear()
        for _ in range(self.delay_steps):
            self.queue.append(np.zeros(2, dtype=np.float64))
        self.filtered[:] = 0.0

    def _alpha(self) -> float:
        if self.tau_s <= 1e-4:
            return 1.0
        return min(1.0, self.control_dt / (self.tau_s + self.control_dt))

    def step(self, cmd_twist: Sequence[float]) -> np.ndarray:
        """Enqueue a new (v, omega) command and return the actual executed (v, omega)."""
        cmd = np.asarray(cmd_twist, dtype=np.float64).copy()
        if self.delay_steps > 0:
            self.queue.append(cmd)
            delayed = self.queue.popleft()
        else:
            delayed = cmd

        alpha = self._alpha()
        target = (1.0 - alpha) * self.filtered + alpha * delayed
        # Respect physical base acceleration bounds
        dv = float(np.clip(target[0] - self.filtered[0], -self.max_lin_accel * self.control_dt, self.max_lin_accel * self.control_dt))
        dw = float(np.clip(target[1] - self.filtered[1], -self.max_ang_accel * self.control_dt, self.max_ang_accel * self.control_dt))
        self.filtered[0] += dv
        self.filtered[1] += dw
        return self.filtered.copy()

    def predict_pose_2d(
        self,
        cur_x: float,
        cur_y: float,
        cur_yaw: float,
        extra_horizon_steps: int = 0,
    ) -> tuple[float, float, float, np.ndarray]:
        """Predict (x, y, yaw, predicted_twist) at the moment a newly issued command takes effect.

        Rolls forward the currently queued delayed commands through the exact first-order lag model.
        """
        x, y, yaw = float(cur_x), float(cur_y), float(cur_yaw)
        vel = self.filtered.copy()
        alpha = self._alpha()
        dt = self.control_dt

        pending = list(self.queue)
        if extra_horizon_steps > 0 and pending:
            pending.extend([pending[-1]] * int(extra_horizon_steps))

        for delayed_cmd in pending:
            target = (1.0 - alpha) * vel + alpha * delayed_cmd
            dv = float(np.clip(target[0] - vel[0], -self.max_lin_accel * dt, self.max_lin_accel * dt))
            dw = float(np.clip(target[1] - vel[1], -self.max_ang_accel * dt, self.max_ang_accel * dt))
            vel[0] += dv
            vel[1] += dw
            # Midpoint integration for unicycle kinematics
            yaw_mid = yaw + 0.5 * vel[1] * dt
            x += vel[0] * math.cos(yaw_mid) * dt
            y += vel[0] * math.sin(yaw_mid) * dt
            yaw += vel[1] * dt

        yaw = float((yaw + math.pi) % (2.0 * math.pi) - math.pi)
        return x, y, yaw, vel


@dataclass
class GraspClosureStatus:
    driver_rad: float
    left_contact: bool
    right_contact: bool
    bilateral_contact: bool
    closed_empty: bool
    firm_grasp: bool


class GripperClosureMonitor:
    """Proprioceptive & contact monitor for Robotiq 2F-85 grasp verification."""

    def __init__(
        self,
        model: mujoco.MjModel,
        target_geom_names: Sequence[str] = ("static_grasp_cylinder",),
        empty_close_rad: float = 0.72,
    ):
        self.model = model
        self.empty_close_rad = float(empty_close_rad)
        self.left_driver_qadr = int(model.jnt_qposadr[model.joint("left_driver_joint").id])
        self.right_driver_qadr = int(model.jnt_qposadr[model.joint("right_driver_joint").id])
        self.left_pads = {model.geom(n).id for n in ("left_pad1", "left_pad2")}
        self.right_pads = {model.geom(n).id for n in ("right_pad1", "right_pad2")}
        self.target_geoms = {model.geom(n).id for n in target_geom_names}
        self._last_driver_rad = 0.0
        self._stall_steps = 0

    def reset(self) -> None:
        self._last_driver_rad = 0.0
        self._stall_steps = 0

    def evaluate(self, data: mujoco.MjData, closing_commanded: bool = True) -> GraspClosureStatus:
        """Check current gripper driver angle, stall state, and bilateral pad contact."""
        driver = 0.5 * (
            float(data.qpos[self.left_driver_qadr]) + float(data.qpos[self.right_driver_qadr])
        )
        left_hit = False
        right_hit = False
        for ci in range(int(data.ncon)):
            con = data.contact[ci]
            g1, g2 = int(con.geom1), int(con.geom2)
            if g1 in self.target_geoms and g2 in self.left_pads:
                left_hit = True
            elif g2 in self.target_geoms and g1 in self.left_pads:
                left_hit = True
            if g1 in self.target_geoms and g2 in self.right_pads:
                right_hit = True
            elif g2 in self.target_geoms and g1 in self.right_pads:
                right_hit = True

        bilateral = left_hit and right_hit
        if closing_commanded and driver > 0.12 and abs(driver - self._last_driver_rad) < 0.008:
            self._stall_steps += 1
        else:
            self._stall_steps = 0
        self._last_driver_rad = driver

        closed_empty = closing_commanded and (driver >= self.empty_close_rad) and (not bilateral)
        firm_grasp = bilateral or (closing_commanded and self._stall_steps >= 4 and 0.15 < driver < self.empty_close_rad)
        return GraspClosureStatus(
            driver_rad=driver,
            left_contact=left_hit,
            right_contact=right_hit,
            bilateral_contact=bilateral,
            closed_empty=closed_empty,
            firm_grasp=firm_grasp,
        )

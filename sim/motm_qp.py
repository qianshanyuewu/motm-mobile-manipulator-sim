"""Core algorithms for ManipulationOnTheMove reproduction on SEER AMB-150 + UR5 + 2F-85.

Implements:
1. Pure-NumPy convex QP solver with box bounds and optional linear inequalities.
2. Holistic Whole-Body Velocity QP (Haviland NEO / RA-L 2022 + Burgess-Limerick ICRA 2023):
   - Non-holonomic differential-drive base + 6-DoF UR5 unified Jacobian
   - Relaxed task-space tracking via eliminated slack variables
   - Yoshikawa manipulability maximization gradient (critical for 6-DoF UR5)
   - NEO joint-limit velocity dampers & tabletop/base clearance dampers
3. Near-range D435 blind-spot 3D constant-velocity Kalman filter.
4. Reactive Base Controller & On-The-Move grasp state machine with failure recovery.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math

import mujoco
import numpy as np

from core.ur5_kinematics import UR5Kinematics


ARM_JOINTS = (
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
)
ARM_ACTUATORS = (
    "shoulder_pan_servo",
    "shoulder_lift_servo",
    "elbow_servo",
    "wrist_1_servo",
    "wrist_2_servo",
    "wrist_3_servo",
)
WHEEL_JOINTS = ("left_wheel_joint", "right_wheel_joint")
WHEEL_ACTUATORS = ("left_wheel_motor", "right_wheel_motor")


TCP_INFLUENCE_M = 0.60
TCP_STANDOFF_M = 0.25
TCP_DAMPING_GAIN = 0.60


def tcp_approach_speed_limit(distance: float) -> float:
    return TCP_DAMPING_GAIN * (distance - TCP_STANDOFF_M) / (TCP_INFLUENCE_M - TCP_STANDOFF_M)


def wrap_angle(angle: float) -> float:
    return float((angle + math.pi) % (2.0 * math.pi) - math.pi)


def arm_bearing(offset_xy: np.ndarray, chassis_yaw: float) -> float | None:
    """Signed mount-to-TCP azimuth from chassis +X, positive to the left."""
    if float(offset_xy @ offset_xy) <= 0.01:
        return None  # The horizontal projection is too short for a useful bearing.
    return wrap_angle(math.atan2(offset_xy[1], offset_xy[0]) - chassis_yaw)


def base_pose_2d(model: mujoco.MjModel, data: mujoco.MjData, base_body_id: int) -> tuple[float, float, float]:
    """Return (x, y, yaw) of the mobile base in world frame."""
    pos = data.xpos[base_body_id]
    R = data.xmat[base_body_id].reshape(3, 3)
    yaw = float(math.atan2(R[1, 0], R[0, 0]))
    return float(pos[0]), float(pos[1]), yaw


def topdown_rotation(yaw_rad: float = 0.0) -> np.ndarray:
    """TCP +Z pointing straight down [0, 0, -1] with gripper jaw yaw around world Z."""
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    return np.array(
        [
            [c, s, 0.0],
            [s, -c, 0.0],
            [0.0, 0.0, -1.0],
        ],
        dtype=float,
    )


def orientation_error_world(R_des: np.ndarray, R_cur: np.ndarray) -> np.ndarray:
    """Compute world-frame angular velocity error vector driving R_cur -> R_des."""
    quat_err = np.zeros(4)
    rot_err = np.zeros(3)
    mujoco.mju_mat2Quat(quat_err, (R_des @ R_cur.T).ravel())
    mujoco.mju_quat2Vel(rot_err, quat_err, 1.0)
    return rot_err


def solve_qp(
    H: np.ndarray,
    g: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    A_ineq: np.ndarray | None = None,
    b_ineq: np.ndarray | None = None,
    x_init: np.ndarray | None = None,
    max_iter: int = 80,
    tol: float = 1e-7,
) -> np.ndarray:
    """Solve strictly convex QP: min 0.5 x^T H x + g^T x  s.t. lb <= x <= ub, A_ineq x <= b_ineq.

    Uses exact Projected Gauss-Seidel when only box bounds are present, and OSQP-style
    ADMM when linear inequalities are also active. Designed for small dense robotics QPs (n<=16).
    """
    n = H.shape[0]
    H_sym = 0.5 * (H + H.T)
    lb = np.asarray(lb, dtype=float)
    ub = np.asarray(ub, dtype=float)
    # Guard infeasible box bounds gracefully
    mid = 0.5 * (lb + ub)
    infeasible = lb > ub
    if np.any(infeasible):
        lb = np.where(infeasible, mid, lb)
        ub = np.where(infeasible, mid, ub)

    if A_ineq is None or b_ineq is None or len(b_ineq) == 0:
        x = np.clip(np.zeros(n) if x_init is None else x_init.copy(), lb, ub)
        diag = np.maximum(np.diag(H_sym), 1e-9)
        for _ in range(max_iter):
            max_delta = 0.0
            for i in range(n):
                r_i = float(H_sym[i] @ x + g[i]) - H_sym[i, i] * x[i]
                x_new = float(np.clip(-r_i / diag[i], lb[i], ub[i]))
                delta = abs(x_new - x[i])
                if delta > max_delta:
                    max_delta = delta
                x[i] = x_new
            if max_delta < tol:
                break
        return x

    # ADMM for box + linear inequalities:
    # min 0.5 x^T H x + g^T x  s.t.  z1 = x in [lb, ub],  z2 = A x <= b
    A = np.atleast_2d(np.asarray(A_ineq, dtype=float))
    b = np.asarray(b_ineq, dtype=float).ravel()
    m = A.shape[0]
    rho = max(1.0, float(np.mean(np.diag(H_sym))))
    M = H_sym + rho * np.eye(n) + rho * (A.T @ A)
    L = np.linalg.cholesky(M)

    x = np.clip(np.zeros(n) if x_init is None else x_init.copy(), lb, ub)
    z1 = x.copy()
    z2 = np.minimum(A @ x, b)
    u1 = np.zeros(n)
    u2 = np.zeros(m)

    for _ in range(max(max_iter, 120)):
        rhs = -g + rho * (z1 - u1) + rho * (A.T @ (z2 - u2))
        y = np.linalg.solve(L, rhs)
        x_new = np.linalg.solve(L.T, y)

        z1_new = np.clip(x_new + u1, lb, ub)
        Ax = A @ x_new
        z2_new = np.minimum(Ax + u2, b)

        u1 += x_new - z1_new
        u2 += Ax - z2_new

        primal_res = max(float(np.max(np.abs(x_new - z1_new))), float(np.max(np.abs(Ax - z2_new))))
        dual_res = rho * max(
            float(np.max(np.abs(z1_new - z1))),
            float(np.max(np.abs(A.T @ (z2_new - z2)))),
        )
        x, z1, z2 = x_new, z1_new, z2_new
        if primal_res < tol and dual_res < tol:
            break

    return np.clip(x, lb, ub)


@dataclass
class HolisticQPConfig:
    """Parameters for the Haviland/Burgess-Limerick Holistic Whole-Body QP."""

    # Base velocity limits (realistic SEER AMB-150 operational bounds)
    v_min: float = -0.35
    v_max: float = 0.55
    omega_max: float = 0.90

    # UR5 joint velocity limits (rad/s)
    arm_qdot_max: np.ndarray = field(
        default_factory=lambda: np.array([1.6, 1.6, 1.8, 2.2, 2.2, 2.5], dtype=float)
    )

    # NEO joint-limit velocity damper parameters
    damper_influence: float = 0.45  # rad from joint limit where damping activates
    damper_safety: float = 0.08     # rad hard safety margin from joint limit
    damper_gain: float = 2.0        # velocity damper gain eta

    # Elbow singularity avoidance (keep elbow_joint >= elbow_min_abs to prevent straight-arm lock)
    elbow_min_pos: float = 0.28
    elbow_max_pos: float = 2.65

    # Cost weights
    base_v_weight: float = 1.6
    base_omega_weight: float = 1.8
    arm_qdot_weight: float = 0.06
    posture_gain: float = 0.35
    manipulability_gain: float = 2.2

    # End-effector slack weights [vx, vy, vz, wx, wy, wz]
    slack_pos_weight: float = 180.0
    slack_rp_weight: float = 45.0
    slack_yaw_weight: float = 2.0  # Relaxed for rotationally symmetric cylinder on 6-DoF UR5
    carry_heading_limit_rad: float = math.radians(45.0)

    # Tabletop safety velocity damper (prevents TCP from slamming below table clearance)
    enable_table_damper: bool = True
    table_damper_influence: float = 0.06
    table_damper_gain: float = 4.0

    # Multi-point arm body safety damper (elbow + wrist D435 bracket alongside TCP)
    enable_arm_body_dampers: bool = True
    arm_body_influence_m: float = 0.52
    arm_body_standoff_m: float = 0.22

    # Command smoothness & manipulability gradient caching
    manip_update_interval: int = 3
    max_base_lin_accel: float = 1.6
    max_base_ang_accel: float = 3.5


@dataclass
class QPSolution:
    base_v: float
    base_omega: float
    arm_qdot: np.ndarray
    slack: np.ndarray
    manipulability: float
    ee_vel_achieved: np.ndarray


class HolisticWholeBodyQP:
    """Whole-body velocity-level relaxed QP controller (NEO / ManipulationOnTheMove)."""

    def __init__(
        self,
        model: mujoco.MjModel,
        cfg: HolisticQPConfig | None = None,
        home_q: np.ndarray | None = None,
    ):
        self.model = model
        self.cfg = HolisticQPConfig() if cfg is None else cfg
        self.scratch = mujoco.MjData(model)

        self.base_body_id = model.body("mobile_base").id
        self.base_joint_id = model.joint("base_pose").id
        self.base_dof = int(model.jnt_dofadr[self.base_joint_id])
        self.tcp_site_id = model.site("tcp").id
        self.arm_frame_id = model.site("arm_frame").id

        self.arm_joint_ids = np.array([model.joint(n).id for n in ARM_JOINTS], dtype=int)
        self.arm_qpos = np.array([model.jnt_qposadr[j] for j in self.arm_joint_ids], dtype=int)
        self.arm_dofs = np.array([model.jnt_dofadr[j] for j in self.arm_joint_ids], dtype=int)

        # Effective safe joint bounds (narrowed elbow range prevents branch-flipping into singularity)
        limits = model.jnt_range[self.arm_joint_ids].copy()
        limits[2, 0] = max(limits[2, 0], self.cfg.elbow_min_pos)
        limits[2, 1] = min(limits[2, 1], self.cfg.elbow_max_pos)
        self.arm_limits = limits

        self.home_q = (
            np.array([-1.75, -1.30, 1.33, -1.60, -1.57, -0.18], dtype=float)
            if home_q is None
            else np.asarray(home_q, dtype=float).copy()
        )
        self._last_u = np.zeros(8, dtype=float)
        self._jacp = np.zeros((3, model.nv), dtype=float)
        self._jacr = np.zeros((3, model.nv), dtype=float)
        self._kin = UR5Kinematics(model)
        self._solve_count = 0
        self._cached_m_val = 0.0
        self._cached_m_grad = np.zeros(6, dtype=float)

    def whole_body_jacobian(self, data: mujoco.MjData) -> tuple[np.ndarray, np.ndarray]:
        """Return (J_whole [6x8], J_arm [6x6]) in world frame for [v, omega, qdot_1..6]."""
        mujoco.mj_jacSite(self.model, data, self._jacp, self._jacr, self.tcp_site_id)
        _, _, yaw = base_pose_2d(self.model, data, self.base_body_id)
        heading = np.array([math.cos(yaw), math.sin(yaw), 0.0], dtype=float)
        z_body = np.array([0.0, 0.0, 1.0], dtype=float)

        b = self.base_dof
        Jv_p = self._jacp[:, b : b + 3] @ heading
        Jv_r = self._jacr[:, b : b + 3] @ heading
        Jw_p = self._jacp[:, b + 3 : b + 6] @ z_body
        Jw_r = self._jacr[:, b + 3 : b + 6] @ z_body

        J_arm = np.vstack((self._jacp[:, self.arm_dofs], self._jacr[:, self.arm_dofs]))
        J_base = np.column_stack((np.concatenate((Jv_p, Jv_r)), np.concatenate((Jw_p, Jw_r))))
        J_whole = np.hstack((J_base, J_arm))
        return J_whole, J_arm

    @staticmethod
    def _manipulability(J_arm: np.ndarray) -> float:
        jjt = J_arm @ J_arm.T
        det = float(np.linalg.det(jjt))
        return math.sqrt(max(det, 0.0))

    def manipulability_and_gradient(self, data: mujoco.MjData, eps: float = 1e-3) -> tuple[float, np.ndarray]:
        """Compute Yoshikawa manipulability m(q) and gradient dm/dq for the 6-DoF UR5."""
        self.scratch.qpos[:] = data.qpos
        mujoco.mj_kinematics(self.model, self.scratch)
        mujoco.mj_comPos(self.model, self.scratch)

        jacp = np.zeros((3, self.model.nv), dtype=float)
        jacr = np.zeros((3, self.model.nv), dtype=float)
        mujoco.mj_jacSite(self.model, self.scratch, jacp, jacr, self.tcp_site_id)
        J0 = np.vstack((jacp[:, self.arm_dofs], jacr[:, self.arm_dofs]))
        m0 = self._manipulability(J0)

        grad = np.zeros(6, dtype=float)
        q0 = self.scratch.qpos[self.arm_qpos].copy()
        for i in range(6):
            self.scratch.qpos[self.arm_qpos[i]] = q0[i] + eps
            mujoco.mj_kinematics(self.model, self.scratch)
            mujoco.mj_comPos(self.model, self.scratch)
            mujoco.mj_jacSite(self.model, self.scratch, jacp, jacr, self.tcp_site_id)
            Ji = np.vstack((jacp[:, self.arm_dofs], jacr[:, self.arm_dofs]))
            grad[i] = (self._manipulability(Ji) - m0) / eps
            self.scratch.qpos[self.arm_qpos[i]] = q0[i]
        return m0, grad

    def solve(
        self,
        data: mujoco.MjData,
        ee_twist_des: np.ndarray,
        base_twist_pref: np.ndarray,
        arm_posture_ref: np.ndarray | None = None,
        slack_weights: np.ndarray | None = None,
        base_weights: tuple[float, float] | None = None,
        tcp_min_z: float | None = None,
        base_x_max: float | None = None,
        nearest_obs_pt: np.ndarray | None = None,
        obs_min_clearance: float = 0.46,
        freeze_base: bool = False,
        tcp_obstacle_xy: np.ndarray | None = None,
        align_carry_heading: bool = False,
        predicted_base_pose: tuple[float, float, float] | None = None,
        control_dt: float = 0.02,
    ) -> QPSolution:
        """Solve one reactive whole-body velocity QP step."""
        c = self.cfg
        J_whole, J_arm = self.whole_body_jacobian(data)
        if (self._solve_count % max(1, c.manip_update_interval)) == 0:
            self._cached_m_val, self._cached_m_grad = self.manipulability_and_gradient(data)
        else:
            self._cached_m_val = self._manipulability(J_arm)
        self._solve_count += 1
        m_val, m_grad = self._cached_m_val, self._cached_m_grad
        q_arm = data.qpos[self.arm_qpos].copy()

        # Cost weights
        bv_w, bw_w = (c.base_v_weight, c.base_omega_weight) if base_weights is None else base_weights
        w_u = np.array([bv_w, bw_w] + [c.arm_qdot_weight] * 6, dtype=float)
        W_u = np.diag(w_u)

        if slack_weights is None:
            w_s = np.array(
                [
                    c.slack_pos_weight,
                    c.slack_pos_weight,
                    c.slack_pos_weight,
                    c.slack_rp_weight,
                    c.slack_rp_weight,
                    c.slack_yaw_weight,
                ],
                dtype=float,
            )
        else:
            w_s = np.asarray(slack_weights, dtype=float)
        W_s = np.diag(w_s)

        q_ref = self.home_q if arm_posture_ref is None else np.asarray(arm_posture_ref, dtype=float)
        u_pref = np.zeros(8, dtype=float)
        u_pref[0] = float(base_twist_pref[0])
        u_pref[1] = float(base_twist_pref[1])
        u_pref[2:] = np.clip(c.posture_gain * (q_ref - q_arm), -0.6, 0.6)

        # Eliminate slack delta = ee_twist_des - J_whole @ u
        H = W_u + J_whole.T @ W_s @ J_whole
        g = -W_u @ u_pref - J_whole.T @ (w_s * ee_twist_des)
        # Maximize manipulability: subtract lambda_m * grad_m from linear cost on arm velocities
        g[2:] -= c.manipulability_gain * m_grad

        # Box constraints + NEO joint-limit velocity dampers
        lb = np.zeros(8, dtype=float)
        ub = np.zeros(8, dtype=float)
        if freeze_base:
            lb[0], ub[0] = 0.0, 0.0
            lb[1], ub[1] = 0.0, 0.0
        else:
            dv_max = c.max_base_lin_accel * control_dt
            dw_max = c.max_base_ang_accel * control_dt
            lb[0] = max(c.v_min, float(self._last_u[0]) - dv_max)
            ub[0] = min(c.v_max, float(self._last_u[0]) + dv_max)
            lb[1] = max(-c.omega_max, float(self._last_u[1]) - dw_max)
            ub[1] = min(c.omega_max, float(self._last_u[1]) + dw_max)

        denom = max(c.damper_influence - c.damper_safety, 1e-3)
        for i in range(6):
            qmax_dot = float(c.arm_qdot_max[i])
            lo, hi = -qmax_dot, qmax_dot
            d_hi = self.arm_limits[i, 1] - q_arm[i]
            d_lo = q_arm[i] - self.arm_limits[i, 0]
            if d_hi < c.damper_influence:
                hi = min(hi, c.damper_gain * (d_hi - c.damper_safety) / denom)
            if d_lo < c.damper_influence:
                lo = max(lo, -c.damper_gain * (d_lo - c.damper_safety) / denom)
            lb[2 + i] = lo
            ub[2 + i] = hi

        # Optional linear inequality constraints (tabletop Z damper & base lateral table clearance)
        A_rows: list[np.ndarray] = []
        b_vals: list[float] = []

        if align_carry_heading:
            # Bearing of mount -> TCP relative to the chassis. Rigid chassis
            # motion rotates both directions equally; only arm columns remain.
            r = data.site_xpos[self.tcp_site_id, :2] - data.site_xpos[self.arm_frame_id, :2]
            _, _, yaw = base_pose_2d(self.model, data, self.base_body_id)
            bearing = arm_bearing(r, yaw)
            if bearing is not None:
                row = np.zeros(8)
                row[2:] = np.array([-r[1], r[0]]) @ J_whole[:2, 2:] / float(r @ r)
                # Pull in progressively after a side grasp. At or beyond the
                # boundary, forbid further outward rotation without mandating
                # an inward velocity that could conflict with obstacle damping.
                limit = c.carry_heading_limit_rad
                # Leave room to reach out on either side at the next table.
                inner_limit = 0.6 * limit
                desired = float(np.clip(bearing, -inner_limit, inner_limit))
                rate = float(np.clip(1.8 * (desired - bearing), -0.9, 0.9))
                H += 4.0 * np.outer(row, row)
                g -= 4.0 * rate * row
                # Only enforce carry-heading as a hard inequality when no obstacle damper is active,
                # preventing infeasible conflicts that could cause ADMM clipping of safety constraints.
                if tcp_obstacle_xy is None:
                    A_rows.extend((row, -row))
                    b_vals.extend((max(0.0, 3.0 * (limit - bearing)), max(0.0, 3.0 * (limit + bearing))))

        if c.enable_table_damper and tcp_min_z is not None:
            tcp_z = float(data.site_xpos[self.tcp_site_id][2])
            clearance_z = tcp_z - tcp_min_z
            if clearance_z < c.table_damper_influence:
                # Require z_dot = J_whole[2, :] @ u >= -gain * clearance_z  =>  -J_whole[2, :] @ u <= gain * clearance_z
                A_rows.append(-J_whole[2, :].copy())
                b_vals.append(float(c.table_damper_gain * clearance_z))

        # Use delay-predicted base pose (if available) for spatial safety dampers so braking anticipates 100ms lag
        bx_ref, by_ref, yaw_ref = (
            base_pose_2d(self.model, data, self.base_body_id)
            if predicted_base_pose is None
            else predicted_base_pose
        )

        if (not freeze_base) and base_x_max is not None:
            dx_clear = base_x_max - bx_ref
            if dx_clear < 0.12:
                # Base x_dot = cos(yaw) * v <= gain * dx_clear
                row = np.zeros(8, dtype=float)
                row[0] = math.cos(yaw_ref)
                A_rows.append(row)
                b_vals.append(float(3.0 * dx_clear))

        if (not freeze_base) and nearest_obs_pt is not None:
            vec_to_obs = np.asarray(nearest_obs_pt, dtype=float) - np.array([bx_ref, by_ref])
            dist = float(np.linalg.norm(vec_to_obs))
            margin = dist - obs_min_clearance
            if dist > 1e-4 and margin < 0.18:
                n_to_obs = vec_to_obs / dist
                heading = np.array([math.cos(yaw_ref), math.sin(yaw_ref)])
                approach_rate_coeff = float(np.dot(n_to_obs, heading))
                # Only brake forward v when obstacle is genuinely dead-ahead (< 38 deg off nose),
                # never freezing the robot while it is actively steering away around the obstacle!
                if approach_rate_coeff > 0.78:
                    row = np.zeros(8, dtype=float)
                    row[0] = approach_rate_coeff
                    A_rows.append(row)
                    b_vals.append(float(2.2 * margin))

        if tcp_obstacle_xy is not None:
            # RA-L 2024, section V. Positive normal velocity is toward the obstacle.
            # Account for base delay shift on TCP/arm points when predicted_base_pose is supplied.
            cur_bx, cur_by, _ = base_pose_2d(self.model, data, self.base_body_id)
            shift_xy = np.array([bx_ref - cur_bx, by_ref - cur_by], dtype=float)

            tcp_xy_pred = data.site_xpos[self.tcp_site_id, :2] + shift_xy
            to_obstacle = tcp_obstacle_xy - tcp_xy_pred
            distance = float(np.linalg.norm(to_obstacle))
            if 1e-8 < distance < TCP_INFLUENCE_M:
                A_rows.append((to_obstacle / distance) @ J_whole[:2])
                b_vals.append(tcp_approach_speed_limit(distance))

            # Multi-point arm body safety dampers (elbow + wrist D435 bracket)
            if c.enable_arm_body_dampers:
                for pt_name, pt_pos, pt_bid, _ in self._kin.control_points_3d(data):
                    if pt_name == "tcp":
                        continue
                    pt_xy_pred = pt_pos[:2] + shift_xy
                    vec = tcp_obstacle_xy - pt_xy_pred
                    d_pt = float(np.linalg.norm(vec))
                    if 1e-8 < d_pt < c.arm_body_influence_m:
                        J_pt = self._kin.whole_body_point_jacobian(data, pt_pos, pt_bid)
                        denom_pt = max(c.arm_body_influence_m - c.arm_body_standoff_m, 1e-3)
                        v_lim = TCP_DAMPING_GAIN * (d_pt - c.arm_body_standoff_m) / denom_pt
                        A_rows.append((vec / d_pt) @ J_pt[:2])
                        b_vals.append(float(v_lim))

        A_ineq = np.vstack(A_rows) if A_rows else None
        b_ineq = np.array(b_vals, dtype=float) if b_vals else None

        u_star = solve_qp(H, g, lb, ub, A_ineq=A_ineq, b_ineq=b_ineq, x_init=self._last_u)
        self._last_u = u_star.copy()

        ee_vel = J_whole @ u_star
        slack = ee_twist_des - ee_vel
        return QPSolution(
            base_v=float(u_star[0]),
            base_omega=float(u_star[1]),
            arm_qdot=u_star[2:].copy(),
            slack=slack,
            manipulability=m_val,
            ee_vel_achieved=ee_vel,
        )


class BlindSpotKalmanFilter:
    """3D constant-velocity Kalman filter for target tracking through D435 near-range blind spots.

    Models Burgess-Limerick ICRA 2023 perception continuity:
    - Updates with wrist RGB-D world measurements when camera distance >= min_valid_range_m.
    - Smoothly coasts via velocity prediction inside the D435 Min-Z blind spot or temporary occlusion.
    """

    def __init__(
        self,
        process_pos_std: float = 0.004,
        process_vel_std: float = 0.04,
        meas_std: float = 0.008,
        static_damping: float = 0.85,
    ):
        self.x = np.zeros(6, dtype=float)  # [px, py, pz, vx, vy, vz]
        self.P = np.eye(6, dtype=float) * 0.25
        self.q_pos = process_pos_std**2
        self.q_vel = process_vel_std**2
        self.R = np.eye(3, dtype=float) * (meas_std**2)
        self.static_damping = static_damping
        self.initialized = False
        self.blind_steps = 0
        self.update_count = 0

    def reset(self, init_pos: np.ndarray | None = None) -> None:
        self.x[:] = 0.0
        self.P = np.eye(6, dtype=float) * 0.25
        self.initialized = False
        self.blind_steps = 0
        self.update_count = 0
        if init_pos is not None:
            self.x[:3] = np.asarray(init_pos, dtype=float)
            self.P[:3, :3] = np.eye(3) * 0.0025
            self.P[3:, 3:] = np.eye(3) * 0.01
            self.initialized = True

    def predict(self, dt: float) -> np.ndarray:
        if not self.initialized:
            return self.x[:3].copy()
        F = np.eye(6, dtype=float)
        F[0, 3] = dt
        F[1, 4] = dt
        F[2, 5] = dt
        # Mild velocity damping prevents runaway drift for static objects during coasting
        damp = self.static_damping ** (dt / 0.05)
        F[3, 3] = damp
        F[4, 4] = damp
        F[5, 5] = damp
        Q = np.diag([self.q_pos, self.q_pos, self.q_pos, self.q_vel, self.q_vel, self.q_vel]) * dt
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        self.blind_steps += 1
        return self.x[:3].copy()

    def update(self, meas_world: np.ndarray, meas_std: float | None = None) -> np.ndarray:
        z = np.asarray(meas_world, dtype=float)
        if not self.initialized:
            self.reset(z)
            self.update_count = 1
            self.blind_steps = 0
            return self.x[:3].copy()

        H = np.zeros((3, 6), dtype=float)
        H[:3, :3] = np.eye(3)
        R = self.R if meas_std is None else np.eye(3, dtype=float) * (meas_std**2)

        y = z - H @ self.x
        # Innovation gate: reject wild outlier detections (> 12 cm jump)
        if float(np.linalg.norm(y)) > 0.12 and self.update_count >= 3:
            return self.x[:3].copy()

        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        I_KH = np.eye(6) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T
        self.blind_steps = 0
        self.update_count += 1
        return self.x[:3].copy()

    @property
    def position(self) -> np.ndarray:
        return self.x[:3].copy()

    @property
    def velocity(self) -> np.ndarray:
        return self.x[3:].copy()


class DelayedBaseActuator:
    """Simulates SEER AMB-150 TCP command latency + first-order velocity response lag."""

    def __init__(self, control_dt: float, latency_ms: float = 0.0, tau_s: float = 0.06):
        self.control_dt = float(control_dt)
        self.delay_steps = max(0, int(round((latency_ms / 1000.0) / control_dt)))
        self.tau_s = max(0.0, float(tau_s))
        self.queue: deque[np.ndarray] = deque()
        self.filtered = np.zeros(2, dtype=float)
        self.reset()

    def reset(self) -> None:
        self.queue.clear()
        for _ in range(self.delay_steps):
            self.queue.append(np.zeros(2, dtype=float))
        self.filtered[:] = 0.0

    def step(self, cmd_twist: np.ndarray) -> np.ndarray:
        cmd = np.asarray(cmd_twist, dtype=float).copy()
        if self.delay_steps > 0:
            self.queue.append(cmd)
            delayed = self.queue.popleft()
        else:
            delayed = cmd
        if self.tau_s > 1e-4:
            alpha = min(1.0, self.control_dt / (self.tau_s + self.control_dt))
            self.filtered = (1.0 - alpha) * self.filtered + alpha * delayed
        else:
            self.filtered = delayed
        return self.filtered.copy()


@dataclass
class MotMTaskConfig:
    """Parameters for the drive-by pick-and-carry ManipulationOnTheMove task."""

    lane_x: float = -0.02           # Base pass-by corridor X (table front edge is x=0.50, chassis half-width=0.28)
    start_y: float = -1.15          # Starting Y before the table
    goal_y: float = 1.25            # Downstream navigation goal Y after the table
    cruise_speed: float = 0.30      # Desired forward base speed (m/s)
    base_x_max: float = 0.14        # Hard lateral safety boundary (keeps >= 8 cm gap to table front)

    # Task phases & timing
    approach_trigger_y: float = -0.95
    hover_height: float = 0.115     # Height above object center during approach
    grasp_z_offset: float = -0.005  # Grasp offset relative to object center
    lift_height: float = 0.155      # Lift clearance above grasp height

    # Final-phase & pre-closing triggers (Burgess-Limerick)
    final_phase_xy_tol: float = 0.095
    preclose_xy_tol: float = 0.022
    preclose_z_tol: float = 0.048
    close_hold_time: float = 0.24   # Time to allow 2F-85 fingers to clamp firmly while tracking
    max_episode_time: float = 18.0

    # Gains
    pos_gain_approach: float = 3.2
    pos_gain_final: float = 4.5
    pos_gain_lift: float = 3.5
    rot_gain: float = 3.0
    max_ee_lin_vel: float = 0.65
    max_ee_ang_vel: float = 1.8

    # Base reactive modulation & failure recovery
    # If base passes beyond obj_y + recovery_y_offset without grasping, smoothly slow/hold base
    recovery_y_start: float = 0.12
    recovery_y_hold: float = 0.36
    recovery_max_reverse: float = -0.15


def compute_lane_base_preference(
    bx: float,
    by: float,
    yaw: float,
    lane_x: float,
    goal_y: float,
    v_target: float,
    k_lat: float = 1.6,
    k_yaw: float = 2.2,
    omega_max: float = 0.8,
) -> np.ndarray:
    """Compute preferred differential-drive (v, omega) to cruise smoothly along x=lane_x toward goal_y."""
    remaining_y = goal_y - by
    # Smoothly decelerate only near the final navigation goal, with a floor to beat static wheel friction
    if remaining_y <= 0.02 and v_target > 0.0:
        v_cmd = 0.0
    elif remaining_y < 0.30 and v_target > 0.0:
        v_cmd = max(0.08, v_target * (remaining_y / 0.30))
    else:
        v_cmd = v_target

    # Heading along +Y is yaw = +pi/2. Lateral error: if bx < lane_x (too far left), steer right (decrease yaw).
    # For yaw = pi/2 + dyaw: x_dot = v * cos(pi/2 + dyaw) = -v * sin(dyaw).
    # So to move toward +x (when lane_x - bx > 0), we want dyaw < 0!
    lat_err = lane_x - bx
    desired_dyaw = float(np.clip(-k_lat * lat_err, -0.35, 0.35))
    desired_yaw = 0.5 * math.pi + desired_dyaw
    yaw_err = wrap_angle(desired_yaw - yaw)
    omega_cmd = float(np.clip(k_yaw * yaw_err, -omega_max, omega_max))
    return np.array([v_cmd, omega_cmd], dtype=float)

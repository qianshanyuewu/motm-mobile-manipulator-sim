"""Shared Layer-1 Core 1: UR5 8-branch analytical IK, FK link capsules, and 3D multi-point Jacobians.

Exact match to `robot_model.xml` CB3 UR5 kinematics:
- Standard UR5 DH parameters (d1=0.089159, a2=-0.425, a3=-0.39225, d4=0.10915, d5=0.09465, d6=0.0823)
  expressed in `base_link_inertia` frame, with automatic world <-> base_link_inertia and
  TCP <-> wrist_3_link conversion read directly from the compiled MuJoCo model.
- Used by Track A for:
  1) 3-point 3D obstacle velocity dampers (elbow + wrist D435 bracket + TCP) in HolisticWholeBodyQP
  2) Exact FK link capsule self-masking in point clouds (replacing crude 0.92 m cylinder)
- Used by Track B for:
  1) Exact 8-branch IK enumeration for multi-grasp candidates (front, yawed, side, top-down)
  2) Whole-arm swept-path collision & clearance auditing against shelf panels and clutter
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import mujoco
import numpy as np


ARM_JOINT_NAMES = (
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
)

# Exact CB3 UR5 DH parameters matching `sim/robot_model.xml`
UR5_DH = {
    "d1": 0.089159,
    "a2": -0.42500,
    "a3": -0.39225,
    "d4": 0.10915,
    "d5": 0.09465,
    "d6": 0.08230,
}


def _wrap_pi(angle: float) -> float:
    return float((angle + math.pi) % (2.0 * math.pi) - math.pi)


def _dh_mat(theta: float, d: float, a: float, alpha: float) -> np.ndarray:
    ct, st = math.cos(theta), math.sin(theta)
    ca, sa = math.cos(alpha), math.sin(alpha)
    return np.array(
        [
            [ct, -st * ca, st * sa, a * ct],
            [st, ct * ca, -ct * sa, a * st],
            [0.0, sa, ca, d],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def _make_T(R: np.ndarray, p: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


def _inv_T(T: np.ndarray) -> np.ndarray:
    R = T[:3, :3]
    p = T[:3, 3]
    Ti = np.eye(4, dtype=np.float64)
    Ti[:3, :3] = R.T
    Ti[:3, 3] = -R.T @ p
    return Ti


def ur5_fk_wrist3(q: Sequence[float]) -> np.ndarray:
    """Analytical forward kinematics from `base_link_inertia` to `wrist_3_link` (4x4)."""
    q1, q2, q3, q4, q5, q6 = [float(v) for v in q]
    T = _dh_mat(q1, UR5_DH["d1"], 0.0, 0.5 * math.pi)
    T = T @ _dh_mat(q2, 0.0, UR5_DH["a2"], 0.0)
    T = T @ _dh_mat(q3, 0.0, UR5_DH["a3"], 0.0)
    T = T @ _dh_mat(q4, UR5_DH["d4"], 0.0, 0.5 * math.pi)
    T = T @ _dh_mat(q5, UR5_DH["d5"], 0.0, -0.5 * math.pi)
    T = T @ _dh_mat(q6, UR5_DH["d6"], 0.0, 0.0)
    return T


def ur5_ik_wrist3(
    T_base_w3: np.ndarray,
    q_ref: np.ndarray | None = None,
    joint_limits: np.ndarray | None = None,
    pos_tol: float = 1e-4,
    rot_tol: float = 1e-3,
) -> list[np.ndarray]:
    """Closed-form 8-branch analytical inverse kinematics for CB3 UR5.

    Args:
        T_base_w3: Desired 4x4 homogeneous transform of `wrist_3_link` in `base_link_inertia`.
        q_ref: Optional reference joint angles (6,) used to unwrap each joint near q_ref.
        joint_limits: Optional (6, 2) [min, max] bounds to filter/unwrap solutions.
        pos_tol: Verification position tolerance (m).
        rot_tol: Verification rotation Frobenius tolerance.

    Returns:
        List of up to 8 valid (6,) joint solutions, sorted by distance to `q_ref` if provided.
    """
    d1 = UR5_DH["d1"]
    a2 = UR5_DH["a2"]
    a3 = UR5_DH["a3"]
    d4 = UR5_DH["d4"]
    d5 = UR5_DH["d5"]
    d6 = UR5_DH["d6"]

    T = np.asarray(T_base_w3, dtype=np.float64)
    p06 = T[:3, 3]
    z06 = T[:3, 2]
    # Wrist center p05 = p06 - d6 * z06
    p05 = p06 - d6 * z06

    r_xy = math.hypot(p05[0], p05[1])
    if r_xy < abs(d4) - 1e-6:
        return []
    ratio_1 = float(np.clip(d4 / max(r_xy, 1e-12), -1.0, 1.0))
    phi1 = math.atan2(p05[1], p05[0])
    phi2 = math.acos(ratio_1)
    q1_cands = (_wrap_pi(phi1 + phi2 + 0.5 * math.pi), _wrap_pi(phi1 - phi2 + 0.5 * math.pi))

    solutions: list[np.ndarray] = []

    for q1 in q1_cands:
        s1, c1 = math.sin(q1), math.cos(q1)
        # q5 from projection of p06 onto frame-1 Z axis
        num5 = p06[0] * s1 - p06[1] * c1 - d4
        c5 = float(np.clip(num5 / d6, -1.0, 1.0))
        if abs(num5 / d6) > 1.0 + 1e-5:
            continue
        q5_abs = math.acos(c5)
        q5_cands = (q5_abs, -q5_abs) if q5_abs > 1e-6 else (0.0,)

        T01 = _dh_mat(q1, d1, 0.0, 0.5 * math.pi)
        T16 = _inv_T(T01) @ T

        for q5 in q5_cands:
            s5 = math.sin(q5)
            # q6 from T61
            T61 = _inv_T(T16)
            if abs(s5) > 1e-6:
                q6 = _wrap_pi(math.atan2(-T61[1, 2] / s5, T61[0, 2] / s5))
            else:
                q6 = float(q_ref[5]) if q_ref is not None else 0.0

            T45 = _dh_mat(q5, d5, 0.0, -0.5 * math.pi)
            T56 = _dh_mat(q6, d6, 0.0, 0.0)
            T14 = T16 @ _inv_T(T45 @ T56)
            p13 = T14[:3, 3] - d4 * T14[:3, 2]  # Wait: in frame 1, p14 - d4*z_4? Let's use exact p13 = T14 @ [0, -d4, 0, 1]
            p13_exact = (T14 @ np.array([0.0, -d4, 0.0, 1.0]))[:3]
            # Wait: T34 = Rz(q4) Tz(d4) Rx(pi/2); inverse puts origin of frame 3 at [0, -d4, 0] in frame 4!
            # Let's check: T34 @ [0, -d4, 0, 1]^T = Rz(q4) Tz(d4) Rx(pi/2) [0, -d4, 0, 1]^T
            # Rx(pi/2) [0, -d4, 0] = [0, 0, -d4]; + Tz(d4) = [0, 0, 0]! EXACT!
            p13_sq = float(p13_exact[0] ** 2 + p13_exact[1] ** 2)
            c3 = (p13_sq - a2 * a2 - a3 * a3) / (2.0 * a2 * a3)
            if abs(c3) > 1.0 + 1e-5:
                continue
            c3 = float(np.clip(c3, -1.0, 1.0))
            q3_abs = math.acos(c3)
            q3_cands = (q3_abs, -q3_abs) if q3_abs > 1e-6 else (0.0,)

            for q3 in q3_cands:
                # Planar 2-link solve in frame-1 XY plane:
                # p13_x = a2 cos(q2) + a3 cos(q2 + q3) = (a2 + a3 cos q3) cos q2 - (a3 sin q3) sin q2
                # p13_y = a2 sin(q2) + a3 sin(q2 + q3) = (a2 + a3 cos q3) sin q2 + (a3 sin q3) cos q2
                k1 = a2 + a3 * math.cos(q3)
                k2 = a3 * math.sin(q3)
                q2 = _wrap_pi(math.atan2(p13_exact[1], p13_exact[0]) - math.atan2(k2, k1))

                T12 = _dh_mat(q2, 0.0, a2, 0.0)
                T23 = _dh_mat(q3, 0.0, a3, 0.0)
                T34 = _inv_T(T12 @ T23) @ T14
                q4 = _wrap_pi(math.atan2(T34[1, 0], T34[0, 0]))

                q = np.array([q1, q2, q3, q4, q5, q6], dtype=np.float64)

                # Unwrap toward q_ref while respecting joint_limits if given
                if q_ref is not None:
                    for j in range(6):
                        best_val = q[j]
                        best_d = abs(best_val - q_ref[j])
                        for k in (-2, -1, 0, 1, 2):
                            cand = q[j] + k * 2.0 * math.pi
                            if joint_limits is not None and not (joint_limits[j, 0] - 1e-6 <= cand <= joint_limits[j, 1] + 1e-6):
                                continue
                            d = abs(cand - q_ref[j])
                            if d < best_d:
                                best_d = d
                                best_val = cand
                        q[j] = best_val

                if joint_limits is not None:
                    if np.any(q < joint_limits[:, 0] - 1e-5) or np.any(q > joint_limits[:, 1] + 1e-5):
                        continue

                # Exact forward verification
                T_chk = ur5_fk_wrist3(q)
                pos_err = float(np.linalg.norm(T_chk[:3, 3] - T[:3, 3]))
                rot_err = float(np.linalg.norm(T_chk[:3, :3] - T[:3, :3]))
                if pos_err <= pos_tol and rot_err <= rot_tol:
                    # Deduplicate identical solutions
                    if not any(float(np.max(np.abs(q - prev))) < 1e-3 for prev in solutions):
                        solutions.append(q)

    if q_ref is not None and solutions:
        solutions.sort(key=lambda sol: float(np.linalg.norm(sol - q_ref)))
    return solutions


@dataclass(frozen=True)
class LinkCapsule:
    """World-frame capsule (segment p0->p1 with radius r) representing a robot link."""

    name: str
    p0: np.ndarray
    p1: np.ndarray
    radius: float


def _point_to_segment_dist_sq(pts: np.ndarray, p0: np.ndarray, p1: np.ndarray) -> np.ndarray:
    """Vectorized squared distance from N 3D points to segment [p0, p1]."""
    seg = p1 - p0
    seg_len_sq = float(seg @ seg)
    if seg_len_sq < 1e-12:
        diff = pts - p0[None, :]
        return np.sum(diff * diff, axis=1)
    t = np.clip(((pts - p0[None, :]) @ seg) / seg_len_sq, 0.0, 1.0)
    proj = p0[None, :] + t[:, None] * seg[None, :]
    diff = pts - proj
    return np.sum(diff * diff, axis=1)


def extract_arm_capsules_world(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    inflate_m: float = 0.0,
) -> list[LinkCapsule]:
    """Extract accurate world-frame link capsules for the UR5 arm + wrist D435 mount + 2F-85 gripper.

    Uses only MuJoCo kinematics (`data.xpos`, `data.xmat`, `data.site_xpos`), so when called on
    an FK-only `MjData` populated from odometry + joint encoders, it strictly preserves the
    zero-cheat sensor contract.
    """
    capsules: list[LinkCapsule] = []

    def _body_pt(body_name: str, local_p: Sequence[float]) -> np.ndarray:
        b = data.body(body_name)
        return b.xpos + b.xmat.reshape(3, 3) @ np.asarray(local_p, dtype=np.float64)

    # UR5 base pedestal + shoulder housing (z ~ 0.74..0.90 m)
    capsules.append(
        LinkCapsule(
            name="base_shoulder",
            p0=_body_pt("base_link_inertia", [0.0, 0.0, -0.02]),
            p1=_body_pt("shoulder_link", [0.0, 0.0, 0.09]),
            radius=0.085 + inflate_m,
        )
    )
    # Upper arm tube (matches upper_arm_col: fromto="0 0 0.13585 -0.425 0 0.13585" size="0.058")
    capsules.append(
        LinkCapsule(
            name="upper_arm",
            p0=_body_pt("upper_arm_link", [0.0, 0.0, 0.13585]),
            p1=_body_pt("upper_arm_link", [-0.425, 0.0, 0.13585]),
            radius=0.062 + inflate_m,
        )
    )
    # Forearm + elbow housing (matches forearm_elbow_col + forearm_tube_col)
    capsules.append(
        LinkCapsule(
            name="forearm",
            p0=_body_pt("forearm_link", [0.02, 0.0, 0.0165]),
            p1=_body_pt("forearm_link", [-0.39225, 0.0, 0.0165]),
            radius=0.056 + inflate_m,
        )
    )
    # Wrist 1 + Wrist 2 cluster
    capsules.append(
        LinkCapsule(
            name="wrist_12",
            p0=_body_pt("wrist_1_link", [0.0, 0.0, 0.0]),
            p1=_body_pt("wrist_2_link", [0.0, 0.0, 0.0]),
            radius=0.052 + inflate_m,
        )
    )
    # Wrist D435 bracket + housing (matches rgbd_top_plate + rgbd_housing)
    capsules.append(
        LinkCapsule(
            name="wrist_d435_bracket",
            p0=_body_pt("wrist_rgbd_mount", [-0.042, 0.010, 0.084]),
            p1=_body_pt("wrist_rgbd_mount", [+0.042, 0.010, 0.084]),
            radius=0.042 + inflate_m,
        )
    )
    # Coupling + Robotiq 2F-85 body to TCP
    p_w3 = data.body("wrist_3_link").xpos.copy()
    p_tcp = data.site("tcp").xpos.copy()
    capsules.append(
        LinkCapsule(
            name="gripper_2f85",
            p0=p_w3,
            p1=p_tcp,
            radius=0.072 + inflate_m,
        )
    )
    return capsules


def points_inside_arm_capsules(
    pts_world: np.ndarray,
    capsules: Sequence[LinkCapsule],
) -> np.ndarray:
    """Return boolean mask [N] of world 3D points falling inside any link capsule."""
    n = pts_world.shape[0]
    mask = np.zeros(n, dtype=bool)
    if n == 0:
        return mask
    for cap in capsules:
        r2 = cap.radius * cap.radius
        mask |= _point_to_segment_dist_sq(pts_world, cap.p0, cap.p1) <= r2
    return mask


class UR5Kinematics:
    """Model-bound UR5 kinematics, 8-branch IK, and 3D multi-point Jacobian helper.

    Reads exact `base_link_inertia` and `wrist_3_link -> tcp` transforms directly from the
    compiled `MjModel`, so parameter edits in `robot_params.yaml` stay 100% synchronized.
    """

    def __init__(self, model: mujoco.MjModel):
        self.model = model
        self.scratch = mujoco.MjData(model)

        self.base_body_id = model.body("mobile_base").id
        self.base_joint_id = model.joint("base_pose").id
        self.base_qadr = int(model.jnt_qposadr[self.base_joint_id])
        self.base_dadr = int(model.jnt_dofadr[self.base_joint_id])

        self.arm_joint_ids = np.array([model.joint(n).id for n in ARM_JOINT_NAMES], dtype=int)
        self.arm_qpos = np.array([model.jnt_qposadr[j] for j in self.arm_joint_ids], dtype=int)
        self.arm_dofs = np.array([model.jnt_dofadr[j] for j in self.arm_joint_ids], dtype=int)
        self.arm_limits = model.jnt_range[self.arm_joint_ids].copy()

        self.base_inertia_id = model.body("base_link_inertia").id
        self.forearm_body_id = model.body("forearm_link").id
        self.wrist_cam_body_id = model.body("wrist_rgbd_mount").id
        self.wrist3_body_id = model.body("wrist_3_link").id
        self.tcp_site_id = model.site("tcp").id

        # Precompute rigid constant transform T_w3_tcp from compiled model
        mujoco.mj_resetData(model, self.scratch)
        mujoco.mj_kinematics(model, self.scratch)
        T_w_w3 = _make_T(
            self.scratch.body("wrist_3_link").xmat.reshape(3, 3),
            self.scratch.body("wrist_3_link").xpos,
        )
        T_w_tcp = _make_T(
            self.scratch.site("tcp").xmat.reshape(3, 3),
            self.scratch.site("tcp").xpos,
        )
        self.T_w3_tcp = _inv_T(T_w_w3) @ T_w_tcp
        self.T_tcp_w3 = _inv_T(self.T_w3_tcp)

        self._jacp = np.zeros((3, model.nv), dtype=np.float64)
        self._jacr = np.zeros((3, model.nv), dtype=np.float64)

    def set_base_pose_2d(self, data: mujoco.MjData, x: float, y: float, yaw: float, z: float = 0.09) -> None:
        """Set mobile base pose in `data.qpos` without stepping physics."""
        data.qpos[self.base_qadr : self.base_qadr + 3] = [x, y, z]
        data.qpos[self.base_qadr + 3 : self.base_qadr + 7] = [
            math.cos(0.5 * yaw),
            0.0,
            0.0,
            math.sin(0.5 * yaw),
        ]

    def T_world_base_inertia(self, data: mujoco.MjData) -> np.ndarray:
        """Return 4x4 transform of `base_link_inertia` in world frame (requires updated kinematics)."""
        b = data.body("base_link_inertia")
        return _make_T(b.xmat.reshape(3, 3), b.xpos)

    def solve_ik_tcp_world(
        self,
        data: mujoco.MjData,
        T_world_tcp: np.ndarray,
        q_ref: np.ndarray | None = None,
        joint_limits: np.ndarray | None = None,
    ) -> list[np.ndarray]:
        """Solve all 8 analytical UR5 IK branches for a desired world-frame TCP pose (4x4)."""
        T_w_base = self.T_world_base_inertia(data)
        T_base_w3 = _inv_T(T_w_base) @ np.asarray(T_world_tcp, dtype=np.float64) @ self.T_tcp_w3
        limits = self.arm_limits if joint_limits is None else joint_limits
        return ur5_ik_wrist3(T_base_w3, q_ref=q_ref, joint_limits=limits)

    def solve_ik_tcp_for_station(
        self,
        base_xy_yaw: tuple[float, float, float],
        T_world_tcp: np.ndarray,
        q_ref: np.ndarray | None = None,
        joint_limits: np.ndarray | None = None,
    ) -> list[np.ndarray]:
        """Solve 8-branch IK for a candidate base station (bx, by, yaw) using internal scratch MjData."""
        self.set_base_pose_2d(self.scratch, base_xy_yaw[0], base_xy_yaw[1], base_xy_yaw[2])
        mujoco.mj_kinematics(self.model, self.scratch)
        return self.solve_ik_tcp_world(self.scratch, T_world_tcp, q_ref=q_ref, joint_limits=joint_limits)

    def whole_body_point_jacobian(
        self,
        data: mujoco.MjData,
        point_world: np.ndarray,
        body_id: int,
    ) -> np.ndarray:
        """Compute 3x8 linear velocity Jacobian of `point_world` on `body_id` w.r.t. [v, omega, qdot_1..6]."""
        mujoco.mj_jac(self.model, data, self._jacp, None, np.asarray(point_world, dtype=np.float64), int(body_id))
        R_b = data.body("mobile_base").xmat.reshape(3, 3)
        yaw = math.atan2(R_b[1, 0], R_b[0, 0])
        heading = np.array([math.cos(yaw), math.sin(yaw), 0.0], dtype=np.float64)
        z_body = np.array([0.0, 0.0, 1.0], dtype=np.float64)

        b = self.base_dadr
        Jv = self._jacp[:, b : b + 3] @ heading
        Jw = self._jacp[:, b + 3 : b + 6] @ z_body
        J_arm = self._jacp[:, self.arm_dofs]
        return np.hstack((Jv[:, None], Jw[:, None], J_arm))

    def control_points_3d(self, data: mujoco.MjData) -> list[tuple[str, np.ndarray, int, float]]:
        """Return 3 key arm control points for 3D obstacle damping: (name, pos_world, body_id, radius_m).

        1) Elbow (`forearm_link` origin, r=0.065 m)
        2) Wrist D435 bracket (`wrist_rgbd_mount` camera housing center, r=0.060 m)
        3) Gripper TCP (`tcp` site, r=0.075 m)
        """
        elbow_pos = data.body("forearm_link").xpos.copy()
        wcam_b = data.body("wrist_rgbd_mount")
        wcam_pos = wcam_b.xpos + wcam_b.xmat.reshape(3, 3) @ np.array([0.0, 0.011, 0.084], dtype=np.float64)
        tcp_pos = data.site("tcp").xpos.copy()
        return [
            ("elbow", elbow_pos, self.forearm_body_id, 0.065),
            ("wrist_d435", wcam_pos, self.wrist_cam_body_id, 0.060),
            ("tcp", tcp_pos, self.wrist3_body_id, 0.075),
        ]

    def arm_min_clearance_to_geoms(
        self,
        data: mujoco.MjData,
        arm_geom_ids: Sequence[int],
        env_geom_ids: Sequence[int],
        dist_max: float = 0.50,
    ) -> float:
        """Exact signed minimum distance between arm+gripper geoms and environment geoms (m)."""
        min_d = float(dist_max)
        for ag in arm_geom_ids:
            for eg in env_geom_ids:
                d = float(mujoco.mj_geomDistance(self.model, data, int(ag), int(eg), dist_max, None))
                if d < min_d:
                    min_d = d
        return min_d

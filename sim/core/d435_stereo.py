"""Shared Layer-1 Core 2: Realistic D435 50 mm Stereo IR Visibility, FK Self-Masking & Fusion.

Provides:
1. `D435StereoCamera`: Renders `realsense_d435i`, `d435_ir_left`, and `d435_ir_right` and enforces
   true 50 mm stereo IR baseline visibility (left-right depth consistency check + Min-Z cutoff),
   so narrow cracks where only one camera sees the target are accurately marked as invalid stereo depth.
2. `robot_fk_self_mask`: Exact robot self-masking in world 3D point clouds using ONLY odometry +
   UR5 joint encoders (`extract_arm_capsules_world` + AMB-150 chassis/cabinet box), replacing the
   crude 0.92 m cylinder mask in Track A without violating the zero-cheat sensor contract.
3. `WeightedPositionFilter`: Range-variance-weighted 3D position fusion for accurate place-pad
   localization across far external and near wrist RGB-D views.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import cv2
import mujoco
import numpy as np

from .ur5_kinematics import ARM_JOINT_NAMES, extract_arm_capsules_world, points_inside_arm_capsules


@dataclass
class StereoObservation:
    rgb: np.ndarray                 # (H, W, 3) uint8
    depth_raw: np.ndarray           # (H, W) float32 metric depth from center camera
    depth_stereo: np.ndarray        # (H, W) float32 with NaN where stereo/Min-Z invalid
    valid_stereo_mask: np.ndarray   # (H, W) bool: passes Min-Z AND left+right IR visibility
    min_z_valid_mask: np.ndarray    # (H, W) bool: passes Min-Z only
    stereo_occluded_mask: np.ndarray  # (H, W) bool: fails left/right baseline consistency
    p_cam: np.ndarray               # (3,) center camera world pos
    R_cam: np.ndarray               # (3, 3) center camera world rot


class D435StereoCamera:
    """Physically grounded RealSense D435 stereo IR + RGB camera model in MuJoCo."""

    def __init__(
        self,
        model: mujoco.MjModel,
        width: int = 848,
        height: int = 480,
        min_z_m: float | None = None,
        max_z_m: float = 3.5,
        depth_noise_std_m: float = 0.002,
        stereo_consistency_tol_m: float = 0.015,
        rng: np.random.Generator | None = None,
    ):
        self.model = model
        self.width = int(width)
        self.height = int(height)
        # Per Intel D400 datasheet: 848x480 Min-Z = 0.195 m, 640x480 Min-Z = 0.175 m
        if min_z_m is None:
            self.min_z_m = 0.195 if self.width >= 800 else 0.175
        else:
            self.min_z_m = float(min_z_m)
        self.max_z_m = float(max_z_m)
        self.depth_noise_std_m = float(depth_noise_std_m)
        self.stereo_consistency_tol_m = float(stereo_consistency_tol_m)
        self.rng = np.random.default_rng(0) if rng is None else rng

        self.cam_mid_id = model.camera("realsense_d435i").id
        self.cam_left_id = model.camera("d435_ir_left").id
        self.cam_right_id = model.camera("d435_ir_right").id

        self.renderer = mujoco.Renderer(model, height=self.height, width=self.width)

        fovy_rad = math.radians(float(model.cam_fovy[self.cam_mid_id]))
        self.fy = self.height / (2.0 * math.tan(0.5 * fovy_rad))
        self.fx = self.fy
        self.cx = (self.width - 1.0) / 2.0
        self.cy = (self.height - 1.0) / 2.0

        cols, rows = np.meshgrid(np.arange(self.width), np.arange(self.height))
        self._ray_x = ((cols - self.cx) / self.fx).astype(np.float32)
        self._ray_y = ((self.cy - rows) / self.fy).astype(np.float32)

    def close(self) -> None:
        self.renderer.close()

    def __enter__(self) -> "D435StereoCamera":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _check_ir_visibility(
        self,
        pts_world: np.ndarray,
        cam_id: int,
        depth_ir: np.ndarray,
        data: mujoco.MjData,
    ) -> np.ndarray:
        """Check whether 3D world points [N, 3] are unobstructed in IR camera `cam_id`."""
        p_ir = data.cam_xpos[cam_id]
        R_ir = data.cam_xmat[cam_id].reshape(3, 3)
        pts_c = (pts_world - p_ir[None, :]) @ R_ir
        z_ir = -pts_c[:, 2]
        in_front = (z_ir > 0.05) & (z_ir < self.max_z_m)

        u = np.rint(self.cx + self.fx * (pts_c[:, 0] / np.maximum(z_ir, 1e-6))).astype(np.int32)
        v = np.rint(self.cy - self.fy * (pts_c[:, 1] / np.maximum(z_ir, 1e-6))).astype(np.int32)
        in_img = in_front & (u >= 0) & (u < self.width) & (v >= 0) & (v < self.height)

        visible = np.zeros(pts_world.shape[0], dtype=bool)
        if not np.any(in_img):
            return visible
        idx = np.flatnonzero(in_img)
        d_obs = depth_ir[v[idx], u[idx]]
        tol = np.maximum(self.stereo_consistency_tol_m, 0.025 * z_ir[idx])
        # Visible if IR camera sees a surface at approximately the same depth (not blocked by a closer occluder)
        visible[idx] = np.isfinite(d_obs) & (np.abs(d_obs - z_ir[idx]) <= tol)
        return visible

    def observe(self, data: mujoco.MjData, add_noise: bool = True) -> StereoObservation:
        """Render RGB + center/left/right IR depth and compute physically valid stereo depth."""
        self.renderer.disable_depth_rendering()
        self.renderer.update_scene(data, camera=self.cam_mid_id)
        rgb = self.renderer.render().copy()

        self.renderer.enable_depth_rendering()
        self.renderer.update_scene(data, camera=self.cam_mid_id)
        d_mid = self.renderer.render().copy()

        self.renderer.update_scene(data, camera=self.cam_left_id)
        d_left = self.renderer.render().copy()

        self.renderer.update_scene(data, camera=self.cam_right_id)
        d_right = self.renderer.render().copy()
        self.renderer.disable_depth_rendering()

        p_mid = data.cam_xpos[self.cam_mid_id].copy()
        R_mid = data.cam_xmat[self.cam_mid_id].reshape(3, 3).copy()

        min_z_valid = np.isfinite(d_mid) & (d_mid >= self.min_z_m) & (d_mid <= self.max_z_m)
        valid_stereo = np.zeros_like(min_z_valid)

        if np.any(min_z_valid):
            vr, vc = np.where(min_z_valid)
            d_val = d_mid[vr, vc].astype(np.float64)
            pts_c = np.column_stack((self._ray_x[vr, vc] * d_val, self._ray_y[vr, vc] * d_val, -d_val))
            pts_w = p_mid[None, :] + pts_c @ R_mid.T

            vis_l = self._check_ir_visibility(pts_w, self.cam_left_id, d_left, data)
            vis_r = self._check_ir_visibility(pts_w, self.cam_right_id, d_right, data)
            valid_stereo[vr, vc] = vis_l & vis_r

        stereo_occluded = min_z_valid & (~valid_stereo)

        depth_stereo = np.full_like(d_mid, np.nan, dtype=np.float32)
        if np.any(valid_stereo):
            d_out = d_mid[valid_stereo].astype(np.float32)
            if add_noise and self.depth_noise_std_m > 0.0:
                # RealSense stereo noise scales quadratically with Z; keep base std at ~0.5 m
                scale = np.maximum(1.0, (d_out / 0.50) ** 2)
                d_out = d_out + self.rng.normal(0.0, self.depth_noise_std_m, size=d_out.shape).astype(np.float32) * scale
            depth_stereo[valid_stereo] = d_out

        return StereoObservation(
            rgb=rgb,
            depth_raw=d_mid,
            depth_stereo=depth_stereo,
            valid_stereo_mask=valid_stereo,
            min_z_valid_mask=min_z_valid,
            stereo_occluded_mask=stereo_occluded,
            p_cam=p_mid,
            R_cam=R_mid,
        )

    @staticmethod
    def build_crop_tensor(
        depth_stereo: np.ndarray,
        valid_mask: np.ndarray,
        target_mask: np.ndarray,
        center_uv: tuple[int, int] | None = None,
        crop_window: tuple[int, int] = (240, 240),
        out_size: int = 96,
    ) -> np.ndarray:
        """Build 3-channel (out_size, out_size) tensor: [rel_depth, valid_mask, target_mask]."""
        h, w = depth_stereo.shape
        if center_uv is None:
            if np.any(target_mask):
                ys, xs = np.where(target_mask)
                cu, cv_i = int(np.median(xs)), int(np.median(ys))
            else:
                cu, cv_i = w // 2, h // 2
        else:
            cu, cv_i = int(center_uv[0]), int(center_uv[1])

        cw, ch = int(crop_window[0]), int(crop_window[1])
        x0 = max(0, min(w - cw, cu - cw // 2))
        y0 = max(0, min(h - ch, cv_i - ch // 2))
        x1 = min(w, x0 + cw)
        y1 = min(h, y0 + ch)

        d_crop = depth_stereo[y0:y1, x0:x1]
        v_crop = valid_mask[y0:y1, x0:x1].astype(np.float32)
        t_crop = target_mask[y0:y1, x0:x1].astype(np.float32)

        ref_vals = d_crop[v_crop > 0.5]
        ref_z = float(np.median(ref_vals)) if ref_vals.size > 0 else 0.5
        rel_d = np.where(v_crop > 0.5, np.clip((d_crop - ref_z) / 0.5, -1.0, 1.0), 0.0).astype(np.float32)

        c0 = cv2.resize(rel_d, (out_size, out_size), interpolation=cv2.INTER_AREA)
        c1 = cv2.resize(v_crop, (out_size, out_size), interpolation=cv2.INTER_NEAREST)
        c2 = cv2.resize(t_crop, (out_size, out_size), interpolation=cv2.INTER_NEAREST)
        return np.stack((c0, c1, c2), axis=0).astype(np.float32)


def robot_fk_self_mask(
    pts_world: np.ndarray,
    model: mujoco.MjModel,
    fk_data: mujoco.MjData,
    odom_xy_yaw: tuple[float, float, float],
    q_arm: Sequence[float],
    arm_inflate_m: float = 0.045,
) -> np.ndarray:
    """Return boolean mask [N] of world points belonging to the robot (True = robot, False = scene).

    Strictly zero-cheat: populates `fk_data` exclusively from base odometry + UR5 joint encoders,
    then masks AMB-150 chassis/cabinet box plus exact UR5+D435+2F-85 link capsules.
    """
    n = pts_world.shape[0]
    if n == 0:
        return np.zeros(0, dtype=bool)

    bx, by, yaw = odom_xy_yaw
    c_y, s_y = math.cos(yaw), math.sin(yaw)
    rel = pts_world[:, :2] - np.array([bx, by], dtype=np.float64)
    x_fwd = rel[:, 0] * c_y + rel[:, 1] * s_y
    y_left = -rel[:, 0] * s_y + rel[:, 1] * c_y
    # Chassis + cabinet envelope (height <= 0.82 m, matching AMB-150 0.80x0.56 m shell + depth noise margin)
    in_chassis = (np.abs(x_fwd) < 0.49) & (np.abs(y_left) < 0.37) & (pts_world[:, 2] > 0.04) & (pts_world[:, 2] < 0.82)

    # Populate FK scratch data strictly from proprioception
    base_qadr = int(model.jnt_qposadr[model.joint("base_pose").id])
    arm_qpos = np.array([model.jnt_qposadr[model.joint(nm).id] for nm in ARM_JOINT_NAMES], dtype=int)
    fk_data.qpos[base_qadr : base_qadr + 3] = [bx, by, 0.09]
    fk_data.qpos[base_qadr + 3 : base_qadr + 7] = [math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)]
    fk_data.qpos[arm_qpos] = np.asarray(q_arm, dtype=np.float64)
    mujoco.mj_kinematics(model, fk_data)

    capsules = extract_arm_capsules_world(model, fk_data, inflate_m=arm_inflate_m)
    in_arm = points_inside_arm_capsules(pts_world, capsules)
    return in_chassis | in_arm


class WeightedPositionFilter:
    """Range-variance-weighted 3D static position estimator (replaces naive EMA for place pad)."""

    def __init__(self, outlier_gate_m: float = 0.16):
        self.mean: np.ndarray | None = None
        self.var: float = 1.0
        self.outlier_gate_m = float(outlier_gate_m)
        self.count: int = 0

    def reset(self) -> None:
        self.mean = None
        self.var = 1.0
        self.count = 0

    def update(self, meas_xyz: np.ndarray, meas_std_m: float) -> np.ndarray:
        z = np.asarray(meas_xyz, dtype=np.float64)
        r_var = max(float(meas_std_m) ** 2, 1e-8)
        if self.mean is None:
            self.mean = z.copy()
            self.var = r_var
            self.count = 1
            return self.mean.copy()

        if self.count >= 2 and float(np.linalg.norm(z - self.mean)) > self.outlier_gate_m:
            return self.mean.copy()

        # Exact scalar-covariance Bayesian update with small floor so near wrist views still refine
        prior_var = max(self.var, 1e-6)
        k = prior_var / (prior_var + r_var)
        self.mean = self.mean + k * (z - self.mean)
        self.var = (1.0 - k) * prior_var
        self.count += 1
        return self.mean.copy()

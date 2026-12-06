"""Zero-Cheat Dual-Camera Perception, Live RGB-D BEV Map, & Smooth Hysteresis Avoidance.

Strict Sensor Contract (NO privileged object/table/obstacle ground truth passed to controller):
1. External Third-Person RGB-D Camera (`third_person_rgbd`, fixed calibrated pose):
   - Discovers orange grasp target (coarse 3D world pose)
   - Discovers green place zone pad (3D world center + measured tabletop Z)
   - Synthesizes a live, height-buffered Bird's-Eye-View (BEV) textured RGB-D map purely by
     unprojecting 3rd-person RGB + Depth pixels (with robot self-masking & occlusion memory)
   - Maintains a 4-second persistent 2D obstacle occupancy grid so temporary occlusion by the
     robot's tall cabinet never causes obstacle flicker
   - Detects corridor box obstacles purely from depth-cloud clusters (zero color hardcoding)
2. Wrist Eye-in-Hand RealSense D435 (`realsense_d435i`):
   - Computes camera world pose strictly through robot FK (base odometry + UR5 joint encoders)
   - Enforces realistic D435 Min-Z = 0.18 m stereo blind spot + depth noise
   - Provides close-range sub-centimeter target & place-pad refinement for the Kalman filter
3. Stateful Hysteresis S-Curve Base Controller:
   - Commits to a side and smooth rear-corner bypass waypoint until the robot clears the obstacle
   - Eliminates boundary chattering and dead-stop heading braking for continuous graceful arcs
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import mujoco
import numpy as np

from core.d435_stereo import robot_fk_self_mask
from motm_qp import ARM_JOINTS, wrap_angle


# Shared world-to-BEV map bounds covering a generous 3.8 m x 4.4 m editable web sandbox
BEV_X_MIN = -1.80
BEV_X_MAX = 2.00
BEV_Y_MIN = -2.00
BEV_Y_MAX = 2.40
BEV_W = 240
BEV_H = 280


@dataclass
class ThirdPersonObservation:
    rgb: np.ndarray
    pick_world: np.ndarray | None
    pick_bbox: tuple[int, int, int, int] | None
    place_world: np.ndarray | None
    place_bbox: tuple[int, int, int, int] | None
    obstacle_xy: np.ndarray  # [M, 2] persistent 2D obstacle points in world XY
    corridor_obs_bbox: tuple[int, int, int, int] | None
    bev_bgr: np.ndarray  # [BEV_H, BEV_W, 3] textured top-down RGB-D projection from 3rd-person cam
    bev_obs_mask: np.ndarray  # [BEV_H, BEV_W] bool mask of elevated obstacles in BEV
    corridor_obs_bboxes: list[tuple[int, int, int, int]] | None = None
    table_bboxes: list[tuple[int, int, int, int]] | None = None


@dataclass
class WristObservation:
    rgb: np.ndarray
    target_world: np.ndarray | None
    target_depth_m: float
    target_bbox: tuple[int, int, int, int] | None
    place_world: np.ndarray | None
    place_depth_m: float


class ThirdPersonRGBDPerception:
    """External elevated RGB-D camera perception + live RGB-D BEV Splat Map + persistent obstacle memory."""

    def __init__(
        self,
        model: mujoco.MjModel,
        camera_name: str = "third_person_rgbd",
        width: int = 480,
        height: int = 360,
        depth_noise_std_m: float = 0.0035,
        object_half_height: float = 0.055,
        occ_memory_s: float = 4.0,
        rng: np.random.Generator | None = None,
    ):
        self.model = model
        self.camera_id = model.camera(camera_name).id
        self.width = int(width)
        self.height = int(height)
        self.depth_noise_std_m = float(depth_noise_std_m)
        self.object_half_height = float(object_half_height)
        self.occ_memory_s = float(occ_memory_s)
        self.rng = np.random.default_rng(0) if rng is None else rng

        self.renderer = mujoco.Renderer(model, height=self.height, width=self.width)
        fovy_rad = math.radians(float(model.cam_fovy[self.camera_id]))
        self.fy = self.height / (2.0 * math.tan(0.5 * fovy_rad))
        self.fx = self.fy
        self.cx = (self.width - 1.0) / 2.0
        self.cy = (self.height - 1.0) / 2.0

        # Precompute normalized pixel ray grid for fast vectorized unprojection
        cols, rows = np.meshgrid(np.arange(self.width), np.arange(self.height))
        self._ray_x = (cols - self.cx) / self.fx
        self._ray_y = (self.cy - rows) / self.fy

        # Fixed calibrated camera pose (read once from static world rig, never depends on dynamic objects)
        tmp = mujoco.MjData(model)
        mujoco.mj_forward(model, tmp)
        self.p_cam = tmp.cam_xpos[self.camera_id].copy()
        self.R_cam = tmp.cam_xmat[self.camera_id].reshape(3, 3).copy()

        # Persistent 5 cm 2D occupancy grid (timestamps of last observation)
        self._occ_res = 0.05
        self._occ_nx = int(round((BEV_X_MAX - BEV_X_MIN) / self._occ_res)) + 1
        self._occ_ny = int(round((BEV_Y_MAX - BEV_Y_MIN) / self._occ_res)) + 1
        self._occ_last_seen = np.full((self._occ_ny, self._occ_nx), -1e9, dtype=np.float64)

        # Persistent textured Bird's-Eye-View RGB-D splat canvas (1 cm/px)
        self._bev_bgr = np.full((BEV_H, BEV_W, 3), (26, 28, 32), dtype=np.uint8)
        self._bev_has_color = np.zeros((BEV_H, BEV_W), dtype=bool)
        self._bev_obs_last_seen = np.full((BEV_H, BEV_W), -1e9, dtype=np.float64)
        self._fk_data = mujoco.MjData(model)

    def close(self) -> None:
        self.renderer.close()

    def clear_memory(self) -> None:
        """Clear persistent occupancy & BEV history (e.g. on reset or camera tripod reposition)."""
        self._occ_last_seen[:] = -1e9
        self._bev_bgr[:] = (26, 28, 32)
        self._bev_has_color[:] = False
        self._bev_obs_last_seen[:] = -1e9

    def sync_camera_pose(self, data: mujoco.MjData, clear_occ: bool = True) -> None:
        """Re-read calibrated external tripod rig extrinsics & intrinsics after user moves tripod."""
        mujoco.mj_forward(self.model, data)
        fovy_rad = math.radians(float(self.model.cam_fovy[self.camera_id]))
        self.fy = self.height / (2.0 * math.tan(0.5 * fovy_rad))
        self.fx = self.fy
        cols, rows = np.meshgrid(np.arange(self.width), np.arange(self.height))
        self._ray_x = (cols - self.cx) / self.fx
        self._ray_y = (self.cy - rows) / self.fy
        self.p_cam = data.cam_xpos[self.camera_id].copy()
        self.R_cam = data.cam_xmat[self.camera_id].reshape(3, 3).copy()
        if clear_occ:
            self.clear_memory()

    def _unproject_mask(self, depth: np.ndarray, mask: np.ndarray) -> np.ndarray:
        valid = mask & np.isfinite(depth) & (depth > 0.25) & (depth < 6.5)
        if not np.any(valid):
            return np.empty((0, 3), dtype=float)
        d = depth[valid].astype(np.float64)
        if self.depth_noise_std_m > 0.0:
            d = d + self.rng.normal(0.0, self.depth_noise_std_m, size=d.shape)
        pts_cam = np.column_stack((self._ray_x[valid] * d, self._ray_y[valid] * d, -d))
        return self.p_cam + pts_cam @ self.R_cam.T

    def _project_world_points(self, pts_w: np.ndarray) -> np.ndarray:
        """Project world 3D points back into 3rd-person camera pixel coordinates [u, v]."""
        pts_cam = (pts_w - self.p_cam) @ self.R_cam
        z_neg = -pts_cam[:, 2]
        valid = z_neg > 0.15
        if not np.any(valid):
            return np.empty((0, 2), dtype=int)
        u = self.cx + self.fx * (pts_cam[valid, 0] / z_neg[valid])
        v = self.cy - self.fy * (pts_cam[valid, 1] / z_neg[valid])
        in_img = (u >= 0) & (u < self.width) & (v >= 0) & (v < self.height)
        return np.column_stack((u[in_img], v[in_img])).astype(int)

    @staticmethod
    def _largest_component(mask: np.ndarray, min_pixels: int) -> tuple[np.ndarray | None, tuple[int, int, int, int] | None]:
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        if num_labels <= 1:
            return None, None
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        area = int(stats[largest, cv2.CC_STAT_AREA])
        if area < min_pixels:
            return None, None
        x0 = int(stats[largest, cv2.CC_STAT_LEFT])
        y0 = int(stats[largest, cv2.CC_STAT_TOP])
        w = int(stats[largest, cv2.CC_STAT_WIDTH])
        h = int(stats[largest, cv2.CC_STAT_HEIGHT])
        return (labels == largest), (x0, y0, x0 + w, y0 + h)

    def observe(
        self,
        data: mujoco.MjData,
        robot_odom_xy_yaw: tuple[float, float, float],
        sim_time: float = 0.0,
        q_arm: np.ndarray | None = None,
    ) -> ThirdPersonObservation:
        """Render third-person RGB-D and extract targets, persistent 2D obstacle cloud, and RGB-D BEV."""
        self.renderer.disable_depth_rendering()
        self.renderer.update_scene(data, camera=self.camera_id)
        rgb = self.renderer.render().copy()

        self.renderer.enable_depth_rendering()
        self.renderer.update_scene(data, camera=self.camera_id)
        depth = self.renderer.render().copy()
        self.renderer.disable_depth_rendering()

        r = rgb[:, :, 0].astype(np.float32)
        g = rgb[:, :, 1].astype(np.float32)
        b = rgb[:, :, 2].astype(np.float32)

        # 1. Orange target tumbler discovery
        orange_raw = (r > 95) & (r > 1.45 * g) & (g > 1.15 * b) & (b < 125)
        orange_mask, pick_bbox = self._largest_component(orange_raw, min_pixels=18)
        pick_world = None
        if orange_mask is not None:
            pts = self._unproject_mask(depth, orange_mask)
            if pts.shape[0] >= 12:
                z_top = float(np.percentile(pts[:, 2], 95.0))
                c_xy = np.median(pts[:, :2], axis=0)
                ray_xy = c_xy - self.p_cam[:2]
                rn = float(np.linalg.norm(ray_xy))
                if rn > 1e-4:
                    c_xy = c_xy + 0.022 * (ray_xy / rn)
                pick_world = np.array([float(c_xy[0]), float(c_xy[1]), z_top - self.object_half_height], dtype=float)

        # 2. Green place-zone pad discovery (gives both XY and measured tabletop Z!)
        green_raw = (g > 90) & (g > 1.35 * r) & (g > 1.25 * b)
        green_mask, place_bbox = self._largest_component(green_raw, min_pixels=40)
        place_world = None
        if green_mask is not None:
            pts = self._unproject_mask(depth, green_mask)
            if pts.shape[0] >= 25:
                c_xyz = np.median(pts, axis=0)
                place_world = np.array([float(c_xyz[0]), float(c_xyz[1]), float(c_xyz[2])], dtype=float)

        # 3. Full-resolution scene unprojection (stride=1 at 5 Hz -> stripe-free photographic RGB-D BEV!)
        d_sub = depth
        rgb_sub = rgb
        rx_sub = self._ray_x
        ry_sub = self._ray_y
        valid = np.isfinite(d_sub) & (d_sub > 0.30) & (d_sub < 6.4)
        vr, vc = np.where(valid)
        d_val = d_sub[valid].astype(np.float64)
        col_val = rgb_sub[valid]  # RGB uint8 [N, 3]
        pts_cam = np.column_stack((rx_sub[valid] * d_val, ry_sub[valid] * d_val, -d_val))
        pts_w = self.p_cam + pts_cam @ self.R_cam.T

        # Mask out robot's own footprint using ONLY robot odometry (+ UR5 joint encoders when provided)
        if q_arm is not None:
            not_robot_all = ~robot_fk_self_mask(pts_w, self.model, self._fk_data, robot_odom_xy_yaw, q_arm)
        else:
            bx, by, yaw = robot_odom_xy_yaw
            c_y, s_y = math.cos(yaw), math.sin(yaw)
            rel_all = pts_w[:, :2] - np.array([bx, by])
            x_fwd_all = rel_all[:, 0] * c_y + rel_all[:, 1] * s_y
            y_left_all = -rel_all[:, 0] * s_y + rel_all[:, 1] * c_y
            in_chassis_all = (np.abs(x_fwd_all) < 0.49) & (np.abs(y_left_all) < 0.37) & (pts_w[:, 2] > 0.04)
            in_arm_all = (pts_w[:, 2] > 0.78) & (np.hypot(rel_all[:, 0], rel_all[:, 1]) < 0.92)
            not_robot_all = ~(in_chassis_all | in_arm_all)

        # --- 3A. Synthesize textured Bird's-Eye-View (BEV) RGB-D map strictly from 3rd-person camera ---
        in_bev = (
            not_robot_all
            & (pts_w[:, 0] >= BEV_X_MIN)
            & (pts_w[:, 0] < BEV_X_MAX)
            & (pts_w[:, 1] >= BEV_Y_MIN)
            & (pts_w[:, 1] < BEV_Y_MAX)
            & (pts_w[:, 2] > -0.05)
            & (pts_w[:, 2] < 1.35)
        )
        if np.any(in_bev):
            bp = pts_w[in_bev]
            bc = col_val[in_bev]  # RGB
            # Sort ascending by Z so higher surfaces (tabletops, cardboard box tops, cup) overwrite floor cleanly
            z_ord = np.argsort(bp[:, 2])
            bp = bp[z_ord]
            bc = bc[z_ord]

            px = np.clip(((bp[:, 0] - BEV_X_MIN) / (BEV_X_MAX - BEV_X_MIN) * (BEV_W - 1)).astype(np.int32), 0, BEV_W - 1)
            py = np.clip(((BEV_Y_MAX - bp[:, 1]) / (BEV_Y_MAX - BEV_Y_MIN) * (BEV_H - 1)).astype(np.int32), 0, BEV_H - 1)

            frame_bgr = np.zeros((BEV_H, BEV_W, 3), dtype=np.uint8)
            frame_hit = np.zeros((BEV_H, BEV_W), dtype=bool)
            # Write BGR directly (RGB reversed)
            frame_bgr[py, px, 0] = bc[:, 2]
            frame_bgr[py, px, 1] = bc[:, 1]
            frame_bgr[py, px, 2] = bc[:, 0]
            frame_hit[py, px] = True

            # Fill sparse oblique-projection cracks cleanly via 2-pass morphological dilate on unobserved cells
            k3 = np.ones((3, 3), np.uint8)
            for _ in range(2):
                dilated_bgr = cv2.dilate(frame_bgr, k3, iterations=1)
                dilated_hit = cv2.dilate(frame_hit.astype(np.uint8), k3, iterations=1) > 0
                fill_gaps = (~frame_hit) & dilated_hit
                frame_bgr[fill_gaps] = dilated_bgr[fill_gaps]
                frame_hit = frame_hit | fill_gaps

            # Merge into persistent BEV canvas (newly seen pixels blend smoothly; occluded pixels persist!)
            first_seen = frame_hit & (~self._bev_has_color)
            update_seen = frame_hit & self._bev_has_color
            self._bev_bgr[first_seen] = frame_bgr[first_seen]
            if np.any(update_seen):
                self._bev_bgr[update_seen] = (
                    0.55 * frame_bgr[update_seen].astype(np.float32)
                    + 0.45 * self._bev_bgr[update_seen].astype(np.float32)
                ).astype(np.uint8)
            self._bev_has_color |= frame_hit

            # Stamp obstacle mask in BEV resolution (elevated objects above z=0.08m, excluding orange cup)
            elev_mask = bp[:, 2] > 0.08
            if pick_world is not None:
                near_cup = (np.hypot(bp[:, 0] - pick_world[0], bp[:, 1] - pick_world[1]) < 0.075) & (
                    bp[:, 2] > pick_world[2] - 0.06
                )
                elev_mask &= ~near_cup
            if np.any(elev_mask):
                self._bev_obs_last_seen[py[elev_mask], px[elev_mask]] = sim_time

        bev_obs_mask = (sim_time - self._bev_obs_last_seen) <= self.occ_memory_s

        # --- 3B. Persistent 5 cm 2D Obstacle Occupancy Grid (with visible-floor clearing for moved/removed boxes!) ---
        # First: clear cells where 3rd-person camera directly observes bare floor (z < 0.045m, outside robot),
        # so moving/deleting a box mid-run clears its ghost within 0.2s, while occluded boxes behind cabinet persist!
        floor_mask = not_robot_all & (pts_w[:, 2] > -0.05) & (pts_w[:, 2] < 0.045)
        pts_floor = pts_w[floor_mask]
        if pts_floor.shape[0] > 0:
            fix = np.round((pts_floor[:, 0] - BEV_X_MIN) / self._occ_res).astype(np.int32)
            fiy = np.round((pts_floor[:, 1] - BEV_Y_MIN) / self._occ_res).astype(np.int32)
            fin = (fix >= 0) & (fix < self._occ_nx) & (fiy >= 0) & (fiy < self._occ_ny)
            self._occ_last_seen[fiy[fin], fix[fin]] = -1e9

        h_mask = not_robot_all & (pts_w[:, 2] > 0.08) & (pts_w[:, 2] < 1.35)
        pts_obs = pts_w[h_mask]
        if pick_world is not None and pts_obs.shape[0] > 0:
            near_pick = (np.hypot(pts_obs[:, 0] - pick_world[0], pts_obs[:, 1] - pick_world[1]) < 0.075) & (
                pts_obs[:, 2] > pick_world[2] - 0.06
            )
            pts_obs = pts_obs[~near_pick]

        if pts_obs.shape[0] > 0:
            ix = np.round((pts_obs[:, 0] - BEV_X_MIN) / self._occ_res).astype(np.int32)
            iy = np.round((pts_obs[:, 1] - BEV_Y_MIN) / self._occ_res).astype(np.int32)
            in_grid = (ix >= 0) & (ix < self._occ_nx) & (iy >= 0) & (iy < self._occ_ny)
            self._occ_last_seen[iy[in_grid], ix[in_grid]] = sim_time

        # Emit all obstacle cells observed within the last `occ_memory_s` seconds
        occ_iy, occ_ix = np.where((sim_time - self._occ_last_seen) <= self.occ_memory_s)
        if occ_ix.size > 0:
            obs_xy = np.column_stack(
                (BEV_X_MIN + occ_ix * self._occ_res, BEV_Y_MIN + occ_iy * self._occ_res)
            ).astype(float)
        else:
            obs_xy = np.empty((0, 2), dtype=float)

        # --- 3C. Zero-Cheat 3D Semantic Segmentation: Tables vs Floor-Resting Cardboard Box Obstacles ---
        corridor_obs_bboxes, table_bboxes = self._segment_tables_and_boxes(
            pts_w=pts_w,
            vr=vr,
            vc=vc,
            not_robot_all=not_robot_all,
            orange_mask=orange_mask,
            green_mask=green_mask,
        )
        corridor_obs_bbox = corridor_obs_bboxes[0] if corridor_obs_bboxes else None

        return ThirdPersonObservation(
            rgb=rgb,
            pick_world=pick_world,
            pick_bbox=pick_bbox,
            place_world=place_world,
            place_bbox=place_bbox,
            obstacle_xy=obs_xy,
            corridor_obs_bbox=corridor_obs_bbox,
            bev_bgr=self._bev_bgr.copy(),
            bev_obs_mask=bev_obs_mask,
            corridor_obs_bboxes=corridor_obs_bboxes,
            table_bboxes=table_bboxes,
        )

    def _segment_tables_and_boxes(
        self,
        pts_w: np.ndarray,
        vr: np.ndarray,
        vc: np.ndarray,
        not_robot_all: np.ndarray,
        orange_mask: np.ndarray | None,
        green_mask: np.ndarray | None,
    ) -> tuple[list[tuple[int, int, int, int]], list[tuple[int, int, int, int]]]:
        """Classify elevated 3D depth clusters into hollow tables vs solid floor-resting boxes.

        Zero-cheat & target-independent: does NOT rely on pick/place markers to exclude tables,
        so empty tables (after cup pickup), rotated tables, and partially occluded tables are
        never misclassified as cardboard boxes.
        """
        if pts_w.shape[0] < 40:
            return [], []

        # Per-pixel world Z map & robot silhouette mask for fast 2D solidity / occlusion checks
        z_img = np.full((self.height, self.width), np.nan, dtype=np.float32)
        z_img[vr, vc] = pts_w[:, 2].astype(np.float32)
        robot_img = np.zeros((self.height, self.width), dtype=bool)
        if np.any(~not_robot_all):
            robot_img[vr[~not_robot_all], vc[~not_robot_all]] = True

        keep = not_robot_all & (pts_w[:, 2] > 0.06) & (pts_w[:, 2] < 1.20)
        if orange_mask is not None:
            keep &= ~orange_mask[vr, vc]
        if not np.any(keep):
            return [], []

        obs_pts = pts_w[keep]
        obs_r = vr[keep]
        obs_c = vc[keep]

        # 3 cm World XY grid for Stage 1 (tabletop plane + hollow-underneath detection)
        res_t = 0.03
        nx_t = int(round((BEV_X_MAX - BEV_X_MIN) / res_t)) + 1
        ny_t = int(round((BEV_Y_MAX - BEV_Y_MIN) / res_t)) + 1
        ix_t = np.round((obs_pts[:, 0] - BEV_X_MIN) / res_t).astype(np.int32)
        iy_t = np.round((obs_pts[:, 1] - BEV_Y_MIN) / res_t).astype(np.int32)
        in_gt = (ix_t >= 0) & (ix_t < nx_t) & (iy_t >= 0) & (iy_t < ny_t)
        obs_pts, obs_r, obs_c = obs_pts[in_gt], obs_r[in_gt], obs_c[in_gt]
        ix_t, iy_t = ix_t[in_gt], iy_t[in_gt]
        if obs_pts.shape[0] < 30:
            return [], []

        # --- Stage 1: Elevated flat hollow tabletop detection ---
        upper = (obs_pts[:, 2] >= 0.62) & (obs_pts[:, 2] <= 1.15)
        table_xy_mask = np.zeros((ny_t, nx_t), dtype=np.uint8)
        table_bboxes: list[tuple[int, int, int, int]] = []
        k3 = np.ones((3, 3), np.uint8)

        if int(np.count_nonzero(upper)) >= 40:
            u_grid = np.zeros((ny_t, nx_t), dtype=np.uint8)
            u_grid[iy_t[upper], ix_t[upper]] = 255
            u_grid = cv2.morphologyEx(u_grid, cv2.MORPH_CLOSE, k3)
            n_u, u_lbl, _, _ = cv2.connectedComponentsWithStats(u_grid, connectivity=8)

            pt_ulbl = np.zeros(obs_pts.shape[0], dtype=np.int32)
            pt_ulbl[upper] = u_lbl[iy_t[upper], ix_t[upper]]

            for cid in range(1, n_u):
                cm = pt_ulbl == cid
                if int(np.count_nonzero(cm)) < 40:
                    continue
                cpts = obs_pts[cm]
                z = cpts[:, 2]
                z10, z50, z90 = np.percentile(z, [10.0, 50.0, 90.0])
                # Tabletops are flat horizontal surfaces above ~0.64 m
                if z50 < 0.64 or (z90 - z10) > 0.12:
                    continue

                c_ix, c_iy = ix_t[cm], iy_t[cm]
                top_cells_grid = np.zeros((ny_t, nx_t), dtype=np.uint8)
                top_cells_grid[c_iy, c_ix] = 255
                top_cell_count = int(np.count_nonzero(top_cells_grid))
                top_area = top_cell_count * (res_t**2)
                if top_area < 0.08:
                    continue

                # Convex hull of tabletop in World XY (+1 cell = 3 cm margin for apron & 4 legs)
                pts_grid = np.column_stack((c_ix, c_iy)).astype(np.int32)
                hull = cv2.convexHull(pts_grid)
                cand_mask = np.zeros((ny_t, nx_t), dtype=np.uint8)
                cv2.fillConvexPoly(cand_mask, hull, 255)
                cand_mask_pad = cv2.dilate(cand_mask, k3, iterations=1)

                # Verify hollow underneath: mid-lower height band [0.10, z50 - 0.14] has only thin legs
                in_fp = cand_mask_pad[iy_t, ix_t] > 0
                mid_under = in_fp & (obs_pts[:, 2] >= 0.10) & (obs_pts[:, 2] <= z50 - 0.14)
                if np.any(mid_under):
                    mid_grid = np.zeros((ny_t, nx_t), dtype=np.uint8)
                    mid_grid[iy_t[mid_under], ix_t[mid_under]] = 255
                    mid_cell_count = int(np.count_nonzero(mid_grid))
                else:
                    mid_cell_count = 0
                if (mid_cell_count / max(1, top_cell_count)) >= 0.20:
                    # Solid tall column/crate, not a hollow table
                    continue

                table_xy_mask |= cand_mask_pad
                tr, tc = obs_r[in_fp], obs_c[in_fp]
                if tr.size >= 20:
                    table_bboxes.append((int(tc.min()), int(tr.min()), int(tc.max()) + 1, int(tr.max()) + 1))

        # --- Stage 2: Cluster remaining non-table obstacles in World XY (2.5 cm resolution) ---
        non_tbl = table_xy_mask[iy_t, ix_t] == 0
        if green_mask is not None:
            non_tbl &= ~green_mask[obs_r, obs_c]
        rem_pts = obs_pts[non_tbl]
        rem_r = obs_r[non_tbl]
        rem_c = obs_c[non_tbl]
        if rem_pts.shape[0] < 40:
            return [], table_bboxes

        res_b = 0.025
        nx_b = int(round((BEV_X_MAX - BEV_X_MIN) / res_b)) + 1
        ny_b = int(round((BEV_Y_MAX - BEV_Y_MIN) / res_b)) + 1
        ix_b = np.clip(np.round((rem_pts[:, 0] - BEV_X_MIN) / res_b).astype(np.int32), 0, nx_b - 1)
        iy_b = np.clip(np.round((rem_pts[:, 1] - BEV_Y_MIN) / res_b).astype(np.int32), 0, ny_b - 1)

        b_grid = np.zeros((ny_b, nx_b), dtype=np.uint8)
        b_grid[iy_b, ix_b] = 255
        b_grid = cv2.morphologyEx(b_grid, cv2.MORPH_CLOSE, k3)
        n_b, b_lbl, _, _ = cv2.connectedComponentsWithStats(b_grid, connectivity=8)
        pt_blbl = b_lbl[iy_b, ix_b]

        # --- Stage 3: Per-cluster geometric verification (solid floor-resting box) ---
        box_candidates: list[tuple[int, tuple[int, int, int, int]]] = []
        for cid in range(1, n_b):
            cm = pt_blbl == cid
            n_pts = int(np.count_nonzero(cm))
            if n_pts < 55:
                continue

            cpts = rem_pts[cm]
            z = cpts[:, 2]
            z10, z50, z95 = np.percentile(z, [10.0, 50.0, 95.0])

            # Substantial 3D horizontal footprint (rejects lone thin table legs)
            c_ix, c_iy = ix_b[cm], iy_b[cm]
            fp_grid = np.zeros((ny_b, nx_b), dtype=np.uint8)
            fp_grid[c_iy, c_ix] = 255
            area_m2 = int(np.count_nonzero(fp_grid)) * (res_b**2)
            dx = float(np.percentile(cpts[:, 0], 98.0) - np.percentile(cpts[:, 0], 2.0))
            dy = float(np.percentile(cpts[:, 1], 98.0) - np.percentile(cpts[:, 1], 2.0))
            if area_m2 < 0.032 or max(dx, dy) < 0.14:
                continue

            # Exact 2D camera bbox + solidity / hollowness check
            cr, cc = rem_r[cm], rem_c[cm]
            x0, x1 = int(cc.min()), int(cc.max()) + 1
            y0, y1 = int(cr.min()), int(cr.max()) + 1
            bw, bh = x1 - x0, y1 - y0
            if bw < 12 or bh < 12:
                continue

            obj_mask = np.zeros((bh, bw), dtype=bool)
            obj_mask[cr - y0, cc - x0] = True
            fill_all = float(obj_mask.mean())
            low_fill = float(obj_mask[bh // 2 :, :].mean())
            lx0 = int(0.2 * bw)
            lx1 = max(lx0 + 1, int(0.8 * bw))
            sub_z = z_img[y0 + bh // 2 : y1, x0 + lx0 : x0 + lx1]
            low_mid_floor = float(np.mean(np.isfinite(sub_z) & (sub_z < 0.05)))

            if fill_all < 0.42 or low_fill < 0.30 or low_mid_floor > 0.45:
                continue

            # Grounding check: must rest on floor OR (when below tabletop height) be occluded from below by the robot
            grounded = (z10 <= 0.28) and (int(np.count_nonzero(z <= 0.32)) >= 25)
            if not grounded:
                below_strip = robot_img[min(self.height - 1, y1) : min(self.height, y1 + 8), x0:x1]
                robot_occluded_below = (
                    (z95 < 0.62)
                    and (area_m2 >= 0.040)
                    and (fill_all >= 0.48)
                    and (low_mid_floor <= 0.25)
                    and (below_strip.size > 0)
                    and (float(below_strip.mean()) >= 0.25)
                )
                if not robot_occluded_below:
                    continue

            pad = 2
            bb = (
                max(0, x0 - pad),
                max(0, y0 - pad),
                min(self.width - 1, x1 + pad),
                min(self.height - 1, y1 + pad),
            )
            box_candidates.append((n_pts, bb))

        box_candidates.sort(key=lambda item: item[0], reverse=True)
        return [bb for _, bb in box_candidates], table_bboxes


class WristD435FKPerception:
    """Eye-in-Hand RealSense D435 perception using STRICT robot FK (no privileged camera world pose)."""

    def __init__(
        self,
        model: mujoco.MjModel,
        cfg: dict,
        min_valid_depth_m: float = 0.18,
        depth_noise_std_m: float = 0.002,
        rng: np.random.Generator | None = None,
    ):
        self.model = model
        self.camera_id = model.camera("realsense_d435i").id
        self.base_qadr = int(model.jnt_qposadr[model.joint("base_pose").id])
        self.arm_qpos = np.array([model.jnt_qposadr[model.joint(n).id] for n in ARM_JOINTS], dtype=int)

        # Isolated FK scratch state (uses ONLY base odometry + UR5 joint encoders)
        self.fk_data = mujoco.MjData(model)

        self.render_w = 320
        self.render_h = 240
        self.renderer = mujoco.Renderer(model, height=self.render_h, width=self.render_w)

        fovy_rad = math.radians(float(model.cam_fovy[self.camera_id]))
        self.fy = self.render_h / (2.0 * math.tan(0.5 * fovy_rad))
        self.fx = self.fy
        self.cx = (self.render_w - 1.0) / 2.0
        self.cy = (self.render_h - 1.0) / 2.0

        self.object_radius = float(cfg["grasp_target"]["radius_m"])
        self.object_half_height = float(cfg["grasp_target"]["half_height_m"])
        self.min_valid_depth_m = float(min_valid_depth_m)
        self.depth_noise_std_m = float(depth_noise_std_m)
        self.rng = np.random.default_rng(1) if rng is None else rng

    def close(self) -> None:
        self.renderer.close()

    def _fk_camera_pose(self, odom_xy_yaw: tuple[float, float, float], q_arm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute D435 pose strictly from odometry + joint encoders (no ground truth read)."""
        bx, by, yaw = odom_xy_yaw
        self.fk_data.qpos[self.base_qadr : self.base_qadr + 3] = [bx, by, 0.09]
        self.fk_data.qpos[self.base_qadr + 3 : self.base_qadr + 7] = [
            math.cos(0.5 * yaw),
            0.0,
            0.0,
            math.sin(0.5 * yaw),
        ]
        self.fk_data.qpos[self.arm_qpos] = q_arm
        mujoco.mj_kinematics(self.model, self.fk_data)
        mujoco.mj_camlight(self.model, self.fk_data)
        return (
            self.fk_data.cam_xpos[self.camera_id].copy(),
            self.fk_data.cam_xmat[self.camera_id].reshape(3, 3).copy(),
        )

    def observe(
        self,
        data: mujoco.MjData,
        odom_xy_yaw: tuple[float, float, float],
        q_arm: np.ndarray,
    ) -> WristObservation:
        self.renderer.disable_depth_rendering()
        self.renderer.update_scene(data, camera=self.camera_id)
        rgb = self.renderer.render().copy()

        self.renderer.enable_depth_rendering()
        self.renderer.update_scene(data, camera=self.camera_id)
        depth = self.renderer.render().copy()
        self.renderer.disable_depth_rendering()

        p_cam, R_cam = self._fk_camera_pose(odom_xy_yaw, q_arm)
        r = rgb[:, :, 0].astype(np.float32)
        g = rgb[:, :, 1].astype(np.float32)
        b = rgb[:, :, 2].astype(np.float32)

        # 1. Close-range orange tumbler detection (with realistic D435 Min-Z = 18 cm blind spot)
        target_world = None
        target_depth = float("nan")
        target_bbox = None
        orange_raw = (r > 85) & (r > 1.38 * g) & (g > 1.12 * b) & (b < 135)
        n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(orange_raw.astype(np.uint8), connectivity=8)
        if n_lbl > 1:
            lg = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            if int(stats[lg, cv2.CC_STAT_AREA]) >= 35:
                mask = labels == lg
                x0 = int(stats[lg, cv2.CC_STAT_LEFT])
                y0 = int(stats[lg, cv2.CC_STAT_TOP])
                target_bbox = (x0, y0, x0 + int(stats[lg, cv2.CC_STAT_WIDTH]), y0 + int(stats[lg, cv2.CC_STAT_HEIGHT]))
                valid = mask & np.isfinite(depth) & (depth >= self.min_valid_depth_m) & (depth < 1.8)
                vr, vc = np.where(valid)
                if vr.size >= 25:
                    dv = depth[valid].astype(np.float64)
                    if self.depth_noise_std_m > 0.0:
                        dv = dv + self.rng.normal(0.0, self.depth_noise_std_m, size=dv.shape)
                    target_depth = float(np.median(dv))
                    pts_cam = np.column_stack(
                        ((vc - self.cx) * dv / self.fx, (self.cy - vr) * dv / self.fy, -dv)
                    )
                    pts_w = p_cam + pts_cam @ R_cam.T
                    z_top = float(np.percentile(pts_w[:, 2], 97.0))
                    top_pts = pts_w[pts_w[:, 2] >= z_top - 0.010]
                    if top_pts.shape[0] >= 18:
                        c_xy = np.median(top_pts[:, :2], axis=0)
                    else:
                        f_xy = np.median(pts_w[:, :2], axis=0)
                        ray = f_xy - p_cam[:2]
                        rn = float(np.linalg.norm(ray))
                        c_xy = f_xy + (self.object_radius * ray / rn if rn > 1e-4 else 0.0)
                    target_world = np.array([float(c_xy[0]), float(c_xy[1]), z_top - self.object_half_height])
                elif np.any(mask):
                    target_depth = float(np.median(depth[mask]))

        # 2. Close-range green place-pad refinement (ONLY when full pad is inside frame, never cropped corners!)
        place_world = None
        place_depth = float("nan")
        green_raw = (g > 90) & (g > 1.35 * r) & (g > 1.25 * b)
        n_g, g_lbl, g_stats, _ = cv2.connectedComponentsWithStats(green_raw.astype(np.uint8), connectivity=8)
        if n_g > 1:
            lg = 1 + int(np.argmax(g_stats[1:, cv2.CC_STAT_AREA]))
            if int(g_stats[lg, cv2.CC_STAT_AREA]) >= 60:
                gx0 = int(g_stats[lg, cv2.CC_STAT_LEFT])
                gy0 = int(g_stats[lg, cv2.CC_STAT_TOP])
                gx1 = gx0 + int(g_stats[lg, cv2.CC_STAT_WIDTH])
                gy1 = gy0 + int(g_stats[lg, cv2.CC_STAT_HEIGHT])
                fully_in_frame = (gx0 >= 6) and (gy0 >= 6) and (gx1 <= self.render_w - 6) and (gy1 <= self.render_h - 6)
                mask = g_lbl == lg
                valid = mask & np.isfinite(depth) & (depth >= self.min_valid_depth_m) & (depth < 1.8)
                vr, vc = np.where(valid)
                if fully_in_frame and vr.size >= 40:
                    dv = depth[valid].astype(np.float64)
                    if self.depth_noise_std_m > 0.0:
                        dv = dv + self.rng.normal(0.0, self.depth_noise_std_m, size=dv.shape)
                    place_depth = float(np.median(dv))
                    pts_cam = np.column_stack(
                        ((vc - self.cx) * dv / self.fx, (self.cy - vr) * dv / self.fy, -dv)
                    )
                    pts_w = p_cam + pts_cam @ R_cam.T
                    place_world = np.median(pts_w, axis=0)

        return WristObservation(
            rgb=rgb,
            target_world=target_world,
            target_depth_m=target_depth,
            target_bbox=target_bbox,
            place_world=place_world,
            place_depth_m=place_depth,
        )


def compute_standoff_from_cloud(
    target_xy: np.ndarray,
    obs_xy: np.ndarray,
    standoff_dist: float = 0.65,
    table_edge_clearance: float = 0.52,
    preferred_dir: np.ndarray | None = None,
    robot_xy: np.ndarray | None = None,
    prev_dir: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Choose a collision-free, reachable pass-by standoff position using ONLY perceived obs_xy cloud."""
    candidates = [
        np.array([-1.0, 0.0]),
        np.array([1.0, 0.0]),
        np.array([0.0, -1.0]),
        np.array([0.0, 1.0]),
    ]
    best_dir = np.array([-1.0, 0.0])
    best_pt = target_xy + standoff_dist * best_dir
    best_score = -1e9
    rel_all = (obs_xy - target_xy) if obs_xy.shape[0] > 0 else None

    for d in candidates:
        if rel_all is not None:
            along_d = rel_all @ d
            perp_d = np.abs(rel_all[:, 0] * (-d[1]) + rel_all[:, 1] * d[0])
            local_tbl = (perp_d < 0.35) & (along_d > -0.30) & (along_d < 0.36)
            if np.any(local_tbl):
                edge_proj = float(np.percentile(along_d[local_tbl], 95.0))
                eff_dist = max(standoff_dist - 0.06, edge_proj + table_edge_clearance)
            else:
                eff_dist = standoff_dist
        else:
            eff_dist = standoff_dist

        pt = target_xy + eff_dist * d
        if obs_xy.shape[0] > 0:
            min_d = float(np.min(np.linalg.norm(obs_xy - pt, axis=1)))
        else:
            min_d = 2.0

        # Clearance saturates once safely collision-free (>= 0.62 m) so a far-side gap never overrides proximity.
        clear_score = min(min_d, 0.62)
        if min_d < 0.44:
            clear_score -= 1.8 * (0.44 - min_d)
        # Penalize standoffs that push target beyond comfortable UR5 reach (~0.78 m from base center).
        reach_pen = 1.2 * max(0.0, eff_dist - 0.78)
        pref_bonus = 0.08 * float(np.dot(d, preferred_dir)) if preferred_dir is not None else 0.0
        # Prefer the side closer to the robot so it does not detour around the back of the table.
        prox_pen = 0.14 * min(float(np.linalg.norm(pt - robot_xy)), 2.5) if robot_xy is not None else 0.0
        # Hysteresis prevents mid-approach side flips from centimeter-level sensor noise.
        hyst_bonus = 0.18 * float(np.dot(d, prev_dir)) if prev_dir is not None else 0.0

        score = clear_score - reach_pen + pref_bonus - prox_pen + hyst_bonus
        if score > best_score:
            best_score = score
            best_dir = d
            best_pt = pt

    return best_pt, best_dir


@dataclass
class AvoidanceCommand:
    v_pref: float
    omega_pref: float
    avoiding: bool
    nearest_obs_pt: np.ndarray | None
    nearest_obs_dist: float
    desired_heading_vec: np.ndarray
    active_waypoint: np.ndarray | None = None


class ReactiveAvoidanceController:
    """Stateful hysteresis S-curve point-cloud obstacle avoidance (zero lingering, zero flip-flop).

    Fixes the 3 causes of hesitation near obstacles:
    1. Side & rear-corner waypoint commitment with hysteresis: once a corridor obstacle is detected,
       commits to the safer bypass side and aims cleanly past the obstacle's REAR corner (advancing
       forward as the robot moves alongside), releasing only once the robot has genuinely cleared it.
    2. Works seamlessly with the 4-second persistent obstacle cloud so cabinet occlusion never causes
       the box to disappear mid-pass.
    3. Smooth curvature speed scaling (no hard cos(2*yaw_err) dead-stop braking) + omega smoothing.
    """

    def __init__(self) -> None:
        self._commit_side: int = 0  # +1 left, -1 right, 0 uncommitted
        self._commit_wp: np.ndarray | None = None
        self._obs_rear_along: float = 0.0
        self._smooth_omega: float = 0.0

    def reset(self) -> None:
        self._commit_side = 0
        self._commit_wp = None
        self._obs_rear_along = 0.0
        self._smooth_omega = 0.0

    def compute(
        self,
        bx: float,
        by: float,
        yaw: float,
        goal_xy: np.ndarray,
        obs_xy: np.ndarray,
        v_cruise: float,
        enable_avoidance: bool = True,
        corridor_bypass: bool = True,
    ) -> AvoidanceCommand:
        pos = np.array([bx, by], dtype=float)
        to_goal = goal_xy - pos
        dist_goal = float(np.linalg.norm(to_goal))
        if dist_goal < 1e-4:
            self._commit_side = 0
            self._commit_wp = None
            return AvoidanceCommand(0.0, 0.0, False, None, 9.99, np.array([math.cos(yaw), math.sin(yaw)]), None)

        goal_dir = to_goal / dist_goal
        perp_left = np.array([-goal_dir[1], goal_dir[0]], dtype=float)

        nearest_pt = None
        nearest_dist = 9.99
        avoiding = False
        active_target = goal_xy.copy()
        v_wall = np.zeros(2, dtype=float)

        if obs_xy.shape[0] > 0:
            diffs = pos - obs_xy
            dists = np.linalg.norm(diffs, axis=1)
            min_idx = int(np.argmin(dists))
            nearest_dist = float(dists[min_idx])
            nearest_pt = obs_xy[min_idx].copy()

            if enable_avoidance:
                if corridor_bypass:
                    rel_obs = obs_xy - pos
                    s_along = rel_obs @ goal_dir
                    s_lat = rel_obs @ perp_left

                    # Hysteresis corridor width: tighter to enter (0.46 m), wider to keep tracking (0.55 m)
                    r_corridor = 0.55 if self._commit_side != 0 else 0.46
                    lookahead = min(max(dist_goal - 0.08, 0.15), 1.85)
                    # Only consider obstacles genuinely AHEAD (s_along > -0.10 m) along the line to goal
                    blocking = (s_along > -0.10) & (s_along < lookahead) & (np.abs(s_lat) < r_corridor)

                    if np.any(blocking):
                        avoiding = True
                        blk_along = s_along[blocking]
                        blk_lat = s_lat[blocking]
                        s_near = float(np.min(blk_along))
                        near_cluster = blk_along <= s_near + 0.55
                        cl_along = blk_along[near_cluster]
                        cl_lat = blk_lat[near_cluster]
                        s_far = float(np.max(cl_along))

                        # Lateral clearance around obstacle cluster (0.81 m from box outer edge -> generous ~52 cm air gap)
                        lat_left = float(np.max(cl_lat)) + 0.81
                        lat_right = float(np.min(cl_lat)) - 0.81

                        # Two-phase smooth S-curve anchor:
                        # - While approaching in front (s_near > 0.18 m): swing out EARLY before reaching box front face
                        # - Once abreast/clearing (s_near <= 0.18 m): glide straight forward past the REAR corner!
                        if s_near > 0.18:
                            s_wp = float(np.clip(s_near - 0.16, 0.06, min(dist_goal, 0.58)))
                        else:
                            s_wp = float(np.clip(s_far + 0.50, 0.60, min(dist_goal + 0.12, 1.28)))

                        cand_left = pos + s_wp * goal_dir + lat_left * perp_left
                        cand_right = pos + s_wp * goal_dir + lat_right * perp_left

                        # Choose bypass side ONCE and commit until cleared (prevents left/right flip-flop!)
                        if self._commit_side == 0:
                            clear_left = float(np.min(np.linalg.norm(obs_xy - cand_left, axis=1)))
                            clear_right = float(np.min(np.linalg.norm(obs_xy - cand_right, axis=1)))
                            self._commit_side = 1 if clear_left >= clear_right - 0.05 else -1

                        raw_wp = cand_left if self._commit_side == 1 else cand_right

                        # Smooth waypoint updates (EMA) so 5 cm grid quantization never causes yaw jitter
                        if self._commit_wp is None:
                            self._commit_wp = raw_wp.copy()
                        else:
                            self._commit_wp = 0.62 * self._commit_wp + 0.38 * raw_wp
                        active_target = self._commit_wp.copy()
                    else:
                        # Direct line-of-sight is clear: check if we should finish gliding past committed waypoint
                        if self._commit_wp is not None:
                            to_wp = self._commit_wp - pos
                            wp_along = float(np.dot(to_wp, goal_dir))
                            wp_dist = float(np.linalg.norm(to_wp))
                            # Release commitment cleanly as soon as we pass abreast of waypoint or reach within 0.30 m
                            if wp_along < 0.08 or wp_dist < 0.30:
                                self._commit_side = 0
                                self._commit_wp = None
                            else:
                                avoiding = True
                                active_target = self._commit_wp.copy()
                else:
                    self._commit_side = 0
                    self._commit_wp = None

                # Gentle short-range wall-keeping safety repulsion ONLY inside 0.48 m
                close_mask = dists < 0.48
                if np.any(close_mask):
                    c_diffs = diffs[close_mask]
                    c_dists = dists[close_mask]
                    for diff, d in zip(c_diffs, c_dists):
                        if d > 1e-4:
                            w = (0.48 - d) / 0.48
                            v_wall += 0.30 * (w**2) * (diff / d)
                    v_wall /= len(c_dists)
                    if corridor_bypass and nearest_dist < 0.46:
                        avoiding = True
        else:
            self._commit_side = 0
            self._commit_wp = None

        to_target = active_target - pos
        d_t = float(np.linalg.norm(to_target))
        speed_mag = min(v_cruise, max(0.08, v_cruise * min(dist_goal, max(d_t, 0.25)) / 0.24))
        v_des = (to_target / max(d_t, 1e-4)) * speed_mag + v_wall
        des_speed = float(np.linalg.norm(v_des))
        if des_speed > v_cruise:
            v_des *= v_cruise / des_speed
            des_speed = v_cruise

        if des_speed < 0.02:
            return AvoidanceCommand(
                0.0, 0.0, avoiding, nearest_pt, nearest_dist, np.array([math.cos(yaw), math.sin(yaw)]), active_target
            )

        des_yaw = math.atan2(v_des[1], v_des[0])
        yaw_err = wrap_angle(des_yaw - yaw)

        # Smooth car-like curvature speed scaling:
        # - If close to an obstacle (nearest_dist < 0.72m) and still turning nose clear, slow forward
        #   creep cleanly so bumper never clips the box corner.
        # - Once aligned along the bypass tangent (abs_err <= 0.24 rad), glide at full cruise speed!
        abs_err = abs(yaw_err)
        if avoiding and nearest_dist < 0.72 and abs_err > 0.24:
            v_cmd = des_speed * max(0.0, math.cos(1.85 * abs_err))
        elif abs_err > 1.15:
            v_cmd = des_speed * max(0.0, math.cos(abs_err))
        else:
            cos_e = max(0.0, math.cos(abs_err))
            v_cmd = des_speed * max(0.25 if avoiding else 0.15, cos_e**1.3)

        raw_omega = float(np.clip(2.8 * yaw_err, -0.90, 0.90))
        self._smooth_omega = 0.25 * self._smooth_omega + 0.75 * raw_omega
        return AvoidanceCommand(
            v_pref=float(v_cmd),
            omega_pref=float(self._smooth_omega),
            avoiding=avoiding,
            nearest_obs_pt=nearest_pt,
            nearest_obs_dist=nearest_dist,
            desired_heading_vec=v_des / max(des_speed, 1e-6),
            active_waypoint=active_target.copy(),
        )


def compute_reactive_avoidance_base(
    bx: float,
    by: float,
    yaw: float,
    goal_xy: np.ndarray,
    obs_xy: np.ndarray,
    v_cruise: float,
    enable_avoidance: bool = True,
) -> AvoidanceCommand:
    """Backward-compatible stateless wrapper."""
    return ReactiveAvoidanceController().compute(
        bx=bx, by=by, yaw=yaw, goal_xy=goal_xy, obs_xy=obs_xy, v_cruise=v_cruise, enable_avoidance=enable_avoidance
    )

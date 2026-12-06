"""ManipulationOnTheMove (ICRA 2023 / RA-L 2024) reproduction on SEER AMB-150 + UR5 + 2F-85.

Compares:
- `motm`: Holistic whole-body relaxed QP + reactive base controller + gripper pre-closing
          + near-range D435 blind-spot Kalman filter + failure recovery.
- `stop_and_go`: Traditional drive -> full stop -> grasp -> lift -> resume baseline.

Examples:
    # Interactive viewer (macOS) - watch ManipulationOnTheMove live:
    .venv/bin/mjpython run_motm.py --viewer --mode motm --scene lab

    # Compare Stop-and-Go vs MotM on 1 trial with viewer:
    .venv/bin/mjpython run_motm.py --viewer --mode stop_and_go --scene lab

    # Headless vision-in-the-loop (wrist D435 + Kalman blind-spot coasting):
    .venv/bin/python run_motm.py --mode motm --perception vision --trials 5

    # Full stress-test benchmark (speeds, AMB-150 base latency, vision & occlusion):
    .venv/bin/python run_motm.py --benchmark
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sim_root = str(_Path(__file__).resolve().parents[1])
if _sim_root not in _sys.path:
    _sys.path.insert(0, _sim_root)


import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import time

import mujoco
import mujoco.viewer
import numpy as np

from motm_qp import (
    ARM_ACTUATORS,
    ARM_JOINTS,
    WHEEL_ACTUATORS,
    WHEEL_JOINTS,
    BlindSpotKalmanFilter,
    DelayedBaseActuator,
    HolisticQPConfig,
    HolisticWholeBodyQP,
    MotMTaskConfig,
    base_pose_2d,
    compute_lane_base_preference,
    orientation_error_world,
    topdown_rotation,
    wrap_angle,
)
from motm_visualizer import DashboardSnapshot, MotMFlowVisualizer
from scene_builder import DEFAULT_PARAMS_YAML, SCENE_FILES, build_spec


HOME_Q = np.array([-1.750700, -1.300557, 1.332773, -1.603012, -1.570796, -0.179903], dtype=float)
# Side-ready pose: UR5 oriented toward robot right (-Y_base = +X_world when heading +Y), high manipulability
SIDE_READY_Q = np.array([-3.05, -1.35, 1.45, -1.67, -1.57, 0.0], dtype=float)


@dataclass
class TrialMetrics:
    mode: str
    perception: str
    cruise_speed: float
    base_latency_ms: float
    occluder: bool
    trial_idx: int
    success: bool
    failure_reason: str
    cycle_time_s: float
    grasp_time_s: float
    min_base_speed_during_grasp: float
    mean_base_speed_during_grasp: float
    min_manipulability: float
    max_tcp_xy_err_at_close: float
    chassis_table_contacts: int
    vision_updates: int
    blind_spot_steps: int
    recovery_triggered: bool
    object_xy: list[float]


class WristRGBDTracker:
    """Wrist RealSense D435 RGB-D orange-tumbler detector with realistic Min-Z blind spot."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        cfg: dict,
        min_valid_depth_m: float = 0.18,
        depth_noise_std_m: float = 0.002,
        rng: np.random.Generator | None = None,
    ):
        self.model = model
        self.data = data
        self.camera_id = model.camera("realsense_d435i").id
        self.width = int(cfg["wrist_camera"]["resolution"][0])
        self.height = int(cfg["wrist_camera"]["resolution"][1])
        # Use 320x240 for fast online 10-15 Hz simulation rendering (preserves exact FoV)
        self.render_w = min(320, self.width)
        self.render_h = min(240, self.height)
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
        self.rng = np.random.default_rng(0) if rng is None else rng

    def detect_world(self) -> tuple[np.ndarray | None, float]:
        """Render wrist RGB-D and return (estimated_object_center_world, median_depth)."""
        import cv2

        self.renderer.disable_depth_rendering()
        self.renderer.update_scene(self.data, camera=self.camera_id)
        rgb = self.renderer.render().copy()

        self.renderer.enable_depth_rendering()
        self.renderer.update_scene(self.data, camera=self.camera_id)
        depth = self.renderer.render().copy()
        self.renderer.disable_depth_rendering()

        red = rgb[:, :, 0].astype(np.float32)
        green = rgb[:, :, 1].astype(np.float32)
        blue = rgb[:, :, 2].astype(np.float32)
        raw_mask = (red > 80) & (red > 1.35 * green) & (green > 1.1 * blue) & (blue < 140)

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            raw_mask.astype(np.uint8), connectivity=8
        )
        if num_labels <= 1:
            return None, float("nan")

        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        mask = labels == largest
        pixel_count = int(stats[largest, cv2.CC_STAT_AREA])
        if pixel_count < 35:
            return None, float("nan")

        # Enforce realistic Intel RealSense D435 stereo Min-Z blind spot
        valid = mask & np.isfinite(depth) & (depth >= self.min_valid_depth_m) & (depth < 2.2)
        valid_rows, valid_cols = np.where(valid)
        if valid_rows.size < 25:
            return None, float(np.median(depth[mask])) if np.any(mask) else float("nan")

        d_vals = depth[valid].astype(np.float64)
        if self.depth_noise_std_m > 0.0:
            d_vals = d_vals + self.rng.normal(0.0, self.depth_noise_std_m, size=d_vals.shape)

        median_depth = float(np.median(d_vals))
        p_cam = self.data.cam_xpos[self.camera_id].copy()
        R_cam = self.data.cam_xmat[self.camera_id].reshape(3, 3).copy()

        pts_cam = np.column_stack(
            (
                (valid_cols - self.cx) * d_vals / self.fx,
                (self.cy - valid_rows) * d_vals / self.fy,
                -d_vals,
            )
        )
        pts_world = p_cam + pts_cam @ R_cam.T

        # Estimate cylinder center: top cap if visible, otherwise surface + radius along camera ray
        z_top = float(np.percentile(pts_world[:, 2], 97.0))
        center_z = z_top - self.object_half_height
        top_pts = pts_world[pts_world[:, 2] >= z_top - 0.010]
        if top_pts.shape[0] >= 18:
            c_xy = np.median(top_pts[:, :2], axis=0)
        else:
            # Viewing mostly the vertical front face of the cylinder -> offset by radius along cam->obj XY ray
            front_xy = np.median(pts_world[:, :2], axis=0)
            ray_xy = front_xy - p_cam[:2]
            ray_norm = float(np.linalg.norm(ray_xy))
            if ray_norm > 1e-4:
                c_xy = front_xy + self.object_radius * (ray_xy / ray_norm)
            else:
                c_xy = front_xy
        return np.array([float(c_xy[0]), float(c_xy[1]), float(center_z)], dtype=float), median_depth

    def close(self) -> None:
        self.renderer.close()


def build_motm_model(
    scene: str = "lab",
    params_path: Path | str = DEFAULT_PARAMS_YAML,
    add_occluder: bool = False,
    occluder_offset_xy: tuple[float, float] = (-0.09, -0.11),
) -> tuple[mujoco.MjModel, mujoco.MjData, dict]:
    """Build parameterized robot + scene, optionally adding a tabletop occluder box."""
    spec, cfg = build_spec(scene=scene, params_path=params_path)
    if add_occluder:
        table_top_z = float(cfg["scenes"]["table_top_z_m"])
        obj_xy = cfg["grasp_target"]["default_xy_m"]
        occ_body = spec.worldbody.add_body()
        occ_body.name = "foreground_occluder"
        # Tall cardboard box near the front-approach edge of the table to block early wrist sightlines
        occ_half = [0.045, 0.055, 0.115]
        occ_body.pos = [
            float(obj_xy[0]) + occluder_offset_xy[0],
            float(obj_xy[1]) + occluder_offset_xy[1],
            table_top_z + occ_half[2],
        ]
        g_vis = occ_body.add_geom()
        g_vis.name = "occluder_box_vis"
        g_vis.type = mujoco.mjtGeom.mjGEOM_BOX
        g_vis.size = occ_half
        g_vis.rgba = [0.68, 0.54, 0.38, 1.0]
        g_vis.group = 2
        g_vis.contype = 0
        g_vis.conaffinity = 0
        g_vis.mass = 0.0

        g_col = occ_body.add_geom()
        g_col.name = "occluder_box_col"
        g_col.type = mujoco.mjtGeom.mjGEOM_BOX
        g_col.size = occ_half
        g_col.rgba = [0.68, 0.54, 0.38, 0.4]
        g_col.group = 3
        g_col.contype = 1
        g_col.conaffinity = 1
        g_col.mass = 0.0

    model = spec.compile()
    data = mujoco.MjData(model)
    return model, data, cfg


class MotMSimRunner:
    """Runs ManipulationOnTheMove or Stop-and-Go episodes with full telemetry."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        cfg: dict,
        scene_name: str = "lab",
        qp_cfg: HolisticQPConfig | None = None,
        task_cfg: MotMTaskConfig | None = None,
        viewer=None,
        viewer_speed: float = 1.0,
        record_video_path: Path | None = None,
        show_dashboard: bool = False,
        record_flow_video_path: Path | None = None,
    ):
        self.model = model
        self.data = data
        self.cfg = cfg
        self.scene_name = scene_name
        self.qp_cfg = HolisticQPConfig() if qp_cfg is None else qp_cfg
        self.task_cfg = MotMTaskConfig() if task_cfg is None else task_cfg
        if scene_name == "home":
            # Respect home living-room sofa clearance at y = +1.05
            self.task_cfg.start_y = max(self.task_cfg.start_y, -1.05)
            self.task_cfg.goal_y = min(self.task_cfg.goal_y, 0.58)

        self.viewer = viewer
        self.viewer_speed = float(viewer_speed)
        self.dt = float(model.opt.timestep)
        self.control_substeps = 10  # 50 Hz control loop (10 * 0.002s = 0.02s)
        self.control_dt = self.dt * self.control_substeps

        self.qp = HolisticWholeBodyQP(model, cfg=self.qp_cfg, home_q=SIDE_READY_Q)

        self.base_body_id = model.body("mobile_base").id
        self.base_joint_id = model.joint("base_pose").id
        self.base_qadr = int(model.jnt_qposadr[self.base_joint_id])
        self.base_dadr = int(model.jnt_dofadr[self.base_joint_id])

        self.arm_joint_ids = np.array([model.joint(n).id for n in ARM_JOINTS], dtype=int)
        self.arm_qpos = np.array([model.jnt_qposadr[j] for j in self.arm_joint_ids], dtype=int)
        self.arm_dofs = np.array([model.jnt_dofadr[j] for j in self.arm_joint_ids], dtype=int)
        self.arm_actuators = np.array([model.actuator(n).id for n in ARM_ACTUATORS], dtype=int)

        self.wheel_dofs = np.array([model.jnt_dofadr[model.joint(n).id] for n in WHEEL_JOINTS], dtype=int)
        self.wheel_actuators = np.array([model.actuator(n).id for n in WHEEL_ACTUATORS], dtype=int)
        self.gripper_actuator = model.actuator("fingers_actuator").id

        self.wheel_radius = float(cfg["base"]["wheel_radius_m"])
        self.wheel_separation = float(cfg["base"]["wheel_separation_m"])
        self.table_top_z = float(cfg["scenes"]["table_top_z_m"])
        self.object_half_height = float(cfg["grasp_target"]["half_height_m"])

        self.tcp_site_id = model.site("tcp").id
        self.object_body_id = model.body("static_grasp_object").id
        self.object_joint_id = model.joint("static_grasp_object_free").id
        self.object_geom_id = model.geom("static_grasp_cylinder").id

        self.left_pads = {model.geom(n).id for n in ("left_pad1", "left_pad2")}
        self.right_pads = {model.geom(n).id for n in ("right_pad1", "right_pad2")}

        # Identify chassis/cabinet geoms and table geoms for collision auditing
        self.chassis_geoms = {
            i
            for i in range(model.ngeom)
            if model.geom(i).name.startswith(("chassis_", "cabinet_")) and model.geom_contype[i] > 0
        }
        self.table_geoms = {
            i
            for i in range(model.ngeom)
            if model.geom(i).name.startswith(("grasp_table", "occluder_")) and model.geom_contype[i] > 0
        }

        # Hide moving mocap marker sphere
        try:
            model.geom("moving_target_marker").rgba[3] = 0.0
        except KeyError:
            pass

        self.record_video_path = record_video_path
        self._video_renderer: mujoco.Renderer | None = None
        self._video_writer = None
        if record_video_path is not None:
            import cv2

            record_video_path.parent.mkdir(parents=True, exist_ok=True)
            self._video_renderer = mujoco.Renderer(model, height=720, width=1280)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self._video_writer = cv2.VideoWriter(str(record_video_path), fourcc, 25.0, (1280, 720))

        self.flow_viz: MotMFlowVisualizer | None = None
        if show_dashboard or record_flow_video_path is not None:
            self.flow_viz = MotMFlowVisualizer(
                model,
                record_path=record_flow_video_path,
                show_window=show_dashboard,
                fps=25.0,
            )

        self._arm_cmd = SIDE_READY_Q.copy()
        self._gripper_cmd = 0.0  # 0=open, 255=closed
        self._base_cmd = np.zeros(2, dtype=float)

    def close(self) -> None:
        if self._video_writer is not None:
            self._video_writer.release()
            self._video_writer = None
        if self._video_renderer is not None:
            self._video_renderer.close()
            self._video_renderer = None
        if self.flow_viz is not None:
            self.flow_viz.close()
            self.flow_viz = None

    def _setup_viewer_camera(self) -> None:
        if self.viewer is None:
            return
        self.viewer.cam.lookat[:] = [0.32, 0.05, 0.72]
        self.viewer.cam.distance = 3.25
        self.viewer.cam.azimuth = -132.0
        self.viewer.cam.elevation = -24.0
        self.viewer.sync()

    def _capture_video_frame(self) -> None:
        if self._video_renderer is None or self._video_writer is None:
            return
        import cv2

        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = [0.30, 0.05, 0.72]
        cam.distance = 3.20
        cam.azimuth = -132.0
        cam.elevation = -24.0
        self._video_renderer.update_scene(self.data, camera=cam)
        rgb = self._video_renderer.render()
        self._video_writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

    def _reset_episode(
        self,
        object_xy: np.ndarray,
        base_start_xy: tuple[float, float],
        base_start_yaw: float = 0.5 * math.pi,
    ) -> None:
        mujoco.mj_resetData(self.model, self.data)
        # Place mobile base facing +Y along pass-by corridor
        self.data.qpos[self.base_qadr : self.base_qadr + 3] = [base_start_xy[0], base_start_xy[1], 0.09]
        self.data.qpos[self.base_qadr + 3 : self.base_qadr + 7] = [
            math.cos(0.5 * base_start_yaw),
            0.0,
            0.0,
            math.sin(0.5 * base_start_yaw),
        ]
        # Start arm in high-manipulability side-ready posture facing the table
        self.data.qpos[self.arm_qpos] = SIDE_READY_Q
        self._arm_cmd = SIDE_READY_Q.copy()
        self._gripper_cmd = 0.0
        self._base_cmd[:] = 0.0

        # Place cylinder on table
        oq = int(self.model.jnt_qposadr[self.object_joint_id])
        od = int(self.model.jnt_dofadr[self.object_joint_id])
        self.data.qpos[oq : oq + 7] = [
            float(object_xy[0]),
            float(object_xy[1]),
            self.table_top_z + self.object_half_height,
            1.0,
            0.0,
            0.0,
            0.0,
        ]
        self.data.qvel[od : od + 6] = 0.0

        self.data.ctrl[self.arm_actuators] = self._arm_cmd
        self.data.ctrl[self.gripper_actuator] = 0.0
        self.data.ctrl[self.wheel_actuators] = 0.0
        mujoco.mj_forward(self.model, self.data)
        self.qp._last_u[:] = 0.0

        # Brief settle (0.12 s) so casters/cylinder rest cleanly on floor/table
        for _ in range(60):
            self._step_physics(np.zeros(2), self._arm_cmd, 0.0)
        self.data.time = 0.0
        self._setup_viewer_camera()

    def _step_physics(self, base_twist: np.ndarray, arm_q_target: np.ndarray, gripper_cmd: float) -> int:
        """Advance one physics step and return count of chassis-table collisions."""
        mujoco.mj_forward(self.model, self.data)
        # Exact gravity + Coriolis compensation for UR5 position servos
        self.data.qfrc_applied[self.arm_dofs] = self.data.qfrc_bias[self.arm_dofs]

        v, yaw_rate = float(base_twist[0]), float(base_twist[1])
        left_target = (v - 0.5 * self.wheel_separation * yaw_rate) / self.wheel_radius
        right_target = (v + 0.5 * self.wheel_separation * yaw_rate) / self.wheel_radius
        wheel_err = np.array([left_target, right_target]) - self.data.qvel[self.wheel_dofs]
        self.data.ctrl[self.wheel_actuators] = np.clip(16.0 * wheel_err, -45.0, 45.0)

        self.data.ctrl[self.arm_actuators] = arm_q_target
        self.data.ctrl[self.gripper_actuator] = gripper_cmd
        mujoco.mj_step(self.model, self.data)

        contacts = 0
        for c_idx in range(self.data.ncon):
            con = self.data.contact[c_idx]
            g1, g2 = int(con.geom1), int(con.geom2)
            if (g1 in self.chassis_geoms and g2 in self.table_geoms) or (
                g2 in self.chassis_geoms and g1 in self.table_geoms
            ):
                contacts += 1
        return contacts

    def _bilateral_pad_contact(self) -> bool:
        left_hit = False
        right_hit = False
        for c_idx in range(self.data.ncon):
            con = self.data.contact[c_idx]
            g1, g2 = int(con.geom1), int(con.geom2)
            other = g2 if g1 == self.object_geom_id else (g1 if g2 == self.object_geom_id else -1)
            if other in self.left_pads:
                left_hit = True
            elif other in self.right_pads:
                right_hit = True
        return left_hit and right_hit

    def _base_forward_speed(self) -> float:
        _, _, yaw = base_pose_2d(self.model, self.data, self.base_body_id)
        vx, vy = float(self.data.qvel[self.base_dadr]), float(self.data.qvel[self.base_dadr + 1])
        return vx * math.cos(yaw) + vy * math.sin(yaw)

    def _compute_ee_twist(
        self,
        goal_xyz: np.ndarray,
        goal_rot: np.ndarray,
        pos_gain: float,
        rot_gain: float,
        feedforward_vel: np.ndarray | None = None,
    ) -> np.ndarray:
        cur_xyz = self.data.site_xpos[self.tcp_site_id].copy()
        cur_rot = self.data.site_xmat[self.tcp_site_id].reshape(3, 3).copy()
        v_lin = pos_gain * (goal_xyz - cur_xyz)
        if feedforward_vel is not None:
            v_lin = v_lin + feedforward_vel
        lin_norm = float(np.linalg.norm(v_lin))
        if lin_norm > self.task_cfg.max_ee_lin_vel:
            v_lin *= self.task_cfg.max_ee_lin_vel / lin_norm

        w_ang = rot_gain * orientation_error_world(goal_rot, cur_rot)
        ang_norm = float(np.linalg.norm(w_ang))
        if ang_norm > self.task_cfg.max_ee_ang_vel:
            w_ang *= self.task_cfg.max_ee_ang_vel / ang_norm
        return np.concatenate((v_lin, w_ang))

    def run_episode(
        self,
        mode: str = "motm",
        perception: str = "oracle",
        cruise_speed: float | None = None,
        base_latency_ms: float = 0.0,
        object_xy: np.ndarray | None = None,
        base_x_jitter: float = 0.0,
        seed: int = 0,
        trial_idx: int = 0,
        occluder: bool = False,
        verbose: bool = True,
    ) -> TrialMetrics:
        rng = np.random.default_rng(seed)
        tcfg = self.task_cfg
        v_cruise = tcfg.cruise_speed if cruise_speed is None else float(cruise_speed)
        if object_xy is None:
            object_xy = np.array(self.cfg["grasp_target"]["default_xy_m"], dtype=float)
        else:
            object_xy = np.asarray(object_xy, dtype=float)

        start_x = tcfg.lane_x + base_x_jitter
        self._reset_episode(object_xy=object_xy, base_start_xy=(start_x, tcfg.start_y))

        base_actuator = DelayedBaseActuator(
            control_dt=self.control_dt,
            latency_ms=base_latency_ms,
            tau_s=0.05,
        )
        kf = BlindSpotKalmanFilter()
        vision_tracker: WristRGBDTracker | None = None
        if perception == "vision":
            vision_tracker = WristRGBDTracker(
                self.model, self.data, self.cfg, min_valid_depth_m=0.18, rng=rng
            )
            # Coarse task-manager prior (~8 cm std) just like ManipulationOnTheMove's high-level goal
            prior_xy = object_xy + rng.uniform(-0.06, 0.06, size=2)
            kf.reset(np.array([prior_xy[0], prior_xy[1], self.table_top_z + self.object_half_height]))
        else:
            kf.reset(np.array([object_xy[0], object_xy[1], self.table_top_z + self.object_half_height]))

        # Jaw yaw aligned roughly with corridor so fingers don't sweep across object unnecessarily
        grasp_rot = topdown_rotation(0.0)

        # Episode state
        phase = "APPROACH"  # APPROACH -> FINAL_PHASE -> CLOSING -> LIFT_CARRY -> DONE
        if mode == "stop_and_go":
            phase = "SG_DRIVE_TO_TABLE"

        close_timer = 0.0
        lift_timer = 0.0
        grasp_time = -1.0
        min_v_grasp = float("inf")
        v_grasp_samples: list[float] = []
        min_manip = float("inf")
        xy_err_at_close = float("nan")
        chassis_table_contacts = 0
        recovery_triggered = False
        vision_step_counter = 0
        last_vision_detected = False
        last_vision_depth = float("nan")
        lift_target_z = self.table_top_z + self.object_half_height + tcfg.grasp_z_offset + tcfg.lift_height
        if self.flow_viz is not None:
            self.flow_viz.reset()

        max_steps = int(round(tcfg.max_episode_time / self.control_dt))
        wall_deadline = time.perf_counter()

        try:
            for ctrl_step in range(max_steps):
                if self.viewer is not None and not self.viewer.is_running():
                    break

                bx, by, yaw = base_pose_2d(self.model, self.data, self.base_body_id)
                cur_v = self._base_forward_speed()
                cur_omega = float(self.data.qvel[self.base_dadr + 5])
                tcp_xyz = self.data.site_xpos[self.tcp_site_id].copy()
                arm_base_xy = self.data.site_xpos[self.model.site("arm_frame").id][:2].copy()
                true_obj_xyz = self.data.xpos[self.object_body_id].copy()

                # --- 1. Perception update (Oracle vs Wrist D435 + Blind-Spot Kalman Filter) ---
                if perception == "oracle":
                    est_obj = true_obj_xyz.copy()
                    last_vision_detected = True
                    last_vision_depth = float(np.linalg.norm(true_obj_xyz - self.data.cam_xpos[self.model.camera("realsense_d435i").id]))
                else:
                    kf.predict(self.control_dt)
                    # Run wrist RGB-D at 12.5 Hz (every 4 control steps) until gripper closes
                    if phase not in ("CLOSING", "LIFT_CARRY", "DONE") and (vision_step_counter % 4 == 0):
                        meas, med_d = vision_tracker.detect_world()
                        last_vision_depth = med_d
                        if meas is not None:
                            kf.update(meas)
                            last_vision_detected = True
                        else:
                            last_vision_detected = False
                    vision_step_counter += 1
                    est_obj = kf.position

                hover_xyz = np.array([est_obj[0], est_obj[1], est_obj[2] + tcfg.hover_height])
                grasp_xyz = np.array([est_obj[0], est_obj[1], est_obj[2] + tcfg.grasp_z_offset])
                dist_arm_to_obj = float(np.linalg.norm(est_obj[:2] - arm_base_xy))
                xy_err = float(np.linalg.norm(tcp_xyz[:2] - est_obj[:2]))
                z_above_grasp = float(tcp_xyz[2] - grasp_xyz[2])

                # --- 2. Task & Controller Mode Dispatch ---
                freeze_base = False
                tcp_min_z: float | None = self.table_top_z + 0.045
                base_weights = (self.qp_cfg.base_v_weight, self.qp_cfg.base_omega_weight)
                slack_weights: np.ndarray | None = None
                ee_twist_des = np.zeros(6, dtype=float)
                base_pref = np.zeros(2, dtype=float)
                arm_ref = SIDE_READY_Q

                if mode == "motm":
                    # --- Reactive Base Controller (Burgess-Limerick ICRA'23 / RA-L'24) ---
                    v_nom = v_cruise
                    if phase in ("APPROACH", "FINAL_PHASE", "CLOSING"):
                        # Adaptive velocity modulation & failure recovery:
                        # Stay at full cruise speed through the approach & primary grasp window;
                        # smoothly slow down ONLY if base starts outrunning an unfinished grasp!
                        y_past = by - est_obj[1]
                        if y_past > tcfg.recovery_y_start:
                            recovery_triggered = True
                            ratio = (y_past - tcfg.recovery_y_start) / max(
                                tcfg.recovery_y_hold - tcfg.recovery_y_start, 0.05
                            )
                            v_nom = v_cruise * max(0.0, 1.0 - ratio)
                            if y_past > tcfg.recovery_y_hold:
                                # Failure recovery: creep gently backward to keep object in workspace
                                v_nom = max(tcfg.recovery_max_reverse, -0.5 * (y_past - tcfg.recovery_y_hold))

                    base_pref = compute_lane_base_preference(
                        bx, by, yaw, lane_x=tcfg.lane_x, goal_y=tcfg.goal_y, v_target=v_nom
                    )

                    # --- Reactive Task FSM ---
                    if phase == "APPROACH":
                        self._gripper_cmd = 0.0
                        if by >= tcfg.approach_trigger_y and dist_arm_to_obj < 1.35:
                            # MotM Reacher: smoothly swing TCP onto hover trajectory above object
                            ee_twist_des = self._compute_ee_twist(
                                hover_xyz, grasp_rot, tcfg.pos_gain_approach, tcfg.rot_gain
                            )
                            # Keep base flowing smoothly while arm reaches out
                            base_weights = (3.5, 3.0)
                            slack_weights = np.array([90.0, 90.0, 90.0, 30.0, 30.0, 1.5])
                            # Transition to Final-Phase Task Controller when in grasp window
                            if (
                                dist_arm_to_obj < 0.78
                                and xy_err < tcfg.final_phase_xy_tol
                                and by > est_obj[1] - 0.55
                            ):
                                phase = "FINAL_PHASE"
                        else:
                            # Far away: relax EE tracking, hold side-ready posture & cruise
                            ee_twist_des = np.zeros(6)
                            slack_weights = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
                            base_weights = (6.0, 4.0)

                    elif phase == "FINAL_PHASE":
                        self._gripper_cmd = 0.0
                        min_v_grasp = min(min_v_grasp, abs(cur_v))
                        v_grasp_samples.append(abs(cur_v))
                        # Final-phase smooth vertical descent coupled with horizontal alignment:
                        # descend faster once XY is well aligned so jaws don't clip the tumbler side
                        xy_gate = max(0.0, min(1.0, 1.0 - max(0.0, xy_err - 0.015) / 0.065))
                        target_z = grasp_xyz[2] + (1.0 - xy_gate) * tcfg.hover_height
                        descend_goal = np.array([grasp_xyz[0], grasp_xyz[1], target_z])
                        ee_twist_des = self._compute_ee_twist(
                            descend_goal, grasp_rot, tcfg.pos_gain_final, tcfg.rot_gain
                        )
                        tcp_min_z = grasp_xyz[2] - 0.008
                        base_weights = (2.8, 2.8)
                        slack_weights = np.array([260.0, 260.0, 260.0, 60.0, 60.0, 2.0])

                        # Gripper Pre-Closing trigger (accounts for 2F-85 closing time while moving!)
                        if xy_err < tcfg.preclose_xy_tol and z_above_grasp < tcfg.preclose_z_tol:
                            phase = "CLOSING"
                            close_timer = 0.0
                            xy_err_at_close = xy_err

                    elif phase == "CLOSING":
                        self._gripper_cmd = 255.0
                        min_v_grasp = min(min_v_grasp, abs(cur_v))
                        v_grasp_samples.append(abs(cur_v))
                        # Continue locking TCP onto object in world frame while fingers clamp!
                        ee_twist_des = self._compute_ee_twist(
                            grasp_xyz, grasp_rot, tcfg.pos_gain_final, tcfg.rot_gain
                        )
                        tcp_min_z = grasp_xyz[2] - 0.008
                        base_weights = (2.6, 2.8)
                        slack_weights = np.array([280.0, 280.0, 280.0, 65.0, 65.0, 2.0])
                        close_timer += self.control_dt
                        if close_timer >= tcfg.close_hold_time:
                            phase = "LIFT_CARRY"
                            grasp_time = float(self.data.time)
                            lift_timer = 0.0

                    elif phase == "LIFT_CARRY":
                        self._gripper_cmd = 255.0
                        lift_timer += self.control_dt
                        # Lift straight up first (0.45 s), then retract comfortably over side deck while cruising!
                        if lift_timer < 0.45:
                            lift_goal = np.array([tcp_xyz[0], tcp_xyz[1], lift_target_z])
                            ee_twist_des = self._compute_ee_twist(
                                lift_goal, grasp_rot, tcfg.pos_gain_lift, tcfg.rot_gain
                            )
                            base_weights = (8.0, 5.0)
                            slack_weights = np.array([0.0, 0.0, 220.0, 40.0, 40.0, 0.0])
                        else:
                            # Carry comfortably while cruising to goal: zero world-XY drag on base!
                            lift_goal = np.array([tcp_xyz[0], tcp_xyz[1], lift_target_z + 0.02])
                            ee_twist_des = self._compute_ee_twist(lift_goal, grasp_rot, 2.5, 2.5)
                            base_weights = (10.0, 6.0)
                            slack_weights = np.array([0.0, 0.0, 140.0, 35.0, 35.0, 0.0])
                            arm_ref = SIDE_READY_Q

                        if by >= tcfg.goal_y - 0.05 and lift_timer >= 0.65:
                            phase = "DONE"
                            break

                else:
                    # --- Traditional Stop-and-Go Baseline (exact same corridor, speed & QP arm tracker) ---
                    # Stop with UR5 mount (offset_x=-0.15m behind base center) aligned opposite the object
                    stop_y = float(est_obj[1]) + 0.14
                    if phase == "SG_DRIVE_TO_TABLE":
                        self._gripper_cmd = 0.0
                        rem = stop_y - by
                        v_sg = 0.0 if abs(rem) < 0.03 else (
                            math.copysign(max(0.06, min(v_cruise, v_cruise * abs(rem) / 0.30)), rem)
                        )
                        base_pref = compute_lane_base_preference(
                            bx, by, yaw, lane_x=tcfg.lane_x, goal_y=stop_y, v_target=v_sg
                        )
                        if abs(rem) < 0.04:
                            base_pref[0] = 0.0
                        ee_twist_des = np.zeros(6)
                        slack_weights = np.zeros(6)
                        base_weights = (8.0, 5.0)
                        if abs(rem) < 0.05 and abs(cur_v) < 0.025:
                            phase = "SG_HOVER"

                    elif phase == "SG_HOVER":
                        freeze_base = True
                        self._gripper_cmd = 0.0
                        ee_twist_des = self._compute_ee_twist(
                            hover_xyz, grasp_rot, tcfg.pos_gain_approach, tcfg.rot_gain
                        )
                        slack_weights = np.array([260.0, 260.0, 260.0, 55.0, 55.0, 2.0])
                        if xy_err < 0.028 and abs(tcp_xyz[2] - hover_xyz[2]) < 0.035:
                            phase = "SG_DESCEND"

                    elif phase == "SG_DESCEND":
                        freeze_base = True
                        self._gripper_cmd = 0.0
                        min_v_grasp = min(min_v_grasp, abs(cur_v))
                        v_grasp_samples.append(abs(cur_v))
                        ee_twist_des = self._compute_ee_twist(
                            grasp_xyz, grasp_rot, tcfg.pos_gain_final, tcfg.rot_gain
                        )
                        slack_weights = np.array([300.0, 300.0, 300.0, 60.0, 60.0, 2.0])
                        tcp_min_z = grasp_xyz[2] - 0.008
                        if xy_err < 0.022 and z_above_grasp < 0.020:
                            phase = "SG_CLOSE"
                            close_timer = 0.0
                            xy_err_at_close = xy_err

                    elif phase == "SG_CLOSE":
                        freeze_base = True
                        self._gripper_cmd = 255.0
                        min_v_grasp = min(min_v_grasp, abs(cur_v))
                        v_grasp_samples.append(abs(cur_v))
                        ee_twist_des = self._compute_ee_twist(
                            grasp_xyz, grasp_rot, tcfg.pos_gain_final, tcfg.rot_gain
                        )
                        slack_weights = np.array([300.0, 300.0, 300.0, 60.0, 60.0, 2.0])
                        tcp_min_z = grasp_xyz[2] - 0.008
                        close_timer += self.control_dt
                        if close_timer >= tcfg.close_hold_time + 0.12:
                            phase = "SG_LIFT"
                            grasp_time = float(self.data.time)
                            lift_timer = 0.0

                    elif phase == "SG_LIFT":
                        freeze_base = True
                        self._gripper_cmd = 255.0
                        lift_timer += self.control_dt
                        lift_goal = np.array([tcp_xyz[0], tcp_xyz[1], lift_target_z])
                        ee_twist_des = self._compute_ee_twist(
                            lift_goal, grasp_rot, tcfg.pos_gain_lift, tcfg.rot_gain
                        )
                        slack_weights = np.array([60.0, 60.0, 240.0, 40.0, 40.0, 1.5])
                        if tcp_xyz[2] >= lift_target_z - 0.025 and lift_timer >= 0.45:
                            phase = "SG_DRIVE_TO_GOAL"

                    elif phase == "SG_DRIVE_TO_GOAL":
                        self._gripper_cmd = 255.0
                        base_pref = compute_lane_base_preference(
                            bx, by, yaw, lane_x=tcfg.lane_x, goal_y=tcfg.goal_y, v_target=v_cruise
                        )
                        lift_goal = np.array([tcp_xyz[0], tcp_xyz[1], lift_target_z + 0.02])
                        ee_twist_des = self._compute_ee_twist(lift_goal, grasp_rot, 2.5, 2.5)
                        base_weights = (10.0, 6.0)
                        slack_weights = np.array([0.0, 0.0, 140.0, 35.0, 35.0, 0.0])
                        arm_ref = SIDE_READY_Q
                        if by >= tcfg.goal_y - 0.05:
                            phase = "DONE"
                            break

                # --- 3. Solve Holistic Whole-Body QP ---
                sol = self.qp.solve(
                    self.data,
                    ee_twist_des=ee_twist_des,
                    base_twist_pref=base_pref,
                    arm_posture_ref=arm_ref,
                    slack_weights=slack_weights,
                    base_weights=base_weights,
                    tcp_min_z=tcp_min_z,
                    base_x_max=tcfg.base_x_max,
                    freeze_base=freeze_base,
                )
                min_manip = min(min_manip, sol.manipulability)

                # Integrate arm velocity command with anti-windup around actual joint positions
                q_actual = self.data.qpos[self.arm_qpos]
                q_next = self._arm_cmd + sol.arm_qdot * self.control_dt
                q_next = np.clip(q_next, q_actual - 0.14, q_actual + 0.14)
                self._arm_cmd = np.clip(q_next, self.qp.arm_limits[:, 0] + 0.02, self.qp.arm_limits[:, 1] - 0.02)

                # Apply realistic base latency & first-order lag to (v, omega)
                cmd_base = np.zeros(2) if freeze_base else np.array([sol.base_v, sol.base_omega])
                actual_base_cmd = base_actuator.step(cmd_base)

                # Step physics for control_dt (10 substeps @ 500 Hz)
                for _ in range(self.control_substeps):
                    chassis_table_contacts += self._step_physics(
                        actual_base_cmd, self._arm_cmd, self._gripper_cmd
                    )

                if self.viewer is not None:
                    self.viewer.sync()
                    wall_deadline += self.control_dt / self.viewer_speed
                    sleep_s = wall_deadline - time.perf_counter()
                    if sleep_s > 0.0:
                        time.sleep(sleep_s)

                if self._video_writer is not None and (ctrl_step % 2 == 0):
                    self._capture_video_frame()

                if self.flow_viz is not None and (ctrl_step % 2 == 0):
                    q_cur = self.data.qpos[self.arm_qpos]
                    near_jlim = bool(
                        np.any(self.qp.arm_limits[:, 1] - q_cur < self.qp_cfg.damper_influence)
                        or np.any(q_cur - self.qp.arm_limits[:, 0] < self.qp_cfg.damper_influence)
                    )
                    near_tbl = bool(
                        tcp_min_z is not None
                        and (float(tcp_xyz[2]) - tcp_min_z) < self.qp_cfg.table_damper_influence
                    )
                    snap = DashboardSnapshot(
                        time_s=float(self.data.time),
                        mode=mode,
                        perception=perception,
                        phase=phase,
                        base_v=cur_v,
                        base_omega=cur_omega,
                        base_v_pref=0.0 if freeze_base else float(base_pref[0]),
                        base_latency_ms=base_latency_ms,
                        xy_err_m=xy_err,
                        z_err_m=max(0.0, z_above_grasp),
                        manipulability=sol.manipulability,
                        slack_norm=float(np.linalg.norm(sol.slack)),
                        gripper_closed=self._gripper_cmd > 100.0,
                        bilateral_contact=self._bilateral_pad_contact(),
                        chassis_contacts=chassis_table_contacts,
                        recovery_active=bool(
                            mode == "motm"
                            and phase in ("APPROACH", "FINAL_PHASE", "CLOSING")
                            and (by - est_obj[1]) > tcfg.recovery_y_start
                        ),
                        vision_detected=last_vision_detected,
                        vision_depth_m=last_vision_depth,
                        vision_updates=int(kf.update_count),
                        blind_steps=int(kf.blind_steps),
                        damper_active=near_jlim or near_tbl,
                    )
                    self.flow_viz.render_and_emit(self.data, snap)

            # --- 4. Post-episode Physical Verification (no teleportation, strict hold check) ---
            final_obj = self.data.xpos[self.object_body_id].copy()
            final_tcp = self.data.site_xpos[self.tcp_site_id].copy()
            obj_to_tcp = float(np.linalg.norm(final_obj - final_tcp))
            lifted = float(final_obj[2]) > self.table_top_z + 0.11
            held = obj_to_tcp < 0.065
            reached_goal = phase == "DONE"
            bilateral = self._bilateral_pad_contact()

            success = bool(reached_goal and lifted and held and (bilateral or obj_to_tcp < 0.045))
            if success:
                reason = "OK"
            elif not reached_goal:
                reason = f"TIMEOUT_IN_{phase}"
            elif not lifted:
                reason = f"NOT_LIFTED(z={final_obj[2]:.3f})"
            elif not held:
                reason = f"DROPPED(dist={obj_to_tcp:.3f})"
            else:
                reason = "NO_BILATERAL_CONTACT"

            metrics = TrialMetrics(
                mode=mode,
                perception=perception,
                cruise_speed=v_cruise,
                base_latency_ms=base_latency_ms,
                occluder=occluder,
                trial_idx=trial_idx,
                success=success,
                failure_reason=reason,
                cycle_time_s=round(float(self.data.time), 3),
                grasp_time_s=round(grasp_time, 3),
                min_base_speed_during_grasp=round(
                    0.0 if not math.isfinite(min_v_grasp) else min_v_grasp, 3
                ),
                mean_base_speed_during_grasp=round(
                    float(np.mean(v_grasp_samples)) if v_grasp_samples else 0.0, 3
                ),
                min_manipulability=round(0.0 if not math.isfinite(min_manip) else min_manip, 4),
                max_tcp_xy_err_at_close=round(
                    -1.0 if math.isnan(xy_err_at_close) else xy_err_at_close, 4
                ),
                chassis_table_contacts=int(chassis_table_contacts),
                vision_updates=int(kf.update_count),
                blind_spot_steps=int(kf.blind_steps),
                recovery_triggered=bool(recovery_triggered),
                object_xy=[round(float(object_xy[0]), 3), round(float(object_xy[1]), 3)],
            )
            if verbose:
                status = "PASS" if success else f"FAIL({reason})"
                print(
                    f"  [{mode:11s}|{perception:6s}|v={v_cruise:.2f}|lat={base_latency_ms:3.0f}ms"
                    f"|occ={int(occluder)}] trial={trial_idx:02d} {status:22s} "
                    f"T={metrics.cycle_time_s:5.2f}s  v_grasp={metrics.mean_base_speed_during_grasp:.2f}m/s "
                    f"(min {metrics.min_base_speed_during_grasp:.2f})  manip_min={metrics.min_manipulability:.4f} "
                    f"recov={int(recovery_triggered)}  vis_upd={metrics.vision_updates}"
                )
            return metrics
        finally:
            if vision_tracker is not None:
                vision_tracker.close()


def sample_trial_conditions(
    cfg: dict, trials: int, seed: int
) -> list[tuple[np.ndarray, float]]:
    """Deterministic paired object-XY & base-lane jitter across trials."""
    rng = np.random.default_rng(seed)
    base_xy = np.array(cfg["grasp_target"]["default_xy_m"], dtype=float)
    out: list[tuple[np.ndarray, float]] = []
    for idx in range(trials):
        if idx == 0:
            out.append((base_xy.copy(), 0.0))
        else:
            dx = float(rng.uniform(-0.055, 0.055))
            dy = float(rng.uniform(-0.14, 0.14))
            bx_jit = float(rng.uniform(-0.035, 0.035))
            out.append((base_xy + np.array([dx, dy]), bx_jit))
    return out


def summarize_group(label: str, results: list[TrialMetrics]) -> dict:
    n = len(results)
    succ = [r for r in results if r.success]
    sr = len(succ) / max(1, n)
    mean_t = float(np.mean([r.cycle_time_s for r in succ])) if succ else float("nan")
    mean_vg = float(np.mean([r.mean_base_speed_during_grasp for r in succ])) if succ else 0.0
    min_vg = float(np.mean([r.min_base_speed_during_grasp for r in succ])) if succ else 0.0
    min_m = float(np.min([r.min_manipulability for r in results])) if results else 0.0
    recov = sum(1 for r in results if r.recovery_triggered)
    col = sum(1 for r in results if r.chassis_table_contacts > 0)
    return {
        "label": label,
        "trials": n,
        "successes": len(succ),
        "success_rate": round(sr, 3),
        "mean_cycle_time_s": None if math.isnan(mean_t) else round(mean_t, 2),
        "mean_grasp_speed_mps": round(mean_vg, 3),
        "min_grasp_speed_mps": round(min_vg, 3),
        "worst_manipulability": round(min_m, 4),
        "recovery_count": recov,
        "chassis_collision_trials": col,
        "failures": [r.failure_reason for r in results if not r.success],
    }


def run_benchmark(scene: str, params_path: Path, trials_per_cfg: int, seed: int) -> dict:
    """Run paired stress-test benchmark characterizing MotM's performance & failure boundaries."""
    print("=" * 102)
    print(f"ManipulationOnTheMove Stress-Test Benchmark (scene={scene}, trials={trials_per_cfg}, seed={seed})")
    print("=" * 102)

    suites = [
        # (label, mode, perception, cruise_speed, latency_ms, occluder)
        ("Stop-and-Go (v=0.30, oracle)", "stop_and_go", "oracle", 0.30, 0.0, False),
        ("MotM (v=0.20, oracle, 0ms)", "motm", "oracle", 0.20, 0.0, False),
        ("MotM (v=0.30, oracle, 0ms)", "motm", "oracle", 0.30, 0.0, False),
        ("MotM (v=0.40, oracle, 0ms)", "motm", "oracle", 0.40, 0.0, False),
        ("MotM (v=0.50, oracle, 0ms)", "motm", "oracle", 0.50, 0.0, False),
        ("MotM (v=0.30, oracle, 150ms lag)", "motm", "oracle", 0.30, 150.0, False),
        ("MotM (v=0.30, oracle, 300ms lag)", "motm", "oracle", 0.30, 300.0, False),
        ("MotM (v=0.25, D435 vision+KF)", "motm", "vision", 0.25, 100.0, False),
        ("MotM (v=0.25, D435 + Occluder)", "motm", "vision", 0.25, 100.0, True),
    ]

    summaries: list[dict] = []
    all_trials: list[dict] = []

    for label, mode, perception, speed, lag_ms, occ in suites:
        print(f"\n--- {label} ---")
        model, data, cfg = build_motm_model(scene=scene, params_path=params_path, add_occluder=occ)
        runner = MotMSimRunner(model, data, cfg, scene_name=scene)
        conditions = sample_trial_conditions(cfg, trials=trials_per_cfg, seed=seed)
        results: list[TrialMetrics] = []
        try:
            for idx, (obj_xy, bx_jit) in enumerate(conditions):
                m = runner.run_episode(
                    mode=mode,
                    perception=perception,
                    cruise_speed=speed,
                    base_latency_ms=lag_ms,
                    object_xy=obj_xy,
                    base_x_jitter=bx_jit,
                    seed=seed + idx * 17,
                    trial_idx=idx,
                    occluder=occ,
                    verbose=True,
                )
                results.append(m)
                all_trials.append(asdict(m))
        finally:
            runner.close()
        summaries.append(summarize_group(label, results))

    # Print clean summary table
    sg_time = summaries[0]["mean_cycle_time_s"]
    print("\n" + "=" * 108)
    print(
        f"{'Configuration':36s} | {'Succ':7s} | {'Time(s)':8s} | {'Speedup':8s} | "
        f"{'v_grasp':7s} | {'MinManip':8s} | {'Recov':5s} | {'Col':3s}"
    )
    print("-" * 108)
    for s in summaries:
        t_str = f"{s['mean_cycle_time_s']:6.2f}s" if s["mean_cycle_time_s"] is not None else "   N/A "
        if sg_time and s["mean_cycle_time_s"] is not None:
            pct = 100.0 * (sg_time - s["mean_cycle_time_s"]) / sg_time
            sp_str = f"{pct:+6.1f}%"
        else:
            sp_str = "   N/A "
        succ_str = f"{s['successes']:2d}/{s['trials']:<2d}"
        print(
            f"{s['label']:36s} | {succ_str:7s} | {t_str:8s} | {sp_str:8s} | "
            f"{s['mean_grasp_speed_mps']:5.2f}m/s | {s['worst_manipulability']:8.4f} | "
            f"{s['recovery_count']:5d} | {s['chassis_collision_trials']:3d}"
        )
    print("=" * 108)

    out_path = Path(__file__).parent / "outputs" / "motm_benchmark_summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"scene": scene, "trials_per_config": trials_per_cfg, "seed": seed, "summaries": summaries, "trials": all_trials}
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved detailed benchmark JSON to: {out_path}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="ManipulationOnTheMove reproduction in MuJoCo.")
    parser.add_argument("--scene", choices=sorted(SCENE_FILES), default="lab")
    parser.add_argument("--params", type=Path, default=DEFAULT_PARAMS_YAML)
    parser.add_argument("--mode", choices=("motm", "stop_and_go"), default="motm")
    parser.add_argument("--perception", choices=("oracle", "vision"), default="oracle")
    parser.add_argument("--cruise-speed", type=float, default=0.30)
    parser.add_argument("--base-latency-ms", type=float, default=0.0)
    parser.add_argument("--occluder", action="store_true", help="add foreground occluder box on table edge")
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--viewer", action="store_true")
    parser.add_argument("--viewer-speed", type=float, default=1.0)
    parser.add_argument("--dashboard", action="store_true", help="open live real-time Architecture Flow Node Monitor window")
    parser.add_argument("--record-video", type=Path, default=None, help="optional 3D-only MP4 path to record")
    parser.add_argument("--record-flow-video", type=Path, default=None, help="optional 1600x800 live Architecture Flow Node MP4 path")
    parser.add_argument("--benchmark", action="store_true", help="run full paired stress-test suite")
    parser.add_argument("--benchmark-trials", type=int, default=6)
    args = parser.parse_args()

    if args.benchmark:
        run_benchmark(
            scene=args.scene,
            params_path=args.params,
            trials_per_cfg=args.benchmark_trials,
            seed=args.seed,
        )
        return

    model, data, cfg = build_motm_model(
        scene=args.scene, params_path=args.params, add_occluder=args.occluder
    )
    viewer = mujoco.viewer.launch_passive(model, data) if args.viewer else None
    runner = MotMSimRunner(
        model,
        data,
        cfg,
        scene_name=args.scene,
        viewer=viewer,
        viewer_speed=args.viewer_speed,
        record_video_path=args.record_video,
        show_dashboard=args.dashboard,
        record_flow_video_path=args.record_flow_video,
    )
    conditions = sample_trial_conditions(cfg, trials=args.trials, seed=args.seed)
    results: list[TrialMetrics] = []
    try:
        for idx, (obj_xy, bx_jit) in enumerate(conditions):
            res = runner.run_episode(
                mode=args.mode,
                perception=args.perception,
                cruise_speed=args.cruise_speed,
                base_latency_ms=args.base_latency_ms,
                object_xy=obj_xy,
                base_x_jitter=bx_jit,
                seed=args.seed + idx * 17,
                trial_idx=idx,
                occluder=args.occluder,
                verbose=True,
            )
            results.append(res)
    finally:
        runner.close()
        if viewer is not None:
            viewer.close()

    summary = summarize_group(f"{args.mode} ({args.perception})", results)
    print(f"\nSummary: {summary}")


if __name__ == "__main__":
    main()

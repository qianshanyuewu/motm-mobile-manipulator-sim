"""Zero-Cheat Dual-Camera On-The-Move Pick -> Obstacle Avoidance -> Place in MuJoCo.

Strict Sensor Contract (controller receives ZERO privileged object/table/obstacle ground truth):
- Sensor 1: External Third-Person RGB-D (`third_person_rgbd`) -> global target discovery,
            green place-zone pad discovery (+ tabletop Z), and live 2D obstacle point cloud.
- Sensor 2: Wrist Eye-in-Hand RealSense D435 (`realsense_d435i`, FK-only pose) -> close-range
            sub-centimeter target & place refinement + <18cm Min-Z blind-spot Kalman coasting.
- Sensor 3: Robot Proprioception -> base odometry (with optional noise), UR5 joint encoders.

Examples:
    # Live real-time Dual-Camera + 2D Map + Architecture Flow Monitor window:
    .venv/bin/python run_motm_pick_place.py --dashboard --trials 1

    # Record 1600x860 Dual-Camera Live Architecture Flow MP4 video:
    .venv/bin/python run_motm_pick_place.py --record-flow-video outputs/motm_dual_cam_pick_place.mp4

    # Run 5 randomized zero-cheat trials + ablation without obstacle avoidance:
    .venv/bin/python run_motm_pick_place.py --trials 5
    .venv/bin/python run_motm_pick_place.py --trials 2 --no-avoidance
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import time
from typing import TYPE_CHECKING

import mujoco
import mujoco.viewer
import numpy as np

from coordination_control import CoordinationController
from core import PredictiveDelayedBaseActuator, WeightedPositionFilter
from dual_cam_perception import (
    ThirdPersonRGBDPerception,
    WristD435FKPerception,
    compute_standoff_from_cloud,
)
from dual_cam_visualizer import DualCamFlowVisualizer, DualCamSnapshot
from motm_qp import (
    ARM_ACTUATORS,
    ARM_JOINTS,
    WHEEL_ACTUATORS,
    WHEEL_JOINTS,
    BlindSpotKalmanFilter,
    DelayedBaseActuator,
    HolisticQPConfig,
    HolisticWholeBodyQP,
    base_pose_2d,
    orientation_error_world,
    topdown_rotation,
)
from scene_builder import DEFAULT_PARAMS_YAML, load_scene

if TYPE_CHECKING:
    from coordination_experiment import CoordinationExperiment


# Compact, poised ready posture (tucked comfortably beside cabinet, wrist slightly pitched forward for wide D435 view)
SIDE_READY_Q = np.array([-2.92, -1.46, 1.66, -1.48, -1.57, 0.0], dtype=float)
# Compact, graceful carry pose during obstacle S-curve transit (minimal arm excursion!)
CARRY_Q = np.array([-2.86, -1.56, 1.82, -1.72, -1.57, 0.0], dtype=float)


def gaze_tilted_rotation(
    tcp_xyz: np.ndarray,
    look_target_xyz: np.ndarray | None,
    tilt_rad: float,
    fallback_dir_xy: tuple[float, float] = (0.75, 0.66),
) -> np.ndarray:
    """Compute a smooth TCP rotation tilted by `tilt_rad` toward `look_target_xyz`.

    Because the wrist D435 is mounted +15 deg toward TCP +X from TCP +Z, tilting TCP +Z by
    `tilt_rad` toward `u_horiz` (with TCP +X in the same vertical plane) gives the D435 a
    combined `(tilt_rad + 15 deg)` forward viewing angle! At `tilt_rad = 0`, smoothly
    reduces to exact vertical top-down grasp orientation.
    """
    if look_target_xyz is not None:
        dxy = np.asarray(look_target_xyz[:2], dtype=float) - np.asarray(tcp_xyz[:2], dtype=float)
        dn = float(np.linalg.norm(dxy))
        if dn > 0.08:
            ux, uy = float(dxy[0] / dn), float(dxy[1] / dn)
        else:
            ux, uy = fallback_dir_xy
    else:
        ux, uy = fallback_dir_xy
    # Clamp yaw bearing gently to the robot's right/forward hemisphere so UR5 wrist never twists sharply
    ang = math.atan2(uy, ux)
    ang = float(np.clip(ang, -0.35, 1.25))
    return pitched_gripper_rotation(ang, tilt_rad)


def pitched_gripper_rotation(heading: float, tilt_rad: float) -> np.ndarray:
    ux, uy = math.cos(heading), math.sin(heading)
    t = float(np.clip(tilt_rad, 0.0, math.radians(42.0)))
    st, ct = math.sin(t), math.cos(t)
    z_des = np.array([st * ux, st * uy, -ct], dtype=float)
    x_des = np.array([ct * ux, ct * uy, st], dtype=float)
    y_des = np.cross(z_des, x_des)
    return np.column_stack((x_des, y_des, z_des))


@dataclass
class PickPlaceMetrics:
    trial_idx: int
    avoidance_enabled: bool
    cruise_speed: float
    base_latency_ms: float
    success: bool
    picked: bool
    avoided_obstacles: bool
    placed_on_pad: bool
    upright: bool
    failure_reason: str
    cycle_time_s: float
    pick_time_s: float
    place_time_s: float
    min_obs_clearance_m: float
    obstacle_collisions: int
    final_pad_xy_err_m: float
    final_upright_cos: float
    min_manipulability: float
    ext_cam_updates: int
    d435_updates: int
    v_pick_mean_mps: float
    v_place_mean_mps: float
    pick_xy: list[float]
    place_xy: list[float]
    base_search_enabled: bool = False
    tcp_damper_enabled: bool = False
    base_search_updates: int = 0
    tcp_damper_steps: int = 0


class DualCamPickPlaceRunner:
    """Zero-cheat Dual-Camera Pick -> Avoid -> Place simulation & auditing harness."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        cfg: dict,
        viewer=None,
        viewer_speed: float = 1.0,
        show_dashboard: bool = False,
        record_flow_video_path: Path | None = None,
    ):
        self.model = model
        self.data = data
        self.cfg = cfg
        self.viewer = viewer
        self.viewer_speed = float(viewer_speed)

        self.dt = float(model.opt.timestep)
        self.control_substeps = 10  # 50 Hz
        self.control_dt = self.dt * self.control_substeps

        # Poised, graceful whole-body QP tuning: penalizes unnecessary wide arm swings while preserving crisp EE lock
        self.qp_cfg = HolisticQPConfig(
            v_min=-0.25,
            v_max=0.45,
            omega_max=0.85,
            arm_qdot_max=np.array([1.10, 1.05, 1.25, 1.55, 1.55, 1.65], dtype=float),
            arm_qdot_weight=0.22,
            posture_gain=0.85,
            manipulability_gain=0.65,
        )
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
        self.object_half_height = float(cfg["grasp_target"]["half_height_m"])

        self.tcp_site_id = model.site("tcp").id
        self.arm_frame_id = model.site("arm_frame").id

        # Ground-truth IDs used EXCLUSIVELY for episode setup & post-episode auditing (NEVER fed to controller!)
        self._audit_object_body_id = model.body("static_grasp_object").id
        self._audit_object_joint_id = model.joint("static_grasp_object_free").id
        self._audit_object_geom_id = model.geom("static_grasp_cylinder").id
        self._audit_place_pad_mocap_id = int(model.body("place_zone_pad").mocapid[0])
        self._audit_table_z = float(cfg["scenes"]["table_top_z_m"])

        self.left_pads = {model.geom(n).id for n in ("left_pad1", "left_pad2")}
        self.right_pads = {model.geom(n).id for n in ("right_pad1", "right_pad2")}
        self.robot_body_geoms = {
            i
            for i in range(model.ngeom)
            if model.geom(i).name.startswith(("chassis_", "cabinet_", "left_tire", "right_tire"))
            and model.geom_contype[i] > 0
        }
        self.obstacle_geoms = {
            i
            for i in range(model.ngeom)
            if model.geom(i).name.startswith(("grasp_table", "place_table", "corridor_obs"))
            and model.geom_contype[i] > 0
        }

        try:
            model.geom("moving_target_marker").rgba[3] = 0.0
        except KeyError:
            pass

        self.flow_viz: DualCamFlowVisualizer | None = None
        if show_dashboard or record_flow_video_path is not None:
            self.flow_viz = DualCamFlowVisualizer(
                model, record_path=record_flow_video_path, show_window=show_dashboard, fps=25.0
            )

        self._arm_cmd = SIDE_READY_Q.copy()
        self._gripper_cmd = 0.0

    def close(self) -> None:
        if self.flow_viz is not None:
            self.flow_viz.close()
            self.flow_viz = None

    def _reset_world(self, pick_xy: np.ndarray, place_xy: np.ndarray, start_xy: tuple[float, float]) -> None:
        mujoco.mj_resetData(self.model, self.data)
        yaw0 = 0.5 * math.pi
        self.data.qpos[self.base_qadr : self.base_qadr + 3] = [start_xy[0], start_xy[1], 0.09]
        self.data.qpos[self.base_qadr + 3 : self.base_qadr + 7] = [
            math.cos(0.5 * yaw0), 0.0, 0.0, math.sin(0.5 * yaw0)
        ]
        self.data.qpos[self.arm_qpos] = SIDE_READY_Q
        self._arm_cmd = SIDE_READY_Q.copy()
        self._gripper_cmd = 0.0

        oq = int(self.model.jnt_qposadr[self._audit_object_joint_id])
        od = int(self.model.jnt_dofadr[self._audit_object_joint_id])
        self.data.qpos[oq : oq + 7] = [
            float(pick_xy[0]), float(pick_xy[1]), self._audit_table_z + self.object_half_height,
            1.0, 0.0, 0.0, 0.0,
        ]
        self.data.qvel[od : od + 6] = 0.0
        self.data.mocap_pos[self._audit_place_pad_mocap_id] = [
            float(place_xy[0]), float(place_xy[1]), self._audit_table_z + 0.001
        ]

        self.data.ctrl[self.arm_actuators] = self._arm_cmd
        self.data.ctrl[self.gripper_actuator] = 0.0
        self.data.ctrl[self.wheel_actuators] = 0.0
        mujoco.mj_forward(self.model, self.data)
        self.qp._last_u[:] = 0.0

        for _ in range(50):
            self._step_physics(np.zeros(2), self._arm_cmd, 0.0)
        self.data.time = 0.0

        if self.viewer is not None:
            self.viewer.cam.lookat[:] = [0.22, 0.38, 0.60]
            self.viewer.cam.distance = 4.35
            self.viewer.cam.azimuth = -142.0
            self.viewer.cam.elevation = -27.0
            self.viewer.sync()

    def _step_physics(self, base_twist: np.ndarray, arm_q_target: np.ndarray, gripper_cmd: float) -> int:
        mujoco.mj_forward(self.model, self.data)
        self.data.qfrc_applied[self.arm_dofs] = self.data.qfrc_bias[self.arm_dofs]

        v, yaw_rate = float(base_twist[0]), float(base_twist[1])
        wl = (v - 0.5 * self.wheel_separation * yaw_rate) / self.wheel_radius
        wr = (v + 0.5 * self.wheel_separation * yaw_rate) / self.wheel_radius
        w_err = np.array([wl, wr]) - self.data.qvel[self.wheel_dofs]
        self.data.ctrl[self.wheel_actuators] = np.clip(16.0 * w_err, -45.0, 45.0)
        self.data.ctrl[self.arm_actuators] = arm_q_target
        self.data.ctrl[self.gripper_actuator] = gripper_cmd
        mujoco.mj_step(self.model, self.data)

        obs_hits = 0
        for ci in range(self.data.ncon):
            con = self.data.contact[ci]
            g1, g2 = int(con.geom1), int(con.geom2)
            if (g1 in self.robot_body_geoms and g2 in self.obstacle_geoms) or (
                g2 in self.robot_body_geoms and g1 in self.obstacle_geoms
            ):
                obs_hits += 1
        return obs_hits

    def _bilateral_pad_contact(self) -> bool:
        l_hit, r_hit = False, False
        for ci in range(self.data.ncon):
            con = self.data.contact[ci]
            g1, g2 = int(con.geom1), int(con.geom2)
            other = g2 if g1 == self._audit_object_geom_id else (g1 if g2 == self._audit_object_geom_id else -1)
            if other in self.left_pads:
                l_hit = True
            elif other in self.right_pads:
                r_hit = True
        return l_hit and r_hit

    def _compute_ee_twist(
        self,
        goal_xyz: np.ndarray,
        goal_rot: np.ndarray,
        pos_gain: float,
        rot_gain: float,
        max_lin: float = 0.62,
    ) -> np.ndarray:
        cur_xyz = self.data.site_xpos[self.tcp_site_id].copy()
        cur_rot = self.data.site_xmat[self.tcp_site_id].reshape(3, 3).copy()
        v_lin = pos_gain * (goal_xyz - cur_xyz)
        ln = float(np.linalg.norm(v_lin))
        if ln > max_lin:
            v_lin *= max_lin / ln
        w_ang = rot_gain * orientation_error_world(goal_rot, cur_rot)
        an = float(np.linalg.norm(w_ang))
        if an > 1.8:
            w_ang *= 1.8 / an
        return np.concatenate((v_lin, w_ang))

    def run_episode(
        self,
        pick_xy: np.ndarray,
        place_xy: np.ndarray,
        start_xy: tuple[float, float] = (-0.04, -1.30),
        cruise_speed: float = 0.28,
        base_latency_ms: float = 100.0,
        enable_avoidance: bool = True,
        odom_noise_std_m: float = 0.003,
        seed: int = 42,
        trial_idx: int = 0,
        verbose: bool = True,
        experiment: CoordinationExperiment | None = None,
        *,
        enable_base_search: bool = True,
        enable_tcp_damper: bool = True,
    ) -> PickPlaceMetrics:
        rng = np.random.default_rng(seed)
        self._reset_world(pick_xy=pick_xy, place_xy=place_xy, start_xy=start_xy)

        ext_cam = ThirdPersonRGBDPerception(
            self.model, object_half_height=self.object_half_height, occ_memory_s=4.0, rng=rng
        )
        wrist_cam = WristD435FKPerception(
            self.model, self.cfg, min_valid_depth_m=0.18, rng=rng
        )
        coordination = (experiment.controller if experiment is not None else
                        CoordinationController(enable_base_search, enable_tcp_damper))
        base_actuator = PredictiveDelayedBaseActuator(self.control_dt, latency_ms=base_latency_ms, tau_s=0.05)

        pick_kf = BlindSpotKalmanFilter(meas_std=0.006)
        place_filter = WeightedPositionFilter(outlier_gate_m=0.16)
        place_est: np.ndarray | None = None
        obs_xy = np.empty((0, 2), dtype=float)
        pick_standoff: np.ndarray | None = None
        place_standoff: np.ndarray | None = None
        t_pass = np.array([0.0, 1.0], dtype=float)
        qdot_smooth = np.zeros(6, dtype=float)
        wrist_tilt_deg = 32.0

        ext_obs = None
        wrist_obs = None
        ext_updates = 0
        d435_updates = 0
        last_wrist_det = False
        last_wrist_depth = float("nan")

        if self.flow_viz is not None:
            self.flow_viz.reset()

        grasp_rot = topdown_rotation(0.0)
        phase = "DISCOVER"
        close_timer = 0.0
        lift_timer = 0.0
        release_timer = 0.0
        retreat_timer = 0.0

        pick_time = -1.0
        place_time = -1.0
        grasp_z_offset = 0.014
        picked_flag = False
        min_obs_clearance = 9.99
        obstacle_collisions = 0
        min_manip = float("inf")
        v_pick_samples: list[float] = []
        v_place_samples: list[float] = []

        max_steps = int(round(32.0 / self.control_dt))
        wall_deadline = time.perf_counter()

        try:
            for ctrl_step in range(max_steps):
                if self.viewer is not None and not self.viewer.is_running():
                    break

                # --- Robot Proprioception (base odometry + UR5 encoders) ---
                true_bx, true_by, true_yaw = base_pose_2d(self.model, self.data, self.base_body_id)
                bx = true_bx + float(rng.normal(0.0, odom_noise_std_m))
                by = true_by + float(rng.normal(0.0, odom_noise_std_m))
                yaw = true_yaw + float(rng.normal(0.0, odom_noise_std_m * 0.6))
                odom = (bx, by, yaw)
                q_arm = self.data.qpos[self.arm_qpos].copy()
                vx_w, vy_w = float(self.data.qvel[self.base_dadr]), float(self.data.qvel[self.base_dadr + 1])
                cur_v = vx_w * math.cos(true_yaw) + vy_w * math.sin(true_yaw)
                cur_omega = float(self.data.qvel[self.base_dadr + 5])

                tcp_xyz = self.data.site_xpos[self.tcp_site_id].copy()
                arm_base_xy = self.data.site_xpos[self.arm_frame_id][:2].copy()

                # --- SENSOR 1: External Third-Person RGB-D (5 Hz = every 10 control steps) ---
                if ctrl_step % 10 == 0:
                    ext_obs = ext_cam.observe(self.data, odom, sim_time=float(self.data.time), q_arm=q_arm)
                    ext_updates += 1
                    obs_xy = ext_obs.obstacle_xy
                    # Coarse pick discovery (before D435 locks on at close range!)
                    if ext_obs.pick_world is not None and phase in ("DISCOVER", "APPROACH_PICK"):
                        if d435_updates == 0:
                            pick_kf.update(ext_obs.pick_world, meas_std=0.025)
                    # Place-zone pad discovery & range-variance-weighted fusion from 3rd-person camera
                    if ext_obs.place_world is not None and phase not in ("FINAL_PLACE", "RELEASE_PLACE"):
                        place_est = place_filter.update(ext_obs.place_world, meas_std_m=0.025)

                    # Derive pass-by standoffs strictly from perceived 2D obstacle cloud (zero hardcoded coords!)
                    if pick_kf.initialized and place_est is not None and obs_xy.shape[0] > 0:
                        if pick_standoff is None:
                            pick_standoff, _ = compute_standoff_from_cloud(
                                pick_kf.position[:2],
                                obs_xy,
                                standoff_dist=0.63,
                                preferred_dir=np.array([-1.0, 0.0]),
                                robot_xy=np.array([bx, by], dtype=float),
                            )
                        if place_standoff is None:
                            place_standoff, _ = compute_standoff_from_cloud(
                                place_est[:2], obs_xy, standoff_dist=0.63, preferred_dir=np.array([-1.0, 0.0])
                            )
                        diff_p = place_standoff - pick_standoff
                        dn = float(np.linalg.norm(diff_p))
                        if dn > 0.2:
                            t_pass = diff_p / dn

                # --- SENSOR 2: Wrist Eye-in-Hand D435 (12.5 Hz = every 4 control steps, FK-only pose!) ---
                pick_kf.predict(self.control_dt)
                if ctrl_step % 4 == 0:
                    wrist_obs = wrist_cam.observe(self.data, odom, q_arm)
                    last_wrist_det = False
                    last_wrist_depth = float("nan")
                    if phase in ("DISCOVER", "APPROACH_PICK", "FINAL_PICK"):
                        last_wrist_depth = wrist_obs.target_depth_m
                        if wrist_obs.target_world is not None:
                            # Higher trust at close range, moderate weight during far wide-gaze look
                            m_std = 0.005 if (math.isfinite(last_wrist_depth) and last_wrist_depth < 0.70) else 0.015
                            pick_kf.update(wrist_obs.target_world, meas_std=m_std)
                            d435_updates += 1
                            last_wrist_det = True
                    elif phase in ("TRANSIT_AVOID", "APPROACH_PLACE", "FINAL_PLACE"):
                        last_wrist_depth = wrist_obs.place_depth_m
                        if wrist_obs.place_world is not None and place_est is not None:
                            if float(np.linalg.norm(wrist_obs.place_world[:2] - place_est[:2])) < 0.16:
                                m_std_p = 0.006 if (math.isfinite(last_wrist_depth) and last_wrist_depth < 0.75) else 0.015
                                place_est = place_filter.update(wrist_obs.place_world, meas_std_m=m_std_p)
                                d435_updates += 1
                                last_wrist_det = True

                # Perceived states
                est_pick = pick_kf.position if pick_kf.initialized else None
                pos_2d = np.array([bx, by], dtype=float)

                # --- FSM & Graceful Whole-Body QP + Active Wrist Gaze Planning ---
                goal_xy = pos_2d.copy()
                carrying = phase == "TRANSIT_AVOID"
                entry_standoff = place_standoff if phase in ("LIFT_PICK", "TRANSIT_AVOID") else None
                v_des_phase = cruise_speed
                ee_twist_des = np.zeros(6, dtype=float)
                slack_weights = np.zeros(6, dtype=float)
                base_weights = (6.0, 4.0)
                arm_ref = SIDE_READY_Q
                tcp_min_z: float | None = None
                active_xy_err = 0.0
                wrist_tilt_deg = 0.0

                if phase == "DISCOVER":
                    self._gripper_cmd = 0.0
                    v_des_phase = 0.0
                    wrist_tilt_deg = 32.0
                    gaze_rot = gaze_tilted_rotation(tcp_xyz, est_pick, math.radians(wrist_tilt_deg))
                    ee_twist_des = self._compute_ee_twist(tcp_xyz, gaze_rot, 0.0, 2.2, max_lin=0.35)
                    slack_weights = np.array([0.0, 0.0, 0.0, 26.0, 26.0, 1.5])
                    if est_pick is not None and place_est is not None and pick_standoff is not None:
                        phase = "APPROACH_PICK"

                elif phase == "APPROACH_PICK":
                    assert est_pick is not None and pick_standoff is not None
                    self._gripper_cmd = 0.0
                    along_pick = float(np.dot(pos_2d - pick_standoff, t_pass))
                    if along_pick > 0.16:
                        goal_xy = pick_standoff.copy()
                    else:
                        goal_xy = pick_standoff + (0.12 if along_pick < -0.15 else 0.25) * t_pass
                    v_des_phase = min(cruise_speed, 0.25)
                    hover_xyz = np.array([est_pick[0], est_pick[1], est_pick[2] + 0.110])
                    active_xy_err = float(np.linalg.norm(tcp_xyz[:2] - est_pick[:2]))
                    dist_arm = float(np.linalg.norm(est_pick[:2] - arm_base_xy))
                    tcp_min_z = float(est_pick[2]) - self.object_half_height + 0.045

                    # Active wrist gaze: tilt +32 deg toward pick table from afar for wide D435 FOV,
                    # then smoothly level to 0 deg (vertical) as arm enters final grasp zone!
                    gaze_frac = float(np.clip((dist_arm - 0.68) / 0.34, 0.0, 1.0))
                    wrist_tilt_deg = 32.0 * gaze_frac
                    approach_rot = gaze_tilted_rotation(tcp_xyz, est_pick, math.radians(wrist_tilt_deg))

                    # Progressive smooth unfolding (no premature wild lunging when target is >1.0 m away!)
                    reach_ramp = float(np.clip((1.02 - dist_arm) / 0.28, 0.0, 1.0))
                    if reach_ramp > 0.05:
                        w_pos = 18.0 + 82.0 * (reach_ramp**1.5)
                        ee_twist_des = self._compute_ee_twist(hover_xyz, approach_rot, 2.6, 2.4, max_lin=0.45)
                        slack_weights = np.array([w_pos, w_pos, w_pos, 32.0, 32.0, 1.5])
                        base_weights = (6.0, 4.0)
                        if dist_arm < 0.88 and active_xy_err < 0.125 and along_pick > -0.52:
                            phase = "FINAL_PICK"
                    else:
                        # Keep arm gracefully tucked at side while pitching wrist to observe table ahead!
                        ee_twist_des = self._compute_ee_twist(tcp_xyz, approach_rot, 0.0, 2.2, max_lin=0.35)
                        slack_weights = np.array([0.0, 0.0, 0.0, 28.0, 28.0, 1.5])
                        base_weights = (8.0, 5.5)

                elif phase == "FINAL_PICK":
                    assert est_pick is not None and pick_standoff is not None
                    self._gripper_cmd = 0.0
                    v_pick_samples.append(abs(cur_v))
                    v_des_phase = min(cruise_speed, 0.24)
                    goal_xy = pick_standoff + 0.25 * t_pass
                    along_pick = float(np.dot(pos_2d - pick_standoff, t_pass))
                    if along_pick > 0.10:
                        v_des_phase *= max(0.0, 1.0 - (along_pick - 0.10) / 0.24)
                    grasp_xyz = np.array([est_pick[0], est_pick[1], est_pick[2] - 0.005])
                    active_xy_err = float(np.linalg.norm(tcp_xyz[:2] - est_pick[:2]))
                    z_above = float(tcp_xyz[2] - grasp_xyz[2])
                    xy_gate = max(0.0, min(1.0, 1.0 - max(0.0, active_xy_err - 0.015) / 0.065))
                    descend_xyz = np.array([grasp_xyz[0], grasp_xyz[1], grasp_xyz[2] + (1.0 - xy_gate) * 0.110])

                    ee_twist_des = self._compute_ee_twist(descend_xyz, grasp_rot, 3.8, 2.8, max_lin=0.48)
                    slack_weights = np.array([250.0, 250.0, 250.0, 62.0, 62.0, 2.0])
                    base_weights = (5.0, 3.5)
                    tcp_min_z = float(grasp_xyz[2]) - 0.008

                    if active_xy_err < 0.022 and z_above < 0.042:
                        phase = "CLOSING_PICK"
                        close_timer = 0.0

                elif phase == "CLOSING_PICK":
                    assert est_pick is not None and pick_standoff is not None
                    self._gripper_cmd = 255.0
                    v_pick_samples.append(abs(cur_v))
                    v_des_phase = min(cruise_speed, 0.22)
                    goal_xy = pick_standoff + 0.25 * t_pass
                    along_pick = float(np.dot(pos_2d - pick_standoff, t_pass))
                    if along_pick > 0.06:
                        v_des_phase *= max(0.0, 1.0 - (along_pick - 0.06) / 0.22)
                    grasp_xyz = np.array([est_pick[0], est_pick[1], est_pick[2] - 0.005])
                    active_xy_err = float(np.linalg.norm(tcp_xyz[:2] - est_pick[:2]))
                    ee_twist_des = self._compute_ee_twist(grasp_xyz, grasp_rot, 4.0, 2.8, max_lin=0.48)
                    slack_weights = np.array([280.0, 280.0, 280.0, 65.0, 65.0, 2.0])
                    base_weights = (5.0, 3.5)
                    tcp_min_z = float(grasp_xyz[2]) - 0.008

                    close_timer += self.control_dt
                    if close_timer >= 0.24:
                        # Record exact proprioceptive vertical grasp offset (TCP Z minus perceived object center Z)
                        # so placement touchdown compensates for high/low grasp height without crushing or dropping!
                        grasp_z_offset = float(np.clip(tcp_xyz[2] - float(est_pick[2]), 0.0, 0.042))
                        phase = "LIFT_PICK"
                        pick_time = float(self.data.time)
                        lift_timer = 0.0

                elif phase == "LIFT_PICK":
                    assert est_pick is not None and place_standoff is not None
                    self._gripper_cmd = 255.0
                    lift_timer += self.control_dt
                    goal_xy = place_standoff - 0.35 * t_pass
                    lift_z = float(est_pick[2]) + 0.17
                    lift_goal = np.array([tcp_xyz[0], tcp_xyz[1], lift_z])
                    # Smoothly begin gentle +12 deg forward wrist gaze as we lift clear of pick table
                    wrist_tilt_deg = 12.0 * min(1.0, lift_timer / 0.42)
                    lift_rot = gaze_tilted_rotation(tcp_xyz, place_est, math.radians(wrist_tilt_deg))
                    ee_twist_des = self._compute_ee_twist(lift_goal, lift_rot, 2.8, 2.2, max_lin=0.42)
                    slack_weights = np.array([0.0, 0.0, 180.0, 38.0, 38.0, 0.0])
                    base_weights = (8.0, 5.5)
                    arm_ref = CARRY_Q
                    if lift_timer >= 0.42:
                        if self._bilateral_pad_contact():
                            picked_flag = True
                        phase = "TRANSIT_AVOID"

                elif phase == "TRANSIT_AVOID":
                    assert est_pick is not None and place_est is not None and place_standoff is not None
                    self._gripper_cmd = 255.0
                    entry_gate = place_standoff - 0.28 * t_pass
                    goal_xy = entry_gate
                    arm_ref = CARRY_Q
                    # Keep the carry gaze pitched forward in chassis coordinates through turns.
                    wrist_tilt_deg = 16.0
                    transit_rot = pitched_gripper_rotation(yaw, math.radians(wrist_tilt_deg))
                    carry_z = max(float(est_pick[2]), float(place_est[2]) + self.object_half_height) + 0.18
                    ee_twist_des = self._compute_ee_twist(
                        np.array([tcp_xyz[0], tcp_xyz[1], carry_z]), transit_rot, 2.0, 2.0, max_lin=0.35
                    )
                    slack_weights = np.array([0.0, 0.0, 95.0, 32.0, 32.0, 0.0])
                    base_weights = (10.0, 6.5)
                    if self._bilateral_pad_contact():
                        picked_flag = True

                    if coordination.reached_place_entry(pos_2d, entry_gate):
                        phase = "APPROACH_PLACE"

                elif phase == "APPROACH_PLACE":
                    assert place_est is not None and place_standoff is not None
                    self._gripper_cmd = 255.0
                    v_des_phase = min(cruise_speed, 0.20)
                    along_place = float(np.dot(pos_2d - place_standoff, t_pass))
                    goal_xy = place_standoff + (0.08 if along_place < -0.05 else 0.65) * t_pass
                    place_hover = np.array([place_est[0], place_est[1], place_est[2] + self.object_half_height + 0.115])
                    active_xy_err = float(np.linalg.norm(tcp_xyz[:2] - place_est[:2]))
                    dist_arm = float(np.linalg.norm(place_est[:2] - arm_base_xy))
                    tcp_min_z = float(place_est[2]) + self.object_half_height + 0.025

                    # Smoothly level wrist from +16 deg gaze back to 0 deg upright EARLY before FINAL_PLACE
                    gaze_frac = float(np.clip((dist_arm - 0.82) / 0.25, 0.0, 1.0))
                    wrist_tilt_deg = 16.0 * gaze_frac
                    place_app_rot = gaze_tilted_rotation(tcp_xyz, place_est, math.radians(wrist_tilt_deg))

                    reach_ramp = float(np.clip((1.05 - dist_arm) / 0.28, 0.0, 1.0))
                    w_pos = 25.0 + 100.0 * (reach_ramp**1.3)
                    ee_twist_des = self._compute_ee_twist(place_hover, place_app_rot, 2.8, 2.8, max_lin=0.45)
                    slack_weights = np.array([w_pos, w_pos, w_pos, 48.0, 48.0, 1.5])
                    base_weights = (5.5, 4.0)

                    if active_xy_err < 0.095 and along_place > -0.48:
                        phase = "FINAL_PLACE"

                elif phase == "FINAL_PLACE":
                    assert place_est is not None and place_standoff is not None
                    self._gripper_cmd = 255.0
                    v_place_samples.append(abs(cur_v))
                    v_des_phase = min(cruise_speed, 0.16)
                    goal_xy = place_standoff + 0.65 * t_pass
                    along_place = float(np.dot(pos_2d - place_standoff, t_pass))
                    if along_place > 0.08:
                        v_des_phase *= max(0.0, 1.0 - (along_place - 0.08) / 0.24)

                    # Self-calibrated touchdown height using proprioceptive grasp_z_offset -> kisses pad cleanly!
                    place_target_z = float(place_est[2]) + self.object_half_height + grasp_z_offset + 0.004
                    place_xyz = np.array([place_est[0], place_est[1], place_target_z])
                    active_xy_err = float(np.linalg.norm(tcp_xyz[:2] - place_est[:2]))
                    z_above = float(tcp_xyz[2] - place_target_z)
                    xy_gate = max(0.0, min(1.0, 1.0 - max(0.0, active_xy_err - 0.014) / 0.060))
                    descend_xyz = np.array([place_xyz[0], place_xyz[1], place_target_z + (1.0 - xy_gate) * 0.11])

                    ee_twist_des = self._compute_ee_twist(descend_xyz, grasp_rot, 4.5, 3.8, max_lin=0.48)
                    slack_weights = np.array([480.0, 480.0, 480.0, 130.0, 130.0, 2.0])
                    base_weights = (3.0, 3.0)
                    tcp_min_z = place_target_z - 0.004

                    if active_xy_err < 0.020 and z_above < 0.010:
                        phase = "RELEASE_PLACE"
                        release_timer = 0.0

                elif phase == "RELEASE_PLACE":
                    assert place_est is not None and place_standoff is not None
                    self._gripper_cmd = 0.0
                    v_place_samples.append(abs(cur_v))
                    v_des_phase = min(cruise_speed, 0.07)
                    goal_xy = place_standoff + 0.65 * t_pass
                    along_place = float(np.dot(pos_2d - place_standoff, t_pass))
                    if along_place > 0.14:
                        v_des_phase *= max(0.0, 1.0 - (along_place - 0.14) / 0.20)

                    place_target_z = float(place_est[2]) + self.object_half_height + grasp_z_offset + 0.005
                    hold_z = place_target_z + (0.09 if release_timer > 0.30 else 0.0)
                    hold_xyz = np.array([place_est[0], place_est[1], hold_z])
                    active_xy_err = float(np.linalg.norm(tcp_xyz[:2] - place_est[:2]))
                    ee_twist_des = self._compute_ee_twist(hold_xyz, grasp_rot, 5.0, 4.2, max_lin=0.45)
                    slack_weights = np.array([540.0, 540.0, 540.0, 145.0, 145.0, 2.0])
                    base_weights = (2.5, 2.5)

                    release_timer += self.control_dt
                    if release_timer >= 0.52:
                        phase = "RETREAT_DONE"
                        place_time = float(self.data.time)
                        retreat_timer = 0.0

                elif phase == "RETREAT_DONE":
                    assert place_est is not None and place_standoff is not None
                    self._gripper_cmd = 0.0
                    retreat_timer += self.control_dt
                    goal_xy = place_standoff + 0.72 * t_pass
                    v_des_phase = cruise_speed
                    # After releasing the cup, gracefully raise wrist to +34 deg forward wide-FOV scan pose!
                    wrist_tilt_deg = 34.0 * min(1.0, retreat_timer / 0.65)
                    look_ahead = np.array([place_est[0] + 0.2, place_est[1] + 1.2, place_est[2]])
                    retreat_rot = gaze_tilted_rotation(tcp_xyz, look_ahead, math.radians(wrist_tilt_deg))
                    retreat_z = float(place_est[2]) + self.object_half_height + 0.19
                    ee_twist_des = self._compute_ee_twist(
                        np.array([tcp_xyz[0], tcp_xyz[1], retreat_z]), retreat_rot, 2.2, 2.2, max_lin=0.38
                    )
                    slack_weights = np.array([0.0, 0.0, 110.0, 32.0, 32.0, 1.0])
                    base_weights = (10.0, 6.0)
                    arm_ref = SIDE_READY_Q
                    if retreat_timer >= 1.1 and float(np.linalg.norm(pos_2d - goal_xy)) < 0.24:
                        phase = "DONE"
                        break

                avoid_cmd, tcp_obstacle_xy = coordination.compute(
                    phase=phase, step=ctrl_step, odom=odom, tcp=tcp_xyz, goal=goal_xy,
                    pick=est_pick, place=place_est, obs_xy=obs_xy, speed=v_des_phase,
                    place_standoff=entry_standoff, place_tangent=t_pass,
                    enable_avoidance=enable_avoidance,
                )
                min_obs_clearance = min(min_obs_clearance, avoid_cmd.nearest_obs_dist)
                base_pref = np.array([avoid_cmd.v_pref, avoid_cmd.omega_pref], dtype=float)

                # --- Holistic Whole-Body QP (with Delay-Predicted Base Pose & 3D Arm-Body Safety Dampers) ---
                pred_bx, pred_by, pred_yaw, _ = base_actuator.predict_pose_2d(*odom)
                sol = self.qp.solve(
                    self.data,
                    ee_twist_des=ee_twist_des,
                    base_twist_pref=base_pref,
                    arm_posture_ref=arm_ref,
                    slack_weights=slack_weights,
                    base_weights=base_weights,
                    tcp_min_z=tcp_min_z,
                    nearest_obs_pt=avoid_cmd.nearest_obs_pt if enable_avoidance else None,
                    obs_min_clearance=0.41,
                    freeze_base=(phase == "DISCOVER"),
                    tcp_obstacle_xy=tcp_obstacle_xy,
                    align_carry_heading=carrying,
                    predicted_base_pose=(pred_bx, pred_by, pred_yaw),
                    control_dt=self.control_dt,
                )
                if experiment is not None:
                    experiment.audit(self, sol, phase, tcp_obstacle_xy)
                min_manip = min(min_manip, sol.manipulability)

                # Smooth low-pass joint velocity filter (graceful during transit, crisp during precision pick/place)
                q_alpha = 0.78 if phase in ("FINAL_PICK", "CLOSING_PICK", "FINAL_PLACE", "RELEASE_PLACE") else 0.52
                qdot_smooth = (1.0 - q_alpha) * qdot_smooth + q_alpha * sol.arm_qdot
                q_next = self._arm_cmd + qdot_smooth * self.control_dt
                q_next = np.clip(q_next, q_arm - 0.12, q_arm + 0.12)
                self._arm_cmd = np.clip(q_next, self.qp.arm_limits[:, 0] + 0.02, self.qp.arm_limits[:, 1] - 0.02)
                actual_base_cmd = base_actuator.step(np.array([sol.base_v, sol.base_omega]))

                for _ in range(self.control_substeps):
                    obstacle_collisions += self._step_physics(actual_base_cmd, self._arm_cmd, self._gripper_cmd)

                if self.viewer is not None:
                    self.viewer.sync()
                    wall_deadline += self.control_dt / self.viewer_speed
                    sleep_s = wall_deadline - time.perf_counter()
                    if sleep_s > 0.0:
                        time.sleep(sleep_s)

                if self.flow_viz is not None and (ctrl_step % 2 == 0):
                    near_jlim = bool(
                        np.any(self.qp.arm_limits[:, 1] - q_arm < self.qp_cfg.damper_influence)
                        or np.any(q_arm - self.qp.arm_limits[:, 0] < self.qp_cfg.damper_influence)
                    )
                    near_obs = bool(enable_avoidance and avoid_cmd.nearest_obs_dist < 0.67)
                    snap = DualCamSnapshot(
                        time_s=float(self.data.time),
                        phase=phase,
                        base_x=bx,
                        base_y=by,
                        base_yaw=yaw,
                        base_v=cur_v,
                        base_omega=cur_omega,
                        base_v_pref=avoid_cmd.v_pref,
                        base_latency_ms=base_latency_ms,
                        avoiding_obstacle=avoid_cmd.avoiding,
                        nearest_obs_dist=avoid_cmd.nearest_obs_dist,
                        obstacle_xy=obs_xy,
                        pick_est=est_pick,
                        place_est=place_est,
                        goal_xy=goal_xy,
                        xy_err_m=active_xy_err,
                        manipulability=sol.manipulability,
                        slack_norm=float(np.linalg.norm(sol.slack)),
                        damper_active=near_jlim or near_obs or coordination.tcp_active,
                        search_state=coordination.search_state,
                        tcp_damper_active=coordination.tcp_active,
                        gripper_closed=self._gripper_cmd > 100.0,
                        bilateral_contact=self._bilateral_pad_contact(),
                        obstacle_collisions=obstacle_collisions,
                        ext_rgb=None if ext_obs is None else ext_obs.rgb,
                        ext_pick_bbox=None if ext_obs is None else ext_obs.pick_bbox,
                        ext_place_bbox=None if ext_obs is None else ext_obs.place_bbox,
                        ext_obs_bbox=None if ext_obs is None else ext_obs.corridor_obs_bbox,
                        ext_updates=ext_updates,
                        wrist_rgb=None if wrist_obs is None else wrist_obs.rgb,
                        wrist_detected=last_wrist_det,
                        wrist_depth_m=last_wrist_depth,
                        wrist_updates=d435_updates,
                        kf_blind_steps=int(pick_kf.blind_steps),
                        bev_bgr=None if ext_obs is None else ext_obs.bev_bgr,
                        bev_obs_mask=None if ext_obs is None else ext_obs.bev_obs_mask,
                        active_waypoint=avoid_cmd.active_waypoint,
                        wrist_pitch_deg=wrist_tilt_deg,
                    )
                    self.flow_viz.render_and_emit(self.data, snap)

            # --- Strict Post-Episode Physical Audit (ONLY place ground truth is read!) ---
            final_obj_pos = self.data.xpos[self._audit_object_body_id].copy()
            final_obj_mat = self.data.xmat[self._audit_object_body_id].reshape(3, 3).copy()
            final_pad_pos = self.data.mocap_pos[self._audit_place_pad_mocap_id].copy()

            pad_xy_err = float(np.linalg.norm(final_obj_pos[:2] - final_pad_pos[:2]))
            upright_cos = float(final_obj_mat[2, 2])
            on_table_z = abs(float(final_obj_pos[2]) - (self._audit_table_z + self.object_half_height)) < 0.025

            avoided = obstacle_collisions == 0
            placed_on_pad = (pad_xy_err <= 0.10) and on_table_z
            upright = upright_cos >= 0.90 and on_table_z
            reached_done = phase == "DONE"
            success = bool(reached_done and picked_flag and avoided and placed_on_pad and upright)

            if success:
                reason = "OK"
            elif not avoided:
                reason = f"OBSTACLE_COLLISION({obstacle_collisions})"
            elif not picked_flag:
                reason = f"MISSED_PICK(phase={phase})"
            elif not reached_done:
                reason = f"TIMEOUT_IN_{phase}"
            elif not placed_on_pad:
                reason = f"OFF_PAD(err={pad_xy_err:.3f},z={final_obj_pos[2]:.3f})"
            else:
                reason = f"TIPPED(cos={upright_cos:.2f})"

            m = PickPlaceMetrics(
                trial_idx=trial_idx,
                avoidance_enabled=enable_avoidance,
                base_search_enabled=enable_avoidance and coordination.base_search,
                tcp_damper_enabled=enable_avoidance and coordination.tcp_damper,
                base_search_updates=coordination.searches,
                tcp_damper_steps=coordination.tcp_constraint_steps,
                cruise_speed=cruise_speed,
                base_latency_ms=base_latency_ms,
                success=success,
                picked=picked_flag,
                avoided_obstacles=avoided,
                placed_on_pad=placed_on_pad,
                upright=upright,
                failure_reason=reason,
                cycle_time_s=round(float(self.data.time), 2),
                pick_time_s=round(pick_time, 2),
                place_time_s=round(place_time, 2),
                min_obs_clearance_m=round(min_obs_clearance, 3),
                obstacle_collisions=int(obstacle_collisions),
                final_pad_xy_err_m=round(pad_xy_err, 4),
                final_upright_cos=round(upright_cos, 3),
                min_manipulability=round(0.0 if not math.isfinite(min_manip) else min_manip, 4),
                ext_cam_updates=ext_updates,
                d435_updates=d435_updates,
                v_pick_mean_mps=round(float(np.mean(v_pick_samples)) if v_pick_samples else 0.0, 3),
                v_place_mean_mps=round(float(np.mean(v_place_samples)) if v_place_samples else 0.0, 3),
                pick_xy=[round(float(pick_xy[0]), 3), round(float(pick_xy[1]), 3)],
                place_xy=[round(float(place_xy[0]), 3), round(float(place_xy[1]), 3)],
            )
            if verbose:
                st = "PASS" if success else f"FAIL({reason})"
                print(
                    f"  [DualCam|avoid={int(enable_avoidance)}|lag={base_latency_ms:3.0f}ms] "
                    f"trial={trial_idx:02d} {st:26s} T={m.cycle_time_s:5.2f}s  "
                    f"v_pick={m.v_pick_mean_mps:.2f}  v_place={m.v_place_mean_mps:.2f}  "
                    f"pad_err={m.final_pad_xy_err_m*100:.1f}cm  upright={m.final_upright_cos:.2f}  "
                    f"col={m.obstacle_collisions}  d435_upd={m.d435_updates}"
                )
            return m
        finally:
            ext_cam.close()
            wrist_cam.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-cheat Dual-Camera Pick -> Avoid -> Place MotM.")
    parser.add_argument("--params", type=Path, default=DEFAULT_PARAMS_YAML)
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cruise-speed", type=float, default=0.28)
    parser.add_argument("--base-latency-ms", type=float, default=100.0)
    parser.add_argument("--no-avoidance", action="store_true", help="ablation: disable 3rd-person obstacle avoidance")
    parser.add_argument("--base-search", action=argparse.BooleanOptionalAction, default=True,
                        help="use A* base references during lift and transit (default: on)")
    parser.add_argument("--tcp-damper", action=argparse.BooleanOptionalAction, default=True,
                        help="limit TCP approach speed toward perceived corridor obstacles (default: on)")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "outputs" / "dual_cam" / "dual_cam_pick_place_results.json")
    parser.add_argument("--viewer", action="store_true")
    parser.add_argument("--dashboard", action="store_true", help="live 1600x860 dual-cam architecture monitor")
    parser.add_argument("--record-flow-video", type=Path, default=None, help="record 1600x860 MP4")
    args = parser.parse_args()

    model, data, cfg = load_scene(scene="pick_place", params_path=args.params)
    viewer = mujoco.viewer.launch_passive(model, data) if args.viewer else None
    runner = DualCamPickPlaceRunner(
        model,
        data,
        cfg,
        viewer=viewer,
        show_dashboard=args.dashboard,
        record_flow_video_path=args.record_flow_video,
    )

    rng = np.random.default_rng(args.seed)
    results: list[PickPlaceMetrics] = []
    try:
        for idx in range(args.trials):
            if idx == 0:
                p_xy = np.array([0.65, -0.45])
                d_xy = np.array([0.65, 1.35])
            else:
                p_xy = np.array([0.65 + rng.uniform(-0.04, 0.04), -0.45 + rng.uniform(-0.09, 0.09)])
                d_xy = np.array([0.65 + rng.uniform(-0.04, 0.04), 1.35 + rng.uniform(-0.09, 0.09)])
            res = runner.run_episode(
                pick_xy=p_xy,
                place_xy=d_xy,
                cruise_speed=args.cruise_speed,
                base_latency_ms=args.base_latency_ms,
                enable_avoidance=not args.no_avoidance,
                enable_base_search=args.base_search,
                enable_tcp_damper=args.tcp_damper,
                seed=args.seed + idx * 31,
                trial_idx=idx,
                verbose=True,
            )
            results.append(res)
    finally:
        runner.close()
        if viewer is not None:
            viewer.close()

    n_pass = sum(1 for r in results if r.success)
    print(f"\nSummary: {n_pass}/{len(results)} PASS  (avoidance={not args.no_avoidance})")
    out_json = args.output
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps([asdict(r) for r in results], indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

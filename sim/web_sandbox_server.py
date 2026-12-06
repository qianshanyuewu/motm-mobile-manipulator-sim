"""Interactive Web Control Sandbox Server for Zero-Cheat Dual-Camera MotM.

Runs MuJoCo + Dual-Camera Zero-Cheat Perception + MotM Holistic Whole-Body QP strictly on the
main thread (required for macOS CGL OpenGL reliability), while serving a ThreadingHTTPServer in
a background thread with:
  - Live MJPEG streams: /stream/overview, /stream/ext_ar, /stream/wrist
  - Live JSON state & telemetry: /api/state
  - Real-time scene editing, mid-run cardboard box dropping, movable 3rd-person tripod camera,
    presets, parameter sliders, 3D overview orbit, and MP4 recording.

Usage:
    Double-click 启动仿真.command at the project root, or run from sim/:
    .venv/bin/python web_sandbox_server.py --port 8765
"""

from __future__ import annotations

import argparse
from collections import deque
import copy
import errno
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import queue
import threading
import time
from urllib.parse import urlparse
import webbrowser

import cv2
import mujoco
import numpy as np

from coordination_control import CoordinationController
from core import PredictiveDelayedBaseActuator, WeightedPositionFilter
from dual_cam_perception import (
    ThirdPersonRGBDPerception,
    WristD435FKPerception,
    compute_standoff_from_cloud,
)
from dual_cam_visualizer import PHASE_CN
from motm_qp import (
    ARM_ACTUATORS,
    ARM_JOINTS,
    WHEEL_ACTUATORS,
    WHEEL_JOINTS,
    BlindSpotKalmanFilter,
    DelayedBaseActuator,
    HolisticQPConfig,
    HolisticWholeBodyQP,
    arm_bearing,
    base_pose_2d,
    orientation_error_world,
    topdown_rotation,
)
from run_motm_pick_place import CARRY_Q, SIDE_READY_Q, gaze_tilted_rotation, pitched_gripper_rotation
from scene_builder import DEFAULT_PARAMS_YAML, load_scene


SIM_DIR = Path(__file__).resolve().parent
UI_HTML_PATH = SIM_DIR / "web_sandbox_ui.html"
RECORDINGS_DIR = SIM_DIR / "outputs" / "web_recordings"

BOX_MOCAP_NAMES = (
    "corridor_obstacle",
    "corridor_obs_extra_1",
    "corridor_obs_extra_2",
    "corridor_obs_extra_3",
    "corridor_obs_extra_4",
    "corridor_obs_extra_5",
)


def _quat_z_deg(deg: float) -> np.ndarray:
    r = math.radians(deg)
    return np.array([math.cos(0.5 * r), 0.0, 0.0, math.sin(0.5 * r)], dtype=float)


def _mat_to_quat(R: np.ndarray) -> np.ndarray:
    q = np.zeros(4, dtype=float)
    mujoco.mju_mat2Quat(q, np.asarray(R, dtype=float).ravel())
    return q


def _lookat_camera_rot(p_cam: np.ndarray, lookat: np.ndarray) -> np.ndarray:
    """Build MuJoCo world-frame camera rotation matrix where -Z points from p_cam to lookat."""
    fwd = np.asarray(lookat, dtype=float) - np.asarray(p_cam, dtype=float)
    fn = float(np.linalg.norm(fwd))
    if fn < 1e-4:
        fwd = np.array([1.0, 0.0, -0.5], dtype=float)
        fn = float(np.linalg.norm(fwd))
    z_axis = -fwd / fn  # MuJoCo cameras look along -Z
    up_hint = np.array([0.0, 0.0, 1.0], dtype=float)
    if abs(float(np.dot(z_axis, up_hint))) > 0.98:
        up_hint = np.array([0.0, 1.0, 0.0], dtype=float)
    x_axis = np.cross(up_hint, z_axis)
    x_axis /= max(float(np.linalg.norm(x_axis)), 1e-6)
    y_axis = np.cross(z_axis, x_axis)
    return np.column_stack((x_axis, y_axis, z_axis))


def default_scene_config() -> dict:
    return {
        "robot_start": {"x": -0.04, "y": -1.30, "yaw_deg": 90.0},
        "pick_table": {"x": 0.76, "y": -0.45, "yaw_deg": 0.0},
        "place_table": {"x": 0.76, "y": 1.35, "yaw_deg": 0.0},
        "pick_obj": {"x": 0.65, "y": -0.45},
        "place_pad": {"x": 0.65, "y": 1.35},
        "boxes": [
            {"id": 0, "x": 0.06, "y": 0.44, "yaw_deg": 0.0},
        ],
        "ext_camera": {
            "x": -2.45,
            "y": 0.45,
            "z": 2.35,
            "look_x": 0.35,
            "look_y": 0.45,
            "look_z": 0.58,
            "fovy": 58.0,
        },
    }


def build_preset(name: str) -> dict:
    cfg = default_scene_config()
    if name == "box_left":
        cfg["boxes"] = [{"id": 0, "x": -0.18, "y": 0.44, "yaw_deg": 12.0}]
    elif name == "offset_tables":
        cfg["pick_table"] = {"x": 0.72, "y": -0.48, "yaw_deg": 0.0}
        cfg["pick_obj"] = {"x": 0.61, "y": -0.48}
        cfg["place_table"] = {"x": 0.92, "y": 1.50, "yaw_deg": 0.0}
        cfg["place_pad"] = {"x": 0.81, "y": 1.50}
        cfg["boxes"] = [{"id": 0, "x": 0.08, "y": 0.48, "yaw_deg": -8.0}]
    elif name == "double_box":
        cfg["boxes"] = [
            {"id": 0, "x": 0.08, "y": 0.36, "yaw_deg": 6.0},
            {"id": 1, "x": -0.48, "y": 0.92, "yaw_deg": -18.0},
        ]
    elif name == "low_tripod":
        cfg["ext_camera"] = {
            "x": -2.15,
            "y": 0.35,
            "z": 1.55,
            "look_x": 0.35,
            "look_y": 0.45,
            "look_z": 0.62,
            "fovy": 62.0,
        }
        cfg["boxes"] = [{"id": 0, "x": 0.05, "y": 0.46, "yaw_deg": 15.0}]
    elif name == "random":
        rng = np.random.default_rng()
        px = round(float(0.76 + rng.uniform(-0.08, 0.10)), 2)
        py = round(float(-0.45 + rng.uniform(-0.10, 0.10)), 2)
        dx = round(float(0.76 + rng.uniform(-0.08, 0.14)), 2)
        dy = round(float(1.35 + rng.uniform(-0.10, 0.18)), 2)
        cfg["pick_table"] = {"x": px, "y": py, "yaw_deg": 0.0}
        cfg["pick_obj"] = {"x": round(px - 0.11 + float(rng.uniform(-0.03, 0.03)), 2), "y": round(py + float(rng.uniform(-0.08, 0.08)), 2)}
        cfg["place_table"] = {"x": dx, "y": dy, "yaw_deg": 0.0}
        cfg["place_pad"] = {"x": round(dx - 0.11 + float(rng.uniform(-0.03, 0.03)), 2), "y": round(dy + float(rng.uniform(-0.08, 0.08)), 2)}
        n_boxes = int(rng.integers(1, 3))
        boxes = [
            {
                "id": 0,
                "x": round(float(rng.uniform(-0.22, 0.22)), 2),
                "y": round(float(rng.uniform(0.32, 0.68)), 2),
                "yaw_deg": round(float(rng.uniform(-25.0, 25.0)), 1),
            }
        ]
        if n_boxes == 2:
            boxes.append(
                {
                    "id": 1,
                    "x": round(float(rng.uniform(-0.65, -0.35)), 2),
                    "y": round(float(rng.uniform(0.75, 1.05)), 2),
                    "yaw_deg": round(float(rng.uniform(-25.0, 25.0)), 1),
                }
            )
        cfg["boxes"] = boxes
    return cfg


class FrameHub:
    """Thread-safe holder for latest JPEG frames of all 3 streams."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._frames: dict[str, bytes] = {}
        self._seq: dict[str, int] = {"overview": 0, "ext_ar": 0, "wrist": 0}

    def update(self, name: str, bgr: np.ndarray, quality: int = 80) -> None:
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        if not ok:
            return
        data = buf.tobytes()
        with self._cond:
            self._frames[name] = data
            self._seq[name] = self._seq.get(name, 0) + 1
            self._cond.notify_all()

    def wait_next(self, name: str, last_seq: int, timeout: float = 1.0) -> tuple[bytes | None, int]:
        with self._cond:
            if self._seq.get(name, 0) <= last_seq:
                self._cond.wait(timeout=timeout)
            return self._frames.get(name), self._seq.get(name, 0)


class InteractiveMotMSandbox:
    """Main-thread MuJoCo + Dual-Camera Zero-Cheat MotM interactive simulation engine."""

    def __init__(self, params_path: Path = DEFAULT_PARAMS_YAML) -> None:
        self.model, self.data, self.cfg = load_scene(scene="pick_place", params_path=params_path)
        self.dt = float(self.model.opt.timestep)
        self.control_substeps = 10  # 50 Hz
        self.control_dt = self.dt * self.control_substeps

        # MotM Holistic Whole-Body QP (core architecture strictly preserved!)
        self.qp_cfg = HolisticQPConfig(
            v_min=-0.25,
            v_max=0.45,
            omega_max=0.85,
            arm_qdot_max=np.array([1.10, 1.05, 1.25, 1.55, 1.55, 1.65], dtype=float),
            arm_qdot_weight=0.22,
            posture_gain=0.85,
            manipulability_gain=0.65,
        )
        self.qp = HolisticWholeBodyQP(self.model, cfg=self.qp_cfg, home_q=SIDE_READY_Q)

        self.base_body_id = self.model.body("mobile_base").id
        self.base_joint_id = self.model.joint("base_pose").id
        self.base_qadr = int(self.model.jnt_qposadr[self.base_joint_id])
        self.base_dadr = int(self.model.jnt_dofadr[self.base_joint_id])

        self.arm_joint_ids = np.array([self.model.joint(n).id for n in ARM_JOINTS], dtype=int)
        self.arm_qpos = np.array([self.model.jnt_qposadr[j] for j in self.arm_joint_ids], dtype=int)
        self.arm_dofs = np.array([self.model.jnt_dofadr[j] for j in self.arm_joint_ids], dtype=int)
        self.arm_actuators = np.array([self.model.actuator(n).id for n in ARM_ACTUATORS], dtype=int)

        self.wheel_dofs = np.array([self.model.jnt_dofadr[self.model.joint(n).id] for n in WHEEL_JOINTS], dtype=int)
        self.wheel_actuators = np.array([self.model.actuator(n).id for n in WHEEL_ACTUATORS], dtype=int)
        self.gripper_actuator = self.model.actuator("fingers_actuator").id

        self.wheel_radius = float(self.cfg["base"]["wheel_radius_m"])
        self.wheel_separation = float(self.cfg["base"]["wheel_separation_m"])
        self.object_half_height = float(self.cfg["grasp_target"]["half_height_m"])
        self.table_z = float(self.cfg["scenes"]["table_top_z_m"])

        self.tcp_site_id = self.model.site("tcp").id
        self.arm_frame_id = self.model.site("arm_frame").id

        # Scene mocap & object IDs
        self.obj_body_id = self.model.body("static_grasp_object").id
        self.obj_joint_id = self.model.joint("static_grasp_object_free").id
        self.obj_geom_id = self.model.geom("static_grasp_cylinder").id
        self.pick_tbl_mocap_id = int(self.model.body("grasp_table").mocapid[0])
        self.place_tbl_mocap_id = int(self.model.body("place_table").mocapid[0])
        self.place_pad_mocap_id = int(self.model.body("place_zone_pad").mocapid[0])
        self.ext_rig_mocap_id = int(self.model.body("third_person_camera_rig").mocapid[0])
        self.ext_cam_id = self.model.camera("third_person_rgbd").id
        self.box_mocap_ids = [int(self.model.body(n).mocapid[0]) for n in BOX_MOCAP_NAMES]

        # Capture fixed local camera rotation inside third_person_camera_rig
        tmp = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, tmp)
        R_rig0 = tmp.xmat[self.model.body("third_person_camera_rig").id].reshape(3, 3)
        R_cam0 = tmp.cam_xmat[self.ext_cam_id].reshape(3, 3)
        self._cam_local_rot = R_rig0.T @ R_cam0

        self.left_pads = {self.model.geom(n).id for n in ("left_pad1", "left_pad2")}
        self.right_pads = {self.model.geom(n).id for n in ("right_pad1", "right_pad2")}
        self.robot_body_geoms = {
            i
            for i in range(self.model.ngeom)
            if self.model.geom(i).name.startswith(("chassis_", "cabinet_", "left_tire", "right_tire"))
            and self.model.geom_contype[i] > 0
        }
        self.obstacle_geoms = {
            i
            for i in range(self.model.ngeom)
            if self.model.geom(i).name.startswith(("grasp_table", "place_table", "corridor_obs"))
            and self.model.geom_contype[i] > 0
        }
        try:
            self.model.geom("moving_target_marker").rgba[3] = 0.0
        except KeyError:
            pass

        # Renderers & Dual-Camera zero-cheat perception (owned strictly by main thread!)
        self.overview_renderer = mujoco.Renderer(self.model, height=480, width=800)
        self.rng = np.random.default_rng(42)
        self.ext_cam = ThirdPersonRGBDPerception(
            self.model, object_half_height=self.object_half_height, occ_memory_s=4.0, rng=self.rng
        )
        self.wrist_cam = WristD435FKPerception(self.model, self.cfg, min_valid_depth_m=0.18, rng=self.rng)

        # Thread-safe communication
        self.cmd_queue: queue.Queue[dict] = queue.Queue()
        self.frame_hub = FrameHub()
        self.state_lock = threading.Lock()
        self._stop_event = threading.Event()

        # Configurable state & parameters
        self.scene_cfg = default_scene_config()
        self.params = {
            "cruise_speed": 0.28,
            "base_latency_ms": 100.0,
            "enable_avoidance": True,
            "enable_base_search": True,
            "enable_tcp_damper": True,
            "odom_noise_std_m": 0.003,
            "overview_azimuth": -142.0,
            "overview_elevation": -27.0,
            "overview_distance": 4.35,
            "overview_lookat": [0.22, 0.38, 0.60],
        }

        # Runtime episode variables
        self.running = False
        self.finished = False
        self.recording = False
        self.video_writer: cv2.VideoWriter | None = None
        self.last_recording_name: str | None = None
        self.latest_state_json: dict = {}

        # Reset into clean ready state
        self._reset_episode(auto_start=False)

    def close(self) -> None:
        self._stop_recording()
        self.overview_renderer.close()
        self.ext_cam.close()
        self.wrist_cam.close()

    def _apply_ext_camera_from_cfg(self, clear_occ: bool = True) -> None:
        ec = self.scene_cfg["ext_camera"]
        p_cam = np.array([float(ec["x"]), float(ec["y"]), float(ec["z"])], dtype=float)
        look = np.array([float(ec["look_x"]), float(ec["look_y"]), float(ec["look_z"])], dtype=float)
        R_cam_des = _lookat_camera_rot(p_cam, look)
        R_rig_des = R_cam_des @ self._cam_local_rot.T
        self.data.mocap_pos[self.ext_rig_mocap_id] = p_cam
        self.data.mocap_quat[self.ext_rig_mocap_id] = _mat_to_quat(R_rig_des)
        self.model.cam_fovy[self.ext_cam_id] = float(np.clip(ec.get("fovy", 58.0), 35.0, 90.0))
        self.ext_cam.sync_camera_pose(self.data, clear_occ=clear_occ)

    def _apply_scene_mocaps(self, move_cup: bool = False) -> None:
        pt = self.scene_cfg["pick_table"]
        self.data.mocap_pos[self.pick_tbl_mocap_id] = [float(pt["x"]), float(pt["y"]), 0.0]
        self.data.mocap_quat[self.pick_tbl_mocap_id] = _quat_z_deg(float(pt.get("yaw_deg", 0.0)))

        dt = self.scene_cfg["place_table"]
        self.data.mocap_pos[self.place_tbl_mocap_id] = [float(dt["x"]), float(dt["y"]), 0.0]
        self.data.mocap_quat[self.place_tbl_mocap_id] = _quat_z_deg(float(dt.get("yaw_deg", 0.0)))

        pad = self.scene_cfg["place_pad"]
        self.data.mocap_pos[self.place_pad_mocap_id] = [float(pad["x"]), float(pad["y"]), self.table_z + 0.001]

        # Apply up to 6 boxes; park unused slots cleanly underground
        boxes = self.scene_cfg.get("boxes", [])[: len(self.box_mocap_ids)]
        for i, mid in enumerate(self.box_mocap_ids):
            if i < len(boxes):
                b = boxes[i]
                self.data.mocap_pos[mid] = [float(b["x"]), float(b["y"]), float(b.get("z", 0.0))]
                self.data.mocap_quat[mid] = _quat_z_deg(float(b.get("yaw_deg", 0.0)))
            else:
                self.data.mocap_pos[mid] = [0.0, 0.0, -5.0]
                self.data.mocap_quat[mid] = [1.0, 0.0, 0.0, 0.0]

        if move_cup:
            po = self.scene_cfg["pick_obj"]
            oq = int(self.model.jnt_qposadr[self.obj_joint_id])
            od = int(self.model.jnt_dofadr[self.obj_joint_id])
            self.data.qpos[oq : oq + 7] = [
                float(po["x"]), float(po["y"]), self.table_z + self.object_half_height,
                1.0, 0.0, 0.0, 0.0,
            ]
            self.data.qvel[od : od + 6] = 0.0

        self._apply_ext_camera_from_cfg(clear_occ=False)
        mujoco.mj_forward(self.model, self.data)

    def _reset_episode(self, auto_start: bool = False) -> None:
        mujoco.mj_resetData(self.model, self.data)
        rs = self.scene_cfg["robot_start"]
        yaw0 = math.radians(float(rs.get("yaw_deg", 90.0)))
        self.data.qpos[self.base_qadr : self.base_qadr + 3] = [float(rs["x"]), float(rs["y"]), 0.09]
        self.data.qpos[self.base_qadr + 3 : self.base_qadr + 7] = [
            math.cos(0.5 * yaw0), 0.0, 0.0, math.sin(0.5 * yaw0)
        ]
        self.data.qpos[self.arm_qpos] = SIDE_READY_Q
        self._arm_cmd = SIDE_READY_Q.copy()
        self._gripper_cmd = 0.0

        self._apply_scene_mocaps(move_cup=True)
        self.ext_cam.clear_memory()
        self._apply_ext_camera_from_cfg(clear_occ=True)

        self.data.ctrl[self.arm_actuators] = self._arm_cmd
        self.data.ctrl[self.gripper_actuator] = 0.0
        self.data.ctrl[self.wheel_actuators] = 0.0
        mujoco.mj_forward(self.model, self.data)
        self.qp._last_u[:] = 0.0

        for _ in range(35):
            self._step_physics(np.zeros(2), self._arm_cmd, 0.0)
        self.data.time = 0.0

        self.coordination = CoordinationController(self.params["enable_base_search"], self.params["enable_tcp_damper"])
        self.base_actuator = PredictiveDelayedBaseActuator(
            self.control_dt, latency_ms=float(self.params["base_latency_ms"]), tau_s=0.05
        )
        self.pick_kf = BlindSpotKalmanFilter(meas_std=0.006)
        self.place_filter = WeightedPositionFilter(outlier_gate_m=0.16)
        self.place_est: np.ndarray | None = None
        self.obs_xy = np.empty((0, 2), dtype=float)
        self.pick_standoff: np.ndarray | None = None
        self.place_standoff: np.ndarray | None = None
        self.pick_standoff_dir: np.ndarray | None = None
        self.place_standoff_dir: np.ndarray | None = None
        self.t_pick = np.array([0.0, 1.0], dtype=float)
        self.t_place = np.array([0.0, 1.0], dtype=float)
        self.qdot_smooth = np.zeros(6, dtype=float)

        self.phase = "DISCOVER"
        self.ctrl_step = 0
        self.close_timer = 0.0
        self.lift_timer = 0.0
        self.release_timer = 0.0
        self.retreat_timer = 0.0
        self.grasp_z_offset = 0.014
        self.picked_flag = False
        self.obstacle_collisions = 0
        self.min_obs_clearance = 9.99
        self.ext_updates = 0
        self.d435_updates = 0
        self.last_wrist_det = False
        self.last_wrist_depth = float("nan")
        self.wrist_tilt_deg = 32.0
        self.active_xy_err = 0.0
        self.last_manip = 0.0
        self.last_slack = 0.0
        self.last_damper = False
        self.last_avoiding = False
        self.last_nearest_dist = 9.99
        self.last_v_pref = 0.0
        self.last_cur_v = 0.0
        self.last_cur_omega = 0.0
        self.last_active_wp: np.ndarray | None = None
        self.last_goal_xy: np.ndarray | None = None
        self.audit_result: dict | None = None

        self.traj_xy: deque[tuple[float, float]] = deque(maxlen=600)
        self.hist_v: deque[float] = deque(maxlen=120)
        self.hist_dobs: deque[float] = deque(maxlen=120)
        self.events: deque[str] = deque(maxlen=8)
        self._last_logged_phase: str | None = None
        self._last_logged_avoid = False
        self._last_logged_d435 = False

        self.ext_obs = None
        self.wrist_obs = None
        self.running = auto_start
        self.finished = False

        # Run one initial sensor snapshot so preview shows live camera feeds & AR immediately
        self._observe_preview_only()
        self._render_all_streams()
        self._publish_state()

    def _log(self, msg: str) -> None:
        self.events.append(f"t={float(self.data.time):4.2f}s  {msg}")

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
            other = g2 if g1 == self.obj_geom_id else (g1 if g2 == self.obj_geom_id else -1)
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
        max_lin: float = 0.52,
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

    def _observe_preview_only(self) -> None:
        self.coordination.invalidate_map()
        self.last_active_wp = None
        self.last_avoiding = False
        true_bx, true_by, true_yaw = base_pose_2d(self.model, self.data, self.base_body_id)
        q_arm = self.data.qpos[self.arm_qpos].copy()
        self.ext_obs = self.ext_cam.observe(self.data, (true_bx, true_by, true_yaw), sim_time=float(self.data.time))
        self.obs_xy = self.ext_obs.obstacle_xy
        self.wrist_obs = self.wrist_cam.observe(self.data, (true_bx, true_by, true_yaw), q_arm)

    def _step_control(self) -> None:
        """Execute one 50 Hz zero-cheat Dual-Camera MotM control tick."""
        odom_noise = float(self.params["odom_noise_std_m"])
        cruise_speed = float(self.params["cruise_speed"])
        enable_avoidance = bool(self.params["enable_avoidance"])
        grasp_rot = topdown_rotation(0.0)

        true_bx, true_by, true_yaw = base_pose_2d(self.model, self.data, self.base_body_id)
        bx = true_bx + float(self.rng.normal(0.0, odom_noise))
        by = true_by + float(self.rng.normal(0.0, odom_noise))
        yaw = true_yaw + float(self.rng.normal(0.0, odom_noise * 0.6))
        odom = (bx, by, yaw)
        q_arm = self.data.qpos[self.arm_qpos].copy()
        vx_w, vy_w = float(self.data.qvel[self.base_dadr]), float(self.data.qvel[self.base_dadr + 1])
        cur_v = vx_w * math.cos(true_yaw) + vy_w * math.sin(true_yaw)
        cur_omega = float(self.data.qvel[self.base_dadr + 5])
        self.last_cur_v = cur_v
        self.last_cur_omega = cur_omega

        tcp_xyz = self.data.site_xpos[self.tcp_site_id].copy()
        arm_base_xy = self.data.site_xpos[self.arm_frame_id][:2].copy()

        # --- SENSOR 1: External Third-Person RGB-D (5 Hz) ---
        if self.ctrl_step % 10 == 0:
            self.ext_obs = self.ext_cam.observe(self.data, odom, sim_time=float(self.data.time), q_arm=q_arm)
            self.ext_updates += 1
            self.obs_xy = self.ext_obs.obstacle_xy
            if self.ext_obs.pick_world is not None and self.phase in ("DISCOVER", "APPROACH_PICK"):
                # Allow live re-tracking if user drags the cup mid-approach!
                if self.d435_updates == 0 or (
                    self.pick_kf.initialized
                    and float(np.linalg.norm(self.ext_obs.pick_world[:2] - self.pick_kf.position[:2])) > 0.08
                ):
                    self.pick_kf.update(self.ext_obs.pick_world, meas_std=0.020)
            if self.ext_obs.place_world is not None and self.phase not in ("FINAL_PLACE", "RELEASE_PLACE"):
                if self.place_est is not None and float(np.linalg.norm(self.ext_obs.place_world[:2] - self.place_est[:2])) > 0.08:
                    # User dragged place pad mid-run -> reset filter for fast adaptation
                    self.place_filter.reset()
                self.place_est = self.place_filter.update(self.ext_obs.place_world, meas_std_m=0.025)

            # Recompute per-table standoffs & table-edge tangents strictly from perceived obstacle cloud!
            if self.pick_kf.initialized and self.place_est is not None and self.obs_xy.shape[0] > 0:
                robot_xy_now = np.array([bx, by], dtype=float)
                p_st, p_n = compute_standoff_from_cloud(
                    self.pick_kf.position[:2],
                    self.obs_xy,
                    standoff_dist=0.63,
                    preferred_dir=np.array([-1.0, 0.0]),
                    robot_xy=robot_xy_now,
                    prev_dir=self.pick_standoff_dir,
                )
                d_st, d_n = compute_standoff_from_cloud(
                    self.place_est[:2],
                    self.obs_xy,
                    standoff_dist=0.63,
                    preferred_dir=np.array([-1.0, 0.0]),
                    prev_dir=self.place_standoff_dir,
                )
                if self.pick_standoff is None or self.phase in ("DISCOVER", "APPROACH_PICK"):
                    self.pick_standoff = p_st
                    self.pick_standoff_dir = p_n.copy()
                if self.place_standoff is None or self.phase not in ("FINAL_PLACE", "RELEASE_PLACE", "RETREAT_DONE"):
                    self.place_standoff = d_st
                    self.place_standoff_dir = d_n.copy()
                # Per-table edge tangent perpendicular to each table's free-floor normal (handles staggered tables!)
                macro = self.place_standoff - self.pick_standoff
                tp = np.array([-self.pick_standoff_dir[1], self.pick_standoff_dir[0]], dtype=float)
                if float(np.dot(tp, macro)) < 0.0:
                    tp = -tp
                td = np.array([-self.place_standoff_dir[1], self.place_standoff_dir[0]], dtype=float)
                if float(np.dot(td, macro)) < 0.0:
                    td = -td
                self.t_pick = tp
                self.t_place = td

        # --- SENSOR 2: Wrist Eye-in-Hand D435 (12.5 Hz, FK-only pose) ---
        self.pick_kf.predict(self.control_dt)
        if self.ctrl_step % 4 == 0:
            self.wrist_obs = self.wrist_cam.observe(self.data, odom, q_arm)
            self.last_wrist_det = False
            self.last_wrist_depth = float("nan")
            if self.phase in ("DISCOVER", "APPROACH_PICK", "FINAL_PICK"):
                self.last_wrist_depth = self.wrist_obs.target_depth_m
                if self.wrist_obs.target_world is not None:
                    m_std = 0.005 if (math.isfinite(self.last_wrist_depth) and self.last_wrist_depth < 0.70) else 0.015
                    self.pick_kf.update(self.wrist_obs.target_world, meas_std=m_std)
                    self.d435_updates += 1
                    self.last_wrist_det = True
            elif self.phase in ("TRANSIT_AVOID", "APPROACH_PLACE", "FINAL_PLACE"):
                self.last_wrist_depth = self.wrist_obs.place_depth_m
                if self.wrist_obs.place_world is not None and self.place_est is not None:
                    if float(np.linalg.norm(self.wrist_obs.place_world[:2] - self.place_est[:2])) < 0.16:
                        m_std_p = 0.006 if (math.isfinite(self.last_wrist_depth) and self.last_wrist_depth < 0.75) else 0.015
                        self.place_est = self.place_filter.update(self.wrist_obs.place_world, meas_std_m=m_std_p)
                        self.d435_updates += 1
                        self.last_wrist_det = True

        est_pick = self.pick_kf.position if self.pick_kf.initialized else None
        pos_2d = np.array([bx, by], dtype=float)

        # --- 7-Stage FSM + Active Wrist Gaze + MotM Whole-Body QP ---
        goal_xy = pos_2d.copy()
        carrying = self.phase == "TRANSIT_AVOID"
        # Stage transitions below take effect after this tick's reference was built.
        entry_standoff = self.place_standoff if self.phase in ("LIFT_PICK", "TRANSIT_AVOID") else None
        v_des_phase = cruise_speed
        ee_twist_des = np.zeros(6, dtype=float)
        slack_weights = np.zeros(6, dtype=float)
        base_weights = (6.0, 4.0)
        arm_ref = SIDE_READY_Q
        tcp_min_z: float | None = None
        self.active_xy_err = 0.0
        self.wrist_tilt_deg = 0.0

        if self.phase == "DISCOVER":
            self._gripper_cmd = 0.0
            v_des_phase = 0.0
            self.wrist_tilt_deg = 32.0
            gaze_rot = gaze_tilted_rotation(tcp_xyz, est_pick, math.radians(self.wrist_tilt_deg))
            ee_twist_des = self._compute_ee_twist(tcp_xyz, gaze_rot, 0.0, 2.2, max_lin=0.35)
            slack_weights = np.array([0.0, 0.0, 0.0, 26.0, 26.0, 1.5])
            if est_pick is not None and self.place_est is not None and self.pick_standoff is not None:
                self.phase = "APPROACH_PICK"

        elif self.phase == "APPROACH_PICK":
            assert est_pick is not None and self.pick_standoff is not None
            self._gripper_cmd = 0.0
            along_pick = float(np.dot(pos_2d - self.pick_standoff, self.t_pick))
            if along_pick > 0.16:
                # Overshoot recovery: re-align back to pick_standoff instead of stalling past the table
                goal_xy = self.pick_standoff.copy()
            else:
                goal_xy = self.pick_standoff + (0.12 if along_pick < -0.15 else 0.25) * self.t_pick
            v_des_phase = min(cruise_speed, 0.25)
            hover_xyz = np.array([est_pick[0], est_pick[1], est_pick[2] + 0.110])
            self.active_xy_err = float(np.linalg.norm(tcp_xyz[:2] - est_pick[:2]))
            dist_arm = float(np.linalg.norm(est_pick[:2] - arm_base_xy))
            tcp_min_z = float(est_pick[2]) - self.object_half_height + 0.045

            gaze_frac = float(np.clip((dist_arm - 0.68) / 0.34, 0.0, 1.0))
            self.wrist_tilt_deg = 32.0 * gaze_frac
            approach_rot = gaze_tilted_rotation(tcp_xyz, est_pick, math.radians(self.wrist_tilt_deg))

            reach_ramp = float(np.clip((1.02 - dist_arm) / 0.28, 0.0, 1.0))
            if reach_ramp > 0.05:
                w_pos = 18.0 + 82.0 * (reach_ramp**1.5)
                ee_twist_des = self._compute_ee_twist(hover_xyz, approach_rot, 2.6, 2.4, max_lin=0.45)
                slack_weights = np.array([w_pos, w_pos, w_pos, 32.0, 32.0, 1.5])
                base_weights = (6.0, 4.0)
                if dist_arm < 0.88 and self.active_xy_err < 0.125 and along_pick > -0.52:
                    self.phase = "FINAL_PICK"
            else:
                ee_twist_des = self._compute_ee_twist(tcp_xyz, approach_rot, 0.0, 2.2, max_lin=0.35)
                slack_weights = np.array([0.0, 0.0, 0.0, 28.0, 28.0, 1.5])
                base_weights = (8.0, 5.5)

        elif self.phase == "FINAL_PICK":
            assert est_pick is not None and self.pick_standoff is not None
            self._gripper_cmd = 0.0
            v_des_phase = min(cruise_speed, 0.24)
            goal_xy = self.pick_standoff + 0.25 * self.t_pick
            along_pick = float(np.dot(pos_2d - self.pick_standoff, self.t_pick))
            if along_pick > 0.10:
                v_des_phase *= max(0.0, 1.0 - (along_pick - 0.10) / 0.24)
            grasp_xyz = np.array([est_pick[0], est_pick[1], est_pick[2] - 0.005])
            self.active_xy_err = float(np.linalg.norm(tcp_xyz[:2] - est_pick[:2]))
            z_above = float(tcp_xyz[2] - grasp_xyz[2])
            xy_gate = max(0.0, min(1.0, 1.0 - max(0.0, self.active_xy_err - 0.015) / 0.065))
            descend_xyz = np.array([grasp_xyz[0], grasp_xyz[1], grasp_xyz[2] + (1.0 - xy_gate) * 0.110])

            ee_twist_des = self._compute_ee_twist(descend_xyz, grasp_rot, 3.8, 2.8, max_lin=0.48)
            slack_weights = np.array([250.0, 250.0, 250.0, 62.0, 62.0, 2.0])
            base_weights = (5.0, 3.5)
            tcp_min_z = float(grasp_xyz[2]) - 0.008

            if self.active_xy_err < 0.022 and z_above < 0.042:
                self.phase = "CLOSING_PICK"
                self.close_timer = 0.0

        elif self.phase == "CLOSING_PICK":
            assert est_pick is not None and self.pick_standoff is not None
            self._gripper_cmd = 255.0
            v_des_phase = min(cruise_speed, 0.22)
            goal_xy = self.pick_standoff + 0.25 * self.t_pick
            along_pick = float(np.dot(pos_2d - self.pick_standoff, self.t_pick))
            if along_pick > 0.06:
                v_des_phase *= max(0.0, 1.0 - (along_pick - 0.06) / 0.22)
            grasp_xyz = np.array([est_pick[0], est_pick[1], est_pick[2] - 0.005])
            self.active_xy_err = float(np.linalg.norm(tcp_xyz[:2] - est_pick[:2]))
            ee_twist_des = self._compute_ee_twist(grasp_xyz, grasp_rot, 4.0, 2.8, max_lin=0.48)
            slack_weights = np.array([280.0, 280.0, 280.0, 65.0, 65.0, 2.0])
            base_weights = (5.0, 3.5)
            tcp_min_z = float(grasp_xyz[2]) - 0.008

            self.close_timer += self.control_dt
            if self.close_timer >= 0.24:
                self.grasp_z_offset = float(np.clip(tcp_xyz[2] - float(est_pick[2]), 0.0, 0.042))
                self.phase = "LIFT_PICK"
                self.lift_timer = 0.0

        elif self.phase == "LIFT_PICK":
            assert est_pick is not None and self.place_standoff is not None
            self._gripper_cmd = 255.0
            self.lift_timer += self.control_dt
            goal_xy = self.place_standoff - 0.35 * self.t_place
            lift_z = float(est_pick[2]) + 0.17
            lift_goal = np.array([tcp_xyz[0], tcp_xyz[1], lift_z])
            self.wrist_tilt_deg = 12.0 * min(1.0, self.lift_timer / 0.42)
            lift_rot = gaze_tilted_rotation(tcp_xyz, self.place_est, math.radians(self.wrist_tilt_deg))
            ee_twist_des = self._compute_ee_twist(lift_goal, lift_rot, 2.8, 2.2, max_lin=0.42)
            slack_weights = np.array([0.0, 0.0, 180.0, 38.0, 38.0, 0.0])
            base_weights = (8.0, 5.5)
            arm_ref = CARRY_Q
            if self.lift_timer >= 0.42:
                if self._bilateral_pad_contact():
                    self.picked_flag = True
                self.phase = "TRANSIT_AVOID"

        elif self.phase == "TRANSIT_AVOID":
            assert est_pick is not None and self.place_est is not None and self.place_standoff is not None
            self._gripper_cmd = 255.0
            entry_gate = self.place_standoff - 0.28 * self.t_place
            goal_xy = entry_gate
            arm_ref = CARRY_Q
            self.wrist_tilt_deg = 16.0
            transit_rot = pitched_gripper_rotation(yaw, math.radians(self.wrist_tilt_deg))
            carry_z = max(float(est_pick[2]), float(self.place_est[2]) + self.object_half_height) + 0.18
            ee_twist_des = self._compute_ee_twist(
                np.array([tcp_xyz[0], tcp_xyz[1], carry_z]), transit_rot, 2.0, 2.0, max_lin=0.35
            )
            slack_weights = np.array([0.0, 0.0, 95.0, 32.0, 32.0, 0.0])
            base_weights = (10.0, 6.5)
            if self._bilateral_pad_contact():
                self.picked_flag = True

            if self.coordination.reached_place_entry(pos_2d, entry_gate):
                self.phase = "APPROACH_PLACE"

        elif self.phase == "APPROACH_PLACE":
            assert self.place_est is not None and self.place_standoff is not None
            self._gripper_cmd = 255.0
            v_des_phase = min(cruise_speed, 0.20)
            along_place = float(np.dot(pos_2d - self.place_standoff, self.t_place))
            goal_xy = self.place_standoff + (0.08 if along_place < -0.05 else 0.65) * self.t_place
            place_hover = np.array(
                [self.place_est[0], self.place_est[1], self.place_est[2] + self.object_half_height + 0.115]
            )
            self.active_xy_err = float(np.linalg.norm(tcp_xyz[:2] - self.place_est[:2]))
            dist_arm = float(np.linalg.norm(self.place_est[:2] - arm_base_xy))
            tcp_min_z = float(self.place_est[2]) + self.object_half_height + 0.025

            gaze_frac = float(np.clip((dist_arm - 0.82) / 0.25, 0.0, 1.0))
            self.wrist_tilt_deg = 16.0 * gaze_frac
            place_app_rot = gaze_tilted_rotation(tcp_xyz, self.place_est, math.radians(self.wrist_tilt_deg))

            reach_ramp = float(np.clip((1.05 - dist_arm) / 0.28, 0.0, 1.0))
            w_pos = 25.0 + 100.0 * (reach_ramp**1.3)
            ee_twist_des = self._compute_ee_twist(place_hover, place_app_rot, 2.8, 2.8, max_lin=0.45)
            slack_weights = np.array([w_pos, w_pos, w_pos, 48.0, 48.0, 1.5])
            base_weights = (5.5, 4.0)

            if self.active_xy_err < 0.095 and along_place > -0.48:
                self.phase = "FINAL_PLACE"

        elif self.phase == "FINAL_PLACE":
            assert self.place_est is not None and self.place_standoff is not None
            self._gripper_cmd = 255.0
            v_des_phase = min(cruise_speed, 0.16)
            goal_xy = self.place_standoff + 0.65 * self.t_place
            along_place = float(np.dot(pos_2d - self.place_standoff, self.t_place))
            if along_place > 0.08:
                v_des_phase *= max(0.0, 1.0 - (along_place - 0.08) / 0.24)

            place_target_z = float(self.place_est[2]) + self.object_half_height + self.grasp_z_offset + 0.004
            place_xyz = np.array([self.place_est[0], self.place_est[1], place_target_z])
            self.active_xy_err = float(np.linalg.norm(tcp_xyz[:2] - self.place_est[:2]))
            z_above = float(tcp_xyz[2] - place_target_z)
            xy_gate = max(0.0, min(1.0, 1.0 - max(0.0, self.active_xy_err - 0.014) / 0.060))
            descend_xyz = np.array([place_xyz[0], place_xyz[1], place_target_z + (1.0 - xy_gate) * 0.11])

            ee_twist_des = self._compute_ee_twist(descend_xyz, grasp_rot, 4.5, 3.8, max_lin=0.48)
            slack_weights = np.array([480.0, 480.0, 480.0, 130.0, 130.0, 2.0])
            base_weights = (3.0, 3.0)
            tcp_min_z = place_target_z - 0.004

            if self.active_xy_err < 0.020 and z_above < 0.010:
                self.phase = "RELEASE_PLACE"
                self.release_timer = 0.0

        elif self.phase == "RELEASE_PLACE":
            assert self.place_est is not None and self.place_standoff is not None
            self._gripper_cmd = 0.0
            v_des_phase = min(cruise_speed, 0.07)
            goal_xy = self.place_standoff + 0.65 * self.t_place
            along_place = float(np.dot(pos_2d - self.place_standoff, self.t_place))
            if along_place > 0.14:
                v_des_phase *= max(0.0, 1.0 - (along_place - 0.14) / 0.20)

            place_target_z = float(self.place_est[2]) + self.object_half_height + self.grasp_z_offset + 0.005
            hold_z = place_target_z + (0.09 if self.release_timer > 0.30 else 0.0)
            hold_xyz = np.array([self.place_est[0], self.place_est[1], hold_z])
            self.active_xy_err = float(np.linalg.norm(tcp_xyz[:2] - self.place_est[:2]))
            ee_twist_des = self._compute_ee_twist(hold_xyz, grasp_rot, 5.0, 4.2, max_lin=0.45)
            slack_weights = np.array([540.0, 540.0, 540.0, 145.0, 145.0, 2.0])
            base_weights = (2.5, 2.5)

            self.release_timer += self.control_dt
            if self.release_timer >= 0.52:
                self.phase = "RETREAT_DONE"
                self.retreat_timer = 0.0

        elif self.phase == "RETREAT_DONE":
            assert self.place_est is not None and self.place_standoff is not None
            self._gripper_cmd = 0.0
            self.retreat_timer += self.control_dt
            goal_xy = self.place_standoff + 0.72 * self.t_place
            v_des_phase = cruise_speed
            self.wrist_tilt_deg = 34.0 * min(1.0, self.retreat_timer / 0.65)
            look_ahead = np.array([self.place_est[0] + 0.2, self.place_est[1] + 1.2, self.place_est[2]])
            retreat_rot = gaze_tilted_rotation(tcp_xyz, look_ahead, math.radians(self.wrist_tilt_deg))
            retreat_z = float(self.place_est[2]) + self.object_half_height + 0.19
            ee_twist_des = self._compute_ee_twist(
                np.array([tcp_xyz[0], tcp_xyz[1], retreat_z]), retreat_rot, 2.2, 2.2, max_lin=0.38
            )
            slack_weights = np.array([0.0, 0.0, 110.0, 32.0, 32.0, 1.0])
            base_weights = (10.0, 6.0)
            arm_ref = SIDE_READY_Q
            if self.retreat_timer >= 1.1 and float(np.linalg.norm(pos_2d - goal_xy)) < 0.24:
                self.phase = "DONE"
                self._finalize_audit()
                self.running = False
                self.finished = True
                return

        avoid_cmd, tcp_obstacle_xy = self.coordination.compute(
            phase=self.phase, step=self.ctrl_step, odom=odom, tcp=tcp_xyz, goal=goal_xy,
            pick=est_pick, place=self.place_est, obs_xy=self.obs_xy, speed=v_des_phase,
            place_standoff=entry_standoff, place_tangent=self.t_place,
            enable_avoidance=enable_avoidance,
        )
        self.min_obs_clearance = min(self.min_obs_clearance, avoid_cmd.nearest_obs_dist)
        self.last_avoiding = avoid_cmd.avoiding
        self.last_nearest_dist = avoid_cmd.nearest_obs_dist
        self.last_v_pref = avoid_cmd.v_pref
        self.last_active_wp = avoid_cmd.active_waypoint
        self.last_goal_xy = goal_xy.copy()
        base_pref = np.array([avoid_cmd.v_pref, avoid_cmd.omega_pref], dtype=float)

        # --- Holistic Whole-Body QP (MotM Core with Delay Prediction & 3D Arm-Body Dampers) ---
        pred_bx, pred_by, pred_yaw, _ = self.base_actuator.predict_pose_2d(*odom)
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
            freeze_base=(self.phase == "DISCOVER"),
            tcp_obstacle_xy=tcp_obstacle_xy,
            align_carry_heading=carrying,
            predicted_base_pose=(pred_bx, pred_by, pred_yaw),
            control_dt=self.control_dt,
        )
        self.last_manip = float(sol.manipulability)
        self.last_slack = float(np.linalg.norm(sol.slack))
        near_jlim = bool(
            np.any(self.qp.arm_limits[:, 1] - q_arm < self.qp_cfg.damper_influence)
            or np.any(q_arm - self.qp.arm_limits[:, 0] < self.qp_cfg.damper_influence)
        )
        self.last_damper = near_jlim or (enable_avoidance and avoid_cmd.nearest_obs_dist < 0.67) or self.coordination.tcp_active

        q_alpha = 0.78 if self.phase in ("FINAL_PICK", "CLOSING_PICK", "FINAL_PLACE", "RELEASE_PLACE") else 0.52
        self.qdot_smooth = (1.0 - q_alpha) * self.qdot_smooth + q_alpha * sol.arm_qdot
        q_next = self._arm_cmd + self.qdot_smooth * self.control_dt
        q_next = np.clip(q_next, q_arm - 0.12, q_arm + 0.12)
        self._arm_cmd = np.clip(q_next, self.qp.arm_limits[:, 0] + 0.02, self.qp.arm_limits[:, 1] - 0.02)
        actual_base_cmd = self.base_actuator.step(np.array([sol.base_v, sol.base_omega]))

        for _ in range(self.control_substeps):
            self.obstacle_collisions += self._step_physics(actual_base_cmd, self._arm_cmd, self._gripper_cmd)

        self.ctrl_step += 1
        self.traj_xy.append((bx, by))
        self.hist_v.append(round(cur_v, 3))
        self.hist_dobs.append(round(min(1.5, avoid_cmd.nearest_obs_dist), 3))

        # Event logging
        if self.phase != self._last_logged_phase:
            self._log(f"阶段切换 → {PHASE_CN.get(self.phase, self.phase)} (v={cur_v:.2f}m/s)")
            self._last_logged_phase = self.phase
        if avoid_cmd.avoiding and not self._last_logged_avoid:
            self._log(f"第三方点云触发避障 (d={avoid_cmd.nearest_obs_dist:.2f}m)")
        self._last_logged_avoid = avoid_cmd.avoiding
        if self.last_wrist_det and not self._last_logged_d435 and self.phase in ("APPROACH_PICK", "FINAL_PICK"):
            self._log(f"腕部 D435 近距锁定取物杯 ({self.last_wrist_depth*100:.0f}cm)")
        self._last_logged_d435 = self.last_wrist_det

        # Hard timeout guard (38s)
        if float(self.data.time) >= 38.0:
            self._finalize_audit()
            self.running = False
            self.finished = True

    def _finalize_audit(self) -> None:
        final_obj_pos = self.data.xpos[self.obj_body_id].copy()
        final_obj_mat = self.data.xmat[self.obj_body_id].reshape(3, 3).copy()
        final_pad_pos = self.data.mocap_pos[self.place_pad_mocap_id].copy()
        pad_xy_err = float(np.linalg.norm(final_obj_pos[:2] - final_pad_pos[:2]))
        upright_cos = float(final_obj_mat[2, 2])
        on_table_z = abs(float(final_obj_pos[2]) - (self.table_z + self.object_half_height)) < 0.025
        avoided = self.obstacle_collisions == 0
        placed = (pad_xy_err <= 0.10) and on_table_z
        upright = upright_cos >= 0.90 and on_table_z
        reached_done = self.phase == "DONE"
        success = bool(reached_done and self.picked_flag and avoided and placed and upright)
        if success:
            reason = "任务成功 PASS"
        elif not avoided:
            reason = f"障碍物碰撞 ({self.obstacle_collisions})"
        elif not self.picked_flag:
            reason = f"未抓稳 ({self.phase})"
        elif not reached_done:
            reason = f"超时 ({self.phase})"
        elif not placed:
            reason = f"落点偏出 ({pad_xy_err*100:.1f}cm)"
        else:
            reason = f"杯子倾倒 (cos={upright_cos:.2f})"
        self.audit_result = {
            "success": success,
            "reason": reason,
            "cycle_time_s": round(float(self.data.time), 2),
            "pad_err_cm": round(pad_xy_err * 100.0, 1),
            "upright_cos": round(upright_cos, 2),
            "collisions": int(self.obstacle_collisions),
        }
        self._log(f"物理审计完成：{reason} · 误差 {pad_xy_err*100:.1f}cm · 碰撞 {self.obstacle_collisions}")
        self._stop_recording()

    def _project_ext_pts(self, pts_w: np.ndarray, dst_w: int, dst_h: int) -> np.ndarray:
        pts_w = np.atleast_2d(np.asarray(pts_w, dtype=float))
        pts_cam = (pts_w - self.ext_cam.p_cam) @ self.ext_cam.R_cam
        z_neg = -pts_cam[:, 2]
        valid = z_neg > 0.15
        if not np.any(valid):
            return np.empty((0, 2), dtype=np.int32)
        sx = dst_w / float(self.ext_cam.width)
        sy = dst_h / float(self.ext_cam.height)
        u = (self.ext_cam.cx + self.ext_cam.fx * (pts_cam[valid, 0] / z_neg[valid])) * sx
        v = (self.ext_cam.cy - self.ext_cam.fy * (pts_cam[valid, 1] / z_neg[valid])) * sy
        return np.column_stack((np.round(u), np.round(v))).astype(np.int32)

    def _render_ext_ar_bgr(self, dst_w: int = 560, dst_h: int = 400) -> np.ndarray:
        if self.ext_obs is None:
            return np.full((dst_h, dst_w, 3), (24, 20, 16), dtype=np.uint8)
        img = cv2.resize(cv2.cvtColor(self.ext_obs.rgb, cv2.COLOR_RGB2BGR), (dst_w, dst_h))
        overlay = img.copy()

        # 1. Ground-plane perceived obstacle contours (strictly from 3rd-cam obs_xy!)
        if self.obs_xy.shape[0] > 0:
            obs_3d = np.column_stack((self.obs_xy, np.full(self.obs_xy.shape[0], 0.012)))
            obs_uv = self._project_ext_pts(obs_3d, dst_w, dst_h)
            if obs_uv.shape[0] > 0:
                mask = np.zeros((dst_h, dst_w), dtype=np.uint8)
                in_b = (obs_uv[:, 0] >= 0) & (obs_uv[:, 0] < dst_w) & (obs_uv[:, 1] >= 0) & (obs_uv[:, 1] < dst_h)
                for u, v in obs_uv[in_b]:
                    cv2.circle(mask, (int(u), int(v)), 5, 255, -1)
                mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(overlay, contours, -1, (36, 191, 251), -1)
                cv2.addWeighted(overlay, 0.22, img, 0.78, 0, img)
                cv2.drawContours(img, contours, -1, (36, 191, 251), 1, cv2.LINE_AA)

        # 2. Ground S-curve trajectory ribbon
        if len(self.traj_xy) >= 2:
            traj_3d = np.array([[tx, ty, 0.018] for tx, ty in self.traj_xy], dtype=float)
            traj_uv = self._project_ext_pts(traj_3d, dst_w, dst_h)
            if traj_uv.shape[0] >= 2:
                cv2.polylines(img, [traj_uv], False, (16, 22, 30), 6, cv2.LINE_AA)
                cv2.polylines(img, [traj_uv], False, (248, 189, 56), 3, cv2.LINE_AA)

        # 3. Robot safety footprint ring + heading arrow
        bx, by, yaw = base_pose_2d(self.model, self.data, self.base_body_id)
        ang = np.linspace(0.0, 2.0 * math.pi, 36, endpoint=True)
        ring_3d = np.column_stack((bx + 0.40 * np.cos(ang), by + 0.40 * np.sin(ang), np.full_like(ang, 0.02)))
        ring_uv = self._project_ext_pts(ring_3d, dst_w, dst_h)
        ring_col = (113, 113, 248) if self.obstacle_collisions > 0 else (153, 211, 52)
        if ring_uv.shape[0] >= 3:
            cv2.polylines(img, [ring_uv], True, (16, 20, 24), 4, cv2.LINE_AA)
            cv2.polylines(img, [ring_uv], True, ring_col, 2, cv2.LINE_AA)

        arr_3d = np.array([[bx, by, 0.025], [bx + 0.48 * math.cos(yaw), by + 0.48 * math.sin(yaw), 0.025]])
        arr_uv = self._project_ext_pts(arr_3d, dst_w, dst_h)
        if arr_uv.shape[0] == 2:
            cv2.arrowedLine(img, tuple(arr_uv[0]), tuple(arr_uv[1]), (16, 20, 24), 4, cv2.LINE_AA, tipLength=0.30)
            cv2.arrowedLine(img, tuple(arr_uv[0]), tuple(arr_uv[1]), (248, 250, 252), 2, cv2.LINE_AA, tipLength=0.30)

        # 4. Active bypass waypoint diamond
        if (self.last_avoiding or self.coordination.search_state == "tracking") and self.last_active_wp is not None:
            wp_3d = np.array([[bx, by, 0.025], [float(self.last_active_wp[0]), float(self.last_active_wp[1]), 0.025]])
            wp_uv = self._project_ext_pts(wp_3d, dst_w, dst_h)
            if wp_uv.shape[0] == 2:
                cv2.line(img, tuple(wp_uv[0]), tuple(wp_uv[1]), (36, 191, 251), 2, cv2.LINE_AA)
                cv2.drawMarker(img, tuple(wp_uv[1]), (16, 20, 24), cv2.MARKER_DIAMOND, 14, 3, cv2.LINE_AA)
                cv2.drawMarker(img, tuple(wp_uv[1]), (36, 191, 251), cv2.MARKER_DIAMOND, 11, 2, cv2.LINE_AA)

        # 5. Bounding boxes for ALL corridor cardboard boxes + pick cup + place pad
        sx = dst_w / float(self.ext_cam.width)
        sy = dst_h / float(self.ext_cam.height)
        for bb in self.ext_obs.corridor_obs_bboxes or []:
            x0, y0, x1, y1 = int(bb[0] * sx), int(bb[1] * sy), int(bb[2] * sx), int(bb[3] * sy)
            cv2.rectangle(img, (x0, y0), (x1, y1), (36, 191, 251), 2, cv2.LINE_AA)
            cv2.putText(img, "BOX", (x0, max(14, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (36, 191, 251), 1, cv2.LINE_AA)
        if self.ext_obs.pick_bbox is not None and self.phase in ("DISCOVER", "APPROACH_PICK", "FINAL_PICK", "CLOSING_PICK"):
            bb = self.ext_obs.pick_bbox
            x0, y0, x1, y1 = int(bb[0] * sx), int(bb[1] * sy), int(bb[2] * sx), int(bb[3] * sy)
            cv2.rectangle(img, (x0, y0), (x1, y1), (60, 146, 251), 2, cv2.LINE_AA)
            cv2.putText(img, "PICK", (x0, max(14, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 146, 251), 1, cv2.LINE_AA)
        if self.ext_obs.place_bbox is not None:
            bb = self.ext_obs.place_bbox
            x0, y0, x1, y1 = int(bb[0] * sx), int(bb[1] * sy), int(bb[2] * sx), int(bb[3] * sy)
            cv2.rectangle(img, (x0, y0), (x1, y1), (153, 211, 52), 2, cv2.LINE_AA)
            cv2.putText(img, "PLACE", (x0, max(14, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (153, 211, 52), 1, cv2.LINE_AA)
        return img

    def _render_all_streams(self) -> None:
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = self.params["overview_lookat"]
        cam.distance = float(self.params["overview_distance"])
        cam.azimuth = float(self.params["overview_azimuth"])
        cam.elevation = float(self.params["overview_elevation"])
        self.overview_renderer.update_scene(self.data, camera=cam)
        ov_bgr = cv2.cvtColor(self.overview_renderer.render(), cv2.COLOR_RGB2BGR)

        ar_bgr = self._render_ext_ar_bgr(560, 400)
        if self.wrist_obs is not None:
            w_bgr = cv2.cvtColor(self.wrist_obs.rgb, cv2.COLOR_RGB2BGR)
        else:
            w_bgr = np.full((240, 320, 3), (24, 20, 16), dtype=np.uint8)

        self.frame_hub.update("overview", ov_bgr, quality=82)
        self.frame_hub.update("ext_ar", ar_bgr, quality=80)
        self.frame_hub.update("wrist", w_bgr, quality=80)

        # Optional live MP4 recording of combined 3-view frame (1360x480)
        if self.recording and self.video_writer is not None:
            rec_frame = np.zeros((480, 1360, 3), dtype=np.uint8)
            rec_frame[0:480, 0:800] = ov_bgr
            rec_frame[0:280, 800:1360] = cv2.resize(ar_bgr, (560, 280))
            rec_frame[280:480, 800:1080] = cv2.resize(w_bgr, (280, 200))
            cv2.putText(
                rec_frame,
                f"t={float(self.data.time):5.2f}s | {self.phase} | col={self.obstacle_collisions}",
                (1090, 330),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (240, 244, 248),
                1,
                cv2.LINE_AA,
            )
            self.video_writer.write(rec_frame)

    def _start_recording(self) -> None:
        if self.recording:
            return
        RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
        fname = f"sandbox_{time.strftime('%Y%m%d_%H%M%S')}.mp4"
        out_path = RECORDINGS_DIR / fname
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.video_writer = cv2.VideoWriter(str(out_path), fourcc, 20.0, (1360, 480))
        self.recording = True
        self.last_recording_name = fname
        self._log(f"开始录制视频：{fname}")

    def _stop_recording(self) -> None:
        if self.video_writer is not None:
            self.video_writer.release()
            self.video_writer = None
        if self.recording:
            self.recording = False
            self._log(f"视频已保存：{self.last_recording_name}")

    def _publish_state(self) -> None:
        bx, by, yaw = base_pose_2d(self.model, self.data, self.base_body_id)
        mount_xy = self.data.site_xpos[self.arm_frame_id, :2]
        tcp_xy = self.data.site_xpos[self.tcp_site_id, :2]
        bearing = arm_bearing(tcp_xy - mount_xy, yaw)
        obj_pos = self.data.xpos[self.obj_body_id]
        est_pick = self.pick_kf.position.tolist() if self.pick_kf.initialized else None
        place_est = self.place_est.tolist() if self.place_est is not None else None
        state = {
            "running": self.running,
            "finished": self.finished,
            "recording": self.recording,
            "last_recording": self.last_recording_name,
            "time_s": round(float(self.data.time), 2),
            "phase": self.phase,
            "phase_cn": PHASE_CN.get(self.phase, self.phase),
            "robot": {
                "x": round(bx, 3),
                "y": round(by, 3),
                "yaw_deg": round(math.degrees(yaw), 1),
                "arm_mount_xy": mount_xy.round(3).tolist(),
                "tcp_xy": tcp_xy.round(3).tolist(),
                "arm_bearing_deg": None if bearing is None else round(math.degrees(bearing), 1),
                "v": round(self.last_cur_v, 3),
                "v_pref": round(self.last_v_pref, 3),
                "omega": round(self.last_cur_omega, 3),
                "gripper_closed": self._gripper_cmd > 100.0,
                "bilateral_contact": self._bilateral_pad_contact(),
            },
            "cup_live": {"x": round(float(obj_pos[0]), 3), "y": round(float(obj_pos[1]), 3)},
            "perception": {
                "ext_updates": self.ext_updates,
                "d435_updates": self.d435_updates,
                "obs_count": int(self.obs_xy.shape[0]),
                "pick_found": est_pick is not None,
                "place_found": place_est is not None,
                "wrist_detected": self.last_wrist_det,
                "wrist_depth_cm": round(self.last_wrist_depth * 100.0, 1) if math.isfinite(self.last_wrist_depth) else None,
                "wrist_pitch_deg": round(self.wrist_tilt_deg, 1),
                "kf_blind_steps": int(self.pick_kf.blind_steps),
                "xy_err_cm": round(self.active_xy_err * 100.0, 1),
            },
            "control": {
                "avoiding": self.last_avoiding,
                "search_state": self.coordination.search_state,
                "carry_limit_deg": round(math.degrees(self.qp_cfg.carry_heading_limit_rad), 1) if self.phase == "TRANSIT_AVOID" else None,
                "alternate_entry_xy": None if self.coordination.alternate_entry is None else self.coordination.alternate_entry.round(3).tolist(),
                "aligning_entry": self.coordination.aligning_entry,
                "planned_route_xy": self.coordination.route.round(3).tolist() if self.coordination.route is not None else [],
                "base_search_updates": self.coordination.searches,
                "tcp_damper_active": self.coordination.tcp_active,
                "tcp_damper_steps": self.coordination.tcp_constraint_steps,
                "tcp_obstacle_m": self.coordination.tcp_distance,
                "nearest_obs_m": round(min(9.99, self.last_nearest_dist), 2),
                "manipulability": round(self.last_manip, 4),
                "slack_norm": round(self.last_slack, 3),
                "damper_active": self.last_damper,
                "collisions": int(self.obstacle_collisions),
                "active_wp": None if self.last_active_wp is None else [round(float(self.last_active_wp[0]), 3), round(float(self.last_active_wp[1]), 3)],
            },
            "traj_xy": [[round(tx, 3), round(ty, 3)] for tx, ty in list(self.traj_xy)[::2]],
            "hist_v": list(self.hist_v),
            "hist_dobs": list(self.hist_dobs),
            "events": list(self.events),
            "audit": self.audit_result,
            "scene": copy.deepcopy(self.scene_cfg),
            "params": copy.deepcopy(self.params),
        }
        with self.state_lock:
            self.latest_state_json = state

    def _drain_commands(self) -> bool:
        """Process queued web UI commands on main thread; returns True if a preview re-render is needed."""
        dirty = False
        while True:
            try:
                cmd = self.cmd_queue.get_nowait()
            except queue.Empty:
                break
            ctype = cmd.get("type")
            if ctype == "control":
                act = cmd.get("action")
                if act == "start":
                    if self.finished:
                        self._reset_episode(auto_start=True)
                    else:
                        self.running = True
                        self._log("用户启动闭环运行")
                elif act == "pause":
                    self.running = False
                    self._log("用户暂停仿真")
                elif act == "reset":
                    self._reset_episode(auto_start=False)
                elif act == "restart":
                    self._reset_episode(auto_start=True)
                elif act == "toggle_record":
                    if self.recording:
                        self._stop_recording()
                    else:
                        self._start_recording()
                dirty = True

            elif ctype == "preset":
                pname = str(cmd.get("name", "default"))
                self.scene_cfg = build_preset(pname)
                self._reset_episode(auto_start=bool(cmd.get("auto_start", False)))
                self._log(f"加载场景预设：{pname}")
                dirty = True

            elif ctype == "scene":
                patch = cmd.get("scene", {})
                live_edit = bool(cmd.get("live", False))
                cam_changed = False
                for k in ("robot_start", "pick_table", "place_table", "pick_obj", "place_pad", "boxes", "ext_camera"):
                    if k in patch:
                        if k == "ext_camera":
                            cam_changed = True
                        self.scene_cfg[k] = patch[k]
                if not self.running and float(self.data.time) < 1e-4:
                    # Before run starts: cleanly reset robot & cup to exact edited layout
                    self._reset_episode(auto_start=False)
                else:
                    # Live mid-run edit: move mocap tables/boxes/pad/camera (and cup if not held!)
                    move_cup = ("pick_obj" in patch) and (not self._bilateral_pad_contact())
                    self._apply_scene_mocaps(move_cup=move_cup)
                    if cam_changed:
                        self._apply_ext_camera_from_cfg(clear_occ=True)
                        self._log("实时调整第三方三脚架相机机位")
                    if live_edit and "boxes" in patch:
                        self._log(f"实时更新场景纸箱布局（共 {len(self.scene_cfg['boxes'])} 个）")
                    self._observe_preview_only()
                dirty = True

            elif ctype == "drop_box":
                x = float(np.clip(cmd.get("x", 0.0), -1.65, 1.85))
                y = float(np.clip(cmd.get("y", 0.5), -1.85, 2.25))
                yaw_deg = float(cmd.get("yaw_deg", float(self.rng.uniform(-20.0, 20.0))))
                boxes = list(self.scene_cfg.get("boxes", []))
                if len(boxes) >= len(self.box_mocap_ids):
                    # Recycle oldest extra box slot so user can always keep dropping boxes!
                    boxes.pop(0)
                used_ids = {b["id"] for b in boxes}
                new_id = next((i for i in range(len(self.box_mocap_ids)) if i not in used_ids), len(boxes))
                boxes.append({"id": new_id, "x": round(x, 2), "y": round(y, 2), "yaw_deg": round(yaw_deg, 1)})
                self.scene_cfg["boxes"] = boxes
                self._apply_scene_mocaps(move_cup=False)
                self._observe_preview_only()
                self._log(f"运行中空投新纸箱 @ ({x:+.2f}, {y:+.2f})！")
                dirty = True

            elif ctype == "clear_boxes":
                self.scene_cfg["boxes"] = []
                self._apply_scene_mocaps(move_cup=False)
                self.ext_cam.clear_memory()
                self._observe_preview_only()
                self._log("清空全部通道纸箱")
                dirty = True

            elif ctype == "params":
                p = cmd.get("params", {})
                old_latency = self.params["base_latency_ms"]
                for k in ("cruise_speed", "base_latency_ms", "overview_azimuth", "overview_elevation", "overview_distance", "overview_lookat"):
                    if k in p:
                        self.params[k] = p[k]
                for k in ("enable_avoidance", "enable_base_search", "enable_tcp_damper"):
                    if isinstance(p.get(k), bool) and self.params[k] != p[k]:
                        self.params[k] = p[k]
                        if k != "enable_tcp_damper":
                            self.coordination.invalidate_map()
                            self.last_active_wp = None
                            self.last_avoiding = False
                        elif not p[k]:
                            self.coordination.tcp_active = False
                self.coordination.base_search = self.params["enable_base_search"]
                self.coordination.tcp_damper = self.params["enable_tcp_damper"]
                if self.params["base_latency_ms"] != old_latency:
                    self.base_actuator = PredictiveDelayedBaseActuator(
                        self.control_dt, latency_ms=float(self.params["base_latency_ms"]), tau_s=0.05
                    )
                dirty = True

        return dirty

    def run_forever(self) -> None:
        """Main-thread simulation + live rendering loop."""
        last_render_t = 0.0
        while not self._stop_event.is_set():
            dirty = self._drain_commands()
            now = time.perf_counter()

            if self.running:
                t0 = time.perf_counter()
                self._step_control()
                # Render streams at ~20-25 Hz (every 2 control steps)
                if self.ctrl_step % 2 == 0 or self.finished:
                    self._render_all_streams()
                    self._publish_state()
                    last_render_t = now
                elapsed = time.perf_counter() - t0
                sleep_s = self.control_dt - elapsed
                if sleep_s > 0.001:
                    time.sleep(sleep_s)
            else:
                if dirty or (now - last_render_t > 0.20):
                    self._render_all_streams()
                    self._publish_state()
                    last_render_t = now
                time.sleep(0.02)


def make_handler(engine: InteractiveMotMSandbox):
    class SandboxHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return  # keep terminal clean

        def _send_json(self, payload: dict, status: int = 200) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                return {}
            body = self.rfile.read(length)
            try:
                return json.loads(body.decode("utf-8"))
            except Exception:
                return {}

        def _stream_mjpeg(self, stream_name: str) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Cache-Control", "no-cache, private")
            self.send_header("Pragma", "no-cache")
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            last_seq = -1
            try:
                while not engine._stop_event.is_set():
                    jpeg, seq = engine.frame_hub.wait_next(stream_name, last_seq, timeout=0.8)
                    if jpeg is None:
                        continue
                    last_seq = seq
                    header = (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        + f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii")
                    )
                    self.wfile.write(header + jpeg + b"\r\n")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                return

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                html = UI_HTML_PATH.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
            elif path == "/api/state":
                with engine.state_lock:
                    st = engine.latest_state_json
                self._send_json(st)
            elif path == "/stream/overview":
                self._stream_mjpeg("overview")
            elif path == "/stream/ext_ar":
                self._stream_mjpeg("ext_ar")
            elif path == "/stream/wrist":
                self._stream_mjpeg("wrist")
            else:
                self._send_json({"error": "Not found"}, status=404)

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            data = self._read_json()
            if path == "/api/control":
                engine.cmd_queue.put({"type": "control", **data})
                self._send_json({"ok": True})
            elif path == "/api/scene":
                engine.cmd_queue.put({"type": "scene", **data})
                self._send_json({"ok": True})
            elif path == "/api/drop_box":
                engine.cmd_queue.put({"type": "drop_box", **data})
                self._send_json({"ok": True})
            elif path == "/api/clear_boxes":
                engine.cmd_queue.put({"type": "clear_boxes"})
                self._send_json({"ok": True})
            elif path == "/api/preset":
                engine.cmd_queue.put({"type": "preset", **data})
                self._send_json({"ok": True})
            elif path == "/api/params":
                engine.cmd_queue.put({"type": "params", "params": data})
                self._send_json({"ok": True})
            else:
                self._send_json({"error": "Not found"}, status=404)

    return SandboxHandler


def _open_browser(url: str) -> None:
    try:
        if webbrowser.open_new_tab(url):
            return
    except (webbrowser.Error, OSError):
        pass
    print(f"无法自动打开浏览器，请手动访问：{url}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive Dual-Camera MotM Web Control Sandbox")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--params", type=Path, default=DEFAULT_PARAMS_YAML)
    parser.add_argument("--open-browser", action="store_true", help="服务就绪后打开网页沙盒")
    args = parser.parse_args()

    engine = InteractiveMotMSandbox(params_path=args.params)
    try:
        try:
            server = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
        except OSError as exc:
            if exc.errno == errno.EADDRINUSE:
                parser.exit(1, f"无法启动仿真：端口 {args.port} 已被占用。请停止占用该端口的服务，或用 --port 指定其他端口。\n")
            raise

        with server:
            srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
            srv_thread.start()
            try:
                browser_host = "127.0.0.1" if args.host in ("", "0.0.0.0") else args.host
                url = f"http://{browser_host}:{server.server_port}"
                print(f"WEB_SANDBOX_READY {url}", flush=True)
                if args.open_browser:
                    print("在网页中点击「开始运行」；在此终端按 Ctrl+C 停止服务。", flush=True)
                    threading.Thread(target=_open_browser, args=(url,), daemon=True).start()
                engine.run_forever()
            finally:
                engine._stop_event.set()
                server.shutdown()
    except KeyboardInterrupt:
        pass
    finally:
        engine.close()


if __name__ == "__main__":
    main()

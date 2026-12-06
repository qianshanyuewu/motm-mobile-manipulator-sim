"""Wrist-camera RGB-D localization followed by a static MuJoCo cylinder grasp.

Supports modular scenes (`--scene home|lab`) and `robot_params.yaml` calibration.

Run one randomized placement with viewer (macOS):
    .venv/bin/mjpython run_visual_grasp.py --viewer --scene home

Run multiple randomized placements headless:
    .venv/bin/python run_visual_grasp.py --trials 5 --seed 7 --scene home
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sim_root = str(_Path(__file__).resolve().parents[1])
if _sim_root not in _sys.path:
    _sys.path.insert(0, _sim_root)


import argparse
from dataclasses import dataclass
from pathlib import Path
import time

import mujoco
import mujoco.viewer
import numpy as np

from run_static_grasp import HOME_Q, OBSERVE_XYZ, StaticGrasp, topdown_grasp_rotation
from scene_builder import DEFAULT_PARAMS_YAML, load_scene


MODEL_PATH = Path(__file__).with_name("mobile_manipulator.xml")
IMAGE_WIDTH = 640
IMAGE_HEIGHT = 480
OBJECT_RADIUS = 0.028
OBJECT_HALF_HEIGHT = 0.055
TABLE_SURFACE_Z = 0.735
OBJECT_REST_Z = TABLE_SURFACE_Z + OBJECT_HALF_HEIGHT
HOVER_CLEARANCE = 0.125
GRASP_Z_OFFSET = -0.005
LIFT_HEIGHT = 0.110


@dataclass(frozen=True)
class Detection:
    center_arm: np.ndarray
    confidence: float
    pixels: int
    median_depth: float


class WristCameraGrasp:
    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        renderer: mujoco.Renderer,
        viewer=None,
        viewer_speed: float = 0.5,
        camera_name: str = "realsense_d435i",
        cfg: dict | None = None,
        scene_name: str = "home",
    ):
        self.model = model
        self.data = data
        self.renderer = renderer
        self.cfg = cfg
        self.scene = StaticGrasp(model, data, viewer, viewer_speed, cfg=cfg, scene_name=scene_name)
        self.camera_id = model.camera(camera_name).id
        self.arm_frame_id = model.site("arm_frame").id
        self.object_joint_id = model.joint("static_grasp_object_free").id

        if cfg is not None:
            self.width = int(cfg["wrist_camera"]["resolution"][0])
            self.height = int(cfg["wrist_camera"]["resolution"][1])
            self.object_radius = float(cfg["grasp_target"]["radius_m"])
            self.object_half_height = float(cfg["grasp_target"]["half_height_m"])
            self.table_surface_z = float(cfg["scenes"]["table_top_z_m"])
            self.observe_xyz = np.array(cfg["scenes"]["observe_tcp_xyz_m"], dtype=float)
        else:
            self.width = IMAGE_WIDTH
            self.height = IMAGE_HEIGHT
            self.object_radius = OBJECT_RADIUS
            self.object_half_height = OBJECT_HALF_HEIGHT
            self.table_surface_z = TABLE_SURFACE_Z
            self.observe_xyz = OBSERVE_XYZ.copy()

        fovy_rad = np.deg2rad(float(model.cam_fovy[self.camera_id]))
        self.fy = self.height / (2.0 * np.tan(0.5 * fovy_rad))
        self.fx = self.fy
        self.cx = (self.width - 1.0) / 2.0
        self.cy = (self.height - 1.0) / 2.0

    def capture_rgbd(self) -> tuple[np.ndarray, np.ndarray]:
        self.renderer.disable_depth_rendering()
        self.renderer.update_scene(self.data, camera=self.camera_id)
        rgb = self.renderer.render().copy()

        self.renderer.enable_depth_rendering()
        self.renderer.update_scene(self.data, camera=self.camera_id)
        depth = self.renderer.render().copy()
        self.renderer.disable_depth_rendering()
        return rgb, depth

    @staticmethod
    def orange_mask(rgb: np.ndarray) -> np.ndarray:
        red = rgb[:, :, 0].astype(np.float32)
        green = rgb[:, :, 1].astype(np.float32)
        blue = rgb[:, :, 2].astype(np.float32)
        return (red > 80) & (red > 1.35 * green) & (green > 1.1 * blue) & (blue < 140)

    def arm_camera_transform(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return camera-to-arm transform using current robot joint state (no ground truth)."""
        mujoco.mj_forward(self.model, self.data)
        p_world_arm = self.data.site_xpos[self.arm_frame_id].copy()
        R_world_arm = self.data.site_xmat[self.arm_frame_id].reshape(3, 3).copy()
        p_world_camera = self.data.cam_xpos[self.camera_id].copy()
        R_world_camera = self.data.cam_xmat[self.camera_id].reshape(3, 3).copy()
        R_arm_camera = R_world_arm.T @ R_world_camera
        p_arm_camera = R_world_arm.T @ (p_world_camera - p_world_arm)
        return p_world_arm, R_world_arm, p_arm_camera, R_arm_camera

    def detect(self, rgb: np.ndarray, depth: np.ndarray) -> Detection | None:
        import cv2

        raw_mask = self.orange_mask(rgb)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            raw_mask.astype(np.uint8), connectivity=8
        )
        if num_labels <= 1:
            return None
        largest_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        mask = labels == largest_label
        rows, cols = np.where(mask)
        pixel_count = int(cols.size)
        if pixel_count < 120:
            return None

        valid = mask & np.isfinite(depth) & (depth > 0.10) & (depth < 2.0)
        valid_rows, valid_cols = np.where(valid)
        valid_count = int(valid_cols.size)
        if valid_count < 100:
            return None

        median_depth = float(np.median(depth[valid]))
        _, _, p_arm_camera, R_arm_camera = self.arm_camera_transform()

        pixel_depth = depth[valid].astype(np.float64)
        point_camera = np.column_stack((
            (valid_cols - self.cx) * pixel_depth / self.fx,
            (self.cy - valid_rows) * pixel_depth / self.fy,
            -pixel_depth,
        ))
        points_arm = p_arm_camera + point_camera @ R_arm_camera.T

        z_top = float(np.percentile(points_arm[:, 2], 98.5))
        center_z = z_top - self.object_half_height
        top_points = points_arm[points_arm[:, 2] >= z_top - 0.008]

        if top_points.shape[0] >= 60:
            center_xy = np.median(top_points[:, :2], axis=0)
            radial = np.hypot(top_points[:, 0] - center_xy[0], top_points[:, 1] - center_xy[1])
            fitted_radius = float(np.percentile(radial, 97.0))
            fit_error = abs(fitted_radius - self.object_radius)
            center_x, center_y = float(center_xy[0]), float(center_xy[1])
        else:
            side_low, side_high = np.percentile(points_arm[:, 2], [15.0, 82.0])
            side_points = points_arm[(points_arm[:, 2] >= side_low) & (points_arm[:, 2] <= side_high)]
            if side_points.shape[0] < 60:
                return None
            circle_matrix = np.column_stack((
                2.0 * side_points[:, 0],
                2.0 * side_points[:, 1],
                np.ones(side_points.shape[0]),
            ))
            circle_rhs = side_points[:, 0] ** 2 + side_points[:, 1] ** 2
            circle_params, *_ = np.linalg.lstsq(circle_matrix, circle_rhs, rcond=None)
            center_x, center_y, circle_constant = circle_params
            radius_sq = circle_constant + center_x**2 + center_y**2
            if radius_sq <= 0:
                return None
            fitted_radius = float(np.sqrt(radius_sq))
            radial_residual = (
                np.hypot(side_points[:, 0] - center_x, side_points[:, 1] - center_y) - fitted_radius
            )
            fit_error = float(np.median(np.abs(radial_residual)))

        center_arm = np.array([center_x, center_y, center_z])

        x0, x1 = int(cols.min()), int(cols.max()) + 1
        y0, y1 = int(rows.min()), int(rows.max()) + 1
        fill = pixel_count / max(1, (x1 - x0) * (y1 - y0))
        depth_fraction = valid_count / pixel_count
        radius_score = float(np.exp(-abs(fitted_radius - self.object_radius) / 0.015))
        fit_score = float(np.exp(-fit_error / 0.008))
        confidence = float(np.clip(
            min(1.0, pixel_count / 800.0)
            * min(1.0, fill / 0.45)
            * depth_fraction
            * radius_score
            * fit_score,
            0.0,
            1.0,
        ))
        if confidence < 0.35:
            return None
        return Detection(center_arm, confidence, pixel_count, median_depth)

    def arm_point_to_world(self, point_arm: np.ndarray) -> np.ndarray:
        p_world_arm, R_world_arm, _, _ = self.arm_camera_transform()
        return p_world_arm + R_world_arm @ point_arm

    def randomize_object(self, xy: np.ndarray) -> None:
        qadr = self.model.jnt_qposadr[self.object_joint_id]
        rest_z = self.table_surface_z + self.object_half_height
        self.data.qpos[qadr : qadr + 7] = [xy[0], xy[1], rest_z, 1.0, 0.0, 0.0, 0.0]
        dofadr = self.model.jnt_dofadr[self.object_joint_id]
        self.data.qvel[dofadr : dofadr + 6] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def run_trial(self, index: int, object_xy: np.ndarray) -> bool:
        self.randomize_object(object_xy)
        self.data.qpos[self.scene.arm_qpos] = HOME_Q
        self.data.ctrl[self.scene.arm_actuators] = HOME_Q
        mujoco.mj_forward(self.model, self.data)
        print(f"\n[Trial {index}] randomized object location on table: xy={object_xy.round(3)} m")

        observation_q = self.scene.solve_ik(self.observe_xyz, HOME_Q)
        print("[1/5] Move to wrist-camera observation pose.")
        self.scene.gripper_command = 0.0
        self.scene.move_joints(observation_q, 1.2)
        self.scene.advance(0.15, render=self.scene.viewer is not None)

        rgb, depth = self.capture_rgbd()
        print(
            f"    RGB-D={self.width}x{self.height}, fx=fy={self.fx:.1f}px, "
            f"cx={self.cx:.1f}px, cy={self.cy:.1f}px"
        )
        detection = self.detect(rgb, depth)
        if detection is None:
            print("    TARGET NOT DETECTED: no confident orange RGB-D region; stopping before approach.")
            return False

        yaw_arm = float(np.arctan2(detection.center_arm[1], detection.center_arm[0]))
        _, R_world_arm, _, _ = self.arm_camera_transform()
        base_yaw = float(np.arctan2(R_world_arm[1, 0], R_world_arm[0, 0]))
        grasp_rot_world = topdown_grasp_rotation(base_yaw + yaw_arm)

        est_world = self.arm_point_to_world(detection.center_arm)
        pregrasp_world = est_world + np.array([0.0, 0.0, HOVER_CLEARANCE])
        grasp_world = est_world + np.array([0.0, 0.0, GRASP_Z_OFFSET])
        lift_world = grasp_world + np.array([0.0, 0.0, LIFT_HEIGHT])

        gt_xyz = self.data.body("static_grasp_object").xpos.copy()
        loc_err_mm = 1000.0 * float(np.linalg.norm(est_world[:2] - gt_xyz[:2]))
        print(
            f"    detection pixels={detection.pixels}, depth={detection.median_depth:.3f}m, "
            f"confidence={detection.confidence:.2f}, est={est_world.round(3)}m "
            f"(xy_err={loc_err_mm:.1f}mm)"
        )

        pregrasp_q = self.scene.solve_ik(pregrasp_world, observation_q, goal_rotation=grasp_rot_world)
        grasp_q = self.scene.solve_ik(grasp_world, pregrasp_q, goal_rotation=grasp_rot_world)
        lift_q = self.scene.solve_ik(lift_world, grasp_q, goal_rotation=grasp_rot_world)

        print("[2/5] Move to perception-derived hover pre-grasp pose.")
        self.scene.move_joints(pregrasp_q, 1.0)
        print("[3/5] Descend vertically onto cylinder and close gripper smoothly.")
        self.scene.move_cartesian_line(grasp_world, 1.0, goal_rotation=grasp_rot_world)
        self.scene.advance(0.15, render=self.scene.viewer is not None)
        self.scene.close_gripper_smoothly(target_cmd=230.0, duration=0.7)
        self.scene.advance(0.25, render=self.scene.viewer is not None)

        left_contact, right_contact = self.scene.contact_sides()
        print(f"    left pad contact={left_contact}, right pad contact={right_contact}")
        if not (left_contact and right_contact):
            print("    GRASP FAILED: bilateral finger-pad contact was not established.")
            return False

        print("[4/5] Lift and hold for 10.0s to verify sustained grasp stability.")
        object_initial_z = float(self.data.body("static_grasp_object").xpos[2])
        self.scene.move_joints(lift_q, 1.2)
        stable_steps = max(1, int(round(0.05 / self.scene.dt)))
        hold_samples = max(1, int(round(10.0 / (stable_steps * self.scene.dt))))
        lift_samples = []
        bilateral_samples = []
        for _ in range(hold_samples):
            self.scene.advance(stable_steps * self.scene.dt, render=self.scene.viewer is not None)
            lift_samples.append(float(self.data.body("static_grasp_object").xpos[2] - object_initial_z))
            left_contact, right_contact = self.scene.contact_sides()
            bilateral_samples.append(left_contact and right_contact)
        min_object_lift = min(lift_samples)
        sustained_contact = all(bilateral_samples)
        success = min_object_lift >= 0.08 and sustained_contact
        print(
            f"    10.0s hold: minimum lift={min_object_lift:.3f}m, "
            f"bilateral contact maintained={sustained_contact}"
        )
        print("[5/5] VISUAL STATIC GRASP: " + ("PASS" if success else "FAIL"))
        return success


def sample_table_position(rng: np.random.Generator, center_xy: tuple[float, float] = (0.64, 0.0)) -> np.ndarray:
    dx = rng.uniform(-0.05, 0.05)
    dy = rng.uniform(-0.12, 0.12)
    return np.array([center_xy[0] + dx, center_xy[1] + dy])


def main() -> int:
    parser = argparse.ArgumentParser(description="RGB-D driven static cylinder grasp in MuJoCo.")
    parser.add_argument("--scene", choices=("home", "lab"), default="home", help="scene template")
    parser.add_argument("--params", type=Path, default=DEFAULT_PARAMS_YAML, help="robot_params.yaml path")
    parser.add_argument("--trials", type=int, default=1, help="number of randomized object placements")
    parser.add_argument("--seed", type=int, default=7, help="randomization seed")
    parser.add_argument("--camera", default="realsense_d435i", help="wrist camera name in MJCF")
    parser.add_argument("--camera-window", action="store_true", help="show live wrist RGB and metric depth")
    parser.add_argument("--observe-only", action="store_true", help="hold observation pose without grasping")
    parser.add_argument("--viewer", action="store_true", help="open the MuJoCo GUI")
    parser.add_argument("--viewer-speed", type=float, default=0.5, help="viewer playback rate")
    parser.add_argument("--hide-target", action="store_true", help="hide target visually to test lost-target handling")
    args = parser.parse_args()

    if args.observe_only and not args.camera_window:
        parser.error("--observe-only requires --camera-window")
    if args.trials < 1:
        parser.error("--trials must be at least 1")
    if args.viewer_speed <= 0:
        parser.error("--viewer-speed must be greater than zero")

    model, data, cfg = load_scene(scene=args.scene, params_path=args.params)
    if args.hide_target:
        model.geom("static_grasp_cylinder_vis").rgba[3] = 0.0

    img_w = int(cfg["wrist_camera"]["resolution"][0])
    img_h = int(cfg["wrist_camera"]["resolution"][1])
    default_xy = tuple(float(x) for x in cfg["grasp_target"]["default_xy_m"])

    viewer = mujoco.viewer.launch_passive(model, data) if args.viewer else None
    rng = np.random.default_rng(args.seed)
    preview = None
    if args.camera_window:
        from camera_preview import CameraPreview
        preview = CameraPreview()

    successes = 0
    with mujoco.Renderer(model, height=img_h, width=img_w) as renderer:
        try:
            for index in range(1, args.trials + 1):
                if index > 1:
                    mujoco.mj_resetData(model, data)
                scene = WristCameraGrasp(
                    model,
                    data,
                    renderer,
                    viewer,
                    args.viewer_speed,
                    camera_name=args.camera,
                    cfg=cfg,
                    scene_name=args.scene,
                )
                if preview is not None:
                    next_frame = time.perf_counter()
                    next_sim_frame = data.time

                    def update_camera():
                        nonlocal next_frame, next_sim_frame
                        if data.time < next_sim_frame or not preview.is_running():
                            return
                        delay = next_frame - time.perf_counter()
                        if delay > 0:
                            time.sleep(delay)
                        rgb, depth = scene.capture_rgbd()
                        detection = scene.detect(rgb, depth)
                        status = "NO TARGET"
                        if detection is not None:
                            status = f"score={detection.confidence:.2f} arm xyz={detection.center_arm.round(3)}m"
                        preview.show(rgb, depth, f"Wrist D435 RGB | Depth 0.1-2m | {status}")
                        next_frame = time.perf_counter() + 0.05
                        next_sim_frame = data.time + 0.05 * args.viewer_speed

                    scene.scene.on_step = update_camera

                xy = sample_table_position(rng, center_xy=default_xy)
                if args.observe_only:
                    scene.randomize_object(xy)
                    scene.scene.move_joints(scene.scene.solve_ik(scene.observe_xyz, HOME_Q), 1.2)
                    print("Observation mode: live RGB-D; close camera window to exit.", flush=True)
                    while preview.is_running() and (viewer is None or viewer.is_running()):
                        scene.scene.advance(0.05)
                    break

                successes += int(scene.run_trial(index, xy))
                if viewer is not None:
                    viewer.sync()

            if not args.observe_only:
                print(f"\nSUMMARY: {successes}/{args.trials} perception-driven grasps succeeded.")
            if preview is not None and not args.observe_only:
                while preview.is_running() and (viewer is None or viewer.is_running()):
                    scene.scene.advance(0.05)
            if viewer is not None and preview is None:
                print("Viewer remains open; close the MuJoCo window to exit.")
                while viewer.is_running():
                    scene.scene.step(5)
                    viewer.sync()
                    time.sleep(5 * model.opt.timestep)
        finally:
            if preview is not None:
                preview.close()
            if viewer is not None:
                viewer.close()

    return 0 if args.observe_only or successes == args.trials else 1


if __name__ == "__main__":
    raise SystemExit(main())

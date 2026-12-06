"""Static cylinder grasp verification supporting modular scenes and robot_params.yaml.

Run with viewer (macOS):
    .venv/bin/mjpython run_static_grasp.py --scene home
    .venv/bin/mjpython run_static_grasp.py --scene lab

Run deterministic headless check:
    .venv/bin/python run_static_grasp.py --no-viewer --scene home
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sim_root = str(_Path(__file__).resolve().parents[1])
if _sim_root not in _sys.path:
    _sys.path.insert(0, _sim_root)


import argparse
from pathlib import Path
import time

import mujoco
import mujoco.viewer
import numpy as np

from scene_builder import DEFAULT_PARAMS_YAML, load_scene


MODEL_PATH = Path(__file__).with_name("mobile_manipulator.xml")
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
HOME_Q = np.array([-1.750700, -1.300557, 1.332773, -1.603012, -1.570796, -0.179903])
OBSERVE_XYZ = np.array([0.46, 0.0, 0.95])
PREGRASP_XYZ = np.array([0.64, 0.0, 0.91])
GRASP_XYZ = np.array([0.64, 0.0, 0.785])
LIFT_XYZ = np.array([0.64, 0.0, 0.895])


def topdown_grasp_rotation(yaw_rad: float = 0.0) -> np.ndarray:
    """Vertical 0-deg top-down grasp rotation (TCP +Z = [0, 0, -1]) with jaw yaw around world Z."""
    c, s = float(np.cos(yaw_rad)), float(np.sin(yaw_rad))
    x_axis = np.array([c, s, 0.0])
    y_axis = np.array([s, -c, 0.0])
    z_axis = np.array([0.0, 0.0, -1.0])
    return np.column_stack((x_axis, y_axis, z_axis))


class StaticGrasp:
    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        viewer=None,
        viewer_speed: float = 1.0,
        cfg: dict | None = None,
        scene_name: str = "home",
    ):
        self.model = model
        self.data = data
        self.cfg = cfg
        self.scene_name = scene_name
        self.on_step = None
        self.viewer = viewer
        self.viewer_speed = viewer_speed
        self.dt = model.opt.timestep

        self.arm_joint_ids = np.array([model.joint(n).id for n in ARM_JOINTS])
        self.arm_qpos = np.array([model.jnt_qposadr[j] for j in self.arm_joint_ids])
        self.arm_dofs = np.array([model.jnt_dofadr[j] for j in self.arm_joint_ids])
        self.arm_actuators = np.array([model.actuator(n).id for n in ARM_ACTUATORS])
        self.wheel_dofs = np.array([
            model.jnt_dofadr[model.joint(n).id]
            for n in ("left_wheel_joint", "right_wheel_joint")
        ])
        self.wheel_actuators = np.array([
            model.actuator(n).id for n in ("left_wheel_motor", "right_wheel_motor")
        ])
        self.gripper_actuator = model.actuator("fingers_actuator").id
        self.tcp_site = model.site("tcp").id
        self.object_body = model.body("static_grasp_object").id
        self.object_geom = model.geom("static_grasp_cylinder").id
        self.pad_geoms = {
            "left": {model.geom(n).id for n in ("left_pad1", "left_pad2")},
            "right": {model.geom(n).id for n in ("right_pad1", "right_pad2")},
        }

        self.arm_target = HOME_Q.copy()
        self.gripper_command = 0.0  # MJCF: 0 = open, 255 = closed
        self.sim_wall_deadline = time.perf_counter()

        model.geom("moving_target_marker").rgba[3] = 0.0
        self.data.qpos[self.arm_qpos] = HOME_Q
        self.data.ctrl[self.arm_actuators] = HOME_Q
        mujoco.mj_forward(model, data)
        self.target_rotation = topdown_grasp_rotation(0.0)

        if self.viewer is not None:
            sc = (cfg or {}).get("scenes", {}).get(scene_name, {})
            self.viewer.cam.lookat[:] = sc.get("viewer_lookat", [0.64, 0.10, 0.80])
            self.viewer.cam.distance = float(sc.get("viewer_distance", 2.65))
            self.viewer.cam.azimuth = float(sc.get("viewer_azimuth", 46.0))
            self.viewer.cam.elevation = float(sc.get("viewer_elevation", -19.0))
            self.viewer.sync()

    def step(self, count: int = 1) -> None:
        for _ in range(count):
            mujoco.mj_forward(self.model, self.data)
            self.data.qfrc_applied[self.arm_dofs] = self.data.qfrc_bias[self.arm_dofs]
            self.data.ctrl[self.arm_actuators] = self.arm_target
            self.data.ctrl[self.wheel_actuators] = np.clip(
                -12.0 * self.data.qvel[self.wheel_dofs], -35.0, 35.0
            )
            self.data.ctrl[self.gripper_actuator] = self.gripper_command
            mujoco.mj_step(self.model, self.data)
            if self.on_step is not None:
                self.on_step()

    def advance(self, duration: float, render: bool = True) -> None:
        steps = max(1, int(round(duration / self.dt)))
        for index in range(steps):
            self.step()
            if render and self.viewer is not None and index % 5 == 0:
                self.viewer.sync()
                self.sim_wall_deadline += 5 * self.dt / self.viewer_speed
                delay = self.sim_wall_deadline - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)

    def solve_ik(
        self,
        goal_xyz: np.ndarray,
        seed: np.ndarray,
        goal_rotation: np.ndarray | None = None,
    ) -> np.ndarray:
        """Solve 6-DoF damped least-squares IK on an isolated MjData scratch copy."""
        target_rot = self.target_rotation if goal_rotation is None else goal_rotation
        scratch = mujoco.MjData(self.model)
        mujoco.mj_copyData(scratch, self.model, self.data)

        q = seed.copy()
        jac_pos = np.zeros((3, self.model.nv))
        jac_rot = np.zeros((3, self.model.nv))
        quat_err = np.zeros(4)
        rot_err = np.zeros(3)
        limits = self.model.jnt_range[self.arm_joint_ids]

        for _ in range(220):
            scratch.qpos[self.arm_qpos] = q
            mujoco.mj_forward(self.model, scratch)
            current_xyz = scratch.site_xpos[self.tcp_site]
            current_rot = scratch.site_xmat[self.tcp_site].reshape(3, 3)

            pos_error = goal_xyz - current_xyz
            mujoco.mju_mat2Quat(quat_err, (target_rot @ current_rot.T).ravel())
            mujoco.mju_quat2Vel(rot_err, quat_err, 1.0)

            if np.linalg.norm(pos_error) < 1e-4 and np.linalg.norm(rot_err) < 1e-3:
                return q

            mujoco.mj_jacSite(self.model, scratch, jac_pos, jac_rot, self.tcp_site)
            jacobian = np.vstack((jac_pos[:, self.arm_dofs], jac_rot[:, self.arm_dofs]))
            damping = 0.02
            dq = jacobian.T @ np.linalg.solve(
                jacobian @ jacobian.T + damping**2 * np.eye(6),
                np.concatenate((pos_error, rot_err)),
            )
            q = np.clip(q + np.clip(dq, -0.08, 0.08), limits[:, 0] + 1e-3, limits[:, 1] - 1e-3)

        raise RuntimeError(f"IK did not converge for TCP target {goal_xyz.tolist()}")

    def move_joints(self, goal_q: np.ndarray, duration: float) -> None:
        start_q = self.data.qpos[self.arm_qpos].copy()
        steps = max(1, int(round(duration / self.dt)))
        for index in range(steps):
            phase = (index + 1) / steps
            smooth_phase = phase * phase * (3.0 - 2.0 * phase)
            self.arm_target = start_q + smooth_phase * (goal_q - start_q)
            self.step()
            if self.viewer is not None and index % 5 == 0:
                self.viewer.sync()
                self.sim_wall_deadline += 5 * self.dt / self.viewer_speed
                delay = self.sim_wall_deadline - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)

    def move_cartesian_line(
        self,
        goal_xyz: np.ndarray,
        duration: float,
        goal_rotation: np.ndarray | None = None,
    ) -> None:
        start_xyz = self.data.site_xpos[self.tcp_site].copy()
        q_seed = self.data.qpos[self.arm_qpos].copy()
        distance = float(np.linalg.norm(goal_xyz - start_xyz))
        segments = max(2, int(np.ceil(distance / 0.01)))
        segment_duration = duration / segments
        for index in range(segments):
            phase = (index + 1) / segments
            smooth_phase = phase * phase * (3.0 - 2.0 * phase)
            waypoint = start_xyz + smooth_phase * (goal_xyz - start_xyz)
            q_seed = self.solve_ik(waypoint, q_seed, goal_rotation=goal_rotation)
            self.move_joints(q_seed, segment_duration)

    def close_gripper_smoothly(self, target_cmd: float = 230.0, duration: float = 0.7) -> None:
        start_cmd = float(self.gripper_command)
        steps = max(1, int(round(duration / self.dt)))
        for index in range(steps):
            phase = (index + 1) / steps
            self.gripper_command = start_cmd + phase * (target_cmd - start_cmd)
            self.step()
            if self.viewer is not None and index % 5 == 0:
                self.viewer.sync()
                self.sim_wall_deadline += 5 * self.dt / self.viewer_speed
                delay = self.sim_wall_deadline - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)

    def contact_sides(self) -> tuple[bool, bool]:
        contacted = {"left": False, "right": False}
        for index in range(self.data.ncon):
            contact = self.data.contact[index]
            if self.object_geom not in (contact.geom1, contact.geom2):
                continue
            other_geom = contact.geom2 if contact.geom1 == self.object_geom else contact.geom1
            for side, geom_ids in self.pad_geoms.items():
                if other_geom in geom_ids:
                    contacted[side] = True
        return contacted["left"], contacted["right"]

    def run(self) -> bool:
        self.advance(0.1, render=False)
        obj_pos = self.data.body("static_grasp_object").xpos.copy()
        object_initial_z = float(obj_pos[2])
        print(f"Object starts at {obj_pos.round(3)} m")

        # Derive hover/grasp/lift targets directly from calibrated scene target pose
        pregrasp_xyz = obj_pos + np.array([0.0, 0.0, 0.120])
        grasp_xyz = obj_pos + np.array([0.0, 0.0, -0.005])
        lift_xyz = grasp_xyz + np.array([0.0, 0.0, 0.110])

        pregrasp_q = self.solve_ik(pregrasp_xyz, HOME_Q)
        grasp_q = self.solve_ik(grasp_xyz, pregrasp_q)
        lift_q = self.solve_ik(lift_xyz, grasp_q)

        print("[1/5] Open gripper and move to hover pre-grasp.")
        self.gripper_command = 0.0
        self.move_joints(pregrasp_q, 1.4)
        self.advance(0.15)
        print(f"    pre-grasp tcp={self.data.site('tcp').xpos.round(3)} m")

        print("[2/5] Descend vertically onto the stationary cylinder.")
        self.move_cartesian_line(grasp_xyz, 1.0)
        self.advance(0.15)
        print(f"    grasp tcp={self.data.site('tcp').xpos.round(3)} m")

        print("[3/5] Close gripper smoothly and verify bilateral pad contact.")
        self.close_gripper_smoothly(target_cmd=230.0, duration=0.7)
        self.advance(0.25)
        left_contact, right_contact = self.contact_sides()
        driver_pos = float(self.data.joint("right_driver_joint").qpos[0])
        print(f"    left pad contact={left_contact}, right pad contact={right_contact}")
        print(
            f"    tcp={self.data.site('tcp').xpos.round(3)} m, "
            f"object={self.data.body('static_grasp_object').xpos.round(3)} m, "
            f"driver={driver_pos:.3f} rad"
        )

        if not (left_contact and right_contact):
            print("[4/5] Grasp did not establish bilateral pad contact.")
            return False

        print("[4/5] Lift 11 cm vertically and verify sustained grasp.")
        self.move_joints(lift_q, 1.2)
        self.advance(0.5)
        object_lift = float(self.data.body("static_grasp_object").xpos[2] - object_initial_z)
        left_contact, right_contact = self.contact_sides()
        success = object_lift >= 0.08 and left_contact and right_contact
        print(f"    object lift={object_lift:.3f} m, bilateral contact={left_contact and right_contact}")
        print("[5/5] STATIC GRASP: " + ("PASS" if success else "FAIL"))
        return success


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a static MuJoCo cylinder grasp.")
    parser.add_argument("--scene", choices=("home", "lab"), default="home", help="scene template")
    parser.add_argument("--params", type=Path, default=DEFAULT_PARAMS_YAML, help="robot_params.yaml path")
    parser.add_argument("--no-viewer", action="store_true", help="run headless without opening viewer")
    args = parser.parse_args()

    model, data, cfg = load_scene(scene=args.scene, params_path=args.params)
    viewer = None if args.no_viewer else mujoco.viewer.launch_passive(model, data)
    scene = StaticGrasp(model, data, viewer, cfg=cfg, scene_name=args.scene)
    success = scene.run()

    if viewer is None:
        return 0 if success else 1

    print("MuJoCo viewer stays open. Close its window to finish.")
    try:
        while viewer.is_running():
            scene.step(5)
            viewer.sync()
            scene.sim_wall_deadline += 5 * scene.dt
            delay = scene.sim_wall_deadline - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
    finally:
        viewer.close()
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())

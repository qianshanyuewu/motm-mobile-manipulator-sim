"""Two-channel control demo supporting modular scenes and robot_params.yaml.

Run headless:
    .venv/bin/python run_demo.py --scene home

Run with interactive MuJoCo viewer (macOS):
    .venv/bin/mjpython run_demo.py --viewer --scene home
    .venv/bin/mjpython run_demo.py --viewer --scene lab
    .venv/bin/mjpython run_demo.py --viewer --scene empty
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

from scene_builder import DEFAULT_PARAMS_YAML, SCENE_FILES, load_scene


MODEL_PATH = Path(__file__).with_name("mobile_manipulator.xml")
WHEEL_RADIUS = 0.09       # Default fallback; overridden from robot_params.yaml
WHEEL_SEPARATION = 0.461  # Default fallback; overridden from robot_params.yaml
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
# Authentic lab posture matching Photo 1: forearm elevated over front deck, 2F-85 pointing down.
INITIAL_ARM_Q = np.array([-1.750700, -1.300557, 1.332773, -1.603012, -1.570796, -0.179903])


class SplitController:
    """Receive base twist, arm joint targets, and gripper commands via separate channels."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        wheel_radius: float = WHEEL_RADIUS,
        wheel_separation: float = WHEEL_SEPARATION,
    ):
        self.model = model
        self.data = data
        self.wheel_radius = float(wheel_radius)
        self.wheel_separation = float(wheel_separation)
        self.base_twist = np.zeros(2)  # [forward_mps, yaw_rps]
        self.arm_q_target = INITIAL_ARM_Q.copy()
        self.gripper_opening = 1.0
        self.arm_dofs = np.array([model.jnt_dofadr[model.joint(n).id] for n in ARM_JOINTS])
        self.arm_aids = np.array([model.actuator(n).id for n in ARM_ACTUATORS])
        self.wheel_dofs = np.array([
            model.jnt_dofadr[model.joint(n).id] for n in ("left_wheel_joint", "right_wheel_joint")
        ])
        self.wheel_aids = np.array([
            model.actuator(n).id for n in ("left_wheel_motor", "right_wheel_motor")
        ])
        self.gripper_aid = model.actuator("fingers_actuator").id

    def reset_arm_pose(self, q: np.ndarray = INITIAL_ARM_Q) -> None:
        for name, val in zip(ARM_JOINTS, q):
            self.data.joint(name).qpos = float(val)
            self.data.joint(name).qvel = 0.0
        self.arm_q_target[:] = q
        mujoco.mj_forward(self.model, self.data)

    def command_base(self, forward_mps: float, yaw_rps: float) -> None:
        self.base_twist[:] = forward_mps, yaw_rps

    def command_arm(self, joint_radians: np.ndarray) -> None:
        q = np.asarray(joint_radians, dtype=float)
        if q.shape != (6,) or not np.all(np.isfinite(q)):
            raise ValueError("Arm command must contain six finite joint angles in radians")
        self.arm_q_target[:] = q

    def command_gripper(self, opening: float) -> None:
        """Set Robotiq 2F-85 opening from 0.0 (closed) to 1.0 (open)."""
        if not np.isfinite(opening):
            raise ValueError("Gripper opening must be finite")
        self.gripper_opening = float(np.clip(opening, 0.0, 1.0))

    def update(self) -> None:
        mujoco.mj_forward(self.model, self.data)
        self.data.qfrc_applied[self.arm_dofs] = self.data.qfrc_bias[self.arm_dofs]

        v, yaw = self.base_twist
        left_speed = (v - 0.5 * self.wheel_separation * yaw) / self.wheel_radius
        right_speed = (v + 0.5 * self.wheel_separation * yaw) / self.wheel_radius
        wheel_err = np.array([left_speed, right_speed]) - self.data.qvel[self.wheel_dofs]
        self.data.ctrl[self.wheel_aids] = np.clip(10.0 * wheel_err, -35.0, 35.0)
        self.data.ctrl[self.arm_aids] = self.arm_q_target
        self.data.ctrl[self.gripper_aid] = 255.0 * (1.0 - self.gripper_opening)


def main() -> None:
    parser = argparse.ArgumentParser(description="AMB-150 + UR5 + 2F-85 two-channel demo.")
    parser.add_argument("--scene", choices=sorted(SCENE_FILES), default="home", help="scene template")
    parser.add_argument("--params", type=Path, default=DEFAULT_PARAMS_YAML, help="robot_params.yaml path")
    parser.add_argument("--viewer", action="store_true", help="open interactive MuJoCo viewer")
    parser.add_argument("--seconds", type=float, default=8.0)
    args = parser.parse_args()

    model, data, cfg = load_scene(scene=args.scene, params_path=args.params)
    ctrl = SplitController(
        model,
        data,
        wheel_radius=cfg["base"]["wheel_radius_m"],
        wheel_separation=cfg["base"]["wheel_separation_m"],
    )
    ctrl.reset_arm_pose(INITIAL_ARM_Q)

    viewer = None
    if args.viewer:
        viewer = mujoco.viewer.launch_passive(model, data)
        sc = cfg["scenes"].get(args.scene, {})
        viewer.cam.lookat[:] = sc.get("viewer_lookat", [0.55, 0.10, 0.78])
        viewer.cam.distance = float(sc.get("viewer_distance", 2.75))
        viewer.cam.azimuth = float(sc.get("viewer_azimuth", 46.0))
        viewer.cam.elevation = float(sc.get("viewer_elevation", -19.0))
        viewer.sync()

    target_mocap_id = int(model.body("moving_target").mocapid[0])
    next_report = 0.0
    try:
        while data.time < args.seconds and (viewer is None or viewer.is_running()):
            if data.time < 4.0:
                ctrl.command_base(-0.14, 0.22)
            else:
                ctrl.command_base(0.0, 0.0)
            ctrl.command_arm(INITIAL_ARM_Q)
            data.mocap_pos[target_mocap_id] = [1.10, 0.25 * np.sin(0.8 * data.time), 0.90]
            ctrl.update()
            mujoco.mj_step(model, data)

            if viewer is not None:
                viewer.sync()
                time.sleep(model.opt.timestep)
            if data.time >= next_report:
                base_xy = data.body("mobile_base").xpos[:2].copy().round(3)
                tcp_xyz = data.site("tcp").xpos.copy().round(3)
                arm_err = np.max(np.abs([
                    float(data.joint(j).qpos[0]) - q0 for j, q0 in zip(ARM_JOINTS, INITIAL_ARM_Q)
                ]))
                print(f"t={data.time:4.1f}s base_xy={base_xy} tcp={tcp_xyz} max_joint_err={arm_err:.4f} rad")
                next_report += 1.0
    finally:
        if viewer is not None:
            viewer.close()


if __name__ == "__main__":
    main()

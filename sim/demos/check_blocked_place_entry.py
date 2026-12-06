"""Regression for a blocked placement entrance in the interactive sandbox."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coordination_control import CoordinationController
from motm_qp import arm_bearing, base_pose_2d
from web_sandbox_server import InteractiveMotMSandbox, build_preset


def check_fully_blocked_lane():
    ctrl = CoordinationController()
    x, y = np.meshgrid(np.arange(-0.6, 0.65, 0.1), np.arange(0.6, 1.85, 0.1))
    goal = np.array([0., 0.92])
    command, _ = ctrl.compute(
        phase="TRANSIT_AVOID", step=0, odom=(0., -0.5, np.pi / 2),
        tcp=np.array([0.4, -0.5, 1.0]), goal=goal, pick=np.array([0.6, -0.45]),
        place=np.array([0.6, 1.20]), obs_xy=np.column_stack((x.ravel(), y.ravel())),
        speed=0.28, enable_avoidance=True, place_standoff=np.array([0., 1.2]),
        place_tangent=np.array([0., 1.]),
    )
    assert ctrl.search_state == "no_path" and command.v_pref == command.omega_pref == 0
    assert not ctrl.reached_place_entry(goal, goal)


def check_double_box():
    sandbox = InteractiveMotMSandbox()
    try:
        sandbox.scene_cfg = build_preset("double_box")
        sandbox._reset_episode(auto_start=True)
        saw_alternate = saw_alignment = False
        carry_start = None
        settled_angles = []
        while not sandbox.finished:
            carrying = sandbox.phase == "TRANSIT_AVOID"
            sandbox._step_control()
            saw_alternate |= sandbox.coordination.alternate_entry is not None
            saw_alignment |= sandbox.coordination.aligning_entry
            if carrying:
                if carry_start is None:
                    carry_start = sandbox.data.time
                # The robot picks from its side, then moves into the carry envelope.
                if sandbox.data.time - carry_start >= 2.0:
                    _, _, yaw = base_pose_2d(sandbox.model, sandbox.data, sandbox.base_body_id)
                    offset = sandbox.data.site_xpos[sandbox.tcp_site_id, :2] - sandbox.data.site_xpos[sandbox.arm_frame_id, :2]
                    angle = arm_bearing(offset, yaw)
                    assert angle is not None
                    settled_angles.append(abs(angle))
        assert saw_alternate and saw_alignment
        assert settled_angles and max(settled_angles) <= sandbox.qp_cfg.carry_heading_limit_rad
        assert sandbox.audit_result["success"], sandbox.audit_result
        print("PASS double_box", sandbox.audit_result)
    finally:
        sandbox.close()


if __name__ == "__main__":
    check_fully_blocked_lane()
    check_double_box()

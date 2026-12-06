"""Verification suite for Phase 1 shared Layer-0/Layer-1 cores (UR5 IK, D435 Stereo, Actuation)."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import time

import mujoco
import numpy as np

SIM_DIR = Path(__file__).resolve().parent.parent
if str(SIM_DIR) not in sys.path:
    sys.path.insert(0, str(SIM_DIR))

from core import (
    D435StereoCamera,
    GripperClosureMonitor,
    PredictiveDelayedBaseActuator,
    UR5Kinematics,
    WeightedPositionFilter,
    robot_fk_self_mask,
    ur5_fk_wrist3,
)
from scene_builder import load_scene


def test_depth_planes(model: mujoco.MjModel) -> None:
    near = float(model.vis.map.znear * model.stat.extent)
    far = float(model.vis.map.zfar * model.stat.extent)
    assert 0.02 < near < 0.10, f"Unexpected near plane: {near:.4f} m"
    assert 8.0 < far < 25.0, f"Unexpected far plane: {far:.4f} m"
    print(f"[PASS] Depth clipping calibrated: near={near*1000:.1f} mm, far={far:.2f} m (ratio={far/near:.0f}x)")


def test_ur5_fk_and_8branch_ik(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    kin = UR5Kinematics(model)
    rng = np.random.default_rng(2026)

    max_fk_pos_err = 0.0
    max_fk_rot_err = 0.0
    max_ik_pos_err = 0.0
    total_branches = 0
    recovered = 0
    n_trials = 50

    t0 = time.perf_counter()
    for _ in range(n_trials):
        bx, by, yaw = rng.uniform([-0.5, -0.5, -math.pi], [0.5, 0.5, math.pi])
        q = rng.uniform([-2.8, -2.5, 0.25, -2.5, -2.5, -2.8], [2.8, -0.3, 2.5, 0.5, 2.5, 2.8])
        kin.set_base_pose_2d(data, bx, by, yaw)
        data.qpos[kin.arm_qpos] = q
        mujoco.mj_kinematics(model, data)

        # 1. Exact analytical FK vs MuJoCo wrist_3_link
        T_w_b = kin.T_world_base_inertia(data)
        T_w_w3_mj = np.eye(4)
        T_w_w3_mj[:3, :3] = data.body("wrist_3_link").xmat.reshape(3, 3)
        T_w_w3_mj[:3, 3] = data.body("wrist_3_link").xpos
        T_w_w3_ana = T_w_b @ ur5_fk_wrist3(q)

        max_fk_pos_err = max(max_fk_pos_err, float(np.linalg.norm(T_w_w3_ana[:3, 3] - T_w_w3_mj[:3, 3])))
        max_fk_rot_err = max(max_fk_rot_err, float(np.linalg.norm(T_w_w3_ana[:3, :3] - T_w_w3_mj[:3, :3])))

        # 2. Exact 8-branch IK for world TCP pose
        T_w_tcp = np.eye(4)
        T_w_tcp[:3, :3] = data.site("tcp").xmat.reshape(3, 3)
        T_w_tcp[:3, 3] = data.site("tcp").xpos

        sols = kin.solve_ik_tcp_world(data, T_w_tcp, q_ref=q)
        total_branches += len(sols)
        assert len(sols) >= 2, f"Expected multiple IK branches, got {len(sols)}"

        # Verify every returned branch hits T_w_tcp in MuJoCo!
        best_q_dist = math.inf
        for qs in sols:
            data.qpos[kin.arm_qpos] = qs
            mujoco.mj_kinematics(model, data)
            err_p = float(np.linalg.norm(data.site("tcp").xpos - T_w_tcp[:3, 3]))
            max_ik_pos_err = max(max_ik_pos_err, err_p)
            best_q_dist = min(best_q_dist, float(np.max(np.abs(qs - q))))
        if best_q_dist < 1e-3:
            recovered += 1

    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / n_trials
    assert max_fk_pos_err < 1e-5, f"FK pos err too large: {max_fk_pos_err}"
    assert max_fk_rot_err < 1e-5, f"FK rot err too large: {max_fk_rot_err}"
    assert max_ik_pos_err < 1e-4, f"IK pos err too large: {max_ik_pos_err}"
    assert recovered == n_trials, f"Recovered {recovered}/{n_trials} original branches"
    print(
        f"[PASS] UR5 Analytical FK/8-Branch IK ({n_trials} random poses): "
        f"FK err={max_fk_pos_err*1e6:.2f} um, IK err={max_ik_pos_err*1e6:.2f} um, "
        f"avg branches={total_branches/n_trials:.1f}, {elapsed_ms:.2f} ms/solve"
    )

    # 3. Verify 3D control-point Jacobian via finite differences
    q0 = np.array([-2.2, -1.4, 1.5, -1.6, -1.57, 0.2])
    kin.set_base_pose_2d(data, 0.0, 0.0, 0.5)
    data.qpos[kin.arm_qpos] = q0
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    pts = kin.control_points_3d(data)
    assert len(pts) == 3
    eps = 1e-5
    for name, p0, bid, _ in pts:
        J = kin.whole_body_point_jacobian(data, p0, bid)
        for j in range(6):
            data.qpos[kin.arm_qpos[j]] = q0[j] + eps
            mujoco.mj_kinematics(model, data)
            if name == "elbow":
                p1 = data.body("forearm_link").xpos.copy()
            elif name == "wrist_d435":
                wb = data.body("wrist_rgbd_mount")
                p1 = wb.xpos + wb.xmat.reshape(3, 3) @ np.array([0.0, 0.011, 0.084])
            else:
                p1 = data.site("tcp").xpos.copy()
            fd = (p1 - p0) / eps
            err = float(np.linalg.norm(fd - J[:, 2 + j]))
            assert err < 1e-3, f"Jacobian mismatch on {name} joint {j}: err={err}"
            data.qpos[kin.arm_qpos[j]] = q0[j]
    print("[PASS] 3D Multi-Point Jacobians (elbow, wrist_d435, tcp) match finite-diff (< 1e-3)")


def test_d435_stereo_and_fk_self_mask(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    kin = UR5Kinematics(model)
    kin.set_base_pose_2d(data, -0.04, -0.50, 0.5 * math.pi)
    q_arm = np.array([-2.85, -1.45, 1.65, -1.50, -1.57, 0.0])
    data.qpos[kin.arm_qpos] = q_arm
    mujoco.mj_forward(model, data)

    # 1. D435 50 mm Stereo IR visibility render (848x480)
    with D435StereoCamera(model, width=848, height=480) as cam:
        obs = cam.observe(data, add_noise=False)
        assert obs.rgb.shape == (480, 848, 3)
        assert obs.depth_stereo.shape == (480, 848)
        n_minz = int(np.count_nonzero(obs.min_z_valid_mask))
        n_stereo = int(np.count_nonzero(obs.valid_stereo_mask))
        n_occ = int(np.count_nonzero(obs.stereo_occluded_mask))
        assert n_stereo > 50000, f"Too few valid stereo pixels: {n_stereo}"
        assert n_occ > 0, "Expected non-zero baseline occlusion pixels at depth edges"

        dummy_target = np.zeros((480, 848), dtype=bool)
        dummy_target[200:280, 380:460] = True
        crop = cam.build_crop_tensor(obs.depth_stereo, obs.valid_stereo_mask, dummy_target)
        assert crop.shape == (3, 96, 96) and crop.dtype == np.float32
        print(
            f"[PASS] D435 848x480 50mm Stereo IR: minZ_valid={n_minz}, "
            f"stereo_valid={n_stereo}, baseline_occluded={n_occ}, crop={crop.shape}"
        )

    # 2. Exact FK self-masking vs old 0.92 m cylinder
    fk_data = mujoco.MjData(model)
    elbow = data.body("forearm_link").xpos.copy()
    # Point 0: on elbow (should be masked); Point 1: obstacle 22 cm away at z=0.95 (must NOT be masked!)
    obs_near = np.array([-0.04 - 0.55, -0.50, 0.95])
    test_pts = np.vstack((elbow, obs_near))
    mask = robot_fk_self_mask(test_pts, model, fk_data, (-0.04, -0.50, 0.5 * math.pi), q_arm)
    assert bool(mask[0]) is True, "Elbow point should be masked as robot"
    assert bool(mask[1]) is False, "Nearby external obstacle 0.55m away at z=0.95 must NOT be erased!"
    print("[PASS] FK Link Capsule Self-Masking: masks arm links while preserving nearby elevated obstacles")

    # 3. WeightedPositionFilter
    wf = WeightedPositionFilter()
    wf.update(np.array([1.0, 2.0, 0.74]), meas_std_m=0.03)
    est = wf.update(np.array([1.03, 2.02, 0.735]), meas_std_m=0.005)
    assert np.linalg.norm(est - np.array([1.03, 2.02, 0.735])) < 0.002
    print("[PASS] WeightedPositionFilter prioritizes near wrist measurement over noisy far view")


def test_delay_predictor_and_gripper(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    dt = 0.02
    act = PredictiveDelayedBaseActuator(control_dt=dt, latency_ms=100.0, tau_s=0.06)
    cmds = [np.array([0.30, 0.40]), np.array([0.35, 0.25]), np.array([0.20, -0.10]), np.array([0.10, -0.30]), np.array([0.0, -0.40])]
    for c in cmds:
        act.step(c)

    # Predict 5 steps ahead from (0, 0, 0)
    px, py, pyaw, pvel = act.predict_pose_2d(0.0, 0.0, 0.0)

    # Now actually roll forward those 5 queued steps by feeding zeros (which enter the back of the queue)
    x, y, yaw = 0.0, 0.0, 0.0
    for _ in range(act.delay_steps):
        v, w = act.step([0.0, 0.0])
        yaw_mid = yaw + 0.5 * w * dt
        x += v * math.cos(yaw_mid) * dt
        y += v * math.sin(yaw_mid) * dt
        yaw += w * dt
    yaw = float((yaw + math.pi) % (2.0 * math.pi) - math.pi)

    err = math.hypot(px - x, py - y) + abs(pyaw - yaw)
    assert err < 1e-9, f"Delay predictor mismatch: {err}"
    print(f"[PASS] PredictiveDelayedBaseActuator 100ms rollout exact match (err={err:.2e})")

    mon = GripperClosureMonitor(model)
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)
    st = mon.evaluate(data, closing_commanded=False)
    assert not st.closed_empty and not st.bilateral_contact
    print(f"[PASS] GripperClosureMonitor initialized cleanly (driver={st.driver_rad:.3f} rad)")


def main() -> None:
    model, data, _ = load_scene(scene="pick_place")
    test_depth_planes(model)
    test_ur5_fk_and_8branch_ik(model, data)
    test_d435_stereo_and_fk_self_mask(model, data)
    test_delay_predictor_and_gripper(model, data)
    print("\nALL PHASE 1 SHARED CORE CHECKS PASSED!")


if __name__ == "__main__":
    main()

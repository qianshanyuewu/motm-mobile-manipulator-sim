"""Comprehensive regression suite:
1. Scratch-state isolation, IK rejection, arm & D435-bracket collision checks, candidate drawing, wrist_2 mount.
2. Modular asset compilation (standalone robot_model.xml + home/lab/empty scenes).
3. Live parameter linkage from robot_params.yaml overrides (cabinet height, arm offset, coupling length, mount_link).
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sim_root = str(_Path(__file__).resolve().parents[1])
if _sim_root not in _sys.path:
    _sys.path.insert(0, _sim_root)


from contextlib import nullcontext
from pathlib import Path

import mujoco
import numpy as np

from grasp_candidates import Candidate, CandidatePlanner, draw_candidates
from run_static_grasp import HOME_Q, OBSERVE_XYZ, StaticGrasp
from scene_builder import DEFAULT_ROBOT_XML, SCENE_FILES, load_scene


def test_grasp_preview_and_colliders() -> None:
    m, d, cfg = load_scene(scene="home")
    s = StaticGrasp(m, d, cfg=cfg, scene_name="home")
    s.move_joints(s.solve_ik(OBSERVE_XYZ, HOME_Q), 1.2)

    p = CandidatePlanner(m, s)
    mujoco.mj_copyData(p.scratch, m, d)
    saved = d.qpos.copy()
    R = d.site_xmat[s.tcp_site].reshape(3, 3).copy()
    seed = d.qpos[s.arm_qpos].copy()

    # 1. Unreachable IK rejected without mutating live MjData
    assert p.ik(np.array([10.0, 10.0, 10.0]), R, seed) is None
    assert np.array_equal(saved, d.qpos)
    assert p.ik(d.site_xpos[s.tcp_site], R, seed) is not None

    # 2. Free-pose robot is self-collision free
    assert p.collision(seed) is None

    # 3. Obstacle colliding with wrist_3_link is detected
    obj_q = m.jnt_qposadr[m.joint("static_grasp_object_free").id]
    p.scratch.qpos[obj_q : obj_q + 3] = d.body("wrist_3_link").xpos
    assert p.collision(seed) is not None

    # 4. Obstacle colliding with the cantilevered D435 camera housing triggers camera-mount collision
    cam_tip = d.geom("rgbd_housing_col").xpos + np.array([0.05, 0.0, 0.0])
    p.scratch.qpos[obj_q : obj_q + 3] = cam_tip
    hit_cam = p.collision(seed)
    assert hit_cam is not None and "rgbd_" in hit_cam, f"Expected camera bracket collision, got {hit_cam}"

    # 5. Candidate wireframe and path drawing
    class DummyViewer:
        user_scn = mujoco.MjvScene(m, maxgeom=100)

        def lock(self):
            return nullcontext()

    v = DummyViewer()
    c = Candidate(
        np.array([0.64, 0.0, 0.79]),
        R,
        0.06,
        "screened",
        path=[np.array([0.64, 0.0, 0.91]), np.array([0.64, 0.0, 0.79])],
    )
    draw_candidates(v, [c])
    assert v.user_scn.ngeom == 4

    # 6. Camera mount clamped onto wrist_2_link distal collar + stereo IR baseline verified
    mount = m.body("wrist_rgbd_mount").id
    assert m.body_parentid[mount] == m.body("wrist_2_link").id
    assert 0.025 <= m.body_pos[mount, 1] <= 0.048
    ir_dist = float(np.linalg.norm(d.camera("d435_ir_right").xpos - d.camera("d435_ir_left").xpos))
    assert abs(ir_dist - float(cfg["wrist_camera"]["stereo_baseline_m"])) < 1e-5


def test_modular_scenes_and_parameter_linkage() -> None:
    # 1. Pure robot_model.xml compiles standalone without any scene clutter
    m_pure = mujoco.MjModel.from_xml_path(str(DEFAULT_ROBOT_XML))
    assert m_pure.body("mobile_base").id > 0

    # 2. All scene templates compile cleanly
    for sc_name in sorted(SCENE_FILES):
        m_sc, d_sc, _ = load_scene(scene=sc_name)
        mujoco.mj_forward(m_sc, d_sc)

    # 3. Real-hardware parameter overrides propagate with exact millimeter precision
    m_base, d_base, _ = load_scene(scene="lab")
    mujoco.mj_forward(m_base, d_base)
    base_arm_x = float(d_base.site("arm_frame").xpos[0])
    base_arm_z = float(d_base.site("arm_frame").xpos[2])
    base_flange_tcp = float(np.linalg.norm(d_base.site("tcp").xpos - d_base.site("flange").xpos))

    m_mod, d_mod, _ = load_scene(
        scene="lab",
        overrides={
            "cabinet": {"top_height_world_m": 0.700},
            "arm_mount": {"offset_x_m": -0.200},
            "gripper": {"coupling_length_m": 0.064},
            "wrist_camera": {"mount_link": "wrist_3_link", "fovy_deg": 62.0},
        },
    )
    mujoco.mj_forward(m_mod, d_mod)
    mod_arm_x = float(d_mod.site("arm_frame").xpos[0])
    mod_arm_z = float(d_mod.site("arm_frame").xpos[2])
    mod_flange_tcp = float(np.linalg.norm(d_mod.site("tcp").xpos - d_mod.site("flange").xpos))

    assert abs((mod_arm_z - base_arm_z) - (-0.040)) < 1e-5, f"Cabinet height delta mismatch: {mod_arm_z - base_arm_z}"
    assert abs((mod_arm_x - base_arm_x) - (-0.050)) < 1e-5, f"Arm offset_x delta mismatch: {mod_arm_x - base_arm_x}"
    assert abs((mod_flange_tcp - base_flange_tcp) - 0.020) < 1e-5, f"Coupling delta mismatch: {mod_flange_tcp - base_flange_tcp}"
    assert m_mod.body_parentid[m_mod.body("wrist_rgbd_mount").id] == m_mod.body("wrist_3_link").id
    assert abs(float(m_mod.camera("realsense_d435i").fovy[0]) - 62.0) < 1e-4


def main() -> None:
    test_grasp_preview_and_colliders()
    test_modular_scenes_and_parameter_linkage()
    print(
        "PASS: grasp preview, D435 bracket collision, 50mm stereo IR baseline, standalone robot_model.xml, "
        "all 3 scenes (home/lab/empty), and exact YAML parameter linkage verified."
    )


if __name__ == "__main__":
    main()

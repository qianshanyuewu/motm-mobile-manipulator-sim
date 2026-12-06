"""Point-cloud grasp hypotheses + scratch-state IK/collision screening.

Includes full collision screening across UR5 links, wrist_2 collar D435 bracket,
black Robotiq coupling, and 2F-85 fingers without mutating live simulation state.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import mujoco
import numpy as np


@dataclass
class Candidate:
    position: np.ndarray
    rotation: np.ndarray
    width: float
    status: str = "pending"
    reason: str = ""
    path: list = field(default_factory=list)

    def record(self) -> dict:
        return {
            "position_world_m": self.position.tolist(),
            "rotation_world": self.rotation.tolist(),
            "width_m": self.width,
            "status": self.status,
            "reason": self.reason,
            "path_samples": len(self.path),
        }


class CandidatePlanner:
    def __init__(self, model: mujoco.MjModel, scene):
        self.model = model
        self.scene = scene
        self.scratch = mujoco.MjData(model)
        self.arm_bodies = set()
        shoulder_id = model.body("shoulder_link").id
        for body in range(model.nbody):
            ancestor = body
            while ancestor:
                if ancestor == shoulder_id:
                    self.arm_bodies.add(body)
                    break
                ancestor = model.body_parentid[ancestor]

    def ik(self, point: np.ndarray, rotation: np.ndarray, seed: np.ndarray) -> np.ndarray | None:
        d, m, s = self.scratch, self.model, self.scene
        q = seed.copy()
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        quat, re = np.zeros(4), np.zeros(3)
        limits = m.jnt_range[s.arm_joint_ids]

        for _ in range(160):
            d.qpos[s.arm_qpos] = q
            mujoco.mj_forward(m, d)
            current = d.site_xmat[s.tcp_site].reshape(3, 3)
            pe = point - d.site_xpos[s.tcp_site]
            mujoco.mju_mat2Quat(quat, (rotation @ current.T).ravel())
            mujoco.mju_quat2Vel(re, quat, 1.0)
            if np.linalg.norm(pe) < 0.001 and np.linalg.norm(re) < 0.015:
                return q
            mujoco.mj_jacSite(m, d, jp, jr, s.tcp_site)
            J = np.vstack((jp[:, s.arm_dofs], jr[:, s.arm_dofs]))
            dq = J.T @ np.linalg.solve(J @ J.T + 0.025**2 * np.eye(6), np.r_[pe, re])
            q = np.clip(q + np.clip(dq, -0.08, 0.08), limits[:, 0] + 0.001, limits[:, 1] - 0.001)
        return None

    def collision(self, q: np.ndarray, ignore_object: bool = False) -> str | None:
        self.scratch.qpos[self.scene.arm_qpos] = q
        mujoco.mj_forward(self.model, self.scratch)
        for index in range(self.scratch.ncon):
            contact = self.scratch.contact[index]
            if contact.dist >= -0.0005:
                continue
            a, b = int(contact.geom1), int(contact.geom2)
            if ignore_object and self.scene.object_geom in (a, b):
                continue
            if self.model.geom_bodyid[a] in self.arm_bodies or self.model.geom_bodyid[b] in self.arm_bodies:
                return f"{self.model.geom(a).name}/{self.model.geom(b).name}"
        return None

    def plan(self, rgbd_scene, data: mujoco.MjData, instance, depth: np.ndarray) -> list[Candidate]:
        mujoco.mj_copyData(self.scratch, self.model, data)
        import cv2

        inner = cv2.erode(instance.mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        mask = inner & np.isfinite(depth) & (depth > 0.05) & (depth < 3.0)
        rows, cols = np.where(mask)
        if len(rows) < 80:
            return []
        z = depth[mask].astype(float)
        med = np.median(z)
        good = np.abs(z - med) < max(0.02, 4.0 * np.median(np.abs(z - med)))
        rows, cols, z = rows[good], cols[good], z[good]
        pc = np.column_stack((
            (cols - rgbd_scene.cx) * z / rgbd_scene.fx,
            (rgbd_scene.cy - rows) * z / rgbd_scene.fy,
            -z,
        ))
        camera = rgbd_scene.camera_id
        points = data.cam_xpos[camera] + pc @ data.cam_xmat[camera].reshape(3, 3).T
        points = points[:: max(1, len(points) // 1500)]
        center = np.median(points, axis=0)
        z_top = float(np.percentile(points[:, 2], 98.0))

        # Generate 9 top-down grasp hypotheses: 3 jaw yaw angles x 3 descent depths
        base_yaw = float(np.arctan2(center[1], center[0] + 0.15))
        candidates = []
        seed = data.qpos[self.scene.arm_qpos].copy()
        approach = np.array([0.0, 0.0, -1.0])
        for angle in [-30, 0, 30]:
            yaw = base_yaw + np.deg2rad(angle)
            c_yaw, s_yaw = float(np.cos(yaw)), float(np.sin(yaw))
            rotation = np.column_stack(([c_yaw, s_yaw, 0.0], [s_yaw, -c_yaw, 0.0], approach))
            closing = rotation[:, 1]
            projections = (points - center) @ closing
            width = float(np.percentile(projections, 98) - np.percentile(projections, 2) + 0.012)
            for depth_drop in [0.025, 0.045, 0.060]:
                grasp_pos = np.array([center[0], center[1], z_top - depth_drop])
                c = Candidate(grasp_pos, rotation, width)
                candidates.append(c)
                if width > 0.085 or width < 0.012:
                    c.status, c.reason = "rejected", "width outside 2F-85 range"
                    continue
                pre = grasp_pos - 0.11 * approach
                q = self.ik(pre, rotation, seed)
                if q is None:
                    c.status, c.reason = "rejected", "pregrasp IK failed"
                    continue
                failed = None
                count = max(2, int(np.ceil(np.max(np.abs(q - seed)) / 0.04)) + 1)
                for alpha in np.linspace(0, 1, count):
                    transit = seed + (q - seed) * alpha
                    hit = self.collision(transit)
                    if hit:
                        failed = "transit collision: " + hit
                        break
                    c.path.append(self.scratch.site_xpos[self.scene.tcp_site].copy())
                if failed is None:
                    for alpha in np.linspace(0, 1, 21):
                        q = self.ik(pre + alpha * 0.11 * approach, rotation, q)
                        if q is None:
                            failed = "approach IK failed"
                            break
                        hit = self.collision(q)
                        if hit:
                            failed = "approach collision: " + hit
                            break
                        c.path.append(self.scratch.site_xpos[self.scene.tcp_site].copy())
                c.status = "rejected" if failed else "screened"
                c.reason = failed or "IK + sampled open-gripper path clear; unseen geometry unverified"
        return candidates


def draw_candidates(viewer, candidates: list[Candidate]) -> None:
    def line(a, b, color, radius=0.002):
        scn = viewer.user_scn
        if scn.ngeom >= scn.maxgeom:
            return
        g = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(
            g,
            mujoco.mjtGeom.mjGEOM_CAPSULE,
            np.zeros(3),
            np.zeros(3),
            np.eye(3).ravel(),
            np.array(color, dtype=np.float32),
        )
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, radius, a, b)
        scn.ngeom += 1

    with viewer.lock():
        viewer.user_scn.ngeom = 0
        for c in candidates:
            color = [0.1, 1.0, 0.25, 0.65] if c.status == "screened" else [1.0, 0.15, 0.1, 0.35]
            side, forward = c.rotation[:, 1], c.rotation[:, 2]
            width = min(c.width, 0.10)
            left, right = c.position - side * width / 2, c.position + side * width / 2
            line(left - forward * 0.045, right - forward * 0.045, color)
            line(left - forward * 0.045, left + forward * 0.025, color)
            line(right - forward * 0.045, right + forward * 0.025, color)
        selected = next((c for c in candidates if c.status == "screened"), None)
        if selected:
            for a, b in zip(selected.path[:-1], selected.path[1:]):
                line(a, b, [0.1, 0.8, 1.0, 1.0], 0.0015)

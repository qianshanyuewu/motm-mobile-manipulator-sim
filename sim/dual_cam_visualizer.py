"""Unified 3rd-Person AR Perception + Chinese Executive Dual-Camera Architecture Visualizer.

Renders a 1600x860 presentation-grade real-time dashboard using Pillow + macOS CJK typography:
- Left-top (960x540): 3D MuJoCo overview with frosted-glass Chinese header bar
- Left-bottom (960x320):
    * Unified CAM 1 (496x304): External Third-Person RGB-D view with live 3D ground-plane AR
      projection (obstacle footprint contours, glowing cyan S-curve trail, safety ring + heading
      arrow, active bypass waypoint diamond, and clean Chinese detection boxes)
    * CAM 2 (254x304): Wrist Eye-in-Hand RealSense D435 (FK pose + active gaze tilt badge)
    * Telemetry (186x304): Dual smooth area sparklines for base speed v(t) and min obstacle distance
- Right (640x860): Clean, modern Chinese+English 4-tier architecture flow diagram with rounded
  cards, pill badges, aligned metrics, 7-stage progress stepper, and Chinese event timeline.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import os
from pathlib import Path

import cv2
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont


# Modern Dark Slate-Navy Palette (RGB for Pillow; helper converts for OpenCV where needed)
C_BG = (13, 17, 23)
C_CARD = (22, 27, 34)
C_CARD_HDR = (29, 36, 46)
C_BORDER = (46, 56, 70)
C_TEXT = (240, 244, 248)
C_MUTED = (148, 163, 184)
C_DIM = (95, 110, 128)

C_CYAN = (56, 189, 248)
C_GREEN = (52, 211, 153)
C_AMBER = (251, 191, 36)
C_ORANGE = (251, 146, 60)
C_RED = (248, 113, 113)
C_VIOLET = (167, 139, 250)


def _bgr(rgb: tuple[int, int, int]) -> tuple[int, int, int]:
    return (rgb[2], rgb[1], rgb[0])


def _load_cjk_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/System/Library/Fonts/STHeiti Medium.ttc",
            "/System/Library/Fonts/Hiragino Sans GB.ttc",
            "/Library/Fonts/Arial Unicode.ttf",
        ]
        if bold
        else [
            "/System/Library/Fonts/Hiragino Sans GB.ttc",
            "/System/Library/Fonts/STHeiti Medium.ttc",
            "/Library/Fonts/Arial Unicode.ttf",
        ]
    )
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


PHASE_CN = {
    "DISCOVER": "1 · 全局发现目标",
    "APPROACH_PICK": "2 · 接近取物桌",
    "FINAL_PICK": "3 · 精定位抓取",
    "CLOSING_PICK": "4 · 闭合夹爪",
    "LIFT_PICK": "4 · 平稳抬升",
    "TRANSIT_AVOID": "5 · 通道绕障搬运",
    "APPROACH_PLACE": "6 · 接近放置区",
    "FINAL_PLACE": "7 · 居中下探放置",
    "RELEASE_PLACE": "7 · 轻触释爪",
    "RETREAT_DONE": "7 · 抬腕撤离完成",
    "DONE": "任务完成",
}


@dataclass
class DualCamSnapshot:
    time_s: float
    phase: str
    base_x: float
    base_y: float
    base_yaw: float
    base_v: float
    base_omega: float
    base_v_pref: float
    base_latency_ms: float
    avoiding_obstacle: bool
    nearest_obs_dist: float
    obstacle_xy: np.ndarray
    pick_est: np.ndarray | None
    place_est: np.ndarray | None
    goal_xy: np.ndarray | None
    xy_err_m: float
    manipulability: float
    slack_norm: float
    damper_active: bool
    gripper_closed: bool
    bilateral_contact: bool
    obstacle_collisions: int
    ext_rgb: np.ndarray | None
    ext_pick_bbox: tuple[int, int, int, int] | None
    ext_place_bbox: tuple[int, int, int, int] | None
    ext_obs_bbox: tuple[int, int, int, int] | None
    ext_updates: int
    wrist_rgb: np.ndarray | None
    wrist_detected: bool
    wrist_depth_m: float
    wrist_updates: int
    kf_blind_steps: int
    bev_bgr: np.ndarray | None = None
    bev_obs_mask: np.ndarray | None = None
    active_waypoint: np.ndarray | None = None
    wrist_pitch_deg: float = 0.0
    search_state: str = "idle"
    tcp_damper_active: bool = False


class DualCamFlowVisualizer:
    """Presentation-grade Chinese+English Dual-Camera AR + Architecture Flow Dashboard."""

    def __init__(
        self,
        model: mujoco.MjModel,
        record_path: Path | None = None,
        show_window: bool = False,
        fps: float = 25.0,
        ext_cam_name: str = "third_person_rgbd",
        ext_cam_w: int = 480,
        ext_cam_h: int = 360,
    ):
        self.model = model
        self.show_window = show_window
        self.width = 1600
        self.height = 860

        self.main_renderer = mujoco.Renderer(model, height=540, width=960)
        self.writer = None
        if record_path is not None:
            record_path.parent.mkdir(parents=True, exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self.writer = cv2.VideoWriter(str(record_path), fourcc, fps, (self.width, self.height))

        # Fixed calibrated external camera parameters for exact 3D ground-plane AR overlay on CAM 1
        self.ext_cam_id = model.camera(ext_cam_name).id
        self.ext_cam_w = int(ext_cam_w)
        self.ext_cam_h = int(ext_cam_h)
        fovy_rad = math.radians(float(model.cam_fovy[self.ext_cam_id]))
        self.ext_fy = self.ext_cam_h / (2.0 * math.tan(0.5 * fovy_rad))
        self.ext_fx = self.ext_fy
        self.ext_cx = (self.ext_cam_w - 1.0) / 2.0
        self.ext_cy = (self.ext_cam_h - 1.0) / 2.0
        tmp = mujoco.MjData(model)
        mujoco.mj_forward(model, tmp)
        self.ext_p_cam = tmp.cam_xpos[self.ext_cam_id].copy()
        self.ext_R_cam = tmp.cam_xmat[self.ext_cam_id].reshape(3, 3).copy()

        # Preload crisp CJK fonts
        self.f_h1 = _load_cjk_font(19, bold=True)
        self.f_h2 = _load_cjk_font(15, bold=True)
        self.f_card = _load_cjk_font(14, bold=True)
        self.f_badge = _load_cjk_font(11, bold=True)
        self.f_body = _load_cjk_font(13, bold=False)
        self.f_small = _load_cjk_font(12, bold=False)
        self.f_tiny = _load_cjk_font(11, bold=False)
        self.f_big_num = _load_cjk_font(18, bold=True)

        self.traj_xy: deque[tuple[float, float]] = deque(maxlen=600)
        self.hist_v: deque[float] = deque(maxlen=180)
        self.hist_dobs: deque[float] = deque(maxlen=180)
        self.events: deque[str] = deque(maxlen=4)
        self._last_phase: str | None = None
        self._last_avoid = False
        self._last_d435_lock = False

    def reset(self) -> None:
        self.traj_xy.clear()
        self.hist_v.clear()
        self.hist_dobs.clear()
        self.events.clear()
        self._last_phase = None
        self._last_avoid = False
        self._last_d435_lock = False

    def close(self) -> None:
        if self.writer is not None:
            self.writer.release()
            self.writer = None
        self.main_renderer.close()
        if self.show_window:
            try:
                cv2.destroyWindow("Dual-Camera On-The-Move Pick-Avoid-Place")
            except Exception:
                pass

    def _log_events(self, s: DualCamSnapshot) -> None:
        if s.phase != self._last_phase:
            cn = PHASE_CN.get(s.phase, s.phase)
            self.events.append(f"t={s.time_s:4.2f}s  切换阶段 → {cn}  (v={s.base_v:.2f}m/s)")
            self._last_phase = s.phase
        if s.search_state == "idle" and s.avoiding_obstacle and not self._last_avoid:
            self.events.append(f"t={s.time_s:4.2f}s  第三方点云 → 触发纸箱 S 弯绕障 (d={s.nearest_obs_dist:.2f}m)")
        self._last_avoid = s.avoiding_obstacle
        if s.wrist_detected and not self._last_d435_lock and s.phase in ("APPROACH_PICK", "FINAL_PICK"):
            self.events.append(f"t={s.time_s:4.2f}s  腕部 D435 → 锁定取物杯 (测距 {s.wrist_depth_m*100:.0f}cm)")
        self._last_d435_lock = s.wrist_detected

    def _project_to_ext_cam(self, pts_w: np.ndarray, dst_w: int, dst_h: int) -> np.ndarray:
        """Project 3D world points [N, 3] into resized CAM 1 pixel coordinates [M, 2]."""
        pts_w = np.atleast_2d(np.asarray(pts_w, dtype=float))
        pts_cam = (pts_w - self.ext_p_cam) @ self.ext_R_cam
        z_neg = -pts_cam[:, 2]
        valid = z_neg > 0.15
        if not np.any(valid):
            return np.empty((0, 2), dtype=np.int32)
        sx = dst_w / float(self.ext_cam_w)
        sy = dst_h / float(self.ext_cam_h)
        u = (self.ext_cx + self.ext_fx * (pts_cam[valid, 0] / z_neg[valid])) * sx
        v = (self.ext_cy - self.ext_fy * (pts_cam[valid, 1] / z_neg[valid])) * sy
        return np.column_stack((np.round(u), np.round(v))).astype(np.int32)

    def _render_unified_ext_ar(self, s: DualCamSnapshot, dst_w: int, dst_h: int) -> np.ndarray:
        """Combine CAM 1 RGB-D + 2D BEV map into a unified 3D ground-plane AR projection view."""
        if s.ext_rgb is None:
            return np.full((dst_h, dst_w, 3), _bgr(C_CARD), dtype=np.uint8)

        img = cv2.resize(cv2.cvtColor(s.ext_rgb, cv2.COLOR_RGB2BGR), (dst_w, dst_h), interpolation=cv2.INTER_LINEAR)
        overlay = img.copy()

        # 1. Ground-plane perceived obstacle footprints (strictly from 3rd-cam obs_xy!)
        if s.obstacle_xy is not None and s.obstacle_xy.shape[0] > 0:
            # Project obstacle grid cells onto floor z=0.012m as subtle glowing amber safety tiles
            obs_3d = np.column_stack((s.obstacle_xy, np.full(s.obstacle_xy.shape[0], 0.012)))
            obs_uv = self._project_to_ext_cam(obs_3d, dst_w, dst_h)
            if obs_uv.shape[0] > 0:
                mask = np.zeros((dst_h, dst_w), dtype=np.uint8)
                in_b = (
                    (obs_uv[:, 0] >= 0)
                    & (obs_uv[:, 0] < dst_w)
                    & (obs_uv[:, 1] >= 0)
                    & (obs_uv[:, 1] < dst_h)
                )
                for u, v in obs_uv[in_b]:
                    cv2.circle(mask, (int(u), int(v)), 5, 255, -1)
                mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(overlay, contours, -1, _bgr(C_AMBER), -1)
                cv2.addWeighted(overlay, 0.24, img, 0.76, 0, img)
                cv2.drawContours(img, contours, -1, _bgr(C_AMBER), 1, cv2.LINE_AA)

        # 2. Ground-plane S-curve robot trajectory ribbon (z=0.018m)
        if len(self.traj_xy) >= 2:
            traj_3d = np.array([[tx, ty, 0.018] for tx, ty in self.traj_xy], dtype=float)
            traj_uv = self._project_to_ext_cam(traj_3d, dst_w, dst_h)
            if traj_uv.shape[0] >= 2:
                cv2.polylines(img, [traj_uv], False, (15, 22, 30), 6, cv2.LINE_AA)
                cv2.polylines(img, [traj_uv], False, _bgr(C_CYAN), 3, cv2.LINE_AA)

        # 3. Robot 3D ground safety ring (r=0.40m) + heading arrow projected right onto the floor!
        angles = np.linspace(0.0, 2.0 * math.pi, 36, endpoint=True)
        ring_3d = np.column_stack(
            (s.base_x + 0.40 * np.cos(angles), s.base_y + 0.40 * np.sin(angles), np.full_like(angles, 0.02))
        )
        ring_uv = self._project_to_ext_cam(ring_3d, dst_w, dst_h)
        ring_col = _bgr(C_RED if s.obstacle_collisions > 0 else C_GREEN)
        if ring_uv.shape[0] >= 3:
            cv2.polylines(img, [ring_uv], True, (16, 20, 24), 4, cv2.LINE_AA)
            cv2.polylines(img, [ring_uv], True, ring_col, 2, cv2.LINE_AA)

        arrow_3d = np.array(
            [
                [s.base_x, s.base_y, 0.025],
                [s.base_x + 0.48 * math.cos(s.base_yaw), s.base_y + 0.48 * math.sin(s.base_yaw), 0.025],
            ]
        )
        arrow_uv = self._project_to_ext_cam(arrow_3d, dst_w, dst_h)
        if arrow_uv.shape[0] == 2:
            p0, p1 = tuple(arrow_uv[0]), tuple(arrow_uv[1])
            cv2.arrowedLine(img, p0, p1, (16, 20, 24), 4, cv2.LINE_AA, tipLength=0.30)
            cv2.arrowedLine(img, p0, p1, (245, 248, 252), 2, cv2.LINE_AA, tipLength=0.30)

        # 4. Active S-curve bypass waypoint projected on the floor when avoiding!
        if (s.avoiding_obstacle or s.search_state == "tracking") and s.active_waypoint is not None:
            wp_3d = np.array(
                [
                    [s.base_x, s.base_y, 0.025],
                    [float(s.active_waypoint[0]), float(s.active_waypoint[1]), 0.025],
                ]
            )
            wp_uv = self._project_to_ext_cam(wp_3d, dst_w, dst_h)
            if wp_uv.shape[0] == 2:
                cv2.line(img, tuple(wp_uv[0]), tuple(wp_uv[1]), _bgr(C_AMBER), 2, cv2.LINE_AA)
                cv2.drawMarker(img, tuple(wp_uv[1]), (18, 20, 24), cv2.MARKER_DIAMOND, 14, 3, cv2.LINE_AA)
                cv2.drawMarker(img, tuple(wp_uv[1]), _bgr(C_AMBER), cv2.MARKER_DIAMOND, 11, 2, cv2.LINE_AA)

        # 5. Clean detection boxes (scaled to dst_w x dst_h; Chinese text drawn later by Pillow!)
        show_pick_box = s.phase in ("DISCOVER", "APPROACH_PICK", "FINAL_PICK", "CLOSING_PICK")
        sx = dst_w / float(self.ext_cam_w)
        sy = dst_h / float(self.ext_cam_h)
        for bbox, col in (
            (s.ext_obs_bbox, C_AMBER),
            (s.ext_pick_bbox if show_pick_box else None, C_ORANGE),
            (s.ext_place_bbox, C_GREEN),
        ):
            if bbox is not None:
                x0, y0, x1, y1 = int(bbox[0] * sx), int(bbox[1] * sy), int(bbox[2] * sx), int(bbox[3] * sy)
                cv2.rectangle(img, (x0, y0), (x1, y1), _bgr(col), 2, cv2.LINE_AA)

        return img

    @staticmethod
    def _draw_rounded_card(
        draw: ImageDraw.ImageDraw,
        box: tuple[int, int, int, int],
        title: str,
        badge: str,
        accent: tuple[int, int, int],
        f_title: ImageFont.ImageFont,
        f_badge: ImageFont.ImageFont,
        hdr_h: int = 30,
    ) -> None:
        x0, y0, x1, y1 = box
        draw.rounded_rectangle(box, radius=10, fill=C_CARD, outline=C_BORDER, width=1)
        # Subtle header bar
        draw.rounded_rectangle((x0 + 1, y0 + 1, x1 - 1, y0 + hdr_h), radius=9, fill=C_CARD_HDR)
        draw.rectangle((x0 + 1, y0 + hdr_h - 8, x1 - 1, y0 + hdr_h), fill=C_CARD_HDR)
        # Left color accent bar
        draw.rounded_rectangle((x0 + 1, y0 + 7, x0 + 5, y0 + hdr_h - 7), radius=2, fill=accent)
        draw.text((x0 + 13, y0 + 7), title, font=f_title, fill=C_TEXT)
        if badge:
            bb = draw.textbbox((0, 0), badge, font=f_badge)
            bw = (bb[2] - bb[0]) + 16
            bx0 = x1 - bw - 8
            draw.rounded_rectangle((bx0, y0 + 6, x1 - 8, y0 + hdr_h - 6), radius=8, fill=accent)
            draw.text((bx0 + 8, y0 + 8), badge, font=f_badge, fill=(14, 18, 24))

    @staticmethod
    def _draw_flow_arrow(
        draw: ImageDraw.ImageDraw,
        p1: tuple[int, int],
        p2: tuple[int, int],
        color: tuple[int, int, int],
    ) -> None:
        draw.line([p1, p2], fill=color, width=2)
        dx, dy = p2[0] - p1[0], p2[1] - p1[1]
        L = max(math.hypot(dx, dy), 1e-6)
        ux, uy = dx / L, dy / L
        px, py = -uy, ux
        tip = p2
        left = (p2[0] - 8 * ux + 4.5 * px, p2[1] - 8 * uy + 4.5 * py)
        right = (p2[0] - 8 * ux - 4.5 * px, p2[1] - 8 * uy - 4.5 * py)
        draw.polygon([tip, left, right], fill=color)

    def _draw_spark_card(
        self,
        draw: ImageDraw.ImageDraw,
        box: tuple[int, int, int, int],
        title: str,
        val_str: str,
        vals: deque[float],
        ymin: float,
        ymax: float,
        accent: tuple[int, int, int],
        warn_line: float | None = None,
    ) -> None:
        x0, y0, x1, y1 = box
        draw.rounded_rectangle(box, radius=10, fill=C_CARD, outline=C_BORDER, width=1)
        draw.text((x0 + 10, y0 + 8), title, font=self.f_small, fill=C_MUTED)
        draw.text((x0 + 10, y0 + 25), val_str, font=self.f_big_num, fill=accent)

        gx0, gy0, gx1, gy1 = x0 + 10, y0 + 54, x1 - 10, y1 - 10
        gh = max(gy1 - gy0, 10)
        gw = max(gx1 - gx0, 10)
        span = max(ymax - ymin, 1e-6)
        # Subtle baseline grid
        draw.line([(gx0, gy1), (gx1, gy1)], fill=C_BORDER, width=1)
        draw.line([(gx0, gy0 + gh // 2), (gx1, gy0 + gh // 2)], fill=(34, 42, 54), width=1)
        if warn_line is not None:
            wy = gy1 - int(gh * max(0.0, min(1.0, (warn_line - ymin) / span)))
            for dx in range(gx0, gx1 - 4, 8):
                draw.line([(dx, wy), (min(dx + 4, gx1), wy)], fill=C_RED, width=1)

        if len(vals) >= 2:
            pts = []
            for i, v in enumerate(vals):
                px = gx0 + int(gw * i / max(1, vals.maxlen - 1))
                py = gy1 - int(gh * max(0.0, min(1.0, (v - ymin) / span)))
                pts.append((px, py))
            draw.line(pts, fill=accent, width=2)
            # Glowing live endpoint dot
            ex, ey = pts[-1]
            draw.ellipse((ex - 3, ey - 3, ex + 3, ey + 3), fill=accent)

    def render_and_emit(self, data: mujoco.MjData, s: DualCamSnapshot) -> np.ndarray:
        self._log_events(s)
        self.traj_xy.append((s.base_x, s.base_y))
        self.hist_v.append(s.base_v)
        self.hist_dobs.append(min(1.5, s.nearest_obs_dist))

        # Base BGR canvas (OpenCV handles fast 3D rendering & AR geometry, Pillow handles crisp CJK UI)
        canvas = np.full((self.height, self.width, 3), _bgr(C_BG), dtype=np.uint8)

        # 1. Left-Top: 3D Overview (960x540)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = [0.22, 0.38, 0.60]
        cam.distance = 4.35
        cam.azimuth = -142.0
        cam.elevation = -27.0
        self.main_renderer.update_scene(data, camera=cam)
        canvas[0:540, 0:960] = cv2.cvtColor(self.main_renderer.render(), cv2.COLOR_RGB2BGR)

        # Top translucent frosted bar on 3D view
        ov = canvas[0:48, 0:960].copy()
        cv2.rectangle(ov, (0, 0), (960, 48), (18, 22, 30), -1)
        cv2.addWeighted(ov, 0.78, canvas[0:48, 0:960], 0.22, 0, canvas[0:48, 0:960])

        # 2. Left-Bottom: Unified 3rd-Person AR View (496x270 image inside card 8..504, y 548..852)
        ar_x0, ar_y0, ar_w, ar_h = 10, 580, 492, 270
        ar_img = self._render_unified_ext_ar(s, ar_w, ar_h)
        canvas[ar_y0 : ar_y0 + ar_h, ar_x0 : ar_x0 + ar_w] = ar_img

        # 3. Left-Bottom Middle: Wrist D435 Eye-in-Hand RGB (252x238 image inside card 512..768, y 548..852)
        w_x0, w_y0, w_w, w_h = 514, 580, 252, 238
        if s.wrist_rgb is not None:
            wb = cv2.cvtColor(s.wrist_rgb, cv2.COLOR_RGB2BGR)
            canvas[w_y0 : w_y0 + w_h, w_x0 : w_x0 + w_w] = cv2.resize(wb, (w_w, w_h))

        # --- Switch to Pillow for crisp rounded cards, anti-aliased Chinese typography, and polished right layout ---
        pil_img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_img)

        # Top bar Chinese title & stage pill
        draw.text((16, 13), "零真值双相机移动操作：边走边抓 · 纸箱避障 · 居中放置", font=self.f_h1, fill=C_TEXT)
        stage_txt = f"t = {s.time_s:5.2f}s  |  {PHASE_CN.get(s.phase, s.phase)}"
        sb = draw.textbbox((0, 0), stage_txt, font=self.f_h2)
        sw = (sb[2] - sb[0]) + 24
        pill_col = C_GREEN if s.phase in ("RETREAT_DONE", "DONE") else (C_AMBER if s.avoiding_obstacle else C_CYAN)
        draw.rounded_rectangle((946 - sw, 10, 946, 38), radius=14, fill=(24, 34, 46), outline=pill_col, width=2)
        draw.text((946 - sw + 12, 15), stage_txt, font=self.f_h2, fill=pill_col)

        # Left-Bottom Card 1: Unified 3rd-Person AR Frame & Chinese Labels
        draw.rounded_rectangle((8, 548, 504, 852), radius=10, outline=C_CYAN, width=2)
        draw.rounded_rectangle((9, 549, 503, 579), radius=9, fill=C_CARD_HDR)
        draw.rectangle((9, 570, 503, 579), fill=C_CARD_HDR)
        draw.rounded_rectangle((11, 555, 15, 573), radius=2, fill=C_CYAN)
        draw.text((22, 556), "相机 1 · 第三方 RGB-D + 地面 3D 避障轨迹 AR 融合", font=self.f_card, fill=C_TEXT)
        draw.rounded_rectangle((432, 554, 496, 573), radius=8, fill=C_CYAN)
        draw.text((440, 556), "AR 实景", font=self.f_badge, fill=(14, 18, 24))

        # Crisp Chinese tags over the AR detection boxes on CAM 1
        show_pick_box = s.phase in ("DISCOVER", "APPROACH_PICK", "FINAL_PICK", "CLOSING_PICK")
        sx = ar_w / float(self.ext_cam_w)
        sy = ar_h / float(self.ext_cam_h)
        for bbox, lbl, col in (
            (s.ext_obs_bbox, "纸箱障碍", C_AMBER),
            (s.ext_pick_bbox if show_pick_box else None, "取物杯", C_ORANGE),
            (s.ext_place_bbox, "放置垫", C_GREEN),
        ):
            if bbox is not None:
                bx0 = ar_x0 + int(bbox[0] * sx)
                by0 = ar_y0 + int(bbox[1] * sy)
                tb = draw.textbbox((0, 0), lbl, font=self.f_tiny)
                tw, th = tb[2] - tb[0], tb[3] - tb[1]
                ty = max(ar_y0 + 2, by0 - th - 6)
                draw.rounded_rectangle((bx0, ty, bx0 + tw + 8, ty + th + 4), radius=4, fill=(16, 20, 26), outline=col, width=1)
                draw.text((bx0 + 4, ty + 2), lbl, font=self.f_tiny, fill=col)

        # Small AR legend pill in bottom-left of CAM 1
        draw.rounded_rectangle((16, 824, 272, 846), radius=6, fill=(15, 20, 28))
        draw.ellipse((24, 831, 32, 839), fill=C_CYAN)
        draw.text((36, 829), "实测轨迹", font=self.f_tiny, fill=C_TEXT)
        draw.ellipse((94, 831, 102, 839), fill=C_GREEN)
        draw.text((106, 829), "安全圈", font=self.f_tiny, fill=C_TEXT)
        draw.ellipse((156, 831, 164, 839), fill=C_AMBER)
        draw.text((168, 829), "障碍/航点投影", font=self.f_tiny, fill=C_TEXT)

        # Left-Bottom Card 2: Wrist D435 Frame & Gaze Status
        w_accent = C_GREEN if s.wrist_detected else (C_AMBER if s.kf_blind_steps >= 2 and s.phase in ("FINAL_PICK", "CLOSING_PICK") else C_CYAN)
        draw.rounded_rectangle((512, 548, 768, 852), radius=10, outline=w_accent, width=2)
        draw.rounded_rectangle((513, 549, 767, 579), radius=9, fill=C_CARD_HDR)
        draw.rectangle((513, 570, 767, 579), fill=C_CARD_HDR)
        draw.rounded_rectangle((515, 555, 519, 573), radius=2, fill=w_accent)
        draw.text((526, 556), "相机 2 · 腕部 D435", font=self.f_card, fill=C_TEXT)
        draw.rounded_rectangle((698, 554, 760, 573), radius=8, fill=w_accent)
        draw.text((706, 556), "FK 定位", font=self.f_badge, fill=(14, 18, 24))
        # Bottom status strip on CAM 2
        draw.rectangle((514, 818, 766, 850), fill=C_CARD)
        if s.wrist_detected and math.isfinite(s.wrist_depth_m):
            w_txt = f"锁定目标 {s.wrist_depth_m*100:.0f}cm · 抬腕 +{s.wrist_pitch_deg:.0f}°"
            w_tc = C_GREEN
        elif s.kf_blind_steps >= 2 and s.phase in ("FINAL_PICK", "CLOSING_PICK"):
            w_txt = "近距盲区 (<18cm) · KF 惯性外推"
            w_tc = C_AMBER
        else:
            w_txt = f"主动广角注视 +{s.wrist_pitch_deg:.0f}° · 帧数 {s.wrist_updates}"
            w_tc = C_CYAN if s.wrist_pitch_deg > 5.0 else C_MUTED
        draw.text((524, 827), w_txt, font=self.f_small, fill=w_tc)

        # Left-Bottom Card 3: Stacked Telemetry Sparklines (x: 776..956)
        self._draw_spark_card(
            draw, (776, 548, 956, 696), "底盘实时线速度", f"{s.base_v:.2f} m/s",
            self.hist_v, -0.05, 0.42, C_GREEN,
        )
        self._draw_spark_card(
            draw, (776, 704, 956, 852), "最近障碍物净距", f"{s.nearest_obs_dist:.2f} m",
            self.hist_dobs, 0.25, 1.45, C_AMBER if s.avoiding_obstacle else C_CYAN, warn_line=0.45,
        )

        # ==================== RIGHT PANEL: EXECUTIVE CHINESE ARCHITECTURE FLOW (x: 960..1600) ====================
        draw.line([(960, 0), (960, 860)], fill=C_BORDER, width=2)
        draw.rectangle((962, 0, 1600, 48), fill=C_CARD_HDR)
        draw.rounded_rectangle((976, 13, 981, 35), radius=2, fill=C_CYAN)
        draw.text((990, 13), "双相机零真值移动操作架构 · 实时数据流", font=self.f_h1, fill=C_TEXT)

        # --- TIER 1: Dual Perception Nodes (y: 60..168) ---
        n_obs = 0 if s.obstacle_xy is None else int(s.obstacle_xy.shape[0])
        self._draw_rounded_card(
            draw, (976, 60, 1280, 168), "1A · 第三方 RGB-D 感知", "5Hz 实时", C_CYAN, self.f_card, self.f_badge
        )
        draw.text((990, 98), f"障碍点云：{n_obs} 点（4 秒遮挡记忆）", font=self.f_body, fill=C_TEXT)
        pk_s = "已锁定" if s.pick_est is not None else "搜索中"
        pl_s = "已锁定" if s.place_est is not None else "搜索中"
        draw.text((990, 121), f"取物目标：{pk_s}   |   放置垫：{pl_s}", font=self.f_small, fill=C_GREEN if s.pick_est is not None else C_MUTED)
        draw.text((990, 143), "传感器契约：零外部世界真值输入", font=self.f_small, fill=C_MUTED)

        d435_badge = "近距锁定" if s.wrist_detected else ("盲区外推" if s.phase in ("FINAL_PICK", "CLOSING_PICK") else "广角巡视")
        d435_col = C_GREEN if s.wrist_detected else (C_AMBER if d435_badge == "盲区外推" else C_CYAN)
        self._draw_rounded_card(
            draw, (1292, 60, 1584, 168), "1B · 腕部 D435 + KF", d435_badge, d435_col, self.f_card, self.f_badge
        )
        draw.text((1306, 98), f"外参来源：纯本体 FK（更新 {s.wrist_updates} 次）", font=self.f_body, fill=C_TEXT)
        d_txt = f"{s.wrist_depth_m*100:.0f} cm" if math.isfinite(s.wrist_depth_m) else "盲区/视外"
        draw.text((1306, 121), f"有效测距：{d_txt}  ·  腕部前倾 +{s.wrist_pitch_deg:.0f}°", font=self.f_small, fill=d435_col)
        draw.text((1306, 143), f"末端目标水平偏差：{s.xy_err_m*100:.1f} cm", font=self.f_small, fill=C_MUTED)

        # Flow arrows Tier 1 -> Tier 2
        self._draw_flow_arrow(draw, (1126, 168), (1126, 194), C_CYAN)
        self._draw_flow_arrow(draw, (1438, 168), (1438, 194), d435_col)
        self._draw_flow_arrow(draw, (1235, 168), (1335, 194), C_CYAN)

        # --- TIER 2: Reactive Base Avoidance (left) + 7-Stage FSM Stepper (right) (y: 196..446) ---
        b_badge = "S弯绕障" if s.avoiding_obstacle else "正常巡航"
        if s.search_state == "tracking":
            b_badge = "A* 跟踪"
        elif s.search_state == "no_path":
            b_badge = "等待路径"
        b_col = C_AMBER if s.avoiding_obstacle else C_GREEN
        self._draw_rounded_card(
            draw, (976, 196, 1264, 446), "2 · 点云底盘控制", b_badge, b_col, self.f_card, self.f_badge
        )
        rows_base = [
            ("期望线速度", f"{s.base_v_pref:+.2f} m/s", C_TEXT),
            ("实测线速度", f"{s.base_v:+.2f} m/s", C_GREEN),
            ("实测角速度", f"{s.base_omega:+.2f} rad/s", C_TEXT),
            ("底盘控制延迟", f"{s.base_latency_ms:.0f} ms", C_MUTED),
            ("最近障碍净距", f"{s.nearest_obs_dist:.2f} m", C_AMBER if s.nearest_obs_dist < 0.52 else C_CYAN),
        ]
        for idx, (k, v, vc) in enumerate(rows_base):
            ry = 236 + idx * 29
            draw.text((990, ry), k, font=self.f_body, fill=C_MUTED)
            vb = draw.textbbox((0, 0), v, font=self.f_body)
            draw.text((1250 - (vb[2] - vb[0]), ry), v, font=self.f_body, fill=vc)
            if idx < len(rows_base) - 1:
                draw.line([(990, ry + 22), (1250, ry + 22)], fill=(34, 42, 54), width=1)

        # Bottom status pill inside Base Card
        pill_bg = (48, 38, 22) if s.avoiding_obstacle else (20, 44, 36)
        pill_msg = "迟滞航点锁定 · 绕行纸箱外侧" if s.avoiding_obstacle else "沿停靠车道行驶"
        if s.search_state == "tracking":
            pill_msg = "跟踪搜索路径上的前瞻航点"
        elif s.search_state == "no_path":
            pill_msg = "无可行路径 · 底盘参考速度归零"
        draw.rounded_rectangle((990, 392, 1250, 432), radius=8, fill=pill_bg, outline=b_col, width=1)
        draw.text((1002, 405), pill_msg, font=self.f_small, fill=b_col)

        # Right Card: 7-Stage FSM Stepper
        self._draw_rounded_card(
            draw, (1278, 196, 1584, 446), "3 · 七阶段任务状态机", "闭环执行", C_CYAN, self.f_card, self.f_badge
        )
        fsm_list = [
            "1 · 第三方全局发现目标与纸箱",
            "2 · 主动抬腕广角接近取物桌",
            "3 · 腕部 D435 精定位下探抓取",
            "4 · 闭合夹爪、记偏移并抬升",
            "5 · 通道绕障搬运",
            "6 · 回正腕姿接近绿色放置垫",
            "7 · 居中轻触释爪并抬腕撤离",
        ]
        phase_map = {
            "DISCOVER": 0,
            "APPROACH_PICK": 1,
            "FINAL_PICK": 2,
            "CLOSING_PICK": 3,
            "LIFT_PICK": 3,
            "TRANSIT_AVOID": 4,
            "APPROACH_PLACE": 5,
            "FINAL_PLACE": 6,
            "RELEASE_PLACE": 6,
            "RETREAT_DONE": 7,
            "DONE": 7,
        }
        cur_row = phase_map.get(s.phase, 0)
        for i, lbl in enumerate(fsm_list):
            py0 = 234 + i * 29
            is_cur = i == cur_row
            is_done = i < cur_row
            if is_cur:
                draw.rounded_rectangle((1290, py0, 1572, py0 + 24), radius=6, fill=C_GREEN)
                # Crisp vector play triangle
                draw.polygon([(1299, py0 + 7), (1299, py0 + 17), (1308, py0 + 12)], fill=(14, 18, 24))
                draw.text((1315, py0 + 5), lbl, font=self.f_small, fill=(14, 18, 24))
            elif is_done:
                draw.rounded_rectangle((1290, py0, 1572, py0 + 24), radius=6, fill=(24, 42, 36))
                # Crisp vector checkmark
                draw.line([(1298, py0 + 12), (1302, py0 + 16), (1309, py0 + 8)], fill=C_GREEN, width=2)
                draw.text((1315, py0 + 5), lbl, font=self.f_small, fill=C_GREEN)
            else:
                draw.rounded_rectangle((1290, py0, 1572, py0 + 24), radius=6, fill=(28, 34, 44))
                # Crisp vector hollow circle
                draw.ellipse((1299, py0 + 8, 1307, py0 + 16), outline=C_DIM, width=1)
                draw.text((1315, py0 + 5), lbl, font=self.f_small, fill=C_DIM)

        # Flow arrows Tier 2 -> Tier 3
        self._draw_flow_arrow(draw, (1120, 446), (1185, 472), b_col)
        self._draw_flow_arrow(draw, (1430, 446), (1375, 472), C_CYAN)

        # --- TIER 3: Holistic Whole-Body QP Controller (y: 474..582) ---
        q_col = C_AMBER if s.damper_active else C_VIOLET
        q_badge = "安全阻尼激活" if s.damper_active else "QP 最优解"
        if s.tcp_damper_active:
            q_badge = "夹爪接近限速"
        self._draw_rounded_card(
            draw, (976, 474, 1584, 582), "4 · 全身松弛 QP 控制器（NEO · 50Hz）", q_badge, q_col, self.f_card, self.f_badge
        )
        draw.text((990, 513), f"联合求解 8-DoF [v, ω, dq1..6]  +  6D 松弛量 ||δ|| = {s.slack_norm:.3f}", font=self.f_body, fill=C_TEXT)
        draw.text((990, 536), f"UR5 可操作度 m(q) = {s.manipulability:.4f}   |   点云安全锥与关节阻尼：{'限幅保护' if s.damper_active else '正常'}", font=self.f_small, fill=C_MUTED)
        draw.text((990, 558), "协调策略：边走边抓 / 边走边放 末端世界系稳像 + 关节速度低通柔化", font=self.f_small, fill=C_CYAN)

        # Flow arrows Tier 3 -> Tier 4
        self._draw_flow_arrow(draw, (1175, 582), (1175, 606), q_col)
        self._draw_flow_arrow(draw, (1395, 582), (1395, 606), q_col)

        # --- TIER 4: Plant & Physical Collision Audit (y: 608..706) ---
        pl_col = C_RED if s.obstacle_collisions > 0 else (C_GREEN if s.bilateral_contact else C_CYAN)
        pl_badge = "碰撞告警!" if s.obstacle_collisions > 0 else ("双指稳定夹持" if s.bilateral_contact else "夹爪张开")
        self._draw_rounded_card(
            draw, (976, 608, 1584, 706), "5 · AMB-150 + UR5 + 2F-85 物理仿真与审计", pl_badge, pl_col, self.f_card, self.f_badge
        )
        # 3 crisp metric mini-boxes
        mini_specs = [
            ("底盘速度 / 重力补偿", f"v = {s.base_v:.2f} m/s", C_TEXT),
            ("2F-85 夹爪与双侧接触", f"{'闭合' if s.gripper_closed else '张开'} · {'已夹紧' if s.bilateral_contact else '未接触'}", C_GREEN if s.bilateral_contact else C_MUTED),
            ("障碍物 / 桌面碰撞审计", f"{s.obstacle_collisions} 次", C_RED if s.obstacle_collisions > 0 else C_GREEN),
        ]
        for i, (mk, mv, mc) in enumerate(mini_specs):
            mx0 = 990 + i * 196
            draw.rounded_rectangle((mx0, 646, mx0 + 186, 696), radius=8, fill=(28, 34, 44))
            draw.text((mx0 + 10, 653), mk, font=self.f_tiny, fill=C_MUTED)
            draw.text((mx0 + 10, 672), mv, font=self.f_card, fill=mc)

        # --- Bottom Event Timeline (y: 718..852) ---
        self._draw_rounded_card(
            draw, (976, 718, 1584, 852), "实时传感器交接与阶段日志", "零作弊审计", C_CYAN, self.f_card, self.f_badge, hdr_h=28
        )
        for i, ev in enumerate(self.events):
            ey = 754 + i * 23
            is_latest = i == len(self.events) - 1
            draw.ellipse((990, ey + 5, 996, ey + 11), fill=C_CYAN if is_latest else C_DIM)
            draw.text((1004, ey), ev, font=self.f_small, fill=C_TEXT if is_latest else C_MUTED)

        out_bgr = cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)
        if self.writer is not None:
            self.writer.write(out_bgr)
        if self.show_window:
            cv2.imshow("Dual-Camera On-The-Move Pick-Avoid-Place", out_bgr)
            cv2.waitKey(1)
        return out_bgr

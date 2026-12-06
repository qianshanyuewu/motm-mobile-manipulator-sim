"""Real-time Architecture Flow Node Dashboard & Video Renderer for ManipulationOnTheMove.

Renders a 1600x800 composite frame combining:
- Left-top: 3D MuJoCo simulation view with phase banner
- Left-bottom: Live wrist D435 RGB inset + scrolling telemetry plots (v_base, xy_err, manipulability)
- Right: Live Architecture Flow Node Diagram highlighting active modules, data-flow arrows,
         real-time QP/KF/base/gripper metrics, and timestamped event ticker.

Works both offline (MP4 recording via OpenCV) and live (interactive `--dashboard` window).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from pathlib import Path

import cv2
import mujoco
import numpy as np


# Color palette (BGR for OpenCV)
BG_DARK = (26, 20, 16)         # #10141A
PANEL_BG = (38, 30, 24)        # #181E26
NODE_IDLE = (52, 43, 35)       # #232B34
BORDER_IDLE = (95, 82, 70)     # #46525F
TEXT_MAIN = (242, 238, 234)
TEXT_MUTED = (165, 155, 145)
GREEN = (120, 225, 95)
CYAN = (235, 205, 70)
AMBER = (65, 190, 245)
ORANGE = (55, 140, 245)
RED = (85, 85, 240)
BLUE = (240, 160, 75)


@dataclass
class DashboardSnapshot:
    time_s: float
    mode: str
    perception: str
    phase: str
    base_v: float
    base_omega: float
    base_v_pref: float
    base_latency_ms: float
    xy_err_m: float
    z_err_m: float
    manipulability: float
    slack_norm: float
    gripper_closed: bool
    bilateral_contact: bool
    chassis_contacts: int
    recovery_active: bool
    vision_detected: bool
    vision_depth_m: float
    vision_updates: int
    blind_steps: int
    damper_active: bool
    wrist_rgb: np.ndarray | None = None
    wrist_bbox: tuple[int, int, int, int] | None = None


class MotMFlowVisualizer:
    """Composites 3D MuJoCo view, wrist D435 camera, telemetry plots, and live Architecture Node Graph."""

    def __init__(
        self,
        model: mujoco.MjModel,
        record_path: Path | None = None,
        show_window: bool = False,
        fps: float = 25.0,
    ):
        self.model = model
        self.show_window = show_window
        self.record_path = record_path
        self.width = 1600
        self.height = 800

        self.main_renderer = mujoco.Renderer(model, height=600, width=960)
        self.wrist_renderer = mujoco.Renderer(model, height=200, width=266)
        self.wrist_cam_id = model.camera("realsense_d435i").id

        self.writer = None
        if record_path is not None:
            record_path.parent.mkdir(parents=True, exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self.writer = cv2.VideoWriter(str(record_path), fourcc, fps, (self.width, self.height))

        self.hist_v: deque[float] = deque(maxlen=180)
        self.hist_err: deque[float] = deque(maxlen=180)
        self.hist_manip: deque[float] = deque(maxlen=180)
        self.events: deque[str] = deque(maxlen=4)
        self._last_phase: str | None = None
        self._last_recovery = False
        self._last_blind = False

    def reset(self) -> None:
        self.hist_v.clear()
        self.hist_err.clear()
        self.hist_manip.clear()
        self.events.clear()
        self._last_phase = None
        self._last_recovery = False
        self._last_blind = False

    def close(self) -> None:
        if self.writer is not None:
            self.writer.release()
            self.writer = None
        self.main_renderer.close()
        self.wrist_renderer.close()
        if self.show_window:
            try:
                cv2.destroyWindow("ManipulationOnTheMove - Live Architecture Flow")
            except Exception:
                pass

    def _log_events(self, snap: DashboardSnapshot) -> None:
        if snap.phase != self._last_phase:
            self.events.append(
                f"t={snap.time_s:4.2f}s  PHASE -> {snap.phase}  (v={snap.base_v:.2f}m/s, xy={snap.xy_err_m*100:.1f}cm)"
            )
            self._last_phase = snap.phase
        if snap.recovery_active and not self._last_recovery:
            self.events.append(f"t={snap.time_s:4.2f}s  BASE -> Reach-margin velocity modulation ACTIVE")
        self._last_recovery = snap.recovery_active
        in_blind = snap.perception == "vision" and snap.blind_steps >= 4 and snap.phase in ("FINAL_PHASE", "CLOSING")
        if in_blind and not self._last_blind:
            self.events.append(f"t={snap.time_s:4.2f}s  KF -> D435 blind-spot coasting (<18cm)")
        self._last_blind = in_blind

    @staticmethod
    def _draw_node_box(
        canvas: np.ndarray,
        x0: int,
        y0: int,
        x1: int,
        y1: int,
        title: str,
        badge: str,
        accent: tuple[int, int, int],
        lines: list[str],
        active: bool = True,
    ) -> None:
        fill = (44, 36, 30) if active else NODE_IDLE
        border = accent if active else BORDER_IDLE
        cv2.rectangle(canvas, (x0, y0), (x1, y1), fill, -1)
        cv2.rectangle(canvas, (x0, y0), (x1, y1), border, 2 if active else 1)
        # Header bar
        cv2.rectangle(canvas, (x0, y0), (x1, y0 + 28), (54, 44, 36), -1)
        cv2.rectangle(canvas, (x0, y0), (x0 + 6, y1), border, -1)
        cv2.putText(canvas, title, (x0 + 14, y0 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.50, TEXT_MAIN, 1, cv2.LINE_AA)
        # Status pill on top-right
        (tw, _), _ = cv2.getTextSize(badge, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        bx0 = max(x0 + 180, x1 - tw - 18)
        cv2.rectangle(canvas, (bx0, y0 + 5), (x1 - 8, y0 + 23), border, -1)
        cv2.putText(canvas, badge, (bx0 + 6, y0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (18, 18, 18), 1, cv2.LINE_AA)
        # Body lines
        for idx, text in enumerate(lines):
            cv2.putText(
                canvas,
                text,
                (x0 + 16, y0 + 48 + idx * 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.44,
                TEXT_MAIN if idx == 0 else TEXT_MUTED,
                1,
                cv2.LINE_AA,
            )

    @staticmethod
    def _draw_arrow(
        canvas: np.ndarray,
        p1: tuple[int, int],
        p2: tuple[int, int],
        color: tuple[int, int, int],
        thickness: int = 2,
    ) -> None:
        cv2.arrowedLine(canvas, p1, p2, color, thickness, cv2.LINE_AA, tipLength=0.18)

    @staticmethod
    def _draw_sparkline(
        canvas: np.ndarray,
        x0: int,
        y0: int,
        w: int,
        h: int,
        values: deque[float],
        ymin: float,
        ymax: float,
        color: tuple[int, int, int],
        label: str,
        val_fmt: str,
    ) -> None:
        cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), PANEL_BG, -1)
        cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), BORDER_IDLE, 1)
        cur_txt = val_fmt.format(values[-1]) if values else "--"
        cv2.putText(canvas, f"{label}: {cur_txt}", (x0 + 8, y0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.44, color, 1, cv2.LINE_AA)
        if len(values) < 2:
            return
        pts = []
        n = len(values)
        span = max(ymax - ymin, 1e-6)
        for i, v in enumerate(values):
            px = x0 + 6 + int((w - 12) * i / max(1, values.maxlen - 1))
            frac = max(0.0, min(1.0, (v - ymin) / span))
            py = y0 + h - 8 - int((h - 32) * frac)
            pts.append((px, py))
        cv2.polylines(canvas, [np.array(pts, dtype=np.int32)], False, color, 2, cv2.LINE_AA)

    def render_and_emit(self, data: mujoco.MjData, snap: DashboardSnapshot) -> np.ndarray:
        self._log_events(snap)
        self.hist_v.append(snap.base_v)
        self.hist_err.append(min(0.40, snap.xy_err_m) * 100.0)
        self.hist_manip.append(snap.manipulability)

        canvas = np.full((self.height, self.width, 3), BG_DARK, dtype=np.uint8)

        # 1. Left-Top: 3D MuJoCo view (960x600)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = [0.30, 0.05, 0.72]
        cam.distance = 3.20
        cam.azimuth = -132.0
        cam.elevation = -24.0
        self.main_renderer.update_scene(data, camera=cam)
        main_bgr = cv2.cvtColor(self.main_renderer.render(), cv2.COLOR_RGB2BGR)
        canvas[0:600, 0:960] = main_bgr

        # Top translucent header banner over 3D view
        overlay = canvas[0:48, 0:960].copy()
        cv2.rectangle(overlay, (0, 0), (960, 48), (18, 18, 22), -1)
        cv2.addWeighted(overlay, 0.72, canvas[0:48, 0:960], 0.28, 0, canvas[0:48, 0:960])
        mode_title = "ManipulationOnTheMove (Whole-Body QP)" if snap.mode == "motm" else "Stop-and-Go Baseline"
        cv2.putText(canvas, mode_title, (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.70, TEXT_MAIN, 2, cv2.LINE_AA)
        cv2.putText(
            canvas,
            f"t = {snap.time_s:5.2f} s   |   PHASE: {snap.phase}",
            (540, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            GREEN if snap.phase in ("LIFT_CARRY", "DONE") else CYAN,
            2,
            cv2.LINE_AA,
        )

        # 2. Left-Bottom-Left: Live Wrist D435 Camera Inset (266x200)
        self.wrist_renderer.update_scene(data, camera=self.wrist_cam_id)
        wrist_bgr = cv2.cvtColor(self.wrist_renderer.render(), cv2.COLOR_RGB2BGR)
        canvas[600:800, 0:266] = wrist_bgr
        cv2.rectangle(canvas, (0, 600), (265, 799), CYAN if snap.vision_detected else BORDER_IDLE, 2)
        cv2.rectangle(canvas, (2, 602), (264, 624), (20, 20, 24), -1)
        cam_tag = "WRIST D435 [LIVE]" if snap.perception == "vision" else "WRIST D435 [MONITOR]"
        cv2.putText(canvas, cam_tag, (8, 618), cv2.FONT_HERSHEY_SIMPLEX, 0.44, CYAN, 1, cv2.LINE_AA)
        if snap.perception == "vision":
            if snap.vision_detected and math.isfinite(snap.vision_depth_m):
                cv2.putText(
                    canvas,
                    f"LOCKED d={snap.vision_depth_m*100:.0f}cm",
                    (8, 790),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.46,
                    GREEN,
                    1,
                    cv2.LINE_AA,
                )
            elif snap.blind_steps >= 2:
                cv2.rectangle(canvas, (4, 768), (262, 796), (25, 45, 70), -1)
                cv2.putText(
                    canvas,
                    "BLIND SPOT (<18cm): KF COAST",
                    (10, 787),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.43,
                    AMBER,
                    1,
                    cv2.LINE_AA,
                )

        # 3. Left-Bottom-Right: 3 Live Sparklines (694x200)
        self._draw_sparkline(canvas, 272, 606, 224, 188, self.hist_v, -0.1, 0.55, GREEN, "Base v", "{:.2f} m/s")
        self._draw_sparkline(canvas, 502, 606, 224, 188, self.hist_err, 0.0, 40.0, AMBER, "TCP XY err", "{:.1f} cm")
        self._draw_sparkline(canvas, 732, 606, 222, 188, self.hist_manip, 0.0, 0.12, CYAN, "UR5 Manip", "{:.4f}")

        # 4. Right Panel: LIVE ARCHITECTURE FLOW NODE DIAGRAM (x: 960..1600, y: 0..800)
        rx0 = 960
        cv2.line(canvas, (rx0, 0), (rx0, 800), BORDER_IDLE, 2)
        cv2.rectangle(canvas, (rx0 + 2, 0), (1600, 46), PANEL_BG, -1)
        cv2.putText(
            canvas,
            "LIVE ARCHITECTURE FLOW MONITOR",
            (rx0 + 18, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.66,
            TEXT_MAIN,
            2,
            cv2.LINE_AA,
        )

        # Node 1: Perception + Blind-Spot KF (y: 58..154)
        if snap.perception == "oracle":
            p_badge, p_color = "ORACLE", CYAN
            p_lines = ["Target state: World ground-truth pose", f"Tracking error: xy={snap.xy_err_m*100:.1f} cm  dz={snap.z_err_m*100:.1f} cm"]
        elif snap.vision_detected:
            p_badge, p_color = "D435 LIVE", GREEN
            p_lines = [
                f"Wrist RGB-D update #{snap.vision_updates}  (d={snap.vision_depth_m*100:.0f} cm)",
                f"KF active  |  xy_err={snap.xy_err_m*100:.1f} cm  dz={snap.z_err_m*100:.1f} cm",
            ]
        else:
            p_badge, p_color = "KF COASTING", AMBER
            p_lines = [
                f"Blind-spot / no-view coast ({snap.blind_steps} steps)",
                f"Updates so far: {snap.vision_updates}  |  xy_err={snap.xy_err_m*100:.1f} cm",
            ]
        self._draw_node_box(canvas, 980, 58, 1580, 146, "1. PERCEPTION & BLIND-SPOT KF", p_badge, p_color, p_lines, True)

        # Arrows from Node 1 -> Node 2 (left) and Node 3 (right)
        self._draw_arrow(canvas, (1120, 146), (1120, 174), p_color, 2)
        self._draw_arrow(canvas, (1430, 146), (1430, 174), p_color, 2)

        # Node 2 (Left): Reactive Base Controller (x: 980..1268, y: 176..364)
        b_badge = "RECOVERY" if snap.recovery_active else ("FROZEN" if snap.base_v_pref == 0.0 and snap.mode != "motm" else "CRUISING")
        b_color = ORANGE if snap.recovery_active else (BORDER_IDLE if b_badge == "FROZEN" else GREEN)
        b_lines = [
            f"v_pref={snap.base_v_pref:+.2f} m/s",
            f"v_act ={snap.base_v:+.2f} m/s",
            f"w_act ={snap.base_omega:+.2f} rad/s",
            f"Latency: {snap.base_latency_ms:.0f} ms",
            "Reach-margin modulation:",
            "  ACTIVE (slowing)" if snap.recovery_active else "  Nominal pass-by",
        ]
        self._draw_node_box(canvas, 980, 176, 1268, 364, "2. BASE CTRL", b_badge, b_color, b_lines, True)

        # Node 3 (Right): Task Phase FSM (x: 1284..1580, y: 176..364)
        self._draw_node_box(canvas, 1284, 176, 1580, 364, "3. TASK FSM", snap.phase[:10], CYAN, [], True)
        if snap.mode == "motm":
            phases = [
                ("APPROACH", "1. APPROACH (MotM Reacher)"),
                ("FINAL_PHASE", "2. FINAL PHASE (Descent)"),
                ("CLOSING", "3. PRE-CLOSING (2F-85)"),
                ("LIFT_CARRY", "4. LIFT & CARRY ON-MOVE"),
                ("DONE", "5. GOAL REACHED"),
            ]
        else:
            phases = [
                ("SG_DRIVE_TO_TABLE", "1. DRIVE TO TABLE"),
                ("SG_HOVER", "2. STOP & HOVER"),
                ("SG_DESCEND", "3. STATIC DESCEND"),
                ("SG_CLOSE", "4. CLOSE & LIFT"),
                ("SG_DRIVE_TO_GOAL", "5. RESUME TO GOAL"),
            ]
        phase_keys = [k for k, _ in phases]
        cur_idx = phase_keys.index(snap.phase) if snap.phase in phase_keys else len(phases)
        for i, (pk, label) in enumerate(phases):
            py0 = 212 + i * 28
            is_cur = pk == snap.phase
            is_done = i < cur_idx or snap.phase == "DONE"
            pill_col = GREEN if is_cur else ((58, 72, 58) if is_done else (42, 36, 32))
            txt_col = (15, 15, 15) if is_cur else (GREEN if is_done else TEXT_MUTED)
            cv2.rectangle(canvas, (1296, py0), (1568, py0 + 23), pill_col, -1)
            prefix = "[>] " if is_cur else ("[x] " if is_done else "[ ] ")
            cv2.putText(canvas, prefix + label, (1302, py0 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.40, txt_col, 1, cv2.LINE_AA)

        # Arrows from Node 2 & Node 3 -> Node 4 (Holistic Whole-Body QP)
        self._draw_arrow(canvas, (1120, 364), (1180, 394), b_color, 2)
        self._draw_arrow(canvas, (1430, 364), (1380, 394), CYAN, 2)

        # Node 4: Holistic Whole-Body QP (y: 396..514)
        q_badge = "DAMPER!" if snap.damper_active else "50Hz QP OK"
        q_color = AMBER if snap.damper_active else BLUE
        q_lines = [
            f"Unified J_whole [6x8]: Base(v,w) + UR5(qdot_1..6)",
            f"Manipulability m(q) = {snap.manipulability:.4f}   |   Slack ||d|| = {snap.slack_norm:.3f}",
            f"NEO Dampers: {'ACTIVE (clamping safe limit)' if snap.damper_active else 'Nominal (inside safe margin)'}",
            "Objective: Track EE twist + Max Manip + Cruise Base",
        ]
        self._draw_node_box(canvas, 980, 396, 1580, 518, "4. HOLISTIC WHOLE-BODY QP (NEO)", q_badge, q_color, q_lines, True)

        # Arrows from Node 4 -> Node 5 (Plant)
        self._draw_arrow(canvas, (1160, 518), (1160, 546), q_color, 2)
        self._draw_arrow(canvas, (1400, 518), (1400, 546), q_color, 2)

        # Node 5: Robot Plant & Physical Grasp Audit (y: 548..658)
        g_state = "CLOSED (CLAMPED)" if (snap.gripper_closed and snap.bilateral_contact) else ("CLOSING" if snap.gripper_closed else "OPEN")
        pl_color = GREEN if (snap.bilateral_contact and snap.chassis_contacts == 0) else (RED if snap.chassis_contacts > 0 else CYAN)
        pl_badge = "GRASPED" if snap.bilateral_contact else ("COLLISION" if snap.chassis_contacts > 0 else "RUNNING")
        pl_lines = [
            f"SEER AMB-150: v={snap.base_v:.2f}m/s  |  UR5 6-DoF Gravity-Comp Servos",
            f"Robotiq 2F-85: {g_state}   |   Bilateral Pads: {'YES' if snap.bilateral_contact else 'NO'}",
            f"Chassis-Table Collisions: {snap.chassis_contacts}",
        ]
        self._draw_node_box(canvas, 980, 548, 1580, 658, "5. AMB-150 + UR5 + 2F-85 PLANT", pl_badge, pl_color, pl_lines, True)

        # Event Log Ticker (y: 670..788)
        cv2.rectangle(canvas, (980, 670), (1580, 788), PANEL_BG, -1)
        cv2.rectangle(canvas, (980, 670), (1580, 788), BORDER_IDLE, 1)
        cv2.putText(canvas, "LIVE EVENT TIMELINE", (992, 690), cv2.FONT_HERSHEY_SIMPLEX, 0.46, CYAN, 1, cv2.LINE_AA)
        for i, ev in enumerate(self.events):
            cv2.putText(canvas, ev, (992, 714 + i * 19), cv2.FONT_HERSHEY_SIMPLEX, 0.41, TEXT_MAIN if i == len(self.events) - 1 else TEXT_MUTED, 1, cv2.LINE_AA)

        if self.writer is not None:
            self.writer.write(canvas)
        if self.show_window:
            cv2.imshow("ManipulationOnTheMove - Live Architecture Flow", canvas)
            cv2.waitKey(1)
        return canvas

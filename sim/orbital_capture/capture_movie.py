"""Render synchronized MuJoCo views and measured telemetry into two offline films."""

import argparse
import hashlib
import json
import os
import tempfile
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from capture_run import OUT, simulate
from pursuit import BRAKE_MS, CLOSE_MS, END_MS, START_MS, STOP_MS, SYNC_MS

INK = "#e9f1f7"
MUTED = "#9cb1c5"
MINT = "#6ee3ce"
GOLD = "#ffb65b"
BG = "#08121c"
PANEL = "#101f2e"
FONTS = Path("/System/Library/Fonts")
FRAME_MS, FPS = 20, 25  # half speed
WIDTH, HEIGHT = 1920, 1080
FILMS = {"capture": "capture", "open": "open"}


@lru_cache(maxsize=30)
def font(size, style):
    if style == "din":
        return ImageFont.truetype(str(FONTS / "Supplemental/DIN Alternate Bold.ttf"), size)
    return ImageFont.truetype(
        str(FONTS / "Hiragino Sans GB.ttc"), size, index=2 if style == "bold" else 0
    )


def place_camera(m, name, eye, aim, fov):
    back = eye - aim
    back /= np.linalg.norm(back)
    right = np.cross([0, 0, 1.0], back)
    right /= np.linalg.norm(right)
    cam = m.camera(name)
    cam.pos[:] = eye
    mj.mju_mat2Quat(cam.quat, np.column_stack((right, np.cross(back, right), back)).flatten())
    cam.fovy[0] = fov


def compose(main, inset, trace, t, name, result):
    page = Image.new("RGB", (WIDTH, HEIGHT), BG)
    page.paste(Image.fromarray(main), (40, 112))
    page.paste(Image.fromarray(inset), (1336, 112))
    pen = ImageDraw.Draw(page)

    def label(x, y, msg, sz=24, col=INK, style="normal", anchor="lm"):
        pen.text((x, y), msg, fill=col, font=font(sz, style), anchor=anchor)

    close = name == "capture"
    color = MINT if close else GOLD
    pen.rectangle((40, 35, 47, 79), fill=color)
    label(68, 55, "卫星动态捕获" if close else "开爪对照", 40, INK, "bold")
    label(379, 58, "固定基座   /   单轴自旋   /   MuJoCo 接触仿真", 24, MUTED)
    label(1360, 58, "仿真时间", 23, MUTED)
    label(1490, 56, f"{t / 1000:05.2f}  /  6.40 s", 35, INK, "din")
    label(1880, 58, "0.5 倍速", 24, MUTED, anchor="rm")

    # The close-up camera follows the measured TCP. Both views share one physical step.
    pen.rectangle((1336, 460, 1879, 518), fill=PANEL)
    label(1356, 488, "随动特写", 23, MUTED)
    force = min(trace["left_N"][t], trace["right_N"][t])
    label(1858, 488, f"两指较小法向力    {force:.1f} N", 23, INK, anchor="rm")
    pen.rectangle((1336, 538, 1879, 923), fill=PANEL)
    label(1360, 575, "沿漂移方向的速度", 26, INK, "bold")
    label(1857, 575, "mm/s", 24, MUTED, "din", "rm")
    left, right, base = 1426, 1848, 790

    def xy(i, v):
        return round(left + (right - left) * i / END_MS), round(base - v * 0.70)

    for v in (0, 80, 160, 240):
        y = xy(0, v)[1]
        pen.line((left, y, right, y), "#314357", 2)
        label(left - 16, y, str(v), 21, MUTED, "din", "rm")
    for key, col in [("tcp_vz_m_s", MINT), ("vz_m_s", GOLD)]:
        values = trace[key] * 1000
        points = [xy(i, values[i]) for i in range(0, t + 1, FRAME_MS)]
        if len(points) > 1:
            pen.line(points, col, 7 if col == MINT else 3, joint="curve")
        x, y = points[-1]
        r = 9 if col == MINT else 5
        pen.ellipse((x - r, y - r, x + r, y + r), fill=col)
    label(left, 816, "0", 20, MUTED, "din", "mm")
    label(right, 816, "6.4 s", 20, MUTED, "din", "rm")
    for x, k, title, col in [(1360, "vz_m_s", "卫星", GOLD), (1625, "tcp_vz_m_s", "夹爪", MINT)]:
        label(x, 872, title, 25, col)
        v = trace[k][t] * 1000
        label(x + 84, 870, f"{v if abs(v) >= 0.05 else 0:.1f}", 42, col, "din")
    stages = [
        (0, "自由漂移"),
        (START_MS, "机械臂接近"),
        (SYNC_MS, "速度匹配"),
        (CLOSE_MS, "闭爪随动" if close else "保持张开"),
        (BRAKE_MS, "平滑减速"),
        (STOP_MS, "保持检验" if close else "卫星漂离"),
    ]
    for i, (start, title) in enumerate(stages):
        end = stages[i + 1][0] if i + 1 < len(stages) else END_MS
        x = 40 + 309 * i
        active = start <= t < end or (t == end and i == len(stages) - 1)
        pen.rectangle((x, 953, x + 294, 958), fill="#263747")
        if t > start:
            pen.rectangle(
                (x, 953, x + round(294 * min(1, (t - start) / (end - start))), 958), fill=color
            )
        label(x, 999, f"0{i + 1}", 26, color if active else MUTED, "din")
        label(x + 53, 999, title, 26, INK if active else MUTED, "bold" if active else "normal")
    label(
        40,
        1050,
        "12 kg 自由刚体    ·    初速 80 mm/s    ·    初始自旋 1°/s    ·    仿真真值跟踪",
        20,
        MUTED,
    )
    label(1880, 1050, "地球背景  NASA  ISS036-E-036601", 19, MUTED, anchor="rm")
    if close and t >= result["both_ms"]:
        msg = "双指接触，继续随动" if t < BRAKE_MS else ("夹持减速" if t < STOP_MS else "检查相对运动")
        if t == END_MS:
            msg = "末秒保持通过"
    elif not close and t >= CLOSE_MS:
        msg = "夹爪未闭合，目标继续漂移"
    else:
        msg = (
            "卫星自由漂移"
            if t < START_MS
            else "追踪抓取销"
            if t < SYNC_MS
            else "匹配位置和速度"
            if t < CLOSE_MS
            else "发出闭爪指令"
        )
    width = pen.textlength(msg, font=font(24, "bold"))
    pen.rounded_rectangle((60, 132, 96 + width, 186), radius=6, fill="#0a1a29")
    label(78, 158, msg, 24, color, "bold")
    return page


def movie(out, name, preview=None):
    report = json.loads((out / "checks.json").read_text())
    result = report["trials"][name]
    source = out / (name + ".csv")
    if hashlib.sha256(source.read_bytes()).hexdigest() != report["sha256"][source.name]:
        raise ValueError("Trace changed. Re-run capture_run.py")
    trace = np.genfromtxt(source, names=True, delimiter=",")
    if result["initial_spin_x_deg_s"] != 1.0 or result["initial"]["qvel"][-4] != 0.080:
        raise ValueError("The captions require a launch speed of 80 mm/s and 1 deg/s")
    opt = mj.MjvOption()
    opt.sitegroup[:] = 0
    opt.geomgroup[3:] = 0
    with tempfile.TemporaryDirectory(dir=out) as temp, ExitStack() as stack:
        file = Path(temp) / (FILMS[name] + ".mp4")
        if preview is None:
            writer = cv2.VideoWriter(str(file), cv2.VideoWriter_fourcc(*"avc1"), FPS, (WIDTH, HEIGHT))
            if not writer.isOpened():
                raise RuntimeError("H.264 encoding unavailable in OpenCV")
            stack.callback(writer.release)
        else:
            preview.mkdir(exist_ok=True, parents=True)
        windows = []

        def render(m, d, t):
            if t % FRAME_MS or (preview is not None and t not in [0, 2400, 2800, 6400]):
                return
            if not windows:
                place_camera(
                    m, "service", np.array([-0.25, -1.85, 1.05]), np.array([-0.46, -0.16, 0.684]), 44
                )
                for w, h in [(1272, 812), (544, 348)]:
                    windows.append(
                        stack.enter_context(mj.Renderer(m, height=h, width=w, max_geom=4000))
                    )
            center = d.site("tcp").xpos.copy()
            place_camera(m, "inspection", center + [0.078, -0.29, 0.52], center, 19)
            mj.mj_camlight(m, d)
            pictures = []
            for window, cam in zip(windows, ["service", "inspection"]):
                window.update_scene(d, camera=cam, scene_option=opt)
                pictures.append(window.render())
            page = compose(*pictures, trace, t, name, result)
            if preview is None:
                writer.write(cv2.cvtColor(np.asarray(page), cv2.COLOR_RGB2BGR))
            else:
                page.save(preview / f"{name}_{t}.png")

        actual, log = simulate(close=name == "capture", spin=1.0, follow_spin=True, render=render)
        fields = np.column_stack([trace[k] for k in trace.dtype.names])
        np.testing.assert_allclose(log, fields, rtol=1e-10, atol=1e-10)
        if actual != result:
            raise ValueError("Rendering and original trial statistics differ")
        if preview is not None:
            return
        stack.close()
        video = cv2.VideoCapture(str(file))
        count = 0
        try:
            while True:
                ok, frame = video.read()
                if not ok:
                    break
                if frame.shape != (HEIGHT, WIDTH, 3):
                    raise ValueError("Invalid frame dimensions")
                count += 1
            if count != 1 + END_MS // FRAME_MS or video.get(cv2.CAP_PROP_FPS) != FPS:
                raise ArithmeticError(f"Incomplete rendering: {count} frames")
        finally:
            video.release()
        os.replace(file, out / file.name)
        print("Verified", file.name, count, "frames", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--preview", type=Path)
    args = parser.parse_args()
    for name in FILMS:
        movie(args.out, name, args.preview)

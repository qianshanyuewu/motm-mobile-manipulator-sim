"""核查 SPADES 的一个指定样本。输入为本地 HDF5，脚本本身不联网。

从项目根目录复现。示例使用 Python 3.13 和临时虚拟环境。
    TMP=$(mktemp -d)
    python3 -m venv "$TMP/venv"
    "$TMP/venv/bin/python" -m pip install numpy==2.2.6 h5py==3.15.1
    curl -fLsS https://huggingface.co/datasets/CVI2-UniLU/SPADES/resolve/1d8902947a37d688385d20a2f9830f3d19427aa3/Synthetic/RT000.h5 -o "$TMP/RT000.h5"
    "$TMP/venv/bin/python" sim/orbital_capture/audit_spades.py "$TMP/RT000.h5"

原始位姿节选的署名、
许可和时间基准说明随同名 JSON 一起保留。
"""

import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path

import h5py
import numpy as np

SOURCE = "https://huggingface.co/datasets/CVI2-UniLU/SPADES"
REVISION = "1d8902947a37d688385d20a2f9830f3d19427aa3"
SHA256 = "309d0e4a79a55be8ddf2e4ad8436748167d27ed9147155017658f206b1d63af0"
OUT = Path(__file__).resolve().parent / "generated" / "data"
HZ = 10
EXCERPT = 65  # 0 到 6.4 s，含两个端点，按数据卡的采样率解释
FIELDS = ("Tx", "Ty", "Tz", "Qx", "Qy", "Qz", "Qw")


def summary(x):
    return {"min": float(x.min()), "median": float(np.median(x)), "max": float(x.max())}


def motion(rows):
    position = np.column_stack([rows[k] for k in FIELDS[:3]]).astype(float)
    q = np.column_stack([rows[k] for k in FIELDS[3:]]).astype(float)
    norm = np.linalg.norm(q, axis=1)
    if not (np.isfinite(position).all() and np.allclose(norm, 1, atol=1e-6, rtol=0)):
        raise ValueError("存在无效位置或非单位四元数")
    # 仅计算角距离时归一化，避免 q 与 -q 表示同一姿态时出现虚假的跳变。
    q /= norm[:, None]
    dot = np.sum(q[:-1] * q[1:], axis=1)
    angle = 2 * np.arccos(np.clip(np.abs(dot), 0, 1))
    step = np.linalg.norm(np.diff(position, axis=0), axis=1)
    return {
        "poses": len(rows),
        "intervals": len(step),
        "range_m": summary(np.linalg.norm(position, axis=1)),
        "quaternion_norm": summary(norm),
        "opposite_sign_pairs": int((dot < 0).sum()),
        "step_mm": summary(step * 1000),
        "step_deg": summary(np.degrees(angle)),
        "assuming_10Hz": {
            "duration_s": len(step) / HZ,
            "speed_m_s": summary(step * HZ),
            "angular_speed_rad_s": summary(angle * HZ),
            "angular_speed_deg_s": summary(np.degrees(angle) * HZ),
        },
    }


def audit(path, out):
    with path.open("rb") as src:
        digest = hashlib.file_digest(src, "sha256").hexdigest()
    if digest != SHA256:
        raise ValueError(f"文件与已核查的 RT000.h5 不符，拒绝覆盖结果。实际 SHA-256 为 {digest}")
    with h5py.File(path, "r") as f:
        rows = f["labels/data"][:]
        events = f["events/ts"]
        event_info = {"count": len(events), "first": int(events[0]), "last": int(events[-1])}
    ticks = rows["timestamp"]
    deltas, counts = np.unique(np.diff(ticks), return_counts=True)
    if len(rows) < EXCERPT or len(deltas) != 1 or deltas[0] <= 0:
        raise ValueError("标签不够长或时间戳间隔不一致，无法按固定采样率计算")
    raw_interval = int(deltas[0])
    excerpt = rows[:EXCERPT]
    csv_path = out / "SPADES-RT000-excerpt.csv"
    result = {
        "source": {
            "title": "SPADES: A Realistic Spacecraft Pose Estimation Dataset using Event Sensing",
            "authors": ["Arunkumar Rathinam", "Haytam Qadadri", "Djamila Aouada"],
            "publisher": "CVI2-UniLU, University of Luxembourg",
            "paper": "https://doi.org/10.1109/ICRA57147.2024.10611231",
            "generation_method": "https://arxiv.org/pdf/2311.05310#page=3",
            "card": SOURCE,
            "revision": REVISION,
            "download": f"{SOURCE}/resolve/{REVISION}/Synthetic/RT000.h5",
            "license": "CC BY 4.0",
            "license_url": "https://creativecommons.org/licenses/by/4.0/",
            "sha256": digest,
            "bytes": path.stat().st_size,
        },
        "scope": "仅核查合成的 Proba-2 序列 RT000。固定相机下的插值运动，未包含机械臂接触。速度为逐帧弦长和最短姿态角差除以假定帧间隔。",
        "fields": "原文件 /labels/data，目标相对相机的平移 Tx Ty Tz（米），姿态四元数 Qx Qy Qz Qw（标量在末位）。",
        "raw_timestamps": {
            "first": int(ticks[0]),
            "last": int(ticks[-1]),
            "interval": raw_interval,
            "intervals": int(counts[0]),
            "event_ts": event_info,
        },
        "timebase": {
            "warning": "数据卡称帧率为 10 Hz，又称每个时间戳计数对应 100 µs。两者与样本的原始间隔无法同时成立。按 10 Hz 推算的速度仅供量级参考，未独立标定时钟。",
            "frame_interval_s_if_100us_per_tick": raw_interval * 1e-4,
            "frame_interval_s_if_10Hz": 1 / HZ,
            "us_per_tick_if_10Hz": 1e6 / (raw_interval * HZ),
        },
        "full": motion(rows),
        "excerpt": dict(
            file=csv_path.name,
            changes="从原始文件截取前 65 帧并转为 CSV，保留原始数值及字段顺序，不变换坐标，不归一化。按 10 Hz 对应 0 至 6.4 s，含两端。请随附本 JSON 中的署名和许可。",
            **motion(excerpt),
        ),
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "h5py": h5py.__version__,
        },
    }
    out.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as csvfile:
        writer = csv.writer(csvfile, lineterminator="\n")
        writer.writerow(["filename", *FIELDS, "timestamp"])
        for row in excerpt:
            writer.writerow(
                [row["filename"].decode(), *(float(row[k]) for k in FIELDS), int(row["timestamp"])]
            )
    (out / "SPADES-RT000.json").write_text(
        json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="核查 SPADES 合成序列 RT000，输出统计和原始位姿节选")
    parser.add_argument("file", type=Path, help="本地 RT000.h5")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    audit(args.file, args.out)

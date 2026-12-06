"""General instance segmentation and visible-surface RGB-D localization.

No color threshold, cylinder dimensions, or target-body ground truth is used here.
"""

from __future__ import annotations

from dataclasses import dataclass
import time

import cv2
import numpy as np
from ultralytics import YOLO


@dataclass
class Instance:
    label: str
    confidence: float
    mask: np.ndarray
    point_arm: np.ndarray | None
    pixel: tuple[int, int] | None
    depth_fraction: float


def localize_mask(mask, depth, intrinsics, translation, rotation):
    """Median of valid visible surface points in arm_frame, NOT full object center."""
    inner = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    valid = inner & np.isfinite(depth) & (depth > 0.05) & (depth < 3.0)
    fraction = valid.sum() / max(1, inner.sum())
    rows, cols = np.where(valid)
    if len(rows) < 30 or fraction < 0.5:
        return None, None, float(fraction)
    z = depth[valid].astype(float)
    median = np.median(z)
    mad = np.median(np.abs(z - median))
    keep = np.abs(z - median) <= max(0.015, 3.0 * 1.4826 * mad)
    rows, cols, z = rows[keep], cols[keep], z[keep]
    if len(z) < 30:
        return None, None, float(fraction)
    fx, fy, cx, cy = intrinsics
    camera_points = np.column_stack(((cols - cx) * z / fx, (cy - rows) * z / fy, -z))
    points = translation + camera_points @ rotation.T
    point = np.median(points, axis=0)
    return point, (int(np.median(cols)), int(np.median(rows))), float(fraction)


class YoloRGBD:
    def __init__(self, weights="yolo11n-seg.pt", confidence=0.35, device="cpu"):
        self.model = YOLO(weights)
        if self.model.task != "segment":
            raise ValueError("Use an instance segmentation checkpoint, e.g. yolo11n-seg.pt")
        self.confidence = confidence
        self.device = device

    def predict(self, rgb, depth, intrinsics, translation, rotation):
        start = time.perf_counter()
        result = self.model.predict(
            np.ascontiguousarray(rgb[:, :, ::-1]),
            conf=self.confidence,
            device=self.device,
            retina_masks=True,
            verbose=False,
        )[0]
        instances = []
        if result.masks is not None:
            for mask, box in zip(result.masks.data.cpu().numpy(), result.boxes):
                mask = cv2.resize(
                    mask, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST
                ) > 0.5
                point, pixel, fraction = localize_mask(
                    mask, depth, intrinsics, translation, rotation
                )
                instances.append(
                    Instance(
                        result.names[int(box.cls.item())],
                        float(box.conf.item()),
                        mask,
                        point,
                        pixel,
                        fraction,
                    )
                )
        return instances, (time.perf_counter() - start) * 1000.0

    @staticmethod
    def annotate(rgb, instances, elapsed_ms):
        output = rgb.copy()
        colors = [(50, 230, 100), (255, 160, 30), (100, 160, 255), (240, 100, 230)]
        for index, item in enumerate(instances):
            color = colors[index % len(colors)]
            output[item.mask] = (output[item.mask] * 0.65 + np.array(color) * 0.35).astype(np.uint8)
            contours, _ = cv2.findContours(
                item.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(output, contours, -1, color, 2)
            if item.pixel is not None:
                cv2.drawMarker(output, item.pixel, color, cv2.MARKER_CROSS, 16, 2)
        lines = [
            f"YOLO segmentation + RGB-D | {elapsed_ms:.0f} ms",
            "XYZ: visible surface, arm frame (m)",
        ]
        if not instances:
            lines += ["NO YOLO DETECTION - no 3D position"]
        for i, item in enumerate(instances[:5]):
            xyz = "invalid depth" if item.point_arm is None else ", ".join(f"{v:+.3f}" for v in item.point_arm)
            lines += [f"{i + 1}: {item.label} {item.confidence:.2f} | {xyz}"]
        for i, line in enumerate(lines):
            y = 22 + i * 22
            cv2.putText(output, line, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(output, line, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.drawMarker(
            output, (rgb.shape[1] // 2, rgb.shape[0] // 2), (255, 255, 255), cv2.MARKER_CROSS, 14, 1
        )
        return output

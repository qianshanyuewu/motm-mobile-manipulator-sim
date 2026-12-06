"""Live wrist_2 collar D435 camera with YOLO instance masks and RGB-D positions."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sim_root = str(_Path(__file__).resolve().parents[1])
if _sim_root not in _sys.path:
    _sys.path.insert(0, _sim_root)


import argparse
import json
from pathlib import Path
import time

import mujoco
import mujoco.viewer
import numpy as np

from camera_preview import CameraPreview
from run_static_grasp import HOME_Q
from run_visual_grasp import WristCameraGrasp, sample_table_position
from scene_builder import DEFAULT_PARAMS_YAML, load_scene


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=("home", "lab"), default="home", help="scene template")
    parser.add_argument("--params", type=Path, default=DEFAULT_PARAMS_YAML, help="robot_params.yaml path")
    parser.add_argument("--weights", default="yolo11n-seg.pt")
    parser.add_argument("--confidence", type=float, default=0.20)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--snapshot", type=Path, help="save one annotated image and JSON; no window")
    parser.add_argument("--candidates", action="store_true", help="preview point-cloud grasp hypotheses and collision screening")
    parser.add_argument("--viewer", action="store_true", help="show full simulation; on macOS run with mjpython")
    parser.add_argument("--hide-target", action="store_true")
    args = parser.parse_args()
    if not 0 < args.confidence <= 1:
        parser.error("--confidence must be in (0, 1]")

    from yolo_rgbd import YoloRGBD

    detector = YoloRGBD(args.weights, args.confidence, args.device)
    model, data, cfg = load_scene(scene=args.scene, params_path=args.params)
    if args.hide_target:
        model.geom("static_grasp_cylinder_vis").rgba[3] = 0.0

    img_w = int(cfg["wrist_camera"]["resolution"][0])
    img_h = int(cfg["wrist_camera"]["resolution"][1])
    default_xy = tuple(float(x) for x in cfg["grasp_target"]["default_xy_m"])

    viewer = None
    preview = None
    with mujoco.Renderer(model, height=img_h, width=img_w) as renderer:
        scene = WristCameraGrasp(model, data, renderer, cfg=cfg, scene_name=args.scene)
        scene.randomize_object(sample_table_position(np.random.default_rng(args.seed), center_xy=default_xy))
        scene.scene.move_joints(scene.scene.solve_ik(scene.observe_xyz, HOME_Q), 1.4)
        scene.scene.advance(0.2, render=False)

        from grasp_candidates import CandidatePlanner, draw_candidates

        planner = CandidatePlanner(model, scene.scene) if args.candidates else None
        candidates = []
        next_plan = 0.0
        if not args.snapshot:
            preview = CameraPreview()

        arm_root = model.body("shoulder_link").id
        robot_geoms = []
        for gid in range(model.ngeom):
            body = model.geom_bodyid[gid]
            while body:
                if body == arm_root:
                    robot_geoms.append(gid)
                    break
                body = model.body_parentid[body]

        try:
            if args.viewer and not args.snapshot:
                viewer = mujoco.viewer.launch_passive(model, data)
                sc = cfg["scenes"].get(args.scene, {})
                viewer.cam.lookat[:] = sc.get("viewer_lookat", [0.64, 0.10, 0.80])
                viewer.cam.distance = float(sc.get("viewer_distance", 2.65))
                viewer.cam.azimuth = float(sc.get("viewer_azimuth", 46.0))
                viewer.cam.elevation = float(sc.get("viewer_elevation", -19.0))
                viewer.sync()

            while (preview is None or preview.is_running()) and (viewer is None or viewer.is_running()):
                start = time.perf_counter()
                rgb, depth = scene.capture_rgbd()
                _, _, translation, rotation = scene.arm_camera_transform()
                instances, elapsed = detector.predict(
                    rgb, depth, (scene.fx, scene.fy, scene.cx, scene.cy), translation, rotation
                )

                renderer.enable_segmentation_rendering()
                renderer.update_scene(data, camera=scene.camera_id)
                segmentation = renderer.render().copy()
                renderer.disable_segmentation_rendering()

                self_mask = (
                    segmentation[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
                ) & np.isin(segmentation[:, :, 0], robot_geoms)
                instances = [
                    item
                    for item in instances
                    if (item.mask & self_mask).sum() / max(1, item.mask.sum()) < 0.5
                ]

                if planner is not None and time.perf_counter() >= next_plan:
                    targets = [item for item in instances if item.point_arm is not None]
                    candidates = (
                        planner.plan(scene, data, max(targets, key=lambda item: item.confidence), depth)
                        if targets
                        else []
                    )
                    next_plan = time.perf_counter() + 5.0
                    print("GRASP PREVIEW:", [(c.status, c.reason) for c in candidates], flush=True)
                if not instances:
                    candidates = []
                if viewer is not None and planner is not None:
                    draw_candidates(viewer, candidates)

                annotated = detector.annotate(rgb, instances, elapsed)
                if planner is not None:
                    import cv2

                    passed = sum(c.status == "screened" for c in candidates)
                    cv2.putText(
                        annotated,
                        f"PREVIEW: {passed}/{len(candidates)} screened | unknown backside",
                        (8, img_h - 25),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        (255, 255, 255),
                        1,
                        cv2.LINE_AA,
                    )
                if args.snapshot:
                    from PIL import Image

                    args.snapshot.parent.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(annotated).save(args.snapshot)
                    metadata = {
                        "scene": args.scene,
                        "grasp_candidates": [c.record() for c in candidates],
                        "inference_and_localization_ms": elapsed,
                        "instances": [
                            {
                                "label": x.label,
                                "confidence": x.confidence,
                                "visible_surface_arm_m": None if x.point_arm is None else x.point_arm.tolist(),
                                "valid_depth_fraction": x.depth_fraction,
                            }
                            for x in instances
                        ],
                    }
                    args.snapshot.with_suffix(".json").write_text(json.dumps(metadata, indent=2))
                    print(json.dumps(metadata, indent=2), flush=True)
                    break

                preview.show(
                    annotated,
                    depth,
                    f"[{args.scene}] Wrist D435 | YOLO + RGB-D | {len(instances)} instances | {elapsed:.0f} ms",
                )
                scene.scene.advance(0.05, render=False)
                if viewer is not None:
                    viewer.sync()
                time.sleep(max(0.0, 0.05 - (time.perf_counter() - start)))
        finally:
            if viewer is not None:
                viewer.close()
            if preview is not None:
                preview.close()


if __name__ == "__main__":
    main()

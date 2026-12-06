"""Modular MjSpec scene composer and real-hardware parameterizer.

Composes pure `robot_model.xml` + any scene in `scenes/*.xml` using `robot_params.yaml`
and MuJoCo's `MjSpec` API, keeping all dimensions synchronized across the robot,
cameras, gripper coupling, and workbench.

Examples:
    # Export default home scene to mobile_manipulator.xml
    .venv/bin/python scene_builder.py --scene home --export mobile_manipulator.xml

    # Preview calibrated geometry summary for lab scene
    .venv/bin/python scene_builder.py --scene lab
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np


SIM_DIR = Path(__file__).resolve().parent
DEFAULT_ROBOT_XML = SIM_DIR / "robot_model.xml"
DEFAULT_PARAMS_YAML = SIM_DIR / "robot_params.yaml"
SCENE_FILES = {
    "home": SIM_DIR / "scenes" / "home_dining.xml",
    "lab": SIM_DIR / "scenes" / "lab_table.xml",
    "empty": SIM_DIR / "scenes" / "empty.xml",
    "pick_place": SIM_DIR / "scenes" / "motm_pick_place.xml",
}


# ------------------------------------------------------------------------------
# Zero-dependency YAML loader (falls back cleanly when PyYAML is not installed)
# ------------------------------------------------------------------------------
def _parse_yaml_scalar(token: str):
    val = token.strip()
    if val.startswith("[") and val.endswith("]"):
        inner = val[1:-1].strip()
        if not inner:
            return []
        return [_parse_yaml_scalar(item) for item in inner.split(",")]
    if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
        return val[1:-1]
    low = val.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low in ("null", "none", "~"):
        return None
    try:
        return int(val)
    except ValueError:
        pass
    try:
        return float(val)
    except ValueError:
        return val


def _simple_yaml_load(text: str) -> dict:
    root: dict = {}
    stack: list[tuple[int, dict]] = [(-1, root)]
    for raw_line in text.splitlines():
        # Strip inline comments outside quotes
        in_quote = None
        clean = []
        for ch in raw_line:
            if ch in ("'", '"'):
                in_quote = None if in_quote == ch else (in_quote or ch)
            elif ch == "#" and in_quote is None:
                break
            clean.append(ch)
        line = "".join(clean).rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        stripped = line.strip()
        if ":" not in stripped:
            continue
        key, rest = stripped.split(":", 1)
        key = key.strip()
        rest = rest.strip()

        while len(stack) > 1 and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]
        if rest == "":
            child: dict = {}
            parent[key] = child
            stack.append((indent, child))
        else:
            parent[key] = _parse_yaml_scalar(rest)
    return root


def _deep_merge(base: dict, overrides: dict) -> dict:
    out = deepcopy(base)
    for k, v in overrides.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = deepcopy(v)
    return out


def load_robot_params(params_path: Path | str | None = None, overrides: dict | None = None) -> dict:
    path = DEFAULT_PARAMS_YAML if params_path is None else Path(params_path)
    text = path.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore
        cfg = yaml.safe_load(text)
    except ImportError:
        cfg = _simple_yaml_load(text)
    if overrides:
        cfg = _deep_merge(cfg, overrides)
    return cfg


# ------------------------------------------------------------------------------
# Clean XML composition (pure robot + standalone scene -> single MjSpec)
# ------------------------------------------------------------------------------
def _merge_robot_and_scene_xml(robot_xml_path: Path, scene_xml_path: Path, mount_link: str) -> str:
    """Merge standalone scene XML and pure robot XML without duplicate defaults/assets."""
    scene_root = ET.parse(scene_xml_path).getroot()
    robot_root = ET.parse(robot_xml_path).getroot()

    # Optional dynamic reparenting of wrist_rgbd_mount BEFORE MjSpec compilation
    if mount_link not in ("wrist_2_link", "wrist_3_link"):
        raise ValueError(f"Unsupported wrist_camera.mount_link={mount_link!r}; expected wrist_2_link or wrist_3_link")
    if mount_link == "wrist_3_link":
        w2 = robot_root.find(".//body[@name='wrist_2_link']")
        w3 = robot_root.find(".//body[@name='wrist_3_link']")
        cam_mount = w2.find("body[@name='wrist_rgbd_mount']") if w2 is not None else None
        if w2 is not None and w3 is not None and cam_mount is not None:
            w2.remove(cam_mount)
            w3.append(cam_mount)

    # Normalize compiler paths to SIM_DIR-relative so exported XML works directly in sim/
    compiler = scene_root.find("compiler")
    if compiler is None:
        compiler = ET.Element("compiler")
        scene_root.insert(0, compiler)
    compiler.set("angle", "radian")
    compiler.set("autolimits", "true")
    compiler.set("meshdir", "assets/meshes")
    compiler.set("texturedir", "assets/textures")
    scene_root.set("model", f"seer_amb150_ur5_2f85_{scene_xml_path.stem}")

    # Merge <default>: robot defaults are authoritative (visual/collision/ur5/2f85);
    # scene visual/collision classes already match robot's visual/collision defaults.
    scene_def = scene_root.find("default")
    robot_def = robot_root.find("default")
    if robot_def is not None:
        if scene_def is not None:
            scene_root.remove(scene_def)
        # Insert right after <visual> or <size> or <option> or <compiler>
        insert_idx = 0
        for idx, child in enumerate(list(scene_root)):
            if child.tag in ("compiler", "option", "size", "visual"):
                insert_idx = idx + 1
        scene_root.insert(insert_idx, deepcopy(robot_def))

    # Merge section elements by tag
    for tag in ("asset", "worldbody", "contact", "equality", "tendon", "actuator", "sensor"):
        r_sec = robot_root.find(tag)
        if r_sec is None:
            continue
        s_sec = scene_root.find(tag)
        if s_sec is None:
            s_sec = ET.SubElement(scene_root, tag)
        existing_names = {
            (el.tag, el.attrib.get("name"))
            for el in s_sec
            if el.attrib.get("name") is not None
        }
        for el in r_sec:
            key = (el.tag, el.attrib.get("name"))
            if key[1] is not None and key in existing_names:
                continue
            s_sec.append(deepcopy(el))

    return ET.tostring(scene_root, encoding="unicode")


def _quat_z_deg(deg: float) -> list[float]:
    rad = np.deg2rad(float(deg))
    return [float(np.cos(0.5 * rad)), 0.0, 0.0, float(np.sin(0.5 * rad))]


def _camera_xyaxes_from_pitch_deg(pitch_deg: float) -> list[float]:
    """Camera orientation inside wrist_rgbd_mount (+Y along gripper, +Z overhang)."""
    rad = np.deg2rad(float(pitch_deg))
    # X_cam = [1, 0, 0], Y_cam = [0, -sin(p), cos(p)] -> -Z_cam = [0, cos(p), sin(p)]
    return [1.0, 0.0, 0.0, 0.0, float(-np.sin(rad)), float(np.cos(rad))]


def _apply_params_to_spec(spec: mujoco.MjSpec, cfg: dict, scene_name: str) -> None:
    """Apply all real-hardware measurements from robot_params.yaml onto MjSpec."""
    base_cfg = cfg["base"]
    cab_cfg = cfg["cabinet"]
    arm_cfg = cfg["arm_mount"]
    cam_cfg = cfg["wrist_camera"]
    grip_cfg = cfg["gripper"]
    target_cfg = cfg["grasp_target"]
    scenes_cfg = cfg["scenes"]

    # 1. AMB-150 base & wheels
    wheel_r = float(base_cfg["wheel_radius_m"])
    wheel_sep = float(base_cfg["wheel_separation_m"])
    deck_h = float(base_cfg["deck_height_m"])

    mobile_base = spec.body("mobile_base")
    mobile_base.pos = [0.0, 0.0, wheel_r]
    mobile_base.mass = float(base_cfg["chassis_mass_kg"])

    left_w = spec.body("left_wheel")
    right_w = spec.body("right_wheel")
    left_w.pos = [0.0, +0.5 * wheel_sep, 0.0]
    right_w.pos = [0.0, -0.5 * wheel_sep, 0.0]
    for gname in ("left_tire_vis", "left_tire", "right_tire_vis", "right_tire"):
        g = spec.geom(gname)
        g.size[0] = wheel_r
    spec.geom("left_tire").mass = float(base_cfg["wheel_mass_kg"])
    spec.geom("right_tire").mass = float(base_cfg["wheel_mass_kg"])

    # Keep caster bottoms flush with floor z = 0
    caster_r = 0.025
    caster_z = -(wheel_r - caster_r)
    for cname in ("caster_fl", "caster_fr", "caster_rl", "caster_rr"):
        c = spec.geom(cname)
        c.pos = [c.pos[0], c.pos[1], caster_z]

    # 2. Equipment cabinet height (top_height_world_m automatically drives every cabinet geom & arm_mount!)
    cab_base_local_z = deck_h - wheel_r
    cab_height = float(cab_cfg["top_height_world_m"]) - deck_h
    if cab_height <= 0.10:
        raise ValueError(f"cabinet.top_height_world_m ({cab_cfg['top_height_world_m']}) must exceed base deck ({deck_h})")

    cab = spec.body("equipment_cabinet")
    cab.pos = [0.0, 0.0, cab_base_local_z]
    cab.mass = float(cab_cfg["mass_kg"])
    cab.ipos = [-0.02, 0.0, 0.5 * cab_height]

    plinth_h = 0.036
    top_plate_h = 0.010
    body_h = cab_height - plinth_h - top_plate_h
    body_cz = plinth_h + 0.5 * body_h
    body_hz = 0.5 * body_h

    for gname in ("cabinet_long_vis", "cabinet_cross_vis",
                  "cabinet_c_fl_vis", "cabinet_c_fr_vis", "cabinet_c_rl_vis", "cabinet_c_rr_vis"):
        g = spec.geom(gname)
        g.pos = [g.pos[0], g.pos[1], body_cz]
        if g.type == mujoco.mjtGeom.mjGEOM_BOX:
            g.size = [g.size[0], g.size[1], body_hz]
        else:
            g.size = [g.size[0], body_hz, 0.0]

    # Side doors centered vertically on cabinet body
    door_hz = min(0.210, 0.43 * body_h)
    for gname, dh in (("door_seam_r", door_hz + 0.005), ("door_panel_r", door_hz),
                      ("door_seam_l", door_hz + 0.005), ("door_panel_l", door_hz)):
        g = spec.geom(gname)
        g.pos = [g.pos[0], g.pos[1], body_cz]
        g.size = [g.size[0], g.size[1], dh]
    for h1 in ("door_hinge_r1", "door_hinge_l1"):
        g = spec.geom(h1)
        g.pos = [g.pos[0], g.pos[1], body_cz + 0.66 * door_hz]
    for h2 in ("door_hinge_r2", "door_hinge_l2"):
        g = spec.geom(h2)
        g.pos = [g.pos[0], g.pos[1], body_cz - 0.66 * door_hz]
    for latch in ("door_latch_r", "door_latch_l"):
        g = spec.geom(latch)
        g.pos = [g.pos[0], g.pos[1], body_cz]

    # Stainless top plate & checkerboard flush at z = cab_height
    top_cz = cab_height - 0.5 * top_plate_h
    for gname, dz in (("top_plate_long_vis", 0.0), ("top_plate_cross_vis", -4e-5),
                      ("top_plate_c_fl_vis", -2e-5), ("top_plate_c_fr_vis", -2e-5),
                      ("top_plate_c_rl_vis", -2e-5), ("top_plate_c_rr_vis", -2e-5)):
        g = spec.geom(gname)
        g.pos = [g.pos[0], g.pos[1], top_cz + dz]
    spec.geom("calib_paper_margin").pos = [0.155, 0.0, cab_height + 0.0005]
    spec.geom("calib_checkerboard").pos = [0.155, 0.0, cab_height + 0.0012]

    # Cabinet collision primitives (1 mm inset)
    col_hz = 0.5 * (cab_height - 0.002)
    for gname in ("cabinet_long_col", "cabinet_cross_col",
                  "cabinet_c_fl_col", "cabinet_c_fr_col", "cabinet_c_rl_col", "cabinet_c_rr_col"):
        g = spec.geom(gname)
        g.pos = [g.pos[0], g.pos[1], col_hz]
        if g.type == mujoco.mjtGeom.mjGEOM_BOX:
            g.size = [g.size[0], g.size[1], col_hz]
        else:
            g.size = [g.size[0], col_hz, 0.0]

    # 3. UR5 arm_mount pose & arm_frame chassis-aligned site
    yaw_deg = float(arm_cfg["yaw_deg"])
    arm_mount = spec.body("arm_mount")
    arm_mount.pos = [float(arm_cfg["offset_x_m"]), float(arm_cfg["offset_y_m"]), cab_height]
    arm_mount.quat = _quat_z_deg(yaw_deg)
    spec.site("arm_frame").quat = _quat_z_deg(-yaw_deg)

    # 4. Wrist D435 camera mount, bracket collider, intrinsics & 50 mm stereo IR pair
    cam_mount = spec.body("wrist_rgbd_mount")
    cam_mount.pos = [float(x) for x in cam_cfg["collar_offset_m"]]

    plate_pos = [float(x) for x in cam_cfg["top_plate_offset_m"]]
    plate_sz = [float(x) for x in cam_cfg["top_plate_half_size_m"]]
    for gname in ("rgbd_top_plate_vis", "rgbd_plate_col"):
        g = spec.geom(gname)
        g.pos = plate_pos
        g.size = plate_sz

    h_pos = [float(x) for x in cam_cfg["housing_offset_m"]]
    for gname in ("rgbd_housing_vis", "rgbd_housing_col"):
        spec.geom(gname).pos = h_pos
    spec.geom("rgbd_bezel_vis").pos = [h_pos[0], h_pos[1] + 0.0125, h_pos[2]]

    half_b = 0.5 * float(cam_cfg["stereo_baseline_m"])
    opt_pos = [float(x) for x in cam_cfg["optical_center_offset_m"]]
    spec.geom("rgbd_lens_ir_l").pos = [opt_pos[0] - half_b, opt_pos[1] - 0.0005, opt_pos[2]]
    spec.geom("rgbd_lens_ir_r").pos = [opt_pos[0] + half_b, opt_pos[1] - 0.0005, opt_pos[2]]
    spec.geom("rgbd_lens_rgb").pos = [opt_pos[0] + half_b + 0.010, opt_pos[1] - 0.0005, opt_pos[2]]

    xyaxes = _camera_xyaxes_from_pitch_deg(float(cam_cfg["pitch_deg"]))
    fovy = float(cam_cfg["fovy_deg"])
    res = [int(cam_cfg["resolution"][0]), int(cam_cfg["resolution"][1])]

    for cname, dx in (("realsense_d435i", 0.0), ("d435_ir_left", -half_b), ("d435_ir_right", +half_b)):
        cam = spec.camera(cname)
        cam.pos = [opt_pos[0] + dx, opt_pos[1], opt_pos[2]]
        cam.alt.xyaxes = xyaxes
        cam.fovy = fovy
        cam.resolution = res

    # 5. Black Robotiq cylindrical coupling + 2F-85 TCP & hull vertex cap
    coup_len = float(grip_cfg["coupling_length_m"])
    coup_rad = float(grip_cfg["coupling_radius_m"])
    coup_mass = float(grip_cfg["coupling_mass_kg"])

    rmount = spec.body("robotiq_mount")
    rmount.mass = coup_mass
    rmount.ipos = [0.0, 0.0, 0.5 * coup_len]
    for gname in ("robotiq_coupling_vis", "robotiq_coupling_col"):
        g = spec.geom(gname)
        g.pos = [0.0, 0.0, 0.5 * coup_len]
        g.size = [coup_rad, 0.5 * coup_len, 0.0]
    spec.geom("robotiq_coupling_led").pos = [0.0, -(coup_rad - 0.0003), 0.32 * coup_len]

    # base_mount sits right at distal face of coupling (base_mount.stl extends -7 mm back)
    spec.body("base_mount").pos = [0.0, 0.0, coup_len + 0.007]

    tcp_z = float(grip_cfg["tcp_z_in_base_m"])
    spec.site("tcp").pos = [0.0, 0.0, tcp_z]
    spec.site("pinch").pos = [0.0, 0.0, tcp_z]

    max_hv = int(grip_cfg.get("collision_maxhullvert", 64))
    for mname in ("g2f85_base_mount_col_mesh", "g2f85_base_col_mesh", "g2f85_driver_col_mesh",
                  "g2f85_coupler_col_mesh", "g2f85_follower_col_mesh", "g2f85_spring_link_col_mesh"):
        spec.mesh(mname).maxhullvert = max_hv

    # 6. Scene workbench height & grasp target synchronization
    table_top_z = float(scenes_cfg["table_top_z_m"])
    t_rad = float(target_cfg["radius_m"])
    t_hh = float(target_cfg["half_height_m"])
    t_xy = [float(target_cfg["default_xy_m"][0]), float(target_cfg["default_xy_m"][1])]

    table_body = spec.body("grasp_table")
    table_top_geom = spec.geom("grasp_tabletop")
    if table_body is not None and table_top_geom is not None:
        cur_top = table_body.pos[2] + table_top_geom.pos[2] + table_top_geom.size[2]
        dz_table = table_top_z - cur_top
        if abs(dz_table) > 1e-6:
            table_body.pos = [table_body.pos[0], table_body.pos[1], table_body.pos[2] + dz_table]
            props_body = spec.body("tabletop_household_props")
            if props_body is not None:
                props_body.pos = [props_body.pos[0], props_body.pos[1], table_top_z]

    obj = spec.body("static_grasp_object")
    if obj is not None:
        if scene_name == "pick_place":
            obj.pos = [obj.pos[0], obj.pos[1], table_top_z + t_hh]
        else:
            obj.pos = [t_xy[0], t_xy[1], table_top_z + t_hh]
        cyl_vis = spec.geom("static_grasp_cylinder_vis")
        if cyl_vis is not None:
            cyl_vis.size = [t_rad, t_hh, 0.0]
        cyl_col = spec.geom("static_grasp_cylinder")
        if cyl_col is not None:
            cyl_col.size = [t_rad, t_hh, 0.0]
            cyl_col.mass = float(target_cfg["mass_kg"])
        ring = spec.geom("tumbler_base_ring_vis")
        if ring is not None:
            ring.pos = [0.0, 0.0, -(t_hh - 0.004)]
            ring.size = [t_rad + 0.0002, 0.0035, 0.0]

    # Sync global viewer framing & tighten depth-buffer near/far planes for high-precision RGB-D
    # (Default zfar=50 * extent~14.7m puts far plane at ~735m, wasting depth precision on macOS GL)
    spec.visual.map.znear = float(scenes_cfg.get("depth_znear_ratio", 0.004))
    spec.visual.map.zfar = float(scenes_cfg.get("depth_zfar_ratio", 1.2))
    sc_view = scenes_cfg.get(scene_name)
    if isinstance(sc_view, dict):
        if "viewer_azimuth" in sc_view:
            spec.visual.global_.azimuth = float(sc_view["viewer_azimuth"])
        if "viewer_elevation" in sc_view:
            spec.visual.global_.elevation = float(sc_view["viewer_elevation"])


def build_spec(
    scene: str = "home",
    params_path: Path | str | None = None,
    overrides: dict | None = None,
) -> tuple[mujoco.MjSpec, dict]:
    if scene not in SCENE_FILES:
        raise ValueError(f"Unknown scene {scene!r}. Choose from: {sorted(SCENE_FILES)}")
    cfg = load_robot_params(params_path=params_path, overrides=overrides)
    mount_link = str(cfg["wrist_camera"]["mount_link"])

    merged_xml = _merge_robot_and_scene_xml(DEFAULT_ROBOT_XML, SCENE_FILES[scene], mount_link=mount_link)
    # Use a temporary virtual file root inside SIM_DIR so relative meshdir/texturedir resolve cleanly
    spec = mujoco.MjSpec.from_string(merged_xml)
    spec.meshdir = str(SIM_DIR / "assets" / "meshes")
    spec.texturedir = str(SIM_DIR / "assets" / "textures")
    _apply_params_to_spec(spec, cfg, scene_name=scene)
    return spec, cfg


def load_scene(
    scene: str = "home",
    params_path: Path | str | None = None,
    overrides: dict | None = None,
) -> tuple[mujoco.MjModel, mujoco.MjData, dict]:
    spec, cfg = build_spec(scene=scene, params_path=params_path, overrides=overrides)
    model = spec.compile()
    data = mujoco.MjData(model)
    return model, data, cfg


def export_xml(
    output_path: Path | str,
    scene: str = "home",
    params_path: Path | str | None = None,
    overrides: dict | None = None,
) -> Path:
    spec, _ = build_spec(scene=scene, params_path=params_path, overrides=overrides)
    # Compile once before serializing, then rewrite absolute asset paths back to portable relative paths
    spec.compile()
    xml_text = spec.to_xml()
    xml_text = xml_text.replace(str(SIM_DIR / "assets" / "meshes"), "assets/meshes")
    xml_text = xml_text.replace(str(SIM_DIR / "assets" / "textures"), "assets/textures")
    out = Path(output_path)
    out.write_text(xml_text, encoding="utf-8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Build, verify, or export parameterized robot + scene MJCF.")
    parser.add_argument("--scene", choices=sorted(SCENE_FILES), default="home", help="scene template to compose")
    parser.add_argument("--params", type=Path, default=DEFAULT_PARAMS_YAML, help="path to robot_params.yaml")
    parser.add_argument("--export", type=Path, help="export compiled portable XML to this path")
    args = parser.parse_args()

    model, data, cfg = load_scene(scene=args.scene, params_path=args.params)
    mujoco.mj_forward(model, data)

    arm_z = float(data.site("arm_frame").xpos[2])
    arm_x = float(data.site("arm_frame").xpos[0])
    flange_tcp = float(np.linalg.norm(data.site("tcp").xpos - data.site("flange").xpos))
    mount_parent = model.body(model.body("wrist_rgbd_mount").parentid[0]).name

    print(f"Scene '{args.scene}' compiled cleanly via MjSpec from {args.params.name}:")
    print(f"  Robot total mass       : {model.body('mobile_base').subtreemass[0]:.2f} kg")
    print(f"  UR5 mount world (x, z) : ({arm_x:+.3f}, {arm_z:.3f}) m  [front-bumper clearance = {0.40 - arm_x:.3f} m]")
    print(f"  Flange -> TCP length   : {flange_tcp * 1000:.1f} mm")
    print(f"  D435 mount parent link : {mount_parent}  (fovy={model.camera('realsense_d435i').fovy[0]:.1f} deg)")
    print(f"  Compiled geoms/meshes  : {model.ngeom} geoms, {model.nmesh} meshes")

    if args.export is not None:
        out = export_xml(args.export, scene=args.scene, params_path=args.params)
        print(f"  Exported portable XML  : {out}")


if __name__ == "__main__":
    main()

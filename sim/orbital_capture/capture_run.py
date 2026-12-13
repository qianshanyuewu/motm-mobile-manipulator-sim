"""Run the pursuit, its open-finger control, and one-factor checks.

Uses only the MJCF, pursuit controller, MuJoCo and NumPy. All logged positions
and derivatives are taken at the pre-integration instant, never from qpos[t+1].
"""

import argparse
import hashlib
import json
import platform
from pathlib import Path

import mujoco as mj
import numpy as np

import pursuit as ctl

HERE = Path(__file__).resolve().parent
OUT = HERE / "generated"
PADS = tuple(f"{side}_pad{i}" for side in ("left", "right") for i in (1, 2))
TIMES = {
    k: getattr(ctl, k) for k in ("START_MS", "SYNC_MS", "CLOSE_MS", "BRAKE_MS", "STOP_MS", "END_MS")
}


def first(mask):
    ids = np.flatnonzero(mask)
    return int(ids[0]) if ids.size else None


def norm(v):
    return np.linalg.norm(v, axis=-1)


def angles(a, b):
    cosine = ((a * b).sum(axis=(-1, -2)) - 1) / 2
    return np.arccos(np.clip(cosine, -1, 1))


def simulate(close=True, spin=0.0, friction=1.8, follow_spin=False, render=None):
    m = mj.MjModel.from_xml_path(str(ctl.XML))
    pads = {m.geom(k).id: i // 2 for i, k in enumerate(PADS)}
    for i in pads:
        m.geom_friction[i, 0] = friction
    d = ctl.initialize(m)
    free = d.joint("target_freejoint")
    free.qvel[3] = np.deg2rad(spin)
    mj.mj_forward(m, d)
    target, tcp = d.body("target_payload"), d.site("tcp")
    pin_id, bus_id = m.geom("grapple_pin_col").id, m.geom("payload_body_col").id
    sensor, vel, tv = np.zeros((3, 6))
    a, b = (d.geom(k).xpos for k in PADS[::2])
    initial = {"qpos": d.qpos.tolist(), "qvel": d.qvel.tolist(), "ctrl": d.ctrl.tolist()}
    n = ctl.END_MS + 1
    pos, pin, vpin, tip, vtip, rel = np.zeros((6, n, 3))
    pose, motion, R, force = np.zeros((n, 4)), np.zeros((n, 6)), np.zeros((n, 3, 3)), np.zeros((n, 2))
    gap, other, hit, friction_used = np.zeros(n), np.zeros(n, bool), np.zeros(n, bool), set()
    forbidden_pair = None
    for t in ctl.run(m, d, close=close, follow_spin=follow_spin):
        B = target.xmat.reshape(3, 3)
        T = tcp.xmat.reshape(3, 3)
        mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_BODY, target.id, vel, 0)
        mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_SITE, tcp.id, tv, 0)
        pos[t], pose[t] = target.xpos, target.xquat
        motion[t, :3], motion[t, 3:] = vel[3:], B.T @ vel[:3]
        offset = -ctl.PIN_DEPTH * B[:, 2]
        pin[t], vpin[t] = pos[t] + offset, vel[3:] + np.cross(vel[:3], offset)
        tip[t], vtip[t] = tcp.xpos, tv[3:]
        rel[t], R[t] = T.T @ (pos[t] - tip[t]), T.T @ B
        gap[t] = np.linalg.norm(a - b)
        for j, c in enumerate(d.contact):
            pair = (c.geom1, c.geom2)
            if bus_id in pair:
                other[t] = True
            if (
                bus_id in pair or (pin_id in pair and not any(g in pads for g in pair))
            ) and forbidden_pair is None:
                forbidden_pair = [m.geom(i).name or m.body(m.geom_bodyid[i]).name for i in pair]
            if pin_id not in pair:
                continue
            hit[t] = True
            g = c.geom2 if c.geom1 == pin_id else c.geom1
            if g not in pads:
                other[t] = True
                continue
            mj.mj_contactForce(m, d, j, sensor)
            force[t, pads[g]] += sensor[0]
            friction_used.add(float(c.friction[0]))
        if render is not None:
            render(m, d, t)
    if t != ctl.END_MS or not np.isfinite(motion).all() or not np.isfinite(force).all():
        raise ArithmeticError("Invalid or incomplete simulation")

    last = slice(-1001, None, 10)
    f, r, x = force[last], R[last], rel[last]
    shift = 1000 * norm(x - x[0]).max()
    rotate = angles(r, r[0]).max()
    speed = 1e5 * norm(np.diff(x, axis=0)).max()
    spin_rate = 100 * angles(r[1:], r[:-1]).max()
    travel = 1000 * (gap[0] - gap[last]).min()
    both = force.min(axis=1) >= 0.5
    one = first(force.max(axis=1) >= 0.5)
    pair_ms = first(both)
    sustain = int(np.flatnonzero(~both)[-1] + 1) if both[-1] else None
    if other.any():
        outcome = "other_contact"
    elif one is None:
        outcome = "no_pad_force"
    elif f.min() < 0.5 or travel < 2:
        outcome = "not_held"
    elif shift > 10 or rotate > 0.1 or speed > 20 or spin_rate > 0.2:
        outcome = "unstable"
    else:
        outcome = "held"

    diff = 1000 * norm(pin - tip)
    dv = 1000 * norm(vpin - vtip)
    window = slice(ctl.CLOSE_MS - 200, ctl.CLOSE_MS + 1)
    synced = bool(diff[window].max() <= 2 and dv[window].max() <= 5)
    finish = ctl.BRAKE_MS
    ref = pos[0] + np.arange(n)[:, None] * motion[0, :3] * 0.001
    begin = first(hit | other)
    pre = slice(0, begin)
    details = {
        "close": close,
        "follow_spin": follow_spin,
        "first_forbidden_pair": forbidden_pair,
        "initial_spin_x_deg_s": spin,
        "pad_friction": friction,
        "contact_friction": sorted(friction_used),
        "initial": initial,
        "first_target_contact_ms": begin,
        "first_pad_ms": one,
        "both_ms": pair_ms,
        "sustained_to_end_ms": sustain,
        "first_forbidden_ms": first(other),
        "sync_pass": synced,
        "sync_max_mm": diff[window].max(),
        "sync_max_mm_s": dv[window].max(),
        "at_command_mm": diff[ctl.CLOSE_MS],
        "at_command_mm_s": dv[ctl.CLOSE_MS],
        "first_touch_mm_s": None if one is None else dv[one],
        "max_free_translation_error_mm": 1000 * norm(pos[pre] - ref[pre]).max(),
        "peak_single_pad_N": force.max(),
        "final_min_pad_N": f.min(),
        "final_min_travel_mm": travel,
        "final_shift_mm": shift,
        "final_turn_rad": rotate,
        "final_max_relative_mm_s": speed,
        "final_max_relative_rad_s": spin_rate,
        "end_speed_mm_s": 1000 * norm(motion[-1, :3]),
        "end_spin_rad_s": norm(motion[-1, 3:]),
        "final_com_z_m": pos[-1, 2],
        "end_pin_offset_mm": diff[-1],
        "outcome": outcome,
    }
    if pair_ms is not None and pair_ms < finish:
        details.update(
            both_to_brake_ms=finish - pair_ms,
            both_to_brake_min_N=force[pair_ms : finish + 1].min(),
            tcp_rise_mm=1000 * (tip[finish, 2] - tip[pair_ms, 2]),
            pin_rise_mm=1000 * (pin[finish, 2] - pin[pair_ms, 2]),
        )
    log = np.column_stack(
        (np.arange(n), pos, pose, motion, pin, tip, vpin, vtip, force, diff, dv, gap * 1000, other)
    )
    return details, log


COLUMNS = (
    "t_ms,x_m,y_m,z_m,qw,qx,qy,qz,vx_m_s,vy_m_s,vz_m_s,wx_body_rad_s,wy_body_rad_s,"
    "wz_body_rad_s,pin_x_m,pin_y_m,pin_z_m,tcp_x_m,tcp_y_m,tcp_z_m,"
    "pin_vx_m_s,pin_vy_m_s,pin_vz_m_s,tcp_vx_m_s,tcp_vy_m_s,tcp_vz_m_s,"
    "left_N,right_N,pin_tcp_mm,delta_v_mm_s,pad_center_distance_mm,other_contact"
)


def verify_pair(results, traces, prefix):
    c, o = results[prefix + "capture"], results[prefix + "open"]
    if (
        c["initial"] != o["initial"]
        or c["outcome"] != "held"
        or not c["sync_pass"]
        or c["first_target_contact_ms"] is None
        or c["first_target_contact_ms"] <= ctl.CLOSE_MS
        or c.get("both_to_brake_min_N", 0) < 0.5
        or o["first_target_contact_ms"] is not None
        or o["max_free_translation_error_mm"] > 1e-5
    ):
        raise ArithmeticError("Check the paired capture and open-control results before publishing")
    free = traces[prefix + "open"]
    # q(t) = q0 * Rx(wt) for a spin around the local principal X axis.
    w, x, y, z = free[0, 4:8]
    angle = np.deg2rad(o["initial_spin_x_deg_s"]) * free[:, 0, None] / 2000
    expected = np.cos(angle) * [w, x, y, z] + np.sin(angle) * [-x, w, z, -y]
    np.testing.assert_allclose(abs((expected * free[:, 4:8]).sum(axis=1)), 1, rtol=0, atol=1e-10)
    np.testing.assert_allclose(
        traces[prefix + "capture"][: ctl.CLOSE_MS + 1],
        traces[prefix + "open"][: ctl.CLOSE_MS + 1],
        rtol=0,
        atol=1e-10,
    )


def generate(out):
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    traces = {}
    variants = {
        "linear_capture": {},
        "linear_open": {"close": False},
        "friction": {"friction": 0.9},
        "fixed_wrist": {"spin": 1.0},
        "capture": {"spin": 1.0, "follow_spin": True},
        "open": {"spin": 1.0, "follow_spin": True, "close": False},
        "spin_check": {"spin": 1.5, "follow_spin": True},
    }
    for name, kw in variants.items():
        details, trace = simulate(**kw)
        results[name] = details
        if name in ("capture", "open", "linear_capture", "linear_open", "fixed_wrist"):
            traces[name] = trace
        print(
            name, details["outcome"], "unexpected contact", details["first_forbidden_pair"], flush=True
        )
    for prefix in ("linear_", ""):
        verify_pair(results, traces, prefix)
    if results["fixed_wrist"]["initial"] != results["capture"]["initial"]:
        raise ValueError("Fixed-wrist case must have the same initial state as the capture")
    c, o = results["capture"], results["open"]
    for name, trace in traces.items():
        np.savetxt(
            out / (name + ".csv"), trace, delimiter=",", fmt="%.12g", header=COLUMNS, comments=""
        )
    files = [ctl.XML, Path(ctl.__file__), Path(__file__), *(out / (n + ".csv") for n in traces)]
    report = {
        "python": platform.python_version(),
        "mujoco": mj.__version__,
        "numpy": np.__version__,
        "times_ms": TIMES,
        "step_ms": 1,
        "frame": "world, quaternion wxyz, omega in body",
        "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        "final_z_difference_mm": 1000 * (o["final_com_z_m"] - c["final_com_z_m"]),
        "trials": results,
    }
    (out / "checks.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    generate(parser.parse_args().out)

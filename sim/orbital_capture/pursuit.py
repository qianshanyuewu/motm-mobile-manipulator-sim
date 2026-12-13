"""Fixed-base UR5 pursuing the free 12 kg satellite in orbital_capture.xml.

Straight-line translation with a fixed grasp orientation or body-X spin tracking.
Only initialize() writes a configuration. In run() the only commands are to
six arm servos and one finger actuator, including after physical contact.
"""

from math import cos, sin
from pathlib import Path

import mujoco as mj
import numpy as np

XML = Path(__file__).resolve().parent / "model" / "orbital_capture.xml"
PIN_DEPTH = 0.205  # centre-of-mass to the chosen contact section, in metres
SPEED = 0.080
START_MS, SYNC_MS, CLOSE_MS = 600, 2100, 2500
BRAKE_MS, STOP_MS, END_MS = 3300, 4900, 6400


def _jacobian(m, d, tcp):
    jac = np.empty((6, m.nv))
    mj.mj_jacSite(m, d, jac[:3], jac[3:], tcp.id)
    arm = jac[:, :6]
    # Calibrated only for this short, well-conditioned path (nominal peak ~13
    # with metres and radians). Abort a badly scaled solve instead of clipping
    # a potentially very large joint command and reporting a nominal trial.
    if not np.isfinite(arm).all() or np.linalg.cond(arm) > 1e3:
        raise ArithmeticError(f"Near-singular arm Jacobian at {d.time:.3f} s")
    return arm


def _command_arm(m, d, command):
    lo, hi = m.actuator_ctrlrange[:6].T
    if not np.all((lo <= command) & (command <= hi)):
        raise ArithmeticError(f"Invalid arm servo command at {d.time:.3f} s")
    d.ctrl[:6] = command


def _rotation_error(current, desired):
    # First-order rotation vector in world coordinates, for small errors.
    skew = desired @ current.T
    return 0.5 * np.array([skew[2, 1] - skew[1, 2], skew[0, 2] - skew[2, 0], skew[1, 0] - skew[0, 1]])


def initialize(m):
    """Return a fresh state with the TCP retracted and the target in free flight."""
    if not (
        np.isclose(m.opt.timestep, 0.001, atol=1e-12, rtol=0)
        and not m.opt.gravity.any()
        and m.nu == 7
        and np.array_equal(m.actuator_trnid[:6, 0], np.arange(6))
    ):
        raise ValueError("Expected the fixed-base 1 ms zero-gravity orbital model")
    d = mj.MjData(m)
    mj.mj_resetDataKeyframe(m, d, m.key("pass_206").id)
    mj.mj_forward(m, d)
    tcp = d.site("tcp")
    origin = tcp.xpos.copy()
    rot = tcp.xmat.reshape(3, 3).copy()
    v = np.array([0.0, 0.0, SPEED])
    obj = d.joint("target_freejoint")
    obj.qpos[:3] = origin + PIN_DEPTH * rot[:, 2] - v * (CLOSE_MS / 1000)
    mj.mju_mat2Quat(obj.qpos[3:], tcp.xmat)
    obj.qvel[:3], obj.qvel[3:] = v, 0

    # Solve the initial arm pose once. The target is already clear of the fingers.
    home = origin - 0.20 * rot[:, 2] - 0.23 * rot[:, 0]
    for _ in range(20):
        mj.mj_forward(m, d)
        error = np.r_[home - tcp.xpos, _rotation_error(tcp.xmat.reshape(3, 3), rot)]
        if np.linalg.norm(error) < 1e-10:
            break
        dq = np.linalg.solve(_jacobian(m, d, tcp), error)
        d.qpos[:6] += dq / max(1.0, np.max(np.abs(dq)) / 0.18)
    else:
        raise ArithmeticError("Initial arm IK did not converge")
    _command_arm(m, d, d.qpos[:6])
    mj.mj_forward(m, d)
    if d.ncon:
        raise ValueError("Initial arm pose is in collision")
    return d


def _blend(ms):
    u = min(1.0, max(0.0, (ms - START_MS) / (SYNC_MS - START_MS)))
    blend = u**3 * (10 - 15 * u + 6 * u**2)
    rate = 30 * u**2 * (1 - u) ** 2 * 1000 / (SYNC_MS - START_MS)
    return blend, rate


def _coast_and_brake(ms):
    cruise = (min(ms, BRAKE_MS) - CLOSE_MS) / 1000
    duration = (STOP_MS - BRAKE_MS) / 1000
    u = min(1.0, max(0.0, (ms - BRAKE_MS) / (STOP_MS - BRAKE_MS)))
    # Cubic speed ramp 1 -> 0 with zero slope at both ends, exactly integrated.
    elapsed = cruise + duration * (u - u**3 + 0.5 * u**4)
    return elapsed, 1 - 3 * u**2 + 2 * u**3


def _reference(ms, home, pin, velocity):
    """Return TCP position and velocity in world coordinates (m, m/s).

    Through CLOSE_MS the inputs describe the current moving pin. Thereafter
    they stay at the last observation to avoid chasing a contact disturbance.
    """
    if ms <= CLOSE_MS:
        blend, rate = _blend(ms)
        return home + blend * (pin - home), blend * velocity + rate * (pin - home)
    elapsed, scale = _coast_and_brake(ms)
    return pin + elapsed * velocity, scale * velocity


def _rx(a):
    return np.array([[1.0, 0.0, 0.0], [0.0, cos(a), -sin(a)], [0.0, sin(a), cos(a)]])


def _spin_reference(ms, home, initial, com, body, linear, angular):
    """Follow the rotating pin. The free joint gives angular velocity in body axes."""
    omega = body @ angular
    if ms <= CLOSE_MS:
        offset = -PIN_DEPTH * body[:, 2]
        pin_velocity = linear + np.cross(omega, offset)
        position, speed = _reference(ms, home, com + offset, pin_velocity)
        relative = initial.T @ body
        angle = np.arctan2(relative[2, 1], relative[1, 1])
        blend, rate = _blend(ms)
        rot = initial @ _rx(blend * angle)
        spin = initial[:, 0] * (blend * angular[0] + rate * angle)
        return position, speed, rot, spin

    # Extrapolate the COM and orientation from the last pre-contact state.
    # The pin follows an arc around the translating COM even during braking.
    elapsed, scale = _coast_and_brake(ms)
    rot = body @ _rx(elapsed * angular[0])
    spin = scale * omega
    offset = -PIN_DEPTH * rot[:, 2]
    position = com + elapsed * linear + offset
    speed = scale * linear + np.cross(spin, offset)
    return position, speed, rot, spin


def run(m, d, close=True, follow_spin=False):
    """Advance the supplied initial state, yielding integer milliseconds.

    At each yield, xpos/xmat and contacts are for ms, while qpos/qvel have
    already integrated to ms+1. Pass initialize(m) for each independent trial.
    follow_spin assumes initial alignment and spin around the principal X axis.
    """
    if d.time != 0 or not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():
        raise ValueError("Provide a fresh finite initial condition for each trial")
    mj.mj_forward(m, d)
    tcp = d.site("tcp")
    target = d.body("target_payload")
    free = d.joint("target_freejoint")
    home, initial = tcp.xpos.copy(), tcp.xmat.reshape(3, 3).copy()
    if follow_spin and (
        np.linalg.norm(free.qvel[4:]) > 1e-9
        or np.linalg.norm(target.xmat.reshape(3, 3) - initial) > 1e-7
        or abs(free.qvel[3]) * CLOSE_MS / 1000 >= np.pi
    ):
        raise ValueError("Expected initial alignment and body-X spin below half a turn before closure")
    # A position servo tracks moving waypoints more accurately with a velocity
    # feedforward term that offsets its own and the joint's viscous damping.
    lead = (m.dof_damping[:6] - m.actuator_biasprm[:6, 2]) / m.actuator_gainprm[:6, 0]
    for ms in range(END_MS + 1):
        mj.mj_step1(m, d)
        if ms <= CLOSE_MS:
            com, body = target.xpos.copy(), target.xmat.reshape(3, 3).copy()
            velocity, angular = free.qvel[:3].copy(), free.qvel[3:].copy()
        if follow_spin:
            position, speed, rot, spin = _spin_reference(
                ms, home, initial, com, body, velocity, angular
            )
        else:
            pin = com - PIN_DEPTH * body[:, 2]
            position, speed = _reference(ms, home, pin, velocity)
            rot, spin = initial, np.zeros(3)
        error = np.r_[position - tcp.xpos, _rotation_error(tcp.xmat.reshape(3, 3), rot)]
        rhs = np.column_stack((error, np.r_[speed, spin]))
        dq, qdot = np.linalg.solve(_jacobian(m, d, tcp), rhs).T
        _command_arm(m, d, d.qpos[:6] + dq + lead * qdot)
        d.actuator("fingers_actuator").ctrl[:] = 255 if close and ms >= CLOSE_MS else 0
        mj.mj_step2(m, d)
        yield ms
    if any(w.number for w in d.warning) or not np.isfinite(d.qpos).all():
        raise ArithmeticError("MuJoCo warning or invalid state")

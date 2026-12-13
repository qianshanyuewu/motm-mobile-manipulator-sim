"""Run with python -B -m unittest discover -s sim/orbital_capture."""

import unittest

import mujoco as mj
import numpy as np

from pursuit import (
    BRAKE_MS,
    CLOSE_MS,
    END_MS,
    PIN_DEPTH,
    SPEED,
    START_MS,
    STOP_MS,
    SYNC_MS,
    XML,
    _reference,
    initialize,
    run,
)


class PursuitTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = mj.MjModel.from_xml_path(str(XML))

    def test_repeatable_solver_and_continuous_arm_command(self):
        def simulate():
            d = initialize(self.model)
            return np.stack([np.r_[ms, d.qpos, d.qvel, d.ctrl] for ms in run(self.model, d)])

        first = simulate()
        np.testing.assert_array_equal(first[:, 0], np.arange(END_MS + 1))
        np.testing.assert_array_equal(first, simulate())
        # A regression guard on this particular command path in radians/ms.
        # The gripper receives its own intentional step command at CLOSE_MS.
        self.assertLess(np.max(np.abs(np.diff(first[:, -7:-1], axis=0))), 0.002)

    def test_reference_is_continuous_in_position_and_speed(self):
        home = np.array([-0.48, -0.2, 0.4])
        origin = np.array([-0.66, -0.26, 0.41])
        v = np.array([0.0, 0.0, SPEED])

        def planned(ms):
            pin = origin + v * min(ms, CLOSE_MS) / 1000
            return _reference(ms, home, pin, v)

        for ms in (START_MS, SYNC_MS, CLOSE_MS, BRAKE_MS, STOP_MS):
            with self.subTest(ms=ms):
                p, speed = planned(ms)
                for h in (-0.1, 0.1):
                    p1, speed1 = planned(ms + h)
                    np.testing.assert_allclose((p1 - p) * 1000 / h, speed, atol=1e-6)
                    np.testing.assert_allclose(speed1, speed, atol=1e-6)
        # After the ramp, braking has consumed half the full-speed distance.
        travel = ((BRAKE_MS + STOP_MS) / 2) * SPEED / 1000
        np.testing.assert_allclose(planned(END_MS)[0], origin + [0.0, 0.0, travel])

    def test_tracking_responds_to_free_body_initial_conditions(self):
        # Keep the arm start and all timings fixed, deliberately move the
        # satellite and change the free-flight speed. A replay would miss.
        for offset, delta_v in ((-0.020, -0.005), (0.020, 0.005)):
            with self.subTest(offset_m=offset, delta_v_m_s=delta_v):
                d = initialize(self.model)
                target = d.joint("target_freejoint")
                target.qpos[2] += offset
                target.qvel[2] += delta_v
                z0 = target.qpos[2]
                error = []
                for ms in run(self.model, d, close=False):
                    if ms >= SYNC_MS:
                        body = d.body("target_payload")
                        pin = body.xpos - PIN_DEPTH * body.xmat.reshape(3, 3)[:, 2]
                        error.append(np.linalg.norm(pin - d.site("tcp").xpos))
                    if ms == CLOSE_MS:
                        break
                self.assertEqual(len(error), CLOSE_MS - SYNC_MS + 1)
                self.assertLess(max(error), 0.0005)
                z = z0 + CLOSE_MS * (SPEED + delta_v) / 1000
                self.assertAlmostEqual(d.site("tcp").xpos[2], z, delta=0.0005)

    def test_body_x_tracking_prevents_pin_spring_contact(self):
        m = self.model
        pin = m.geom("grapple_pin_col").id
        pads = {
            m.geom(f"{side}_pad{i}").id: j for j, side in enumerate(("left", "right")) for i in (1, 2)
        }
        for follow, spin in ((False, 1.0), (True, 1.0), (True, -1.0)):
            with self.subTest(follow_spin=follow, spin_deg_s=spin):
                d = initialize(m)
                d.joint("target_freejoint").qvel[3] = np.deg2rad(spin)
                other = set()
                sensor = np.empty(6)
                weakest = np.inf
                for ms in run(m, d, follow_spin=follow):
                    forces = [0.0, 0.0]
                    for i, contact in enumerate(d.contact):
                        pair = contact.geom1, contact.geom2
                        if pin not in pair:
                            continue
                        g = pair[1] if pair[0] == pin else pair[0]
                        if g not in pads:
                            other.add(m.geom(g).name)
                        else:
                            mj.mj_contactForce(m, d, i, sensor)
                            forces[pads[g]] += sensor[0]
                    if ms >= END_MS - 1000:
                        weakest = min(weakest, *forces)
                if follow:
                    self.assertFalse(other)
                    self.assertGreaterEqual(weakest, 0.5)
                else:
                    self.assertIn("r_spring_col", other)

    def test_spin_reference_rejects_unsupported_initial_states(self):
        for idx, value in ((4, 0.001), (5, -0.001), (3, 2.0)):
            with self.subTest(dof=idx):
                d = initialize(self.model)
                d.joint("target_freejoint").qvel[idx] = value
                with self.assertRaisesRegex(ValueError, "body-X"):
                    next(run(self.model, d, follow_spin=True))
                self.assertEqual(d.time, 0.0)

    def test_bad_initial_states_fail_before_integration(self):
        m = self.model
        d = initialize(m)
        d.qpos[:6] = 0.0
        with self.assertRaisesRegex(ArithmeticError, "singular"):
            next(run(m, d))
        self.assertEqual(d.time, 0.0)
        d = initialize(m)
        d.qvel[-1] = np.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            next(run(m, d))
        self.assertEqual(d.time, 0.0)
        d = initialize(m)
        next(run(m, d))
        with self.assertRaisesRegex(ValueError, "fresh"):
            next(run(m, d))


if __name__ == "__main__":
    unittest.main()

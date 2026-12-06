"""Paired MuJoCo experiment for task-conditioned base routing and a gripper velocity damper.

Run from sim: .venv/bin/python coordination_experiment.py --trials 5 --seed 42
The existing pick/place controller remains the baseline. Only the carried-object
route and/or TCP velocity constraint change. See Burgess-Limerick et al.,
Reactive Base Control for On-the-Move Mobile Manipulation, sections III–V.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import mujoco
import numpy as np

from coordination_control import CoordinationController
from motm_qp import TCP_INFLUENCE_M, tcp_approach_speed_limit
from run_motm_pick_place import DualCamPickPlaceRunner
from scene_builder import load_scene


MODES = ("baseline", "base", "tcp", "combined")


class CoordinationExperiment:
    def __init__(self, mode, runner):
        self.controller = CoordinationController(mode in ("base", "combined"), mode in ("tcp", "combined"))
        self.damper_steps = self.binding_steps = 0
        self.max_command_violation = 0.0
        self.min_tcp_box = math.inf
        self.min_chassis_box = math.inf
        self.min_tcp_perceived = math.inf
        self.carry_error_sq = 0.0
        self.carry_steps = 0
        # These geometry handles are for the independent audit only.
        self.box_id = runner.model.geom("corridor_obs_col").id
        self.chassis_ids = sorted(runner.robot_body_geoms)
        self.box_size = runner.model.geom_size[self.box_id, :2].copy()

    def audit(self, runner, solution, phase, tcp_obstacle):
        data = runner.data
        tcp = data.site_xpos[runner.tcp_site_id, :2]
        box_xy = data.geom_xpos[self.box_id, :2]
        rot = data.geom_xmat[self.box_id].reshape(3, 3)[:2, :2]
        delta = np.abs(rot.T @ (tcp - box_xy)) - self.box_size
        signed_gap = np.linalg.norm(np.maximum(delta, 0)) + min(0.0, max(delta))
        self.min_tcp_box = min(self.min_tcp_box, float(signed_gap))
        for geom in self.chassis_ids:
            gap = mujoco.mj_geomDistance(runner.model, data, geom, self.box_id, 2.0, None)
            self.min_chassis_box = min(self.min_chassis_box, gap)
        if self.controller.closest_perceived is not None:
            self.min_tcp_perceived = min(self.min_tcp_perceived, float(np.linalg.norm(tcp-self.controller.closest_perceived)))
        if phase == "TRANSIT_AVOID":
            self.carry_error_sq += float(solution.slack[:3] @ solution.slack[:3])
            self.carry_steps += 1
        if tcp_obstacle is not None:
            vec = tcp_obstacle - tcp
            d = np.linalg.norm(vec)
            if 1e-8 < d < TCP_INFLUENCE_M:
                self.damper_steps += 1
                residual = float((vec / d) @ solution.ee_vel_achieved[:2] - tcp_approach_speed_limit(d))
                self.max_command_violation = max(self.max_command_violation, residual)
                self.binding_steps += int(residual >= -0.005)

    def summary(self):
        return dict(search_updates=self.controller.searches, no_path_updates=self.controller.no_path, route_steps=self.controller.route_steps,
                    tcp_constraint_steps=self.damper_steps, tcp_near_bound_steps=self.binding_steps,
                    tcp_max_command_violation_mps=round(self.max_command_violation, 5),
                    min_tcp_box_xy_signed_m=round(self.min_tcp_box, 4),
                    min_tcp_perceived_corridor_xy_m=(round(self.min_tcp_perceived, 4)
                                                      if math.isfinite(self.min_tcp_perceived) else None),
                    min_chassis_box_geom_m=round(self.min_chassis_box, 4),
                    carry_linear_twist_residual_rms_mps=(round(math.sqrt(self.carry_error_sq / self.carry_steps), 4)
                                                         if self.carry_steps else None))


def trial_layouts(seed, n):
    rng = np.random.default_rng(seed)
    for idx in range(n):
        pick, place = np.array([0.65, -0.45]), np.array([0.65, 1.35])
        if idx:
            pick += rng.uniform([-0.04, -0.09], [0.04, 0.09])
            place += rng.uniform([-0.04, -0.09], [0.04, 0.09])
        yield idx, pick, place, seed + 31 * idx


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent/"outputs"/"coordination"/"paired.json")
    args = parser.parse_args()
    if args.trials < 1 or len(set(args.modes)) != len(args.modes):
        parser.error("Specify a positive trial count and distinct modes.")
    results = []
    for mode in args.modes:
        model, data, cfg = load_scene(scene="pick_place")
        runner = DualCamPickPlaceRunner(model, data, cfg)
        try:
            for idx, pick, place, seed in trial_layouts(args.seed, args.trials):
                experiment = CoordinationExperiment(mode, runner)
                metrics = runner.run_episode(pick, place, seed=seed, trial_idx=idx, experiment=experiment)
                results.append(dict(mode=mode, episode_seed=seed, **asdict(metrics), **experiment.summary()))
        finally:
            runner.close()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=args.output.parent, delete=False, encoding="utf-8") as f:
        json.dump(dict(layout_seed=args.seed, trials_per_mode=args.trials, results=results), f,
                  ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
    Path(f.name).replace(args.output)


if __name__ == "__main__":
    main()

"""S12 cross-check on the robot: the race body walking the tripod prior on
the lab mat (mat under the robot from the start) at bump_softness None, 1.0,
1.5, 3.0 and the cap: per-foot penetration into the bump hulls, the result
(fitness, forward, failed, rules) and the rollout time, plus a champion if
runs/fast-l-robust is readable (read-only). Softness values are on the
relative scale of the S12 fix (mm beyond the rigid build's own 0.533 mm;
cap MAX_BUMP_SOFTNESS_MM = 3.0).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # the project root

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from hexapod.controller import GaitEncoding, OscillatorController, encoding_for, make_controller  # noqa: E402
from hexapod.evolve import EvalSpec  # noqa: E402
from hexapod.morphology import HexapodConfig  # noqa: E402
from hexapod.simulation import HexapodSim, Scenario  # noqa: E402
from hexapod.terrain import MAX_BUMP_SOFTNESS_MM, TERRAINS, bump_contact_params, bump_geom_ids  # noqa: E402

RACE_BODY = HexapodConfig(
    upper_leg_bricks=2, lower_leg_bricks=1, knee_rotation_deg=45, spine_spacer_bricks=2,
)


def tripod() -> OscillatorController:
    encoding = GaitEncoding("bilateral")
    return OscillatorController(encoding.decode(encoding.prior()))


def walk(sim: HexapodSim, controller, softness, seconds: float, label: str) -> None:
    model, data = sim.model, sim.data
    feet = set(int(g) for g in sim._feet)
    mat = bump_geom_ids(model)
    bumps = set(int(g) for g in mat[model.geom_type[mat] == mujoco.mjtGeom.mjGEOM_MESH])
    pens, forces = [], []

    def look(s: HexapodSim) -> None:
        if s._control_step < 50:
            return
        force = np.zeros(6)
        for i in range(data.ncon):
            c = data.contact[i]
            if (c.geom1 in feet and c.geom2 in bumps) or (c.geom2 in feet and c.geom1 in bumps):
                mujoco.mj_contactForce(model, data, i, force)
                if force[0] > 0.5:
                    pens.append(-float(c.dist) * 1e3)
                    forces.append(float(force[0]))

    scenario = Scenario(course_order=(2, 0, 1), bump_softness=softness)
    started = time.perf_counter()
    result = sim.rollout(controller, seconds, scenario=scenario, measure_legs=True)
    elapsed = time.perf_counter() - started
    sim.rollout(controller, seconds, scenario=scenario, on_step=look)
    pens_a, forces_a = np.array(pens), np.array(forces)
    solref, solimp = bump_contact_params(softness)
    print(f"[{label}] softness {softness}: solref ({solref[0]:.4f}, {solref[1]}); fitness {result.fitness:.3f}, "
          f"forward {result.forward:.2f} m, failed {result.failed}, min clearance {result.min_clearance * 100:.2f} cm, "
          f"min leg gap {result.min_leg_gap * 100:.2f} cm; {elapsed * 1e3:.0f} ms")
    if len(pens_a):
        print(f"    foot-on-hull samples {len(pens_a)}: penetration mm p5/50/95/max "
              f"{np.percentile(pens_a, 5):.3f} / {np.percentile(pens_a, 50):.3f} / {np.percentile(pens_a, 95):.3f} / "
              f"{pens_a.max():.3f}; normal force N p50/95 {np.percentile(forces_a, 50):.1f} / "
              f"{np.percentile(forces_a, 95):.1f}")


def main() -> None:
    lab = HexapodSim(RACE_BODY, TERRAINS["lab"])
    for softness in (None, 0.5, 1.0, 1.5, MAX_BUMP_SOFTNESS_MM):
        walk(lab, tripod(), softness, 15.0, "race body, tripod prior")
    best = Path(__file__).resolve().parents[3] / "runs" / "fast-l-robust" / "best.json"
    if best.exists():
        record = json.loads(best.read_text())
        spec = EvalSpec.from_dict(record["spec"]) if "spec" in record else None
        if spec is not None:
            sim = HexapodSim(spec.morphology, TERRAINS["lab"], spec.sim)
            encoding = encoding_for(spec.controller, spec.symmetry)
            genome = np.asarray(record["genome"], dtype=float)
            for softness in (None, 1.0, 1.5):
                controller = make_controller(spec.controller, encoding.decode(genome), sim.control_dt)
                walk(sim, controller, softness, 30.0, "fast-l-robust champion, 30 s")


if __name__ == "__main__":
    main()

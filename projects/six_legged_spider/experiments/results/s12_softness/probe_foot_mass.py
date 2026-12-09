"""S12 cross-check: the race body's own feet. MuJoCo's soft-contact
penetration scales with a0 = F / m_eff (the contact's unconstrained
acceleration), so the probe's 12 N on a 0.055 kg free brick (a0 = 218 m/s^2)
is representative only if the robot's foot sees a similar F * A_zz, where
A_zz = (J M^-1 J^T)_zz is the inverse effective mass at the foot's contact.

Measures, on the plane and on the lab mat (mat under the robot from the
start, Scenario(course_order=(2, 0, 1))), with the tripod prior gait and
with the robot standing still:
  per foot: normal force, penetration (-dist), A_zz, 1/A_zz, F * A_zz,
  at every control step, summarised as percentiles over the stance samples.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # the project root

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from hexapod.controller import GaitEncoding, OscillatorController  # noqa: E402
from hexapod.morphology import NUM_JOINTS, HexapodConfig  # noqa: E402
from hexapod.simulation import NOMINAL, HexapodSim, Scenario  # noqa: E402
from hexapod.terrain import TERRAINS, bump_geom_ids  # noqa: E402

RACE_BODY = HexapodConfig(
    upper_leg_bricks=2, lower_leg_bricks=1, knee_rotation_deg=45, spine_spacer_bricks=2,
)


class Still:
    def reset(self) -> None:
        pass

    def __call__(self, t: float) -> np.ndarray:  # noqa: ARG002
        return np.zeros(NUM_JOINTS)


def tripod() -> OscillatorController:
    encoding = GaitEncoding("bilateral")
    return OscillatorController(encoding.decode(encoding.prior()))


def measure(sim: HexapodSim, controller, scenario=NOMINAL, seconds: float = 15.0, label: str = "") -> None:
    model, data = sim.model, sim.data
    feet = list(sim._feet)
    foot_body = [int(model.geom_bodyid[g]) for g in feet]
    mat = set(int(g) for g in bump_geom_ids(model))
    bumps = set(int(g) for g in mat if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH)
    rows = []  # (step, foot, fn, pen_mm, A_zz, on_bump)
    force = np.zeros(6)
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))

    def look(s: HexapodSim) -> None:
        if s._control_step < 50:  # after the stand-up second
            return
        per_foot: dict[int, list] = {}
        for i in range(data.ncon):
            c = data.contact[i]
            for k, g in enumerate(feet):
                if g in (c.geom1, c.geom2):
                    other = c.geom2 if c.geom1 == g else c.geom1
                    if not s._is_floor[other]:
                        continue
                    mujoco.mj_contactForce(model, data, i, force)
                    per_foot.setdefault(k, []).append((float(force[0]), -float(c.dist), np.array(c.pos),
                                                       np.array(c.frame[:3]), other in bumps, other in mat))
        for k, cs in per_foot.items():
            fn = sum(f for f, *_ in cs)
            if fn <= 0.5:
                continue
            pen = max(p for _, p, *_ in cs)
            # inverse effective mass along the contact normal at the deepest contact
            deepest = max(cs, key=lambda r: r[1])
            mujoco.mj_jac(model, data, jacp, jacr, deepest[2], foot_body[k])
            jn = deepest[3] @ jacp  # the contact normal direction
            x = np.zeros((1, model.nv))
            mujoco.mj_solveM(model, data, x, jn.reshape(1, -1))
            a_nn = float(jn @ x[0])
            rows.append((s._control_step, k, fn, pen * 1e3, a_nn, deepest[4], deepest[5]))

    result = sim.rollout(controller, seconds, scenario=scenario, on_step=look)
    rows_a = np.array([(r[2], r[3], r[4], r[5], r[6]) for r in rows], dtype=float)
    fn, pen, a, on_bump, on_mat = rows_a.T
    f_a = fn * a
    print(f"\n[{label}] fitness {result.fitness:.3f}, forward {result.forward:.2f} m, failed {result.failed}; "
          f"{len(rows)} stance samples (foot x control step) after the first second")

    def pct(v: np.ndarray) -> str:
        return " / ".join(f"{np.percentile(v, q):.3g}" for q in (5, 50, 95))

    print(f"  normal force N        p5/50/95: {pct(fn)}")
    print(f"  penetration mm        p5/50/95: {pct(pen)}")
    print(f"  A_nn 1/kg             p5/50/95: {pct(a)}   (free 0.055 kg brick: {1 / 0.055:.1f})")
    print(f"  1/A_nn kg (m_eff)     p5/50/95: {pct(1 / a)}")
    print(f"  F * A_nn m/s^2 (a0)   p5/50/95: {pct(f_a)}   (probe: 12 N on 0.055 kg = 218)")
    if on_mat.any():
        for name, mask in (("on a bump hull", on_bump > 0), ("on a strip", (on_mat > 0) & (on_bump == 0)),
                           ("on a slab / elsewhere", on_mat == 0)):
            if mask.sum() == 0:
                continue
            print(f"  {name}: {int(mask.sum())} samples; fn {pct(fn[mask])}; pen mm {pct(pen[mask])}; "
                  f"a0 {pct(f_a[mask])}")


def main() -> None:
    flat = HexapodSim(RACE_BODY, TERRAINS["flat"])
    print(f"plane: {flat.model.ngeom} geoms, robot mass {mujoco.mj_getTotalmass(flat.model):.3f} kg")
    measure(flat, Still(), label="plane, standing still")
    measure(flat, tripod(), label="plane, tripod prior")
    lab = HexapodSim(RACE_BODY, TERRAINS["lab"])
    mat_first = Scenario(course_order=(2, 0, 1))
    measure(lab, Still(), scenario=mat_first, label="lab mat under the robot, standing still")
    measure(lab, tripod(), scenario=mat_first, label="lab mat under the robot, tripod prior")


if __name__ == "__main__":
    main()

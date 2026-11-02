"""Race the scratch run's champion (geared stiff servo, race rules) on the four
floors (30 s) nominally and at the servo uncertainty extremes (stall x0.75/1.25,
no-load speed x0.75/1.25), with the swept lane strip. Read-only."""
import json
import sys
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path("/Users/user/Desktop/Research Robotics")
sys.path.insert(0, str(ROOT))
OUT = Path(__file__).resolve().parent
RUN = OUT / "runs/final-geared-race-s42"

from hexapod.controller import encoding_for, make_controller  # noqa: E402
from hexapod.replay import load_champion, terrain_for  # noqa: E402
from hexapod.simulation import ROBOT_PREFIX, HexapodSim  # noqa: E402

FLOORS = ["flat", "linoleum", "carpet", "rugged_carpet"]


def race(floor: str, sim_changes: dict, duration: float = 30.0) -> dict:
    spec, genome = load_champion(RUN)
    sim_config = replace(spec.sim, **sim_changes)
    sim = HexapodSim(spec.morphology, terrain_for(spec, floor), sim_config)
    m, d = sim.model, sim.data
    robot = [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name.startswith(ROBOT_PREFIX)]
    params = encoding_for(spec.controller, spec.symmetry).decode(genome)
    controller = make_controller(spec.controller, params, sim.control_dt)
    st = {"lo": np.inf, "hi": -np.inf, "strip3": None, "t": 0.0, "start": None}

    def on_step(s: HexapodSim) -> None:
        if st["start"] is None:
            st["start"] = d.xpos[s.core_body][:2].copy()
            fwd, left = s._heading()
            st["fwd"], st["n"] = fwd[:2], np.array([left[0], left[1], 0.0])
        n = st["n"]
        for g in robot:
            c = float(d.geom_xpos[g] @ n)
            R = d.geom_xmat[g].reshape(3, 3)
            ext = float(np.abs(R.T @ n) @ m.geom_size[g]) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX else float(m.geom_size[g].max())
            st["lo"], st["hi"] = min(st["lo"], c - ext), max(st["hi"], c + ext)
        st["t"] += s.control_dt
        if st["strip3"] is None and float((d.xpos[s.core_body][:2] - st["start"]) @ st["fwd"]) >= 3.0:
            st["strip3"] = st["hi"] - st["lo"]

    r = sim.rollout(controller, duration, on_step=on_step, measure_legs=True)
    return {"floor": floor, "t3m": r.time_to_3m, "strip_to_3m": st["strip3"], "min_leg_gap": r.min_leg_gap,
            "min_clearance": r.min_clearance, "lateral": r.lateral, "yaw": r.yaw, "failed": r.failed,
            "forward_30s": r.forward}


def main() -> None:
    spec, _ = load_champion(RUN)
    base = spec.sim
    cases = {
        "nominal": {},
        "stall x0.75": {"servo_torque_limit": base.servo_torque_limit * 0.75},
        "stall x1.25": {"servo_torque_limit": base.servo_torque_limit * 1.25},
        "speed x0.75": {"max_joint_speed": base.max_joint_speed * 0.75},
        "speed x1.25": {"max_joint_speed": base.max_joint_speed * 1.25},
        "stall x0.75 + speed x0.75": {"servo_torque_limit": base.servo_torque_limit * 0.75,
                                      "max_joint_speed": base.max_joint_speed * 0.75},
    }
    rows = []
    for name, ch in cases.items():
        for floor in FLOORS:
            r = race(floor, ch)
            rows.append({"case": name, **r})
            t = "DNF" if r["t3m"] is None else f"{r['t3m']:.2f}s"
            s3 = "-" if r["strip_to_3m"] is None else f"{r['strip_to_3m']:.2f}m"
            print(f"{name:26s} {floor:14s} 3m {t:7s} strip {s3:6s} legs {r['min_leg_gap']*100:5.1f}cm "
                  f"body {r['min_clearance']*100:5.1f}cm lat {r['lateral']:+.2f} yaw {r['yaw']:+.2f}"
                  f"{'  FAIL' if r['failed'] else ''}", flush=True)
    (OUT / "race_check.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()

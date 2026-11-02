"""Lane-width check (read-only): the strip swept by every robot geom (box
half-extents projected on the t = 0 'left' axis) until the core first crosses
3 m, and over the whole 15 s rollout. Validates the method on fast-l-robust
(METHODOLOGY 9.11: 1.23-1.27 m) and applies it to the stiff-servo gait."""
import json
import sys
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path("/Users/user/Desktop/Research Robotics")
sys.path.insert(0, str(ROOT))
OUT = Path(__file__).resolve().parent

from hexapod.controller import encoding_for, make_controller  # noqa: E402
from hexapod.replay import load_champion, terrain_for  # noqa: E402
from hexapod.simulation import ROBOT_PREFIX, HexapodSim  # noqa: E402


def measure(run: str, floor: str, steering: float | None, duration: float = 15.0) -> dict:
    spec, genome = load_champion(ROOT / "runs" / run)
    sim_config = spec.sim if steering is None else replace(spec.sim, steering_gain=steering)
    sim = HexapodSim(spec.morphology, terrain_for(spec, floor), sim_config)
    m, d = sim.model, sim.data
    robot = [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name.startswith(ROBOT_PREFIX)]
    params = encoding_for(spec.controller, spec.symmetry).decode(genome)
    controller = make_controller(spec.controller, params, sim.control_dt)
    state = {"lo": np.inf, "hi": -np.inf, "lo3": None, "hi3": None, "t3": None,
             "start": None, "fwd": None, "left": None, "t": 0.0, "hip_lo": np.inf, "hip_hi": -np.inf}

    def on_step(s: HexapodSim) -> None:
        if state["start"] is None:
            state["start"] = d.xpos[s.core_body][:2].copy()
            fwd, left = s._heading()
            state["fwd"], state["left"] = fwd[:2], left[:2]
        left = state["left"]
        n = np.array([left[0], left[1], 0.0])
        lo, hi = np.inf, -np.inf
        for g in robot:
            c = float(d.geom_xpos[g] @ n)
            R = d.geom_xmat[g].reshape(3, 3)
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
                ext = float(np.abs(R.T @ n) @ m.geom_size[g])
            else:
                ext = float(m.geom_size[g].max())
            lo, hi = min(lo, c - ext), max(hi, c + ext)
        state["lo"], state["hi"] = min(state["lo"], lo), max(state["hi"], hi)
        state["t"] += s.control_dt
        moved = d.xpos[s.core_body][:2] - state["start"]
        if state["t3"] is None and float(moved @ state["fwd"]) >= 3.0:
            state["t3"] = state["t"]
            state["lo3"], state["hi3"] = state["lo"], state["hi"]

    result = sim.rollout(controller, duration, on_step=on_step, measure_legs=True)
    return {
        "run": run, "floor": floor, "steering": sim_config.steering_gain,
        "t3m": result.time_to_3m, "strip_to_3m": None if state["lo3"] is None else state["hi3"] - state["lo3"],
        "strip_15s": state["hi"] - state["lo"], "lateral_end": result.lateral, "yaw_end": result.yaw,
        "min_leg_gap": result.min_leg_gap, "min_clearance": result.min_clearance, "failed": result.failed,
    }


def main() -> None:
    cases = [
        ("fast-l-robust", "flat", None), ("fast-l-robust", "linoleum", None),
        ("speed-geared-knee45-thigh2-spine2", "flat", None),
        ("speed-geared-knee45-thigh2-spine2", "linoleum", None),
        ("speed-geared-knee45-thigh2-spine2", "flat", 2.0),
        ("speed-geared-knee45-thigh2-spine2", "linoleum", 2.0),
        ("speed-geared-knee45-thigh2-spine2", "carpet", 2.0),
    ]
    rows = []
    for run, floor, steer in cases:
        r = measure(run, floor, steer)
        rows.append(r)
        print(f"{run:36s} {floor:9s} steer {r['steering']:3.1f}  3m {str(r['t3m']):6s} "
              f"strip->3m {r['strip_to_3m'] if r['strip_to_3m'] is None else round(r['strip_to_3m'], 3)}  "
              f"strip15s {r['strip_15s']:.3f}  lat_end {r['lateral_end']:+.2f} yaw_end {r['yaw_end']:+.2f} "
              f"legs {r['min_leg_gap']*100:.1f}cm body {r['min_clearance']*100:.1f}cm", flush=True)
    (OUT / "sweep_width.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()

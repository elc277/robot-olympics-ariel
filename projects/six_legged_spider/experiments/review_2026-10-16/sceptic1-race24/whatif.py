"""What-if: race24-legs-forever with no slew limit / faster or stronger servo (read-only)."""
import dataclasses
import math
import sys
from pathlib import Path

ROOT = Path("/Users/user/Desktop/Research Robotics")
sys.path.insert(0, str(ROOT))

from hexapod.controller import encoding_for, make_controller  # noqa: E402
from hexapod.replay import load_champion, terrain_for  # noqa: E402
from hexapod.simulation import HexapodSim  # noqa: E402

RUN = sys.argv[1] if len(sys.argv) > 1 else "race24-legs-forever"
TERRAINS = ["flat", "linoleum", "carpet", "rugged_carpet"]
spec, genome = load_champion(ROOT / "runs" / RUN)
params = encoding_for(spec.controller, spec.symmetry).decode(genome)
variants = {
    "nominal": spec.sim,
    "no slew limit": dataclasses.replace(spec.sim, max_joint_speed=None),
    "slew x1.25": dataclasses.replace(spec.sim, max_joint_speed=spec.sim.max_joint_speed * 1.25),
    "kp,kv x1.25": dataclasses.replace(spec.sim, servo_kp=1.25, servo_kv=1.25),
    "kp,kv x2": dataclasses.replace(spec.sim, servo_kp=2.0, servo_kv=2.0),
}
for name, sim_config in variants.items():
    cells = []
    for terrain in TERRAINS:
        sim = HexapodSim(spec.morphology, terrain_for(spec, terrain), sim_config)
        controller = make_controller(spec.controller, params, sim.control_dt)
        r = sim.rollout(controller, 30.0, measure_legs=True)
        t3 = "DNF" if r.time_to_3m is None else f"{r.time_to_3m:.2f}"
        cells.append(f"{terrain}: t3m={t3} gap={r.min_leg_gap*100:+.2f}cm close={r.legs_too_close:.2f}"
                     f" low={r.body_too_low:.2f} lat={r.lateral*100:+.0f}cm yaw={math.degrees(r.yaw):+.0f}")
    print(f"== {RUN} / {name}\n   " + "\n   ".join(cells))

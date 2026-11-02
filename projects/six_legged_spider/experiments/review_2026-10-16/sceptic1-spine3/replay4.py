import sys, json, math
from pathlib import Path
from dataclasses import replace
import numpy as np, mujoco
from hexapod.simulation import HexapodSim
from hexapod.controller import encoding_for, make_controller
from hexapod.replay import load_champion
R = Path("/Users/user/Desktop/Research Robotics/runs")
FLOORS = ("flat", "linoleum", "carpet", "rugged_carpet")

def lateral_sweep(sim, ctrl, seconds):
    m, d = sim.model, sim.data
    mujoco.mj_resetData(m, d); mujoco.mj_forward(m, d)
    _, left = sim._heading(); origin = d.xpos[sim.core_body][:2].copy()
    robot = np.array([g for g in range(m.ngeom) if m.geom(g).name.startswith("robot1_")])
    lv = np.array([left[0], left[1], 0.0])
    rec = []
    def on_step(sim):
        Rm = d.geom_xmat[robot].reshape(-1, 3, 3); hs = m.geom_size[robot]
        proj = np.sum(np.abs(np.einsum('nij,j->ni', np.transpose(Rm, (0, 2, 1)), lv)) * hs, axis=1)
        lat = np.abs((d.geom_xpos[robot, :2] - origin) @ left) + proj
        rec.append((d.time, float(lat.max())))
    r = sim.rollout(ctrl, seconds, on_step=on_step, measure_legs=True)
    t3 = r.time_to_3m
    upto = [w for t, w in rec if t3 is None or t <= t3]
    return r, round(2 * rec[0][1], 3), round(2 * max(upto), 3)

# A: evolved champions on their own bodies (spec as trained: no steering)
for run in ("speed-ariel-knee45-thigh2-spine2", "speed-ariel-knee45-thigh2-spine2-seed1",
            "speed-ariel-knee45-thigh2-spine3", "speed-ariel-knee45-thigh2-spine3-seed1"):
    spec, genome = load_champion(R / run)
    params = encoding_for(spec.controller, spec.symmetry).decode(genome)
    b = json.load(open(R / run / "best.json"))
    print(f"## {run} gait={json.dumps(b.get('gait'))[:400]}")
    for floor in FLOORS:
        sim = HexapodSim(spec.morphology, spec.terrain(floor), spec.sim)
        ctrl = make_controller(spec.controller, params, sim.control_dt)
        r = sim.rollout(ctrl, 15.0, measure_legs=True)
        r30 = sim.rollout(ctrl, 30.0, measure_legs=True)
        print(f"  {floor:14s} fwd15={r.forward:5.2f} fit={r.fitness:6.2f} legs15={(r.min_leg_gap or 0)*100:5.2f}cm clear15={r.min_clearance*100:5.2f} | 30s: legs={(r30.min_leg_gap or 0)*100:5.2f}cm clear={r30.min_clearance*100:5.2f} low={r30.body_too_low:.3f} close={r30.legs_too_close:.3f} t3m={r30.time_to_3m}")
        sys.stdout.flush()

# B: lane sweep, fast-l-robust gait with its own steering (gain 2) on both bodies
spec, genome = load_champion(R / "fast-l-robust")
params = encoding_for(spec.controller, spec.symmetry).decode(genome)
print("## fast-l-robust transplant, steering gain", spec.sim.steering_gain)
for spine in (2, 3):
    for floor in FLOORS:
        sim = HexapodSim(replace(spec.morphology, spine_spacer_bricks=spine), spec.terrain(floor), spec.sim)
        ctrl = make_controller(spec.controller, params, sim.control_dt)
        r, rest, swept = lateral_sweep(sim, ctrl, 30.0)
        print(f"  spine={spine} {floor:14s} rest_width={rest} swept_to_3m={swept} legs={(r.min_leg_gap or 0)*100:5.2f}cm clear={r.min_clearance*100:5.2f} yaw={math.degrees(r.yaw):6.1f} t3m={r.time_to_3m} mass={float(sum(sim.model.body_mass)):.2f}kg")
        sys.stdout.flush()

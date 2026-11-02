"""Is the network's edge an amplitude-cap artefact? Re-evaluate race24-cpg's
champion with its hip amplitudes scaled from the 1.3 rad gene cap towards the
network's pi/2 limit (no re-evolution), on the run's own four floors."""
import sys, json
from dataclasses import replace
from pathlib import Path
import numpy as np
ROOT = Path("/Users/user/Desktop/Research Robotics")
sys.path.insert(0, str(ROOT))
from hexapod.replay import load_champion, terrain_for
from hexapod.controller import encoding_for, make_controller, HIP, KNEE
from hexapod.simulation import HexapodSim

run = sys.argv[1] if len(sys.argv) > 1 else "race24-cpg"
spec, genome = load_champion(ROOT / "runs" / run)
base = encoding_for(spec.controller, spec.symmetry).decode(genome)
print("hip amps", np.round(base.amplitude[:, HIP], 4).tolist(), "knee amps", np.round(base.amplitude[:, KNEE], 3).tolist())
floors = [t.name for t in spec.terrains]
for hip_scale, knee_scale in [(1.0, 1.0), (1.1, 1.0), (np.pi / 2 / 1.3, 1.0), (np.pi / 2 / 1.3, 1.1)]:
    amp = base.amplitude.copy(); amp[:, HIP] *= hip_scale; amp[:, KNEE] *= knee_scale
    params = replace(base, amplitude=amp)
    row = {"hip_scale": round(hip_scale, 3), "knee_scale": knee_scale}
    fits = []
    for name in floors:
        sim = HexapodSim(spec.morphology, terrain_for(spec, name), spec.sim)
        qadr = np.array([sim.model.jnt_qposadr[sim.model.actuator_trnid[a, 0]] for a in sim._actuators])
        Q = []
        res = sim.rollout(make_controller(spec.controller, params, sim.control_dt), 15.0,
                          on_step=lambda s: Q.append(s.data.qpos[qadr].copy()), measure_legs=True)
        Q = np.array(Q)[250:]
        exe = (Q.max(0) - Q.min(0))[0::2]
        fits.append(res.fitness)
        row[name] = dict(fit=round(res.fitness, 3), fwd=round(res.forward, 2), t3m=res.time_to_3m,
                         leg=round(res.min_leg_gap, 3), clr=round(res.min_clearance, 3),
                         hip_exe_pp=round(float(exe.mean()), 2))
    row["mean_fitness"] = round(float(np.mean(fits)), 3)
    print(json.dumps(row), flush=True)

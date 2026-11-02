"""Replay fast-l-robust with its hip amplitude scaled, slew limit kept or not.
Read-only: nothing is written inside runs/."""
import dataclasses, sys, time
from pathlib import Path
import numpy as np
from hexapod.replay import load_champion, terrain_for
from hexapod.controller import encoding_for, make_controller, HIP
from hexapod.simulation import HexapodSim

run = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("runs/fast-l-robust")
floors = sys.argv[2].split(",") if len(sys.argv) > 2 else ["flat", "linoleum", "carpet", "rugged_carpet"]
configs = sys.argv[3].split(";") if len(sys.argv) > 3 else [
    "hip=1.0,slew=1", "hip=1.1,slew=1", "hip=1.2,slew=1", "hip=1.0,slew=0", "hip=1.1,slew=0", "hip=1.2,slew=0",
]
spec, genome = load_champion(run)
base = encoding_for(spec.controller, spec.symmetry).decode(genome)
print(f"{run}: f={base.frequency:.3f} Hz duty={base.duty:.3f} hip_amp={base.amplitude[:3, HIP]} hip_off={base.offset[:3, HIP]}")
print("config | floor | 3m time | fitness15? no: forward30 | min_leg_gap cm | legs_too_close | min_clear cm | body_too_low | lateral cm | yaw deg")
for cfg in configs:
    kv = dict(item.split("=") for item in cfg.split(","))
    hip = float(kv.get("hip", 1.0)); slew = kv.get("slew", "1") == "1"; fscale = float(kv.get("f", 1.0))
    amp = base.amplitude.copy(); amp[:, HIP] *= hip
    params = dataclasses.replace(base, amplitude=amp, frequency=base.frequency * fscale)
    sim_cfg = spec.sim if slew else dataclasses.replace(spec.sim, max_joint_speed=None)
    for floor in floors:
        t0 = time.time()
        sim = HexapodSim(spec.morphology, terrain_for(spec, floor), sim_cfg)
        ctrl = make_controller(spec.controller, params, sim.control_dt)
        r = sim.rollout(ctrl, 30.0, measure_legs=True)
        t3 = "none" if r.time_to_3m is None else f"{r.time_to_3m:5.2f}"
        print(f"{cfg:22s} | {floor:13s} | {t3} | {r.forward:5.2f} | {100*r.min_leg_gap:5.2f} | {r.legs_too_close:.3f} | "
              f"{100*r.min_clearance:5.2f} | {r.body_too_low:.3f} | {100*r.lateral:6.1f} | {np.degrees(r.yaw):6.1f} | failed={r.failed} ({time.time()-t0:.0f}s)", flush=True)

import sys, numpy as np
sys.path.insert(0, "/Users/user/Desktop/Research Robotics")
from pathlib import Path
from dataclasses import replace
import hexapod.simulation as simmod
from hexapod.simulation import HexapodSim, SimConfig, SERVO_MAX_SPEED, JOINT_LIMIT
from hexapod.controller import encoding_for, OscillatorController, stance_swing_warp
from hexapod.replay import load_champion
from hexapod.terrain import TERRAINS
ROOT = Path("/Users/user/Desktop/Research Robotics")
spec, genome = load_champion(ROOT / "runs/fast-l-robust")
p = encoding_for(spec.controller, spec.symmetry).decode(genome)

s = HexapodSim(spec.morphology, TERRAINS["flat"], spec.sim)
print("actuator ctrllimited:", s.model.actuator_ctrllimited[s._actuators].tolist()[:2], "ctrlrange:", s.model.actuator_ctrlrange[s._actuators][0].round(4).tolist(), "forcelimited:", s.model.actuator_forcelimited[s._actuators][0])

def race(cfg, label, widen=False):
    old = simmod.JOINT_LIMIT
    try:
        sim = HexapodSim(spec.morphology, TERRAINS["flat"], cfg)
        if widen:
            simmod.JOINT_LIMIT = 10.0
            sim.model.actuator_ctrlrange[sim._actuators] = (-10.0, 10.0)
        r = sim.rollout(OscillatorController(p), 30.0, measure_legs=True)
    finally:
        simmod.JOINT_LIMIT = old
    print(f"  {label:36s} 3 m in {r.time_to_3m}  forward(30 s)={r.forward:.2f} yaw={r.yaw:+.2f} min_leg_gap={r.min_leg_gap*100:.1f} cm min_clear={r.min_clearance*100:.1f} cm failed={r.failed}")
race(spec.sim, "as evolved")
race(spec.sim, "no clip (python + mujoco ctrlrange)", widen=True)
race(replace(spec.sim, max_joint_speed=None), "no slew, no clip", widen=True)

# float32 feasibility of a 1e-6 rad tolerance for a bit-exact firmware diff
dt = 0.02; k = np.arange(750)
def osc(dtype):
    f = dtype(p.frequency); duty = dtype(p.duty)
    t = (k.astype(dtype) * dtype(dt))
    theta = (dtype(2*np.pi) * f * t)[:, None] + p.leg_phase.astype(dtype)[None, :]
    psi = stance_swing_warp(theta, duty)  # numpy keeps dtype
    wave = np.stack([np.cos(psi), np.sin(psi + p.knee_lag.astype(dtype))], axis=2)
    return (p.offset.astype(dtype)[None] + p.amplitude.astype(dtype)[None] * wave).reshape(750, 12)
d64, d32 = osc(np.float64), osc(np.float32)
print(f"float32 vs float64 oscillator over 15 s: max |diff| = {np.abs(d64 - d32.astype(np.float64)).max():.2e} rad (tolerance proposed: 1e-6)")
# with phase wrapped per tick in double, then float32 trig:
theta = np.mod((2*np.pi*p.frequency*(k*dt))[:, None] + p.leg_phase[None, :], 2*np.pi).astype(np.float32)
psi = stance_swing_warp(theta, np.float32(p.duty))
wave = np.stack([np.cos(psi), np.sin(psi + p.knee_lag.astype(np.float32))], axis=2)
d32w = (p.offset.astype(np.float32)[None] + p.amplitude.astype(np.float32)[None] * wave).reshape(750, 12)
print(f"float32 after wrapping the phase mod 2pi in double: max |diff| = {np.abs(d64 - d32w.astype(np.float64)).max():.2e} rad")

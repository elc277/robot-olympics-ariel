"""Sceptic check: does the 2 Hz frequency cap bind in a way that costs speed?

For each stiff-servo champion: re-evaluate the SAME gait with the frequency
replaced (and optionally the amplitudes scaled) on the run's three floors,
15 s each (nominal). Also measure how saturated the hips are at 2 Hz:
fraction of control steps with |hip qvel| above 80% of the no-load speed,
executed vs commanded hip sweep.
Read-only: writes nothing inside the project.
"""
import json, sys, os
from dataclasses import replace
from pathlib import Path
import numpy as np

ROOT = Path("/Users/user/Desktop/Research Robotics")
os.chdir(ROOT)  # ARIEL creates ./__data__ in the cwd (already exists there)
sys.path.insert(0, str(ROOT))
from hexapod.controller import encoding_for, make_controller
from hexapod.replay import load_champion
from hexapod.simulation import HexapodSim

RUNS = sys.argv[1].split(",")
FREQS = [float(x) for x in sys.argv[2].split(",")]
AMPS = [float(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else [1.0]

for run in RUNS:
    spec, genome = load_champion(ROOT / "runs" / run)
    params = encoding_for(spec.controller, spec.symmetry).decode(genome)
    sims = {t.name: HexapodSim(spec.morphology, t, spec.sim) for t in spec.terrains}
    vmax = spec.sim.max_joint_speed
    print(f"\n== {run}: champion f={params.frequency:.3f} Hz, duty={params.duty:.2f}, "
          f"hip amp cmd (rad)={np.round(params.amplitude[:3,0],2)}, vmax={vmax:.2f} rad/s, "
          f"servo kp={spec.sim.servo_kp} torque={spec.sim.servo_torque_limit} arm={spec.sim.servo_armature}")

    # --- saturation of the champion at its own frequency (first terrain) ---
    sim = sims[spec.terrains[0].name]
    dofs = sim._servo_dofs
    jnts = sim.model.dof_jntid[dofs]
    qadr = sim.model.jnt_qposadr[jnts]
    hip = np.array([i % 2 == 0 for i in range(len(dofs))])  # canonical order hip, knee, ...
    rec = {"qvel": [], "qpos": [], "ctrl": [], "t": []}
    def on_step(s):
        rec["qvel"].append(s.data.qvel[dofs].copy())
        rec["qpos"].append(s.data.qpos[qadr].copy())
        rec["ctrl"].append(s.data.ctrl[s._actuators].copy())
    r = sim.rollout(make_controller(spec.controller, params, sim.control_dt), spec.duration, on_step=on_step)
    qv = np.array(rec["qvel"]); qp = np.array(rec["qpos"]); ct = np.array(rec["ctrl"])
    after = int(2.0 / sim.control_dt)  # skip stand-up + settle
    hv = np.abs(qv[after:, hip]); kv = np.abs(qv[after:, ~hip])
    print(f"  {spec.terrains[0].name}: fitness={r.fitness:.3f} forward={r.forward:.2f} m t3m={r.time_to_3m}")
    print(f"  hips : mean|qvel|={hv.mean():.2f} rad/s, frac steps |qvel|>0.8 vmax={np.mean(hv>0.8*vmax):.2f}, >vmax={np.mean(hv>vmax):.2f}, p95={np.percentile(hv,95):.2f}")
    print(f"  knees: mean|qvel|={kv.mean():.2f} rad/s, frac steps |qvel|>0.8 vmax={np.mean(kv>0.8*vmax):.2f}, >vmax={np.mean(kv>vmax):.2f}")
    exec_pp = qp[after:, hip].max(0) - qp[after:, hip].min(0)
    cmd_pp = ct[after:, hip].max(0) - ct[after:, hip].min(0)
    print(f"  hip executed peak-to-peak (rad): {np.round(exec_pp,2)}")
    print(f"  hip slewed-command peak-to-peak (rad): {np.round(cmd_pp,2)}   (raw cmd 2*amp: {np.round(2*params.amplitude[:,0],2)})")
    print(f"  slew-limited sweep at f: vmax/(2f) = {vmax/(2*params.frequency):.2f} rad peak-to-peak")

    # --- frequency x amplitude sweep ---
    print(f"  {'f Hz':>5} {'ampx':>5} | " + " ".join(f"{t.name:>14}" for t in spec.terrains) + " | mean fit")
    for f in FREQS:
        for a in AMPS:
            p = replace(params, frequency=f, amplitude=params.amplitude * a)
            fits, t3 = [], []
            for t in spec.terrains:
                s = sims[t.name]
                res = s.rollout(make_controller(spec.controller, p, s.control_dt), spec.duration)
                fits.append(res.fitness); t3.append(res.time_to_3m)
            cells = " ".join(f"{fi:6.2f}/{(t3i if t3i is None else round(t3i,2))!s:>6}" for fi, t3i in zip(fits, t3))
            print(f"  {f:5.2f} {a:5.2f} | {cells} | {np.mean(fits):6.2f}")

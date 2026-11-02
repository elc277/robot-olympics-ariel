import json, math, sys, time
from dataclasses import replace
from pathlib import Path
import numpy as np
sys.path.insert(0, "/Users/user/Desktop/Research Robotics")
from hexapod.replay import load_champion, terrain_for
from hexapod.controller import encoding_for, OscillatorController
from hexapod.simulation import HexapodSim, SERVO_MAX_SPEED, JOINT_LIMIT, ROBOT_PREFIX, SimConfig
from hexapod.morphology import joint_names, HexapodConfig
from hexapod.calibration import load_calibration

RUNS = Path("/Users/user/Desktop/Research Robotics/runs")
DT = 0.02

def controller_for(run):
    spec, genome = load_champion(RUNS / run)
    params = encoding_for(spec.controller, spec.symmetry).decode(genome)
    return spec, OscillatorController(params)

print("=== A. raw open-loop command statistics (no steering), 750 ticks at 50 Hz ===")
for run in ["fast-l-robust", "fast-k45t1s1", "race24-cpg", "speed-datasheet-knee45-spine1", "speed-geared-knee45-thigh2-spine2"]:
    try:
        spec, ctrl = controller_for(run)
    except Exception as e:
        print(run, "ERR", e); continue
    T = np.array([ctrl(k * DT) for k in range(750)])          # (750, 12) raw
    rate = np.abs(np.diff(T, axis=0)) / DT                     # rad/s per tick, (749, 12)
    any_over = (rate > SERVO_MAX_SPEED).any(axis=1).mean()
    per_joint_over = (rate > SERVO_MAX_SPEED).mean(axis=0)
    clipped = (np.abs(T) > JOINT_LIMIT)
    any_clip = clipped.any(axis=1).mean()
    per_joint_clip = clipped.mean(axis=0)
    # slew-shaped command as the sim sends it
    S = np.zeros_like(T); tgt = np.zeros(12); md = SERVO_MAX_SPEED * DT
    for k in range(750):
        w = np.clip(T[k], -JOINT_LIMIT, JOINT_LIMIT)
        tgt = np.clip(w, tgt - md, tgt + md); S[k] = tgt
    diff = np.abs(S[100:] - np.clip(T[100:], -JOINT_LIMIT, JOINT_LIMIT))
    print(f"{run}: servo={spec.sim.servo_kp}/{spec.sim.servo_kv}/{spec.sim.servo_torque_limit} f={ctrl.params.frequency:.3f}Hz duty={ctrl.params.duty:.3f}")
    print(f"  ticks with ANY joint raw rate > {SERVO_MAX_SPEED:.2f} rad/s: {100*any_over:.1f}%  peak rate {rate.max():.1f} rad/s; per-joint share over slew: min {100*per_joint_over.min():.0f}% max {100*per_joint_over.max():.0f}%")
    print(f"  ticks with ANY joint beyond +-90deg: {100*any_clip:.1f}%; per-joint share clipped: {np.round(100*per_joint_clip).astype(int).tolist()}")
    print(f"  |slewed+clipped - clipped| after 2 s: mean {diff.mean():.3f} rad, max {diff.max():.3f} rad; share of ticks where slew changes some joint >0.05 rad: {100*(diff>0.05).any(axis=1).mean():.0f}%")

print("\n=== D. servo signs (hip,knee per leg L1..R3) ===")
for name, morph in [("default body", HexapodConfig()), ("fast-l-robust body", load_champion(RUNS/"fast-l-robust")[0].morphology)]:
    sim = HexapodSim(morph)
    print(f"  {name} ({morph}): {dict(zip(joint_names(), sim.servo_signs.astype(int).tolist()))}")

print("\n=== B. does the command slew limit matter in sim? flat, 30 s, nominal ===")
for run in ["fast-l-robust", "race24-cpg"]:
    spec, ctrl = controller_for(run)
    terrain = terrain_for(spec, "flat")
    for label, cfg in [("as evolved (slew 5.82)", spec.sim), ("no command slew", replace(spec.sim, max_joint_speed=None)),
                       ("slew 11.6 (2x)", replace(spec.sim, max_joint_speed=2*SERVO_MAX_SPEED))]:
        sim = HexapodSim(spec.morphology, terrain, cfg)
        t0 = time.time()
        r = sim.rollout(ctrl, 30.0, measure_legs=True)
        print(f"  {run:14s} {label:24s}: fitness15? n/a  forward30={r.forward:.2f} m  3m in {r.time_to_3m}  min_leg_gap={r.min_leg_gap}  min_clear={r.min_clearance:.3f} failed={r.failed} ({time.time()-t0:.0f}s)")

print("\n=== C. how closely does the hinge follow the command? fast-l-robust, flat, 15 s ===")
spec, ctrl = controller_for("fast-l-robust")
terrain = terrain_for(spec, "flat")
cal = load_calibration(Path("/Users/user/Desktop/Research Robotics/experiments/datasheet_servo.json"))
geared = load_calibration(Path("/Users/user/Desktop/Research Robotics/experiments/geared_servo.json"))
for label, cfg in [("ARIEL servo kp=kv=1", spec.sim), ("datasheet stiff servo", cal.apply_to_sim(spec.sim)), ("geared stiff servo", geared.apply_to_sim(spec.sim))]:
    sim = HexapodSim(spec.morphology, terrain, cfg)
    qadr = [sim.model.joint(f"{ROBOT_PREFIX}{j}_servo").qposadr[0] for j in joint_names()]
    cmd, ang = [], []
    def on_step(s):
        cmd.append((s.data.ctrl[s._actuators] * s.servo_signs).copy())
        ang.append((s.data.qpos[qadr] * s.servo_signs).copy())
    r = sim.rollout(ctrl, 15.0, on_step=on_step, measure_legs=True)
    cmd, ang = np.array(cmd)[100:], np.array(ang)[100:]
    pp_c = cmd.max(0) - cmd.min(0); pp_a = ang.max(0) - ang.min(0)
    ratio = pp_a / pp_c
    # lag by cross-correlation per joint
    lags = []
    for j in range(12):
        c = cmd[:, j] - cmd[:, j].mean(); a = ang[:, j] - ang[:, j].mean()
        best = max(range(0, 60), key=lambda L: np.dot(c[:len(c)-L], a[L:]))
        lags.append(best * DT)
    print(f"  {label:22s}: forward15={r.forward:.2f} m, 3m in {r.time_to_3m}, failed={r.failed}, legs_too_close={r.legs_too_close:.2f}, min_clear={r.min_clearance:.3f}")
    print(f"     executed/commanded peak-to-peak per joint: {np.round(ratio,2).tolist()}  (mean {ratio.mean():.2f})")
    print(f"     lag (s) per joint: {np.round(lags,2).tolist()}  (mean {np.mean(lags):.2f})")

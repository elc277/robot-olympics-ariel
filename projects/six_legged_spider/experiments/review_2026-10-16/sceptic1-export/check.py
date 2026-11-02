import sys, json, math, time
from pathlib import Path
import numpy as np
sys.path.insert(0, "/Users/user/Desktop/Research Robotics")
import hexapod.simulation as simmod
from hexapod.simulation import HexapodSim, SimConfig, JOINT_LIMIT, SERVO_MAX_SPEED, NUM_JOINTS
from hexapod.controller import encoding_for, OscillatorController
from hexapod.replay import load_champion
from hexapod.terrain import TERRAINS
from hexapod.morphology import joint_names, HexapodConfig
from dataclasses import replace

ROOT = Path("/Users/user/Desktop/Research Robotics")
names = joint_names()

def raw_stats(run, steer_yaw=None):
    spec, genome = load_champion(ROOT / run)
    p = encoding_for(spec.controller, spec.symmetry).decode(genome)
    ctl = OscillatorController(p)
    dt = 1 / spec.sim.control_hz
    T = np.arange(750) * dt
    raw = np.array([ctl(t) for t in T])            # (750, 12) raw oscillator output
    rate = np.abs(np.diff(raw, axis=0)) / dt        # (749, 12) rad/s
    any_over = (rate.max(axis=1) > SERVO_MAX_SPEED).mean()
    jt_over = (rate > SERVO_MAX_SPEED).mean()
    any_clip = (np.abs(raw).max(axis=1) > JOINT_LIMIT).mean()
    jt_clip = (np.abs(raw) > JOINT_LIMIT).mean()
    # executed (clip + slew) as in _rollout
    tgt = np.zeros(12); exe = []
    for w in raw:
        w = np.clip(w, -JOINT_LIMIT, JOINT_LIMIT)
        tgt = np.clip(w, tgt - SERVO_MAX_SPEED*dt, tgt + SERVO_MAX_SPEED*dt); exe.append(tgt.copy())
    exe = np.array(exe)
    diff = exe[100:] - raw[100:]
    print(f"{run}: f={p.frequency:.3f} Hz  peak raw rate {rate.max():.1f} rad/s | ticks with ANY joint > {SERVO_MAX_SPEED:.2f}: {any_over*100:.0f}% | joint-ticks > slew: {jt_over*100:.0f}% | ticks with ANY joint beyond +-pi/2: {any_clip*100:.0f}% | joint-ticks clipped: {jt_clip*100:.0f}% | RMS(executed-raw) after 2 s = {np.sqrt((diff**2).mean()):.3f} rad, max {np.abs(diff).max():.3f}")
    return spec, genome, p

for run in ["runs/fast-l-robust", "runs/fast-k45t1s1", "runs/race24-cpg", "runs/speed-datasheet-thigh1-spine2", "runs/speed-geared-knee45-thigh1-spine1"]:
    raw_stats(run)

print("\n--- servo signs ---")
for label, m in [("default short", HexapodConfig()), ("fast-l (knee45,2 thigh,2 spine)", load_champion(ROOT/"runs/fast-l-robust")[0].morphology)]:
    s = HexapodSim(m, TERRAINS["flat"], SimConfig())
    print(label, dict(zip(names, s.servo_signs.astype(int))))

print("\n--- soft servo tracking, fast-l-robust, flat, nominal, 15 s ---")
spec, genome, p = raw_stats("runs/fast-l-robust")
ctl = OscillatorController(p)
sim = HexapodSim(spec.morphology, TERRAINS["flat"], spec.sim)
adr = [sim.model.joint(f"robot1_{j}_servo").qposadr[0] for j in names]
sent, got = [], []
def on_step(s):
    sent.append(s.data.ctrl[s._actuators].copy()); got.append(s.data.qpos[adr].copy())
t0=time.time(); r = sim.rollout(ctl, 15.0, on_step=on_step); print(f"rollout {time.time()-t0:.1f}s  forward={r.forward:.3f} fitness={r.fitness:.3f} t3m={r.time_to_3m}")
sent = np.array(sent); got = np.array(got)
dt = sim.control_dt; k0 = int(5/dt)
for i, j in enumerate(names):
    c, q = sent[k0:, i], got[k0:, i]
    pp_c, pp_q = np.ptp(c), np.ptp(q)
    # lag by cross-correlation of de-meaned signals
    cc = np.correlate(q - q.mean(), c - c.mean(), mode="full"); lag = (np.argmax(cc) - (len(c)-1)) * dt
    print(f"  {j:8s} commanded p-p {pp_c:.2f} rad, joint p-p {pp_q:.2f} rad = {pp_q/pp_c*100:4.0f}%  lag {lag*1000:5.0f} ms  mean cmd {c.mean():+.2f} mean joint {q.mean():+.2f}")

print("\n--- does omitting slew / clip change the walk? fast-l-robust, flat, 30 s race (nominal) ---")
def race(cfg, label, limit=None):
    old = simmod.JOINT_LIMIT
    if limit is not None: simmod.JOINT_LIMIT = limit
    try:
        s = HexapodSim(spec.morphology, TERRAINS["flat"], cfg)
        r = s.rollout(OscillatorController(p), 30.0, measure_legs=True)
    finally:
        simmod.JOINT_LIMIT = old
    print(f"  {label:34s} 3 m in {r.time_to_3m}  forward(30 s)={r.forward:.2f} yaw={r.yaw:+.2f} min_leg_gap={r.min_leg_gap*100:.1f} cm min_clear={r.min_clearance*100:.1f} cm failed={r.failed}")
race(spec.sim, "as evolved (clip + slew 5.82)")
race(replace(spec.sim, max_joint_speed=None), "no slew limit")
race(spec.sim, "no +-90 deg clip (limit=10)", limit=10.0)
race(replace(spec.sim, max_joint_speed=None), "no slew, no clip", limit=10.0)
race(replace(spec.sim, control_delay=0.03), "as evolved + 30 ms delay")

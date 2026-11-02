import sys, numpy as np
from pathlib import Path
from hexapod.replay import load_champion, terrain_for
from hexapod.simulation import HexapodSim, JOINT_LIMIT
from hexapod.controller import encoding_for, make_controller
from hexapod.morphology import joint_names

class Wrap:
    def __init__(s, c, log): s.c, s.log = c, log
    def __call__(s, t):
        out = np.asarray(s.c(t), dtype=float); s.log.append(out.copy()); return out
    def __getattr__(s, n): return getattr(s.c, n)

def analyse(run, terrain_name, duration=15.0):
    spec, genome = load_champion(Path(run))
    params = encoding_for(spec.controller, spec.symmetry).decode(genome)
    sim = HexapodSim(spec.morphology, terrain_for(spec, terrain_name), spec.sim)
    ctrl = make_controller(spec.controller, params, sim.control_dt)
    wlog, qlog, vlog = [], [], []
    names = joint_names()
    adr = [int(sim.model.joint(f"robot1_{n}_servo").qposadr[0]) for n in names]
    vadr = [int(sim.model.joint(f"robot1_{n}_servo").dofadr[0]) for n in names]
    def on_step(s):
        qlog.append(s.data.qpos[adr].copy()); vlog.append(s.data.qvel[vadr].copy())
    res = sim.rollout(Wrap(ctrl, wlog), duration, on_step=on_step, measure_legs=True)
    W = np.clip(np.array(wlog), -JOINT_LIMIT, JOINT_LIMIT); Q = np.array(qlog); V = np.array(vlog)
    dt = sim.control_dt; md = spec.sim.max_joint_speed * dt
    T = np.zeros_like(W); t = np.zeros(W.shape[1])
    for i in range(len(W)):
        t = np.clip(W[i], t - md, t + md); T[i] = t
    steady = slice(int(3/dt), len(W))
    dT = np.abs(np.diff(T[steady], axis=0))
    slew = (dT >= md - 1e-9).mean(axis=0)
    sat = (np.abs(T[steady]) >= JOINT_LIMIT - 1e-6).mean(axis=0)
    cmd_p2p = T[steady].max(0) - T[steady].min(0)
    q_p2p = Q[steady].max(0) - Q[steady].min(0)
    print(f"{run} on {terrain_name}: forward {res.forward:.3f} m, fitness {res.fitness:.3f}, steps {len(W)} qlog {len(Q)}")
    hips = [i for i, n in enumerate(names) if n.endswith('hip')]; knees = [i for i in range(12) if i not in hips]
    for lab, idx in (("hips", hips), ("knees", knees)):
        print(f"  {lab}: cmd p2p {cmd_p2p[idx].mean():.3f} rad, joint p2p {q_p2p[idx].mean():.3f} rad ({100*(q_p2p[idx]/cmd_p2p[idx]).mean():.0f}%), "
              f"slew-limited ticks {100*slew[idx].mean():.0f}%, at +-pi/2 {100*sat[idx].mean():.0f}% of ticks, max |qvel| {np.abs(V[steady][:, idx]).max():.2f} rad/s (limit {spec.sim.max_joint_speed:.2f})")
    # command fundamental frequency from zero crossings of a hip command (minus its mean)
    h = T[steady][:, hips[0]] - T[steady][:, hips[0]].mean()
    zc = np.sum(np.diff(np.sign(h)) != 0); dur = len(h)*dt
    print(f"  hip L1 command freq ~{zc/2/dur:.2f} Hz; joint L1 hip lag vs command: ", end="")
    q = Q[steady][:, hips[0]] - Q[steady][:, hips[0]].mean()
    lags = range(0, 40); corr = [np.corrcoef(h[:len(h)-l] if l else h, q[l:])[0,1] for l in lags]
    print(f"{int(np.argmax(corr))*dt*1000:.0f} ms (max corr {max(corr):.2f})")

for run in sys.argv[1:]:
    for tn in ("flat", "linoleum"):
        analyse(run, tn)

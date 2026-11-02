"""Read-only 30 s race check of the race24 champions with per-step instrumentation."""
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path("/Users/user/Desktop/Research Robotics")
sys.path.insert(0, str(ROOT))

from hexapod.controller import encoding_for, make_controller  # noqa: E402
from hexapod.replay import load_champion, terrain_for  # noqa: E402
from hexapod.simulation import JOINT_LIMIT, HexapodSim  # noqa: E402

RUNS = sys.argv[1:] or ["race24-legs-forever", "race24-contact-seeded-forever", "race24-cpg"]
TERRAINS = ["flat", "linoleum", "carpet", "rugged_carpet"]
DURATION = 30.0


def run_one(run: str, terrain: str) -> None:
    spec, genome = load_champion(ROOT / "runs" / run)
    params = encoding_for(spec.controller, spec.symmetry).decode(genome)
    sim = HexapodSim(spec.morphology, terrain_for(spec, terrain), spec.sim)
    controller = make_controller(spec.controller, params, sim.control_dt)
    rec = {"t": [], "pos": [], "head": [], "ctrl": [], "gap": [], "feet": [], "clear": []}

    def on_step(s: HexapodSim) -> None:
        rec["t"].append(float(s.data.time))
        rec["pos"].append(s.data.xpos[s.core_body][:2].copy())
        f = s.data.xmat[s.core_body].reshape(3, 3)[:2, 1]
        rec["head"].append(math.atan2(f[1], f[0]))
        rec["ctrl"].append(s.data.ctrl[s._actuators].copy())
        rec["gap"].append(s.leg_gap())
        rec["feet"].append(s.foot_contacts().copy())
        rec["clear"].append(s.body_clearance())

    res = sim.rollout(controller, DURATION, on_step=on_step, measure_legs=True)
    t = np.array(rec["t"]); pos = np.array(rec["pos"]); head = np.unwrap(np.array(rec["head"]))
    ctrl = np.array(rec["ctrl"]); gap = np.array(rec["gap"]); feet = np.array(rec["feet"])
    clear = np.array(rec["clear"])
    fwd = np.array([math.cos(head[0]), math.sin(head[0])]); left = np.array([-fwd[1], fwd[0]])
    d = pos - pos[0]
    forward = d @ fwd; lateral = d @ left; yaw = head - head[0]
    i3 = int(np.argmax(forward >= 3.0)) if np.any(forward >= 3.0) else None
    dt = sim.control_dt
    max_delta = spec.sim.max_joint_speed * dt
    hips = ctrl[:, 0::2]
    after = t >= 2.0
    sat = float(np.mean(np.abs(hips[after]) >= JOINT_LIMIT - 1e-6))
    dh = np.abs(np.diff(hips, axis=0))
    slew = float(np.mean(dh[after[1:]] >= max_delta - 1e-9))
    knees = ctrl[:, 1::2]
    ksat = float(np.mean(np.abs(knees[after]) >= JOINT_LIMIT - 1e-6))
    dk = np.abs(np.diff(knees, axis=0))
    kslew = float(np.mean(dk[after[1:]] >= max_delta - 1e-9))

    def win(a, b):
        m = (t >= a) & (t < b)
        return m

    def speed(a, b):
        ia = int(np.argmax(t >= a)); ib = int(np.argmax(t >= b)) if b < t[-1] else len(t) - 1
        return (forward[ib] - forward[ia]) / (t[ib] - t[ia])

    nfeet = feet.sum(axis=1)
    print(f"{run:32s} {terrain:14s} t3m={res.time_to_3m} fit15-style forward@15={forward[int(np.argmax(t>=15.0))]:.3f}")
    if i3 is not None:
        print(f"   at 3 m: t={t[i3]:.2f} lateral={lateral[i3]*100:+.1f} cm yaw={math.degrees(yaw[i3]):+.1f} deg")
    for a, b in [(0, 15), (15, 30)]:
        m = win(a, b)
        m1 = m & (t >= 1.0)
        print(f"   [{a:2d},{b:2d}) s: min leg gap={gap[m].min()*100:.2f} cm  frac<1cm={np.mean(gap[m] < 0.01):.3f}"
              f"  min clearance={clear[m1].min()*100:.2f} cm frac<2cm={np.mean(clear[m1] < 0.02):.3f}"
              f"  lateral@end={lateral[m][-1]*100:+.1f} cm yaw@end={math.degrees(yaw[m][-1]):+.1f} deg")
    print(f"   speed 5-15 s={speed(5,15):.3f}  15-30 s={speed(15,30):.3f} m/s;"
          f" hip |cmd|=pi/2 frac={sat:.2f} hip slew-limited frac={slew:.2f};"
          f" knee sat={ksat:.2f} knee slew={kslew:.2f}")
    print(f"   feet down: <3 frac={np.mean(nfeet[after] < 3):.3f}  mean={nfeet[after].mean():.2f};"
          f" result: min_leg_gap={res.min_leg_gap*100:.2f} cm legs_too_close={res.legs_too_close:.3f}"
          f" body_too_low={res.body_too_low:.3f} min_clear={res.min_clearance*100:.2f} cm"
          f" lateral30={res.lateral*100:+.1f} cm yaw30={math.degrees(res.yaw):+.1f} deg fitness30={res.fitness:.3f}")


for run in RUNS:
    for terrain in TERRAINS:
        run_one(run, terrain)

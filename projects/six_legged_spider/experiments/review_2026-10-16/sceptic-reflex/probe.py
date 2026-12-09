"""Sceptic probe: can a hand-wired Cruse-style reflex make the clock-free
foot-switch network (neural-legs-contact) step at generation 0 on the
24-brick race body?  Read-only: builds genomes in memory, rolls them out on
flat for 15 s, prints forward distance / fitness / foot-switch statistics.
"""
import itertools
import json
import sys
import time

import numpy as np

sys.path.insert(0, "/Users/user/Desktop/Research Robotics")

from hexapod.controller import (  # noqa: E402
    NEURAL_WEIGHT_SCALE, STANDING_KNEE, encoding_for, make_controller,
)
from hexapod.evolve import EvalSpec  # noqa: E402
from hexapod.simulation import HexapodSim  # noqa: E402

HIP, KNEE = 0, 1
cfg = json.load(open("/Users/user/Desktop/Research Robotics/runs/race24-contact/config.json"))
spec_d = dict(cfg["spec"])
spec_d["terrains"] = [t for t in spec_d["terrains"] if t["name"] in ("flat", "linoleum")]
spec = EvalSpec.from_dict(spec_d)
enc = encoding_for(spec.controller, spec.symmetry)
assert enc.size == 202, enc.size
ix = enc.input_index
sims = {t.name: HexapodSim(spec.morphology, t, spec.sim) for t in spec.terrains}


def pack(w_in, b_in, w_out, b_out):
    x = np.concatenate([w_in.ravel(), b_in, w_out.ravel(), b_out]) / NEURAL_WEIGHT_SCALE
    assert np.all(np.abs(x) <= 1.0), np.abs(x).max()
    return x


def reflex(push=0.8, theta=0.5, inhibit=0.4, lift_units=2, sym="none", sym_gain=0.5,
           knee_standing=STANDING_KNEE):
    w_in = np.zeros((enc.hidden, enc.inputs))
    b_in = np.zeros(enc.hidden)
    w_out = np.zeros((enc.outputs, enc.hidden))
    b_out = np.zeros(enc.outputs)
    # h0, h1: bistable hip memory  hip <- tanh(2 tanh(hip) + push)
    for h in (0, 1):
        w_in[h, ix("own_hip")] = 1.0
        w_out[HIP, h] = 1.0
    # h2: foot state pushes the hip: foot down (+1) -> back, foot up (-1) -> forward
    w_in[2, ix("own_foot")] = 1.0
    w_out[HIP, 2] = -push
    # h3.. : lift when hip + theta*foot < 0, inhibited by a swinging front/opposite leg
    for h in range(3, 3 + lift_units):
        w_in[h, ix("own_hip")] = -1.0
        w_in[h, ix("own_foot")] = -theta
        w_in[h, ix("front_foot")] = inhibit
        w_in[h, ix("opposite_foot")] = inhibit
        if sym == "side":
            w_in[h, ix("side")] = sym_gain
        elif sym == "rows":
            w_in[h, ix("row_1")] = sym_gain
            w_in[h, ix("row_2")] = -sym_gain
            w_in[h, ix("row_3")] = sym_gain
        elif sym == "side+rows":
            w_in[h, ix("side")] = sym_gain
            w_in[h, ix("row_1")] = sym_gain
            w_in[h, ix("row_2")] = -sym_gain
            w_in[h, ix("row_3")] = sym_gain
        w_out[KNEE, h] = 1.0
    b_out[KNEE] = np.arctanh(knee_standing / (np.pi / 2))
    return pack(w_in, b_in, w_out, b_out)


def run(x, terrain="flat"):
    sim = sims[terrain]
    params = enc.decode(x)
    ctrl = make_controller(spec.controller, params, sim.control_dt)
    feet = []

    def on_step(s):
        feet.append(s.foot_contacts().copy())

    r = sim.rollout(ctrl, spec.duration, on_step=on_step, measure_legs=True)
    f = np.array(feet, dtype=bool)
    duty = f.mean(axis=0)
    lifts = np.sum((~f[1:]) & f[:-1], axis=0)  # down -> up transitions
    return r, duty, lifts, len(f)


def report(label, r, duty, lifts, n):
    print(f"{label:48s} fwd {r.forward:+.2f} m  fit {r.fitness:+.2f}  lat {r.lateral:+.2f} "
          f"yaw {np.degrees(r.yaw):+5.0f}  low {r.body_too_low:.2f} legs<gap {r.legs_too_close:.2f} "
          f"clear {r.min_clearance*100:4.1f}cm  duty {np.round(duty,2).tolist()}  lifts {lifts.tolist()}"
          f"{'  FAILED' if r.failed else ''}")


t0 = time.time()
report("standing prior (what the runs start from)", *run(enc.prior()))
grid = list(itertools.product([0.6, 0.8, 1.0], [0.3, 0.6], [0.0, 0.4], ["none", "side", "rows", "side+rows"]))
if len(sys.argv) > 1 and sys.argv[1] == "quick":
    grid = [(0.8, 0.5, 0.4, s) for s in ("none", "side", "rows", "side+rows")]
best = None
for push, theta, inhibit, sym in grid:
    x = reflex(push=push, theta=theta, inhibit=inhibit, sym=sym)
    r, duty, lifts, n = run(x)
    report(f"push {push} theta {theta} inh {inhibit} sym {sym}", r, duty, lifts, n)
    if best is None or r.fitness > best[0]:
        best = (r.fitness, (push, theta, inhibit, sym))
print("best:", best, f"({time.time()-t0:.0f} s)")

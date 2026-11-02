"""Second round: coordination (front/opposite/rear inhibition), a tripod-group
offset built from two XOR-like hidden units, a raised body, one or two lift
units. Same read-only setup as probe.py."""
import itertools, json, sys, time
import numpy as np
sys.path.insert(0, "/Users/user/Desktop/Research Robotics")
from hexapod.controller import NEURAL_WEIGHT_SCALE, STANDING_KNEE, encoding_for, make_controller
from hexapod.evolve import EvalSpec
from hexapod.simulation import HexapodSim
HIP, KNEE = 0, 1
cfg = json.load(open("/Users/user/Desktop/Research Robotics/runs/race24-contact/config.json"))
spec_d = dict(cfg["spec"]); spec_d["terrains"] = [t for t in spec_d["terrains"] if t["name"] == "flat"]
spec = EvalSpec.from_dict(spec_d); enc = encoding_for(spec.controller, spec.symmetry); ix = enc.input_index
sim = HexapodSim(spec.morphology, spec.terrains[0], spec.sim)

def pack(w_in, b_in, w_out, b_out):
    x = np.concatenate([w_in.ravel(), b_in, w_out.ravel(), b_out]) / NEURAL_WEIGHT_SCALE
    assert np.all(np.abs(x) <= 1.0), np.abs(x).max(); return x

def reflex(push, theta, inh, rear_inh, lift_units, tripod_gain, knee_standing, lift_bias):
    w_in = np.zeros((enc.hidden, enc.inputs)); b_in = np.zeros(enc.hidden)
    w_out = np.zeros((enc.outputs, enc.hidden)); b_out = np.zeros(enc.outputs)
    for h in (0, 1):
        w_in[h, ix("own_hip")] = 1.0; w_out[HIP, h] = 1.0
    w_in[2, ix("own_foot")] = 1.0; w_out[HIP, 2] = -push
    for h in range(3, 3 + lift_units):
        w_in[h, ix("own_hip")] = -1.0; w_in[h, ix("own_foot")] = -theta
        w_in[h, ix("front_foot")] = inh; w_in[h, ix("opposite_foot")] = inh; w_in[h, ix("rear_foot")] = rear_inh
        b_in[h] = lift_bias
        w_out[KNEE, h] = 1.0
    if tripod_gain:
        # u1 = tanh(side + r1 - r2 + r3 - 1), u2 = tanh(-side - r1 + r2 - r3 - 1):
        # sum is -0.23 for tripod group A (L1, L3, R2) and -1.52 for group B.
        for h, s in ((6, 1.0), (7, -1.0)):
            w_in[h, ix("side")] = s; w_in[h, ix("row_1")] = s; w_in[h, ix("row_2")] = -s; w_in[h, ix("row_3")] = s
            b_in[h] = -1.0; w_out[KNEE, h] = tripod_gain
        b_out[KNEE] = np.arctanh(knee_standing / (np.pi / 2)) + 0.23 * tripod_gain  # group A unbiased
    else:
        b_out[KNEE] = np.arctanh(knee_standing / (np.pi / 2))
    return pack(w_in, b_in, w_out, b_out)

def run(x):
    ctrl = make_controller(spec.controller, enc.decode(x), sim.control_dt); feet = []
    r = sim.rollout(ctrl, spec.duration, on_step=lambda s: feet.append(s.foot_contacts().copy()), measure_legs=True)
    f = np.array(feet, dtype=bool); return r, f.mean(axis=0), np.sum((~f[1:]) & f[:-1], axis=0)

t0 = time.time(); rows = []
grid = itertools.product([0.6, 0.8], [0.3, 0.5], [0.4, 0.8, 1.0], [0.0, 0.5], [1, 2], [0.0, 0.5, 1.0], [-0.9, -1.1], [0.0, -0.5])
for g in grid:
    r, duty, lifts = run(reflex(*g))
    rows.append((r.fitness, r.forward, r.body_too_low, r.legs_too_close, r.min_clearance, g, np.round(duty, 2).tolist(), lifts.tolist()))
rows.sort(key=lambda t: -t[0])
print(f"{len(rows)} rollouts in {time.time()-t0:.0f} s; positive fitness: {sum(1 for t in rows if t[0] > 0)}; fitness > 0.5: {sum(1 for t in rows if t[0] > 0.5)}")
print("best 10 (fit, fwd, low, legs, clear, (push,theta,inh,rear,lift,tripod,knee,bias), duty, lifts):")
for t in rows[:10]:
    print(f"  fit {t[0]:+.2f} fwd {t[1]:+.2f} low {t[2]:.2f} legs {t[3]:.2f} clear {t[4]*100:4.1f}cm  {t[5]}  duty {t[6]} lifts {t[7]}")
print("most forward 3:")
for t in sorted(rows, key=lambda t: -t[1])[:3]:
    print(f"  fit {t[0]:+.2f} fwd {t[1]:+.2f} low {t[2]:.2f} legs {t[3]:.2f}  {t[5]}  lifts {t[7]}")

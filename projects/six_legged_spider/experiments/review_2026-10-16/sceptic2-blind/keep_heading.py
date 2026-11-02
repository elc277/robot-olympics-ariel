"""Keep only some IMU inputs of race24-legs-forever (others zeroed): does the
integrated heading alone give the champion its straightness? 30 s, 4 floors."""
import json, sys, types
from pathlib import Path
import numpy as np
ROOT = Path("/Users/user/Desktop/Research Robotics"); sys.path.insert(0, str(ROOT))
from hexapod.controller import encoding_for, make_controller
from hexapod.replay import load_champion
from hexapod.simulation import HexapodSim
FLOORS = ("flat", "linoleum", "carpet", "rugged_carpet")
spec, genome = load_champion(ROOT / "runs" / "race24-legs-forever")
enc = encoding_for(spec.controller, spec.symmetry)
KEEP = {"heading_only": [5], "gyroz_heading": [4, 5], "gyro3_heading": [2, 3, 4, 5], "tilt_only": [0, 1]}
def wrap(ctl, keep):
    original = ctl.observe
    def observe(self, sim):
        original(sim)
        mask = np.zeros_like(self._sensors); mask[keep] = 1.0
        self._sensors = self._sensors * mask
    ctl.observe = types.MethodType(observe, ctl); return ctl
def run(floor, keep):
    sim = HexapodSim(spec.morphology, spec.terrain(floor), spec.sim)
    ctl = wrap(make_controller(spec.controller, enc.decode(genome), sim.control_dt), keep)
    rec = []; head = {}
    def on_step(s):
        if "fwd" not in head:
            R = s.data.xmat[s.core_body].reshape(3, 3); head["fwd"] = R[:2, 1] / np.linalg.norm(R[:2, 1])
            head["p0"] = s.data.xpos[s.core_body][:2].copy()
        rec.append(s.data.xpos[s.core_body][:2].copy())
    r = sim.rollout(ctl, 30.0, on_step=on_step, measure_legs=True)
    p = np.array(rec) - head["p0"]; fwd = head["fwd"]; left = np.array([-fwd[1], fwd[0]])
    f = p @ fwd; l = p @ left
    i3 = int(np.argmax(f >= 3.0)) if (f >= 3.0).any() else None
    return dict(t3m=r.time_to_3m, lat3=None if i3 is None else round(float(l[i3]), 3), lat30=round(r.lateral, 3),
                yaw30=round(float(np.degrees(r.yaw)), 1), fit15eq=None, gap_cm=round(100 * r.min_leg_gap, 2),
                close=round(r.legs_too_close, 4), low=round(r.body_too_low, 4), ok=not r.failed)
out = {}
for label, keep in KEEP.items():
    out[label] = {}
    for floor in FLOORS:
        out[label][floor] = run(floor, keep)
        print(f"{label:14s} {floor:14s} {out[label][floor]}")
Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1))

"""Stride geometry and foot slip: how much of the speed is stepping vs skating?"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

PROJECT = Path("/Users/user/Desktop/Research Robotics")
sys.path.insert(0, str(PROJECT))
OUT = Path(__file__).resolve().parent
from hexapod.controller import encoding_for, make_controller  # noqa: E402
from hexapod.morphology import LEG_NAMES  # noqa: E402
from hexapod.replay import load_champion, terrain_for  # noqa: E402
from hexapod.simulation import HexapodSim  # noqa: E402

runs = sys.argv[1].split(",")
floors = sys.argv[2:] or ["flat", "linoleum", "carpet"]
rows = []
for run in runs:
    spec, genome = load_champion(PROJECT / "runs" / run)
    params = encoding_for(spec.controller, spec.symmetry).decode(genome)
    for floor in floors:
        sim = HexapodSim(spec.morphology, terrain_for(spec, floor), spec.sim)
        controller = make_controller(spec.controller, params, sim.control_dt)
        feet_w, feet_b, core, contact, hd = [], [], [], [], []

        def on_step(s):
            d = s.data
            R = d.xmat[s.core_body].reshape(3, 3)
            p = d.xpos[s.core_body]
            fw = d.geom_xpos[s._feet].copy()
            feet_w.append(fw)
            feet_b.append((fw - p) @ R)  # body frame: columns x (right?), y (forward), z
            core.append(p.copy())
            contact.append(s.foot_contacts().copy())
            f, _ = s._heading()
            hd.append(math.atan2(f[1], f[0]))

        r = sim.rollout(controller, 30.0, on_step=on_step, measure_legs=True)
        dt = sim.control_dt
        feet_w = np.array(feet_w); feet_b = np.array(feet_b); core = np.array(core); contact = np.array(contact)
        win = slice(int(5 / dt), int(15 / dt))
        h0 = hd[0]; fwd0 = np.array([math.cos(h0), math.sin(h0), 0.0])
        # foot world velocity while in contact (slip): finite difference over one tick
        vf = np.diff(feet_w, axis=0) / dt  # (T-1, 6, 3)
        inc = contact[1:] & contact[:-1]
        slip = np.linalg.norm(vf[..., :2], axis=2)  # horizontal speed of foot
        slip_in_contact = slip[win][inc[win]]
        # body speed along course
        vcore = np.diff(core, axis=0) / dt
        vbody = float(np.mean(vcore[win] @ fwd0))
        # stride: forward (body-frame y) excursion of each foot per cycle during stance
        fy = feet_b[:, :, 1]
        stride = []
        for leg in range(6):
            c = contact[:, leg]
            # stance segments
            segs = []
            start = None
            for i in range(win.start, win.stop):
                if c[i] and start is None:
                    start = i
                elif not c[i] and start is not None:
                    segs.append((start, i)); start = None
            ex = [fy[a, leg] - fy[b - 1, leg] for a, b in segs if b - a >= 3]
            stride.append(float(np.median(ex)) if ex else float("nan"))
        # body displacement during a stance segment of L1 vs the foot's body-frame excursion
        row = {
            "run": run, "floor": floor, "t3m": r.time_to_3m, "v_body_5_15": round(vbody, 3),
            "median_stance_stride_m": [round(s, 3) for s in stride],
            "slip_median_m_s": float(np.median(slip_in_contact)),
            "slip_p90_m_s": float(np.percentile(slip_in_contact, 90)),
            "frac_contact_slipping_gt_2cm_s": float(np.mean(slip_in_contact > 0.02)),
            "frac_contact_slipping_gt_5cm_s": float(np.mean(slip_in_contact > 0.05)),
            "stance_frac": contact[win].mean(axis=0).round(3).tolist(),
            "foot_y_range_body_m": [round(float(np.percentile(fy[win, l], 99) - np.percentile(fy[win, l], 1)), 3) for l in range(6)],
            "foot_x_range_body_m": [round(float(np.percentile(feet_b[win, l, 0], 99) - np.percentile(feet_b[win, l, 0], 1)), 3) for l in range(6)],
        }
        rows.append(row)
        print(json.dumps(row), flush=True)
(OUT / f"stride_{'_'.join(runs)}.json").write_text(json.dumps(rows, indent=1))

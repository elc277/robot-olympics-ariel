"""Aggregate race_trace.py outputs per champion and floor."""

import json
import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent


def med(xs):
    xs = [x for x in xs if x is not None]
    return f"{np.median(xs):.1f}" if xs else "-"


def main() -> int:
    mode = sys.argv[1] if len(sys.argv) > 1 else "heldout"
    rows = json.loads((OUT / f"{mode}_summary.json").read_text())
    runs = sorted({r["run"] for r in rows}, key=lambda n: [r["run"] for r in rows].index(n))
    floors = sorted({r["terrain"] for r in rows}, key=lambda n: [r["terrain"] for r in rows].index(n))
    print(f"{mode}: per champion and floor, held-out rollouts only (k >= 1) unless mode == race")
    print(f"{'run':30s} {'floor':13s} {'n':>2s} {'DNF':>3s} {'3m med':>6s} {'3m max':>6s} "
          f"{'legRule<3m':>10s} {'touch<3m':>8s} {'clr<3m':>6s} {'lane<3m':>7s} "
          f"{'minLeg<3m':>9s} {'minClr<3m':>9s} {'|lat|@3m':>8s} {'|yaw|@3m':>8s} "
          f"{'|lat|30':>7s} {'ext<3m':>6s} {'ext30':>5s} {'fwd@1s':>6s}")
    for run in runs:
        tot = dict(n=0, dnf=0, leg=0, touch=0, clr=0, lane=0)
        for floor in floors:
            sel = [r for r in rows if r["run"] == run and r["terrain"] == floor
                   and (mode == "race" or r["k"] >= 1)]
            if not sel:
                continue
            n = len(sel)
            dnf = sum(r["t3"] is None for r in sel)
            leg = sum(r["leg_rule_broken_before_3m"] for r in sel)
            touch = sum(r["leg_touch_before_3m"] for r in sel)
            clr = sum(r["clear_broken_before_3m"] for r in sel)
            lane = sum(r.get("lane_left_before_3m", False) for r in sel)
            for k, v in zip(("n", "dnf", "leg", "touch", "clr", "lane"), (n, dnf, leg, touch, clr, lane)):
                tot[k] += v
            t3s = [r["t3"] for r in sel if r["t3"] is not None]
            print(f"{run:30s} {floor:13s} {n:2d} {dnf:3d} {med(t3s):>6s} "
                  f"{(f'{max(t3s):.1f}' if t3s else '-'):>6s} "
                  f"{leg:10d} {touch:8d} {clr:6d} {lane:7d} "
                  f"{min(r['leg_min_from0_to_3m_cm'] for r in sel):9.2f} "
                  f"{min(r['clear_min_to_3m_cm'] for r in sel if r['clear_min_to_3m_cm'] is not None):9.2f} "
                  f"{max(abs(r['lat_at_3m']) for r in sel if r['lat_at_3m'] is not None):8.2f} "
                  f"{max(abs(r['yaw_at_3m_deg']) for r in sel if r['yaw_at_3m_deg'] is not None):8.1f} "
                  f"{max(abs(r['lat_30']) for r in sel):7.2f} "
                  f"{max(r.get('max_extent_to_3m_m', 0) for r in sel):6.2f} "
                  f"{max(r.get('max_extent_30_m', 0) for r in sel):5.2f} "
                  f"{np.mean([r['forward_at_1s'] for r in sel]):6.2f}")
        print(f"{run:30s} {'TOTAL':13s} {tot['n']:2d} {tot['dnf']:3d} {'':>6s} {'':>6s} "
              f"{tot['leg']:10d} {tot['touch']:8d} {tot['clr']:6d} {tot['lane']:7d}")
    print()
    print("first leg-rule break (s from t=0) per held-out rollout, networks:")
    for run in runs:
        for floor in floors:
            sel = [r for r in rows if r["run"] == run and r["terrain"] == floor and r["k"] >= 1]
            if sel:
                firsts = [r["leg_first_rule_from0_s"] for r in sel]
                print(f"{run:30s} {floor:13s} " + " ".join("-" if f is None else f"{f:4.1f}" for f in firsts))
    if mode == "race":
        print()
        print("crossing-point ambiguity (nominal): core 3 m vs front edge vs whole robot; rest size")
        for r in rows:
            print(f"{r['run']:30s} {r['terrain']:13s} core {r['t3']:.1f} s  front {r['t3_front_edge']:.1f} s  "
                  f"whole {r['t3_whole_robot']:.1f} s   rest {r['rest_width_m']:.2f} x {r['rest_length_m']:.2f} m  "
                  f"extent to 3 m {r['max_extent_to_3m_m']:.2f} m (half-lane 0.75)  30 s {r['max_extent_30_m']:.2f} m")
    failures = [r for r in rows if r["failed"] or r["t3"] is None]
    if failures:
        print()
        print("failures / DNFs:")
        for r in failures:
            print(f"{r['run']:30s} {r['terrain']:13s} k={r['k']} scenario={r['scenario']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

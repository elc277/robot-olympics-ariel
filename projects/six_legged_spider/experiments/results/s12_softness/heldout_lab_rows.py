"""Per-course rows of `experiments/heldout.py lab` under the calibrated S12
softness table and under the provisional mapping S6 measured with (patched
into hexapod.simulation in this process only; nothing is written to the tree).
Serial, because the patch must not depend on how workers start. Read-only on
runs/. Run from the project root:
    .venv/bin/python experiments/results/s12_softness/heldout_lab_rows.py
Evidence for METHODOLOGY 9.15 (surface_design.md 4.4, task S12)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]

import numpy as np  # noqa: E402

import heldout  # noqa: E402
import hexapod.simulation as sim  # noqa: E402
from hexapod.terrain import BUMP_RIGID_SOLIMP, BUMP_RIGID_SOLREF, TERRAINS, bump_contact_params  # noqa: E402


def provisional(softness):
    """The pre-S12 mapping (S12's before-copy of terrain.bump_contact_params)."""
    if softness is None or softness == 0:
        return BUMP_RIGID_SOLREF, BUMP_RIGID_SOLIMP
    tc, dr = BUMP_RIGID_SOLREF
    d0, dw, w, mid, power = BUMP_RIGID_SOLIMP
    return (tc + float(softness) * 0.05, dr), (d0, dw, w + float(softness) * 0.001, mid, power)


def cell(row):
    return "DNF" if row[5] is None else f"{row[5]:.1f}"


courses = heldout.lab_scenarios()
lab = TERRAINS[heldout.LAB_TERRAIN]
print("course: softness mm (beyond rigid), calibrated solref timeconst, ramp deg, ramp foot m, section order")
for i, s in enumerate(courses):
    print(f"  {i:2d}: {s.bump_softness:.3f} mm, tc {bump_contact_params(s.bump_softness)[0][0]:.4f}, "
          f"ramp {s.ramp_angle_deg:.2f} deg, foot {sim.course_layout(lab, s).ramp[2]:.2f} m, "
          f"order {s.course_order}")
for label in heldout.LAB_RUNS:
    jobs = heldout.jobs_for({label}, lab_only=True)
    for name, mapping in (("calibrated", bump_contact_params), ("provisional", provisional)):
        sim.bump_contact_params = mapping
        rows = [heldout.evaluate(job) for job in jobs]
        held = rows[1:]
        times = [r[5] for r in held if r[5] is not None]
        legs = [r[7] for r in held if r[7] is not None]
        print(f"\n{label} [{name}] nominal {cell(rows[0])} s, lane {rows[0][8]:.2f} m; "
              f"12 random: median {np.median(times) if times else float('nan'):.1f} s, "
              f"DNF {len(held) - len(times)}, too low {sum(r[2] > 0 for r in held)}, "
              f"lowest {min(r[3] for r in held) * 100:.1f} cm, legs {min(legs) * 100:.1f} cm, "
              f"lane {max(r[8] for r in held):.2f} m")
        print("  course 3 m s / lowest cm / legs cm / lane m:")
        for i, r in enumerate(held):
            print(f"  {i:2d}: {cell(r):>5s} / {r[3] * 100:5.1f} / {r[7] * 100:5.1f} / {r[8]:.2f}")

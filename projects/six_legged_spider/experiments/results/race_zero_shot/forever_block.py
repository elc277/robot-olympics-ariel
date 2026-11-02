"""Scratch, read-only: the heldout race + lab blocks for snapshots of the forever runs (same scenarios and evaluate as experiments/heldout.py)."""
import json, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
ROOT = Path("/Users/user/Desktop/Research Robotics")
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]
import heldout  # noqa: E402
from hexapod.simulation import Scenario  # noqa: E402
SNAP = Path(__file__).parent / "snap"
LABELS = ["lab-legs-forever", "lab-fl-forever", "lab-fl-forever-b1", "lab-cpg-forever", "lab-contact-forever", "course-legs"]
def main():
    os.chdir(ROOT)
    out = {}
    for terrain, scenarios in (("race", heldout.race_scenarios()), ("lab", heldout.lab_scenarios())):
        jobs = [(l, str(SNAP / l), {}, terrain, s) for l in LABELS for s in [Scenario(), *scenarios]]
        with ProcessPoolExecutor(max_workers=6) as pool:
            rows = list(pool.map(heldout.evaluate, jobs, chunksize=2))
        if terrain == "race":
            heldout._print_race_block(rows, LABELS)
        else:
            heldout._print_lab_block(rows, LABELS)
        out[terrain] = [{"label": r[0], "i": i % 13, "too_low": r[2], "clearance": r[3], "lateral": r[4], "t3": r[5], "failed": r[6], "gap": r[7], "lane": r[8]} for i, r in enumerate(rows)]
        out[terrain + "_scen"] = [{"order": s.course_order, "heights": s.section_heights, "angle": s.ramp_angle_deg} for s in scenarios]
    (Path(__file__).parent / "forever_block.json").write_text(json.dumps(out, default=float))
if __name__ == "__main__":
    main()

"""Fine timeconst steps across the 0.06-0.07 jump of the A family, with the contact rows."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))  # probe_softness.py beside this file
from probe_softness import *  # noqa: F403

scene = build_scene("bump", "z")
for tc in (0.058, 0.06, 0.061, 0.062, 0.063, 0.064, 0.065, 0.0675, 0.07, 0.0725, 0.075):
    pen = run_penetration(scene, (tc, 1.0), BUMP_RIGID_SOLIMP, seconds=2.0)
    c = pen["contacts"][0] if pen["contacts"] else {}
    print(f"tc {tc:.4f}: pen {pen['penetration_mm']:.3f} mm, settle {pen['settle_ms']:.0f} ms, Fn {pen['fn']:.2f}, "
          f"ncon {pen['ncon']}, normal {c.get('normal')}, dist {c.get('dist_mm', float('nan')):.3f} mm")

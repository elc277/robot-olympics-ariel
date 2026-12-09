"""Where the probe's corner leaves the top terrace for the flanks: fine timeconst
steps between 0.0630 and 0.0640 (the S12 table's last terrace row and its first
flank row), 1.5 s settle as in the test's probe. Decides the cap of the
relative softness scale (S12 fix, finding 1)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))  # probe_softness.py beside this file
from probe_softness import *  # noqa: F403

scene = build_scene("bump", "z")
for tc in (0.0630, 0.0631, 0.0632, 0.0633, 0.0634, 0.0635, 0.0636, 0.0637, 0.0638, 0.0639, 0.0640):
    pen = run_penetration(scene, (tc, 1.0), BUMP_RIGID_SOLIMP, seconds=1.5)
    c = pen["contacts"][0] if pen["contacts"] else {}
    print(f"tc {tc:.4f}: pen {pen['penetration_mm']:.3f} mm (rel {pen['penetration_mm'] - 0.533:.3f}), settle {pen['settle_ms']:.0f} ms, "
          f"Fn {pen['fn']:.2f}, ncon {pen['ncon']}, normal {c.get('normal')}")

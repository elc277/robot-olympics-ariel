"""Run hexapod.evolve with the frequency gene's upper bound patched in-process
(review experiment; no project file is modified). Usage:
  evolve_cap.py <cap_hz> <evolve args...>
Single worker only: the patch lives in this process."""
import sys
from pathlib import Path

ROOT = Path("/Users/user/Desktop/Research Robotics")
sys.path.insert(0, str(ROOT))

import hexapod.controller as controller  # noqa: E402

cap = float(sys.argv[1])
low, _, prior = controller._RANGES["frequency"]
controller._RANGES["frequency"] = (low, cap, prior)
print(f"[evolve_cap] frequency range patched to {controller._RANGES['frequency']}", flush=True)

import hexapod.evolve as evolve  # noqa: E402

sys.exit(evolve.main(sys.argv[2:]))

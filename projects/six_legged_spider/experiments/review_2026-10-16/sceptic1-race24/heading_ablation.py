"""Does race24-legs-forever use its heading input? Drift with/without it, nominal and perturbed."""
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path("/Users/user/Desktop/Research Robotics")
sys.path.insert(0, str(ROOT))

from hexapod.controller import encoding_for, make_controller  # noqa: E402
from hexapod.replay import load_champion, terrain_for  # noqa: E402
from hexapod.simulation import JOINT_LIMIT, HexapodSim, Scenario  # noqa: E402

RUN = sys.argv[1] if len(sys.argv) > 1 else "race24-legs-forever"
spec, genome = load_champion(ROOT / "runs" / RUN)
params = encoding_for(spec.controller, spec.symmetry).decode(genome)
CASES = {
    "nominal": Scenario(),
    "friction x0.8": Scenario(friction_scale=0.8),
    "friction x1.2": Scenario(friction_scale=1.2),
    "servo x0.85": Scenario(servo_scale=0.85),
    "delay +40 ms": Scenario(extra_delay=0.04),
    "payload +0.25 kg": Scenario(extra_payload=0.25),
}
for terrain in ["flat", "rugged_carpet"]:
    for name, scenario in CASES.items():
        for no_heading in (False, True):
            sim = HexapodSim(spec.morphology, terrain_for(spec, terrain), spec.sim)
            controller = make_controller(spec.controller, params, sim.control_dt)
            if no_heading:
                orig = controller.observe

                def observe(s, _orig=orig, _c=controller):
                    _orig(s)
                    _c._sensors[5] = 0.0  # heading change since start

                controller.observe = observe
            hipmax = [0.0]

            def on_step(s, _h=hipmax):
                _h[0] = max(_h[0], float(np.abs(s.data.ctrl[s._actuators][0::2]).max()))

            r = sim.rollout(controller, 30.0, on_step=on_step, scenario=scenario, measure_legs=True)
            t3 = "DNF" if r.time_to_3m is None else f"{r.time_to_3m:.2f}"
            print(f"{RUN} {terrain:13s} {name:16s} heading={'off' if no_heading else 'on ':3s}"
                  f" t3m={t3:>5s} lat30={r.lateral*100:+6.1f} cm yaw30={math.degrees(r.yaw):+6.1f} deg"
                  f" gap={r.min_leg_gap*100:+.2f} cm close={r.legs_too_close:.3f} low={r.body_too_low:.3f}"
                  f" max|hip cmd|={hipmax[0]:.4f} (limit {JOINT_LIMIT:.4f}) failed={r.failed}")

import sys
from pathlib import Path
import numpy as np
ROOT = Path("/Users/user/Desktop/Research Robotics"); sys.path.insert(0, str(ROOT))
from hexapod.controller import encoding_for, make_controller
from hexapod.replay import load_champion
from hexapod.simulation import HexapodSim
for name in ["race24-legs-forever", "race24-contact-seeded-forever", "race24-cpg", "fast-l-robust"]:
    spec, genome = load_champion(ROOT / "runs" / name)
    sim = HexapodSim(spec.morphology, spec.terrain("flat"), spec.sim)
    ctl = make_controller(spec.controller, encoding_for(spec.controller, spec.symmetry).decode(genome), sim.control_dt)
    cmd, t = [], []
    def on_step(s):
        cmd.append((s.data.ctrl[s._actuators] * s.servo_signs).copy()); t.append(s.data.time)
    sim.rollout(ctl, 15.0, on_step=on_step)
    c = np.array(cmd)[np.array(t) > 5]
    sat = np.abs(c) >= 0.95 * np.pi / 2
    step = np.abs(np.diff(c, axis=0))
    print(f"{name:32s} hip sat {sat[:,0::2].mean():.2f} knee sat {sat[:,1::2].mean():.2f} | mean |dcmd/step| hip {step[:,0::2].mean():.3f} knee {step[:,1::2].mean():.3f} rad | share of steps at slew limit (0.116) hip {(step[:,0::2]>=0.115).mean():.2f} knee {(step[:,1::2]>=0.115).mean():.2f}")

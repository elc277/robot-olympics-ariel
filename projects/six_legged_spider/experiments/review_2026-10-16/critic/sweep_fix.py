import sys, json
from pathlib import Path
sys.path.insert(0, "/private/tmp/claude-501/-Users-user-Desktop-Research-Robotics/ca37bd99-58be-4332-8953-78b779ad7dcf/scratchpad/review2/critic")
import double_hip as DH
import numpy as np, mujoco
from dataclasses import replace
from hexapod.simulation import HexapodSim
from hexapod.controller import encoding_for, make_controller
from hexapod.replay import load_champion
from hexapod.morphology import LEG_NAMES

def sweep(sim, ctrl):
    m, d = sim.model, sim.data
    mujoco.mj_resetData(m, d); mujoco.mj_forward(m, d)
    _, left = sim._heading(); origin = d.xpos[sim.core_body][:2].copy()
    robot = np.array([g for g in range(m.ngeom) if m.geom(g).name.startswith("robot1_")])
    # lateral extent of box geoms: centre offset + projection of half-sizes onto the lateral axis
    st = {"max": 0.0, "rest": None}
    def on_step(sim):
        R = d.geom_xmat[robot].reshape(-1, 3, 3); hs = m.geom_size[robot]
        ext = np.abs(R[:, 0, :] * left[0] + R[:, 1, :] * left[1]) @ np.ones(3)  # placeholder
        proj = np.sum(np.abs(np.einsum('nij,j->ni', np.transpose(R, (0, 2, 1)), np.array([left[0], left[1], 0.0]))) * hs, axis=1)
        lat = np.abs((d.geom_xpos[robot, :2] - origin) @ left) + proj
        st["max"] = max(st["max"], float(lat.max()))
        if st["rest"] is None: st["rest"] = float(lat.max())
    r = sim.rollout(ctrl, 15.0, on_step=on_step, measure_legs=True)
    return round(2 * st["rest"], 3), round(2 * st["max"], 3), round(r.forward, 3)

rd = Path("/Users/user/Desktop/Research Robotics/runs/fast-l-robust")
spec, genome = load_champion(rd)
cfg = replace(spec.sim, steering_gain=0.0)
params = encoding_for(spec.controller, spec.symmetry).decode(genome)
for legs, upper, gains in [((), 2, [(0, 1)]), (tuple(LEG_NAMES), 1, [(0, 1), (0.5, 1), (1, 1)]), (tuple(LEG_NAMES), 2, [(1, 1)])]:
    DH.DOUBLE["legs"] = legs
    for g2, g1 in gains:
        sim = HexapodSim(replace(spec.morphology, upper_leg_bricks=upper), spec.terrain("flat"), cfg)
        ctrl = make_controller(spec.controller, params, sim.control_dt)
        if legs:
            drv = DH.Hip2Driver(ctrl, sim, g2, g1); DH.apply_servo_model_to_hip2(sim, drv); ctrl = drv
        print(json.dumps(dict(hip2_legs=len(legs), upper=upper, g2=g2, g1=g1, width_rest_m=None, sweep=sweep(sim, ctrl))))

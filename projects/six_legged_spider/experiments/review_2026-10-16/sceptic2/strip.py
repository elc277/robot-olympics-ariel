import sys, json, math
from pathlib import Path
from dataclasses import replace
import numpy as np, mujoco
CRIT = "/private/tmp/claude-501/-Users-user-Desktop-Research-Robotics/ca37bd99-58be-4332-8953-78b779ad7dcf/scratchpad/review2/critic"
sys.path.insert(0, CRIT)
import double_hip as DH
from hexapod.simulation import HexapodSim
from hexapod.controller import encoding_for, make_controller
from hexapod.replay import load_champion
from hexapod.morphology import LEG_NAMES
from ariel.body_phenotypes.robogen_lite.config import ModuleFaces
from ariel.body_phenotypes.robogen_lite.modules.brick import BrickModule
from ariel.body_phenotypes.robogen_lite.modules.hinge import HingeModule
UPPER = {}
def _attach_leg3(leg, parent, face, config, index):
    side = -1 if leg.startswith("R") else 1
    hip = HingeModule(index=index()); hip.rotate(side * config.hip_rotation_deg)
    parent.sites[face].attach_body(body=hip.body, prefix=f"{leg}_hip_")
    tip = hip
    if leg in DH.DOUBLE["legs"]:
        hip2 = HingeModule(index=index()); hip2.rotate(0)
        tip.sites[ModuleFaces.FRONT].attach_body(body=hip2.body, prefix=f"{leg}_hip2_"); tip = hip2
    for k in range(UPPER.get(leg, config.upper_leg_bricks)):
        b = BrickModule(index=index()); tip.sites[ModuleFaces.FRONT].attach_body(body=b.body, prefix=f"{leg}_up{k}_"); tip = b
    knee = HingeModule(index=index()); knee.rotate(side * config.knee_rotation_deg)
    tip.sites[ModuleFaces.FRONT].attach_body(body=knee.body, prefix=f"{leg}_knee_"); tip = knee
    for k in range(config.lower_leg_bricks):
        b = BrickModule(index=index()); tip.sites[ModuleFaces.FRONT].attach_body(body=b.body, prefix=f"{leg}_low{k}_"); tip = b
DH._attach_leg2 = _attach_leg3
spec, genome = load_champion(Path("/Users/user/Desktop/Research Robotics/runs/fast-l-robust"))
params = encoding_for(spec.controller, spec.symmetry).decode(genome)
OUTER = ("L1", "R1", "L3", "R3")
def strip(label, legs, upper_map, upper_default, spine, g2, floor, steer):
    DH.DOUBLE["legs"] = legs; UPPER.clear(); UPPER.update(upper_map)
    cfg = replace(spec.sim, steering_gain=steer)
    sim = HexapodSim(replace(spec.morphology, upper_leg_bricks=upper_default, spine_spacer_bricks=spine), spec.terrain(floor), cfg)
    ctrl = make_controller(spec.controller, params, sim.control_dt)
    if legs:
        drv = DH.Hip2Driver(ctrl, sim, g2, 1.0); DH.apply_servo_model_to_hip2(sim, drv); ctrl = drv
    m, d = sim.model, sim.data
    robot = np.array([g for g in range(m.ngeom) if m.geom(g).name.startswith("robot1_")])
    mujoco.mj_resetData(m, d); mujoco.mj_forward(m, d)
    fwd, left = sim._heading(); origin = d.xpos[sim.core_body][:2].copy()
    lv = np.array([left[0], left[1], 0.0])
    st = {"lo": 1e9, "hi": -1e9, "lo3": None, "hi3": None, "done": False}
    def on_step(sim):
        R = d.geom_xmat[robot].reshape(-1, 3, 3); hs = m.geom_size[robot]
        proj = np.sum(np.abs(np.einsum('nij,j->ni', np.transpose(R, (0, 2, 1)), lv)) * hs, axis=1)
        c = (d.geom_xpos[robot, :2] - origin) @ left
        st["lo"] = min(st["lo"], float((c - proj).min())); st["hi"] = max(st["hi"], float((c + proj).max()))
        prog = float((d.xpos[sim.core_body][:2] - origin) @ fwd)
        if not st["done"] and prog >= 3.0:
            st["done"] = True; st["lo3"], st["hi3"] = st["lo"], st["hi"]
    r = sim.rollout(ctrl, 30.0, on_step=on_step, measure_legs=True)
    print(json.dumps(dict(label=label, floor=floor, steer=steer, t3m=r.time_to_3m, yaw_deg=round(math.degrees(r.yaw), 1),
                          lateral=round(r.lateral, 3), strip_3m=None if st["lo3"] is None else round(st["hi3"] - st["lo3"], 3),
                          strip_30s=round(st["hi"] - st["lo"], 3), leg_gap_cm=round((r.min_leg_gap or 0) * 100, 2),
                          clear_cm=round(r.min_clearance * 100, 2)))); sys.stdout.flush()
for floor in ("flat", "linoleum", "carpet"):
    strip("A baseline fast-l-robust", (), {}, 2, 2, 0, floor, 2.0)
    strip("D corrected 16-servo g2=0.5", OUTER, {"L2": 2, "R2": 2}, 1, 3, 0.5, floor, 2.0)
    strip("E corrected 16-servo g2=0.75", OUTER, {"L2": 2, "R2": 2}, 1, 3, 0.75, floor, 2.0)
strip("A baseline fast-l-robust (steer off)", (), {}, 2, 2, 0, "flat", 0.0)

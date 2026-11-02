"""Read-only check of yaw/lateral/lane extent for the race24 networks (30 s)."""
import csv, os, sys, math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
import numpy as np

PROJECT = Path("/Users/user/Desktop/Research Robotics")
os.chdir(PROJECT)
sys.path.insert(0, str(PROJECT))
from hexapod.controller import encoding_for, make_controller
from hexapod.replay import load_champion, terrain_for
from hexapod.simulation import HexapodSim, Scenario, RACE_DISTANCE
import mujoco

OUT = Path(sys.argv[1])
RUNS = [r for r in sys.argv[2:]] or ["race24-legs-forever", "race24-contact-seeded-forever", "race24-cpg"]
LANE_HALF = 0.75
DURATION = 30.0

def held_out_scenarios():
    rng = np.random.default_rng(2026)
    return [Scenario(friction_scale=float(rng.uniform(0.75, 1.25)), servo_scale=float(rng.uniform(0.85, 1.15)),
                     extra_delay=float(rng.uniform(0, 0.04)), extra_payload=float(rng.uniform(0, 0.25)),
                     phase=float(rng.uniform(0, 1)), bump_seed=int(rng.integers(10, 30))) for _ in range(12)]

def evaluate(job):
    run, label, terrain_name, scenario = job
    spec, genome = load_champion(Path("runs") / run)
    params = encoding_for(spec.controller, spec.symmetry).decode(genome)
    terrain = terrain_for(spec, terrain_name)
    if scenario.bump_seed and terrain.relief > 0:
        terrain = replace(terrain, seed=terrain.seed + scenario.bump_seed)
    sim = HexapodSim(spec.morphology, terrain, spec.sim)
    controller = make_controller(spec.controller, params, sim.control_dt)
    model, data = sim.model, sim.data
    boxes = [g for g in range(model.ngeom) if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX]
    sizes = model.geom_size[boxes]
    signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)
    state = {"init": False}
    rec = {"t": [], "yaw": [], "lat": [], "ext_left": [], "ext_right": [], "fwd": []}
    def cb(s):
        d = s.data
        if not state["init"]:
            fwd, left = s._heading()
            state.update(init=True, fwd=fwd.copy(), left=left.copy(), start=d.xpos[s.core_body][:2].copy(),
                         heading=math.atan2(fwd[1], fwd[0]), yaw=0.0)
        fwd_now, _ = s._heading()
        now = math.atan2(fwd_now[1], fwd_now[0])
        state["yaw"] += (now - state["heading"] + math.pi) % (2 * math.pi) - math.pi
        state["heading"] = now
        rel = d.xpos[s.core_body][:2] - state["start"]
        corners = d.geom_xpos[boxes][:, None, :] + np.einsum("gij,cj->gci", d.geom_xmat[boxes].reshape(-1, 3, 3), signs[None] * sizes[:, None, :]) if False else None
        # corners: for each box, 8 corners = pos + R @ (sign * size)
        R = d.geom_xmat[boxes].reshape(-1, 3, 3)
        local = signs[None, :, :] * sizes[:, None, :]           # (G, 8, 3)
        world = d.geom_xpos[boxes][:, None, :] + np.einsum("gij,gcj->gci", R, local)  # (G, 8, 3)
        lat = (world[:, :, :2] - state["start"]) @ state["left"]
        rec["t"].append(d.time); rec["yaw"].append(state["yaw"]); rec["lat"].append(float(rel @ state["left"]))
        rec["fwd"].append(float(rel @ state["fwd"])); rec["ext_left"].append(float(lat.max())); rec["ext_right"].append(float(-lat.min()))
    r = sim.rollout(controller, DURATION, on_step=cb, scenario=scenario, measure_legs=True)
    t = np.array(rec["t"]); yaw = np.degrees(rec["yaw"]); lat = np.array(rec["lat"]); fwd = np.array(rec["fwd"])
    ext = np.maximum(rec["ext_left"], rec["ext_right"])
    i3 = int(np.argmax(fwd >= RACE_DISTANCE)) if np.any(fwd >= RACE_DISTANCE) else None
    exit_idx = np.nonzero(ext > LANE_HALF)[0]
    first_exit = float(t[exit_idx[0]]) if len(exit_idx) else None
    return dict(run=run, label=label, terrain=terrain_name, t3=r.time_to_3m, failed=r.failed,
                yaw_3m=(float(yaw[i3]) if i3 is not None else None), lat_3m=(float(lat[i3]) if i3 is not None else None),
                ext_before_3m=(float(ext[:i3 + 1].max()) if i3 is not None else float(ext.max())),
                yaw_30=float(yaw[-1]), lat_30=float(lat[-1]), ext_30=float(ext[-1]), ext_max=float(ext.max()),
                first_exit_s=first_exit, exits_before_3m=(first_exit is not None and r.time_to_3m is not None and first_exit <= r.time_to_3m),
                min_leg_gap=r.min_leg_gap, min_clearance=r.min_clearance, forward=r.forward, fitness=r.fitness)

if __name__ == "__main__":
    jobs = []
    for run in RUNS:
        for tn in ("flat", "linoleum", "carpet", "rugged_carpet"):
            jobs.append((run, "nominal", tn, Scenario()))
        jobs.append((run, "flat_fric1.5", "flat", Scenario(friction_scale=1.5)))
        for k, sc in enumerate(held_out_scenarios()):
            for tn in ("linoleum", "carpet", "rugged_carpet"):
                jobs.append((run, f"heldout{k:02d}", tn, sc))
    fields = ["run", "label", "terrain", "t3", "failed", "yaw_3m", "lat_3m", "ext_before_3m", "yaw_30", "lat_30", "ext_30", "ext_max",
              "first_exit_s", "exits_before_3m", "min_leg_gap", "min_clearance", "forward", "fitness"]
    with OUT.open("w", newline="") as f, ProcessPoolExecutor(2) as pool:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); f.flush()
        for row in pool.map(evaluate, jobs):
            w.writerow(row); f.flush()
            print(row, flush=True)

"""Axis, extents, RNG literals, pickle contents, champion replay equality."""
import sys, json, pickle, numpy as np
sys.path.insert(0, "/Users/user/Desktop/Research Robotics")
from pathlib import Path
import mujoco
from hexapod.simulation import HexapodSim, Scenario, NOMINAL
from hexapod.morphology import HexapodConfig, MORPHOLOGIES
from hexapod.terrain import TERRAINS, spawn_height, build_world
from hexapod.evolve import Randomization, EvolutionConfig, validation_scenarios
from hexapod.report import champion_results
R = Path("/Users/user/Desktop/Research Robotics/runs")
cfg = json.load(open(R / "fast-l-robust/config.json"))
morph = HexapodConfig(**cfg["spec"]["morphology"])
print("MORPHOLOGIES:", sorted(MORPHOLOGIES))
for label, m in (("fast-l body", morph), ("short", MORPHOLOGIES["short"])):
    sim = HexapodSim(m, TERRAINS["flat"])
    mujoco.mj_resetData(sim.model, sim.data); mujoco.mj_forward(sim.model, sim.data)
    fwd, left = sim._heading()
    robot = [g for g in range(sim.model.ngeom) if sim.model.geom(g).name.startswith("robot1_")]
    xp = sim.data.geom_xpos[robot]; rb = sim.model.geom_rbound[robot]
    # exact AABB from box corners
    lo = np.full(3, np.inf); hi = np.full(3, -np.inf)
    for g in robot:
        s = sim.model.geom_size[g]; Rm = sim.data.geom_xmat[g].reshape(3,3); c = sim.data.geom_xpos[g]
        for sx in (-1,1):
            for sy in (-1,1):
                for sz in (-1,1):
                    p = c + Rm @ (s*[sx,sy,sz]); lo = np.minimum(lo,p); hi = np.maximum(hi,p)
    print(f"{label}: forward {fwd.round(3)} left {left.round(3)}; core z {sim.data.xpos[sim.core_body][2]:.4f}; "
          f"sphere extents x [{(xp[:,0]-rb).min():.3f},{(xp[:,0]+rb).max():.3f}] y [{(xp[:,1]-rb).min():.3f},{(xp[:,1]+rb).max():.3f}]; "
          f"corner AABB x [{lo[0]:.3f},{hi[0]:.3f}] y [{lo[1]:.3f},{hi[1]:.3f}] z [{lo[2]:.4f},{hi[2]:.3f}]; spawn_height {spawn_height(build_world(TERRAINS['flat']))}")
    print("   belly points per geom:", [len(p) for _, p in sim._body_points], "sum", sum(len(p) for _, p in sim._body_points))

# RNG
rng = np.random.default_rng([1, 2]); draws = Randomization().draw(rng, 3)
for s in draws: print("fast-l-robust validation draw:", s)
rec = json.load(open(R / "fast-l-robust/best.json"))
print("equal to best.json:", [s.to_dict() == d for s, d in zip(draws, rec["validation_scenarios"][1:])])
r1 = np.random.default_rng(5); a = r1.uniform(0, 0); b = r1.uniform(0, 1)
r2 = np.random.default_rng(5); c = r2.uniform(0, 1)
print("uniform(0,0) consumes a draw:", a, b, c, "->", b != c)
r1 = np.random.default_rng(5); r1.integers(1); b = r1.uniform(0, 1)
r2 = np.random.default_rng(5); c = r2.uniform(0, 1)
print("integers(1) consumes nothing:", b == c)
rng = np.random.default_rng(2026)
print("heldout first draw:", rng.uniform(0.75,1.25), rng.uniform(0.85,1.15), rng.uniform(0,0.04), rng.uniform(0,0.25), rng.uniform(0,1), rng.integers(10,30))
print("vectorised uniform(0.3,1.2,3) seed 3:", np.random.default_rng(3).uniform(0.3, 1.2, 3).tolist())

# pickle scan
for run in ("fast-l-robust", "fast-k45t1s1", "race24-cpg", "race24-legs-forever"):
    blob = (R / run / "checkpoint.pkl").read_bytes()
    print(run, "checkpoint has 'Scenario':", b"Scenario" in blob, "has 'Terrain':", b"Terrain" in blob, "size MB", round(len(blob)/1e6, 1))

# old-pickle shape test for a frozen dataclass with new plain defaults
import dataclasses
@dataclasses.dataclass(frozen=True)
class S2:
    a: float = 1.0
    b: tuple = ()
old = object.__new__(S2); object.__setattr__(old, "a", 1.0)
print("old instance without b reads class default:", old.b, "== S2():", old == S2())

# champion replay equality (4 rollouts, nominal)
res = champion_results(R / "fast-l-robust", ["flat", "linoleum", "carpet", "rugged_carpet"], 15.0)
for n in ("flat", "linoleum", "carpet", "rugged_carpet"):
    stored = rec["terrains"][f"{n}#0"]
    print(n, "fitness ==", res[n].fitness == stored["fitness"], "forward ==", res[n].forward == stored["forward"], "min_clearance ==", res[n].min_clearance == stored["min_clearance"], "leg gap ==", res[n].min_leg_gap == stored.get("min_leg_gap"))
rec2 = json.load(open(R / "fast-k45t1s1/best.json")); print("fast-k45t1s1 terrains keys:", list(rec2["terrains"]), "validation_scenarios:", rec2.get("validation_scenarios"))
res2 = champion_results(R / "fast-k45t1s1", ["flat"], 15.0)
print("fast-k45t1s1 flat fitness ==", res2["flat"].fitness == rec2["terrains"]["flat"]["fitness"], res2["flat"].fitness, rec2["terrains"]["flat"]["fitness"])
# perturbed validation scenario replay (flat#1)
spec_sim = HexapodSim(morph, TERRAINS["flat"], __import__("hexapod.simulation", fromlist=["SimConfig"]).SimConfig(**cfg["spec"]["sim"]))
from hexapod.controller import encoding_for, make_controller
params = encoding_for("oscillator", "bilateral").decode(np.asarray(rec["genome"]))
ctrl = make_controller("oscillator", params, spec_sim.control_dt)
sc = Scenario(**rec["validation_scenarios"][1])
r = spec_sim.rollout(ctrl, 15.0, scenario=sc)
print("flat#1 replay fitness ==", r.fitness == rec["terrains"]["flat#1"]["fitness"], r.fitness, rec["terrains"]["flat#1"]["fitness"])

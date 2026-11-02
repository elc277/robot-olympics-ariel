import sys, json, numpy as np
sys.path.insert(0, "/Users/user/Desktop/Research Robotics")
from pathlib import Path
from hexapod.simulation import HexapodSim, Scenario, SimConfig
from hexapod.morphology import HexapodConfig
from hexapod.terrain import TERRAINS
from hexapod.report import champion_results
from hexapod.controller import encoding_for, make_controller
R = Path("/Users/user/Desktop/Research Robotics/runs")
rec2 = json.load(open(R / "fast-k45t1s1/best.json"))
res2 = champion_results(R / "fast-k45t1s1", ["linoleum", "carpet", "rugged_carpet"], 15.0)
for n in ("linoleum", "carpet", "rugged_carpet"):
    print("fast-k45t1s1", n, "fitness ==", res2[n].fitness == rec2["terrains"][n]["fitness"], res2[n].fitness, rec2["terrains"][n]["fitness"])
cfg = json.load(open(R / "fast-l-robust/config.json")); rec = json.load(open(R / "fast-l-robust/best.json"))
morph = HexapodConfig(**cfg["spec"]["morphology"]); simc = SimConfig(**cfg["spec"]["sim"])
params = encoding_for("oscillator", "bilateral").decode(np.asarray(rec["genome"]))
for name in ("flat", "carpet"):
    sim = HexapodSim(morph, TERRAINS[name], simc); ctrl = make_controller("oscillator", params, sim.control_dt)
    for k in (1, 3):
        sc = Scenario(**rec["validation_scenarios"][k])
        r = sim.rollout(ctrl, 15.0, scenario=sc)
        print(f"{name}#{k} perturbed replay fitness ==", r.fitness == rec["terrains"][f"{name}#{k}"]["fitness"], r.fitness, rec["terrains"][f"{name}#{k}"]["fitness"])
# race24 runs: controller + spec summary
for run in ("race24-cpg", "race24-legs-forever"):
    c = json.load(open(R / run / "config.json")); b = json.load(open(R / run / "best.json"))
    print(run, c["spec"]["controller"], c["spec"]["morphology"], [t["name"] for t in c["spec"]["terrains"]], "rand:", c["evolution"].get("randomization"), "fitness", b["fitness"], "keys", list(b["terrains"])[:5])

"""Dry run of the proposed robot-in-the-loop CMA-ES, entirely in simulation.
'sim' = the model the champion was evolved under; 'robot' = a different model.
Protocol under test: start at the sim champion, pycma popsize 6, sigma 0.05 (and 0.1),
12 generations = 72 rollouts, fitness = measured time to 3 m (15 s rollouts, the
project minimum), any leg contact / belly scrape / fall = failure.
Noisy variant: timing noise N(0, 0.15 s) + per-rollout friction x U(0.9, 1.1),
servo strength x U(0.95, 1.05) (battery), random start phase (my assumptions
about a lab session, not measured)."""
import sys, json, dataclasses, time
sys.path.insert(0, "/Users/user/Desktop/Research Robotics")
from pathlib import Path
import numpy as np, cma
from hexapod.simulation import HexapodSim, Scenario
from hexapod.controller import GaitEncoding, OscillatorController
from hexapod.replay import load_champion
R = Path("/Users/user/Desktop/Research Robotics/runs")
ONLY = sys.argv[1].split(",")
OUT = Path(__file__).with_name(f"dryrun_{sys.argv[1].replace(',','_')}.json")
GEARED = dict(servo_armature=0.005, servo_frictionloss=0.1)
STIFF = dict(servo_kp=13.0, servo_kv=0.23, servo_torque_limit=1.32)
FLOOR = "linoleum"

def sim_for(spec, **over):
    return HexapodSim(spec.morphology, spec.terrain(FLOOR), dataclasses.replace(spec.sim, **over))

ds_spec, ds_g = load_champion(R / "speed-datasheet-thigh1-spine1")
ge_spec, ge_g = load_champion(R / "speed-geared-thigh1-spine1")
fl_spec, fl_g = load_champion(R / "fast-l-robust")
SETUPS = {
    # name: (spec, start genome, robot sim, reference t3m of a champion evolved under the robot model)
    "A_datasheet->geared": (ds_spec, ds_g, sim_for(ds_spec, **GEARED), 3.20),
    "B_datasheet->stall1.0": (ds_spec, ds_g, sim_for(ds_spec, servo_torque_limit=1.0), None),
    "C_ariel(fast-l-robust)->geared": (fl_spec, fl_g, sim_for(fl_spec, **STIFF, **GEARED), None),
}
FAIL = 40.0

def measure(sim, spec, x, rng=None, noisy=False):
    """One 'timed run'. Returns (fitness to minimise, true record)."""
    enc = GaitEncoding(spec.symmetry)
    ctrl = OscillatorController(enc.decode(np.clip(x, -1, 1)))
    scen = Scenario()
    if noisy:
        scen = Scenario(friction_scale=rng.uniform(0.9, 1.1), servo_scale=rng.uniform(0.95, 1.05),
                        phase=rng.uniform(0, 1))
    r = sim.rollout(ctrl, 15.0, scenario=scen, measure_legs=True)
    legs = r.min_leg_gap if r.min_leg_gap is not None else 1.0
    failed = r.failed or legs <= 0.0 or r.min_clearance <= 0.0
    if failed:
        f = FAIL
    elif r.time_to_3m is None:
        f = 15.0 + 5.0 * max(0.0, 3.0 - r.forward)
    else:
        f = r.time_to_3m + (rng.normal(0, 0.15) if noisy else 0.0)
    rec = dict(t3m=r.time_to_3m, forward=round(r.forward, 2), legs_cm=round(legs * 100, 1),
               clear_cm=round(r.min_clearance * 100, 1), failed=bool(failed))
    return f, rec

def cmaes_session(setup, sigma, popsize, gens, seed, noisy):
    spec, x0, sim, _ = SETUPS[setup]
    rng = np.random.default_rng(seed)
    es = cma.CMAEvolutionStrategy(x0, sigma, {"popsize": popsize, "seed": seed + 1, "bounds": [-1, 1], "verbose": -9})
    best_obs, best_x, curve = np.inf, x0.copy(), []
    for g in range(gens):
        X = es.ask()
        F = []
        for x in X:
            f, _ = measure(sim, spec, x, rng, noisy)
            F.append(f)
            if f < best_obs:
                best_obs, best_x = f, np.array(x)
        es.tell(X, F)
        curve.append(round(min(F), 2))
    # what the session hands back: the best observed genome, re-timed under nominal robot conditions
    f_best, rec_best = measure(sim, spec, best_x)
    f_mean, rec_mean = measure(sim, spec, es.mean)
    return dict(best_observed=round(best_obs, 2), handed_back=rec_best, cma_mean=rec_mean, curve=curve, sigma_end=round(es.sigma, 4))

def random_session(setup, sigma, n, seed, noisy):
    spec, x0, sim, _ = SETUPS[setup]
    rng = np.random.default_rng(seed)
    best_obs, best_x = np.inf, x0.copy()
    for _ in range(n):
        x = np.clip(x0 + rng.normal(0, sigma, x0.shape), -1, 1)
        f, _ = measure(sim, spec, x, rng, noisy)
        if f < best_obs:
            best_obs, best_x = f, x
    return dict(best_observed=round(best_obs, 2), handed_back=measure(sim, spec, best_x)[1])

results = {}
t0 = time.time()
for setup in SETUPS:
    if not any(setup.startswith(o) for o in ONLY):
        continue
    spec, x0, sim, ref = SETUPS[setup]
    results[setup] = {"baseline": measure(sim, spec, x0)[1], "reference_champion_t3m": ref, "sessions": []}
    print(f"\n### {setup}: baseline {results[setup]['baseline']} reference {ref}", flush=True)
    for noisy in (False, True):
        for sigma in (0.05, 0.1):
            for seed in (0, 1, 2):
                r = cmaes_session(setup, sigma, 6, 12, seed, noisy)
                r.update(kind="cmaes", sigma=sigma, popsize=6, gens=12, evals=72, seed=seed, noisy=noisy)
                results[setup]["sessions"].append(r)
                print(f"cmaes pop6x12 sigma{sigma} noisy={noisy} seed{seed}: observed {r['best_observed']} -> handed back {r['handed_back']} | mean {r['cma_mean']} | curve {r['curve']}", flush=True)
            for seed in (0, 1, 2):
                r = random_session(setup, sigma, 72, seed, noisy)
                r.update(kind="random72", sigma=sigma, evals=72, seed=seed, noisy=noisy)
                results[setup]["sessions"].append(r)
                print(f"random72 sigma{sigma} noisy={noisy} seed{seed}: observed {r['best_observed']} -> handed back {r['handed_back']}", flush=True)
    # larger budgets, deterministic, to see how much budget the gap needs
    for popsize, gens in ((24, 12), (24, 30)):
        r = cmaes_session(setup, 0.05, popsize, gens, 0, False)
        r.update(kind="cmaes", sigma=0.05, popsize=popsize, gens=gens, evals=popsize * gens, seed=0, noisy=False)
        results[setup]["sessions"].append(r)
        print(f"cmaes pop{popsize}x{gens} sigma0.05 det: observed {r['best_observed']} -> handed back {r['handed_back']} | curve[::5] {r['curve'][::5]}", flush=True)
    OUT.write_text(json.dumps(results, indent=1, default=str))
print(f"\nDONE in {time.time()-t0:.0f} s -> {OUT}")

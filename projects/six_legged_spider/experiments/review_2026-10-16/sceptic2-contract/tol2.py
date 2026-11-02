"""Seeds for the timing results, stacked imperfections, realistic IMU errors."""
import json, sys, types
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from tol import ROOT, FLOORS, JitterSim, float32_controller, noisy_controller, dropping_controller  # noqa: E402
from hexapod.controller import encoding_for, make_controller, TILT_SCALE, HEADING_SCALE  # noqa: E402
from hexapod.replay import load_champion  # noqa: E402

G = 9.81


def accel_tilt_controller(ctl, tau):
    """Tilt from a raw accelerometer (finite-difference body acceleration + g);
    tau > 0: complementary-filter proxy, error = low-passed accelerometer error."""
    original = ctl.observe
    st = {"x": None, "v": None, "err": np.zeros(2)}

    def observe(self, sim):
        original(sim)
        data, body = sim.data, sim.core_body
        R = data.xmat[body].reshape(3, 3)
        x = data.xipos[body].copy()
        if st["x"] is None:
            st["x"], st["v"] = x, np.zeros(3)
            return
        v = (x - st["x"]) / sim.control_dt
        a = (v - st["v"]) / sim.control_dt
        st["x"], st["v"] = x, v
        f = R.T @ (a + np.array([0, 0, G]))          # what the accelerometer reads
        raw_down = -f / max(np.linalg.norm(f), 1e-6)
        truth = R.T @ np.array([0.0, 0.0, -1.0])
        err = raw_down[:2] - truth[:2]
        if tau > 0:
            st["err"] += (sim.control_dt / tau) * (err - st["err"])
            err = st["err"]
        self._sensors[:2] = np.clip((truth[:2] + err) / TILT_SCALE, -1, 1)

    ctl.observe = types.MethodType(observe, ctl)
    return ctl


def heading_drift_controller(ctl, bias_rad_s):
    original = ctl.observe
    st = {"t": 0.0}

    def observe(self, sim):
        original(sim)
        st["t"] += sim.control_dt
        self._sensors[5] = np.clip(self._sensors[5] + bias_rad_s * st["t"] / HEADING_SCALE, -1, 1)

    ctl.observe = types.MethodType(observe, ctl)
    return ctl


def job(args):
    name, mode, seed, floor = args
    rng = np.random.default_rng(seed)
    spec, genome = load_champion(ROOT / "runs" / name)
    params = encoding_for(spec.controller, spec.symmetry).decode(genome)
    cfg = spec.sim
    if mode == "stack":
        cfg = replace(cfg, control_delay=0.02)
    sim = JitterSim(spec.morphology, spec.terrain(floor), cfg)
    ctl = make_controller(spec.controller, params, sim.control_dt)
    if mode == "drop2%":
        ctl = dropping_controller(ctl, 0.02, rng)
    elif mode == "jitter":
        sim.jitter_rng = rng
    elif mode == "stack":  # float32 + 20 ms delay + jitter + IMU noise 0.05
        ctl = float32_controller(ctl)
        ctl = noisy_controller(ctl, 0.05, rng)
        sim.jitter_rng = rng
    elif mode == "accel_raw":
        ctl = accel_tilt_controller(ctl, 0.0)
    elif mode == "accel_fused0.5":
        ctl = accel_tilt_controller(ctl, 0.5)
    elif mode == "accel_fused2":
        ctl = accel_tilt_controller(ctl, 2.0)
    elif mode == "heading_drift0.5dps":
        ctl = heading_drift_controller(ctl, np.radians(0.5))
    elif mode == "heading_drift2dps":
        ctl = heading_drift_controller(ctl, np.radians(2.0))
    elif mode != "baseline":
        raise ValueError(mode)
    r = sim.rollout(ctl, 15.0, measure_legs=True)
    return (name, mode, seed, floor, round(r.fitness, 3), r.time_to_3m, r.min_leg_gap)


if __name__ == "__main__":
    nets = ["race24-legs-forever", "race24-contact-seeded-forever"]
    seeded = ["drop2%", "jitter", "stack"]
    fixed = ["baseline", "accel_raw", "accel_fused0.5", "accel_fused2", "heading_drift0.5dps", "heading_drift2dps"]
    jobs = [(n, m, s, f) for n in nets for m in seeded for s in (1, 2, 3) for f in FLOORS]
    jobs += [(n, m, 0, f) for n in nets for m in fixed for f in FLOORS]
    out = {}
    with ProcessPoolExecutor(max_workers=2) as pool:
        for name, mode, seed, floor, fit, t3m, gap in pool.map(job, jobs):
            out.setdefault(name, {}).setdefault(mode, {}).setdefault(str(seed), {})[floor] = (fit, t3m, gap)
    for name in nets:
        base = np.mean([v[0] for v in out[name]["baseline"]["0"].values()])
        print(f"== {name} baseline mean {base:.3f}")
        for mode in seeded + fixed[1:]:
            means = [np.mean([v[0] for v in per.values()]) for per in out[name][mode].values()]
            flats = [per["flat"][0] for per in out[name][mode].values()]
            print(f"  {mode:20s} mean over floors {np.round(means,3).tolist()}  ({100*(np.mean(means)/base-1):+5.1f}%)   flat {flats}")
    Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1, default=str))

"""Sceptic check of the on-robot contract opportunity (read-only).

Per champion x 4 floors x 15 s: baseline; float32 inference (weights, state
and maths in float32); IMU noise sigma 0.005 / 0.02 / 0.05 (scaled units,
white, per 20 ms step); dropped ticks (2% of control steps re-send the
previous command, network state untouched); loop-rate jitter (each control
step holds the command for 9, 10 or 11 physics steps, i.e. 20 +- 2 ms).
Plus: executed/commanded amplitude and lag of race24-legs-forever on flat.
"""
import json, sys, time, types
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
import numpy as np

ROOT = Path("/Users/user/Desktop/Research Robotics")
sys.path.insert(0, str(ROOT))
from hexapod.controller import encoding_for, make_controller  # noqa: E402
from hexapod.replay import load_champion  # noqa: E402
from hexapod.simulation import HexapodSim, ROBOT_PREFIX  # noqa: E402
from hexapod.morphology import joint_names  # noqa: E402

FLOORS = ("flat", "linoleum", "carpet", "rugged_carpet")
OUT = Path(__file__).with_suffix(".json")


class JitterSim(HexapodSim):
    jitter_rng = None

    def _advance(self, segments):
        if self.jitter_rng is not None and len(segments) == 1:
            cmd, n = segments[0]
            segments = [(cmd, max(1, n + int(self.jitter_rng.integers(-1, 2))))]
        super()._advance(segments)


def float32_controller(ctl):
    p = ctl.neural_params
    w_in, b_in, w_out, b_out = (np.asarray(a, dtype=np.float32) for a in (p.w_in, p.b_in, p.w_out, p.b_out))

    def network(self, inputs):
        x = np.asarray(inputs, dtype=np.float32)
        h = np.tanh(x @ w_in.T + b_in)
        return np.tanh(h @ w_out.T + b_out).astype(np.float32)

    def call(self, t):
        out = (np.float32(np.pi / 2) * self.network(self.leg_inputs(np.float32(t)))).reshape(-1)
        self._command = out  # float32 state, like a float32 robot
        return self._command.copy()

    ctl.network = types.MethodType(network, ctl)
    ctl.__call__ = types.MethodType(call, ctl)
    # instance __call__ is not used by `controller(t)`; wrap the class call instead
    cls = type(ctl)
    sub = type(cls.__name__ + "F32", (cls,), {"__call__": call, "network": network})
    ctl.__class__ = sub
    return ctl


def noisy_controller(ctl, sigma, rng):
    original = ctl.observe

    def observe(self, sim):
        original(sim)
        self._sensors = np.clip(self._sensors + rng.normal(0, sigma, self._sensors.shape), -1, 1)

    ctl.observe = types.MethodType(observe, ctl)
    return ctl


def dropping_controller(ctl, p, rng):
    cls = type(ctl)
    orig_call = cls.__call__
    state = {"last": None}

    def call(self, t):
        if state["last"] is not None and rng.random() < p:
            return state["last"].copy()
        state["last"] = orig_call(self, t)
        return state["last"].copy()

    ctl.__class__ = type(cls.__name__ + "Drop", (cls,), {"__call__": call})
    return ctl


def job(args):
    name, mode, floor = args
    rng = np.random.default_rng(hash((name, mode, floor)) % (2**32))
    spec, genome = load_champion(ROOT / "runs" / name)
    enc = encoding_for(spec.controller, spec.symmetry)
    params = enc.decode(genome)
    sim = JitterSim(spec.morphology, spec.terrain(floor), spec.sim)
    ctl = make_controller(spec.controller, params, sim.control_dt)
    neural = hasattr(ctl, "observe")
    if mode == "float32":
        if not neural:
            return (name, mode, floor, None)
        ctl = float32_controller(ctl)
    elif mode.startswith("noise"):
        if not neural:
            return (name, mode, floor, None)
        ctl = noisy_controller(ctl, float(mode.split("@")[1]), rng)
    elif mode == "drop2%":
        ctl = dropping_controller(ctl, 0.02, rng)
    elif mode == "jitter":
        sim.jitter_rng = rng
    elif mode != "baseline":
        raise ValueError(mode)
    t0 = time.time()
    r = sim.rollout(ctl, 15.0, measure_legs=True)
    return (name, mode, floor, dict(fitness=round(r.fitness, 3), forward=round(r.forward, 3),
                                     t3m=r.time_to_3m, min_leg_gap=r.min_leg_gap,
                                     min_clear=round(r.min_clearance, 4), failed=r.failed,
                                     wall=round(time.time() - t0, 1)))


def tracking(name):
    spec, genome = load_champion(ROOT / "runs" / name)
    params = encoding_for(spec.controller, spec.symmetry).decode(genome)
    sim = HexapodSim(spec.morphology, spec.terrain("flat"), spec.sim)
    ctl = make_controller(spec.controller, params, sim.control_dt)
    enc = encoding_for(spec.controller, spec.symmetry)
    qadr = [sim.model.joint(f"{ROBOT_PREFIX}{j}_servo").qposadr[0] for j in joint_names()]
    cmd, ang = [], []

    def on_step(s):
        cmd.append((s.data.ctrl[s._actuators] * s.servo_signs).copy())
        ang.append((s.data.qpos[qadr] * s.servo_signs).copy())

    r = sim.rollout(ctl, 15.0, on_step=on_step, measure_legs=True)
    cmd, ang = np.array(cmd)[100:], np.array(ang)[100:]
    ratio = (ang.max(0) - ang.min(0)) / (cmd.max(0) - cmd.min(0))
    lags = []
    for j in range(12):
        c = cmd[:, j] - cmd[:, j].mean(); a = ang[:, j] - ang[:, j].mean()
        lags.append(max(range(60), key=lambda L: np.dot(c[:len(c) - L], a[L:])) * 0.02)
    return dict(inputs=getattr(enc, "inputs", None), input_names=list(getattr(enc, "input_names", ())),
                genes=len(genome), fitness=round(r.fitness, 3),
                ratio=np.round(ratio, 2).tolist(), lag_s=np.round(lags, 2).tolist())


if __name__ == "__main__":
    runs = sys.argv[1:] or ["race24-legs-forever", "race24-contact-seeded-forever", "fast-l-robust"]
    modes = ["baseline", "float32", "noise@0.005", "noise@0.02", "noise@0.05", "drop2%", "jitter"]
    jobs = [(n, m, f) for n in runs for m in modes for f in FLOORS]
    out = {}
    with ProcessPoolExecutor(max_workers=2) as pool:
        for name, mode, floor, res in pool.map(job, jobs):
            if res is None:
                continue
            out.setdefault(name, {}).setdefault(mode, {})[floor] = res
            print(f"{name:32s} {mode:12s} {floor:14s} fit {res['fitness']:7.3f} t3m {res['t3m']} legs {res['min_leg_gap']} wall {res['wall']}s", flush=True)
    for name in out:
        print(f"== {name}")
        base = np.mean([v["fitness"] for v in out[name]["baseline"].values()])
        for mode, per in out[name].items():
            m = np.mean([v["fitness"] for v in per.values()])
            print(f"  {mode:12s} mean {m:6.3f}  ({100*(m/base-1):+5.1f}%)  {[v['fitness'] for v in per.values()]}")
    out["tracking_race24-legs-forever"] = tracking("race24-legs-forever")
    print(json.dumps(out["tracking_race24-legs-forever"], indent=0))
    OUT.write_text(json.dumps(out, indent=1, default=str))

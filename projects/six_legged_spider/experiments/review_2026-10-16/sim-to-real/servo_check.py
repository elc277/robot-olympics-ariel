"""Verify the soft-servo claim on the fast-l body.

Step (1 rad) and sine (0.8 Hz, 1 rad) on L1_hip and L1_knee, in the air
(gravity off) and standing on the flat floor at the champion's offset pose,
under ARIEL's default servo, experiments/datasheet_servo.json and
experiments/geared_servo.json. Then the real champion gait (fast-l-robust):
executed joint swing vs commanded, lag, and peak servo torque.

Read-only: builds its own HexapodSim objects; writes only to the scratch dir.
"""
import json
import sys
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path("/Users/user/Desktop/Research Robotics")
sys.path.insert(0, str(ROOT))
OUT = Path(__file__).resolve().parent

from hexapod.calibration import load_calibration  # noqa: E402
from hexapod.controller import encoding_for, make_controller  # noqa: E402
from hexapod.morphology import NUM_JOINTS, joint_names  # noqa: E402
from hexapod.replay import load_champion, terrain_for  # noqa: E402
from hexapod.simulation import ROBOT_PREFIX, HexapodSim  # noqa: E402

JOINTS = joint_names()
SERVOS = {
    "ariel": {},
    "datasheet": load_calibration(ROOT / "experiments/datasheet_servo.json").sim,
    "geared": load_calibration(ROOT / "experiments/geared_servo.json").sim,
}
spec, genome = load_champion(ROOT / "runs/fast-l-robust")
params = encoding_for(spec.controller, spec.symmetry).decode(genome)
OFFSET = params.offset.reshape(NUM_JOINTS)
FLAT = terrain_for(spec, "flat")


def build(servo: str, gravity: bool) -> HexapodSim:
    sim = HexapodSim(spec.morphology, FLAT, replace(spec.sim, steering_gain=0.0, **SERVOS[servo]))
    if not gravity:
        sim.model.opt.gravity[:] = 0.0
    return sim


def qpos_adr(sim: HexapodSim) -> np.ndarray:
    return np.array([sim.model.joint(f"{ROBOT_PREFIX}{j}_servo").qposadr[0] for j in JOINTS])


def settle(sim: HexapodSim, seconds: float = 3.0) -> None:
    """Hold the offset pose until the robot stands still (or floats)."""
    mujoco.mj_resetData(sim.model, sim.data)
    mujoco.mj_forward(sim.model, sim.data)
    for _ in range(round(seconds / sim.control_dt)):
        sim._advance([(OFFSET, sim.substeps)])


def measure(sim: HexapodSim, command_fn, seconds: float):
    """Drive the plant directly (no slew limit, torque-speed line applied),
    return (t, normalised commanded, normalised actual, actuator force)."""
    adr = qpos_adr(sim)
    n = round(seconds / sim.control_dt)
    t = np.arange(n) * sim.control_dt
    cmd = np.zeros((n, NUM_JOINTS))
    act = np.zeros((n, NUM_JOINTS))
    force = np.zeros((n, NUM_JOINTS))
    for k in range(n):
        c = command_fn(t[k])
        cmd[k] = c
        sim._advance([(c, sim.substeps)])
        act[k] = sim.servo_signs * sim.data.qpos[adr]
        force[k] = sim.data.actuator_force[sim._actuators]
    # undo the torque-speed line like rollout() does
    if sim._stall_torque is not None:
        sim.model.actuator_forcerange[sim._actuators] = (-sim._stall_torque, sim._stall_torque)
    return t, cmd, act, force


def step_test(sim: HexapodSim, j: int, size: float, seconds: float = 3.0) -> dict:
    settle(sim)
    adr = qpos_adr(sim)
    before = sim.servo_signs[j] * sim.data.qpos[adr[j]]

    def fn(t):
        c = OFFSET.copy()
        c[j] += size
        return c

    t, cmd, act, force = measure(sim, fn, seconds)
    moved = act[:, j] - before
    target = cmd[0, j] - before  # the step relative to where the joint really was
    frac = moved / target
    def t_at(level):
        idx = np.argmax(frac >= level)
        return float(t[idx]) if frac[idx] >= level else None
    return {
        "joint": JOINTS[j], "step_rad": size, "start_error_rad": float(OFFSET[j] - before),
        "t63": t_at(0.63), "t90": t_at(0.90),
        "frac_0.1s": float(frac[round(0.1 / sim.control_dt)]),
        "frac_0.3s": float(frac[round(0.3 / sim.control_dt)]),
        "frac_1s": float(frac[round(1.0 / sim.control_dt)]),
        "final_frac": float(frac[-1]), "overshoot": float(frac.max() - 1) if frac.max() > 1 else 0.0,
        "peak_torque": float(np.abs(force[:, j]).max()),
        "peak_speed": float(np.abs(np.diff(act[:, j])).max() / sim.control_dt),
    }


def sine_test(sim: HexapodSim, j: int, hz: float, amp: float, seconds: float = 8.0) -> dict:
    settle(sim)

    def fn(t):
        c = OFFSET.copy()
        c[j] += amp * np.sin(2 * np.pi * hz * t)
        return c

    t, cmd, act, force = measure(sim, fn, seconds)
    keep = t >= seconds - 4 / hz  # last 4 cycles
    tt, c, a = t[keep], cmd[keep, j], act[keep, j]
    # least-squares fit a*sin + b*cos + c0 to the actual angle
    X = np.column_stack([np.sin(2 * np.pi * hz * tt), np.cos(2 * np.pi * hz * tt), np.ones_like(tt)])
    sa, ca, c0 = np.linalg.lstsq(X, a, rcond=None)[0]
    gain = float(np.hypot(sa, ca) / amp)
    lag_rad = float(np.arctan2(-ca, sa))  # actual = A sin(wt - lag)
    lag_ms = lag_rad / (2 * np.pi * hz) * 1000
    return {
        "joint": JOINTS[j], "hz": hz, "amp_rad": amp,
        "gain": gain, "lag_deg": float(np.degrees(lag_rad)), "lag_ms": float(lag_ms),
        "p2p_cmd": float(c.max() - c.min()), "p2p_act": float(a.max() - a.min()),
        "p2p_ratio": float((a.max() - a.min()) / (c.max() - c.min())),
        "mean_shift_rad": float(c0 - OFFSET[j]),
        "peak_torque": float(np.abs(force[keep, j]).max()),
    }


def champion_test(servo: str, duration: float = 15.0) -> dict:
    """The real gait through rollout() (slew limit, signs, delay) on flat."""
    sim = HexapodSim(spec.morphology, FLAT, replace(spec.sim, **SERVOS[servo]))
    controller = make_controller(spec.controller, params, sim.control_dt)
    adr = qpos_adr(sim)
    log_act, log_force, log_cmd = [], [], []

    class Wrapped:
        def reset(self):
            controller.reset()
        def __call__(self, t):
            c = controller(t)
            log_cmd.append(np.asarray(c, dtype=float).copy())
            return c
        @property
        def params(self):
            return controller.params
        @property
        def frequency(self):
            return getattr(controller, "frequency", controller.params.frequency)

    def on_step(s):
        log_act.append(s.servo_signs * s.data.qpos[adr])
        log_force.append(s.data.actuator_force[s._actuators].copy())

    r = sim.rollout(Wrapped(), duration, on_step=on_step, measure_legs=True)
    act, force, cmd = np.array(log_act), np.array(log_force), np.array(log_cmd)
    # the command the servo saw: clipped to +-pi/2 and slew-limited; reconstruct
    sent = np.clip(cmd, -np.pi / 2, np.pi / 2)
    max_delta = sim.config.max_joint_speed * sim.control_dt
    s = np.zeros_like(sent)
    prev = np.zeros(NUM_JOINTS)
    for k in range(len(sent)):
        prev = np.clip(sent[k], prev - max_delta, prev + max_delta)
        s[k] = prev
    t0 = round(5.0 / sim.control_dt)
    per_joint = {}
    for j, name in enumerate(JOINTS):
        c, a = s[t0:, j], act[t0:, j]
        # lag by cross-correlation of the de-meaned signals
        cc = np.correlate(a - a.mean(), c - c.mean(), mode="full")
        lag_steps = int(np.argmax(cc) - (len(c) - 1))
        per_joint[name] = {
            "p2p_cmd": float(c.max() - c.min()), "p2p_act": float(a.max() - a.min()),
            "ratio": float((a.max() - a.min()) / (c.max() - c.min())),
            "lag_ms": lag_steps * sim.control_dt * 1000,
            "peak_torque": float(np.abs(force[t0:, j]).max()),
            "torque_over_1.32_frac": float(np.mean(np.abs(force[t0:, j]) > 1.32)),
            "peak_speed_rad_s": float(np.abs(np.diff(a)).max() / sim.control_dt),
        }
    hips = [per_joint[n] for n in JOINTS if n.endswith("hip")]
    knees = [per_joint[n] for n in JOINTS if n.endswith("knee")]
    return {
        "servo": servo, "fitness": r.fitness, "forward": r.forward, "time_to_3m": r.time_to_3m,
        "min_leg_gap": r.min_leg_gap, "min_clearance": r.min_clearance, "failed": r.failed,
        "hip_ratio_mean": float(np.mean([h["ratio"] for h in hips])),
        "knee_ratio_mean": float(np.mean([k["ratio"] for k in knees])),
        "hip_lag_ms_mean": float(np.mean([h["lag_ms"] for h in hips])),
        "knee_lag_ms_mean": float(np.mean([k["lag_ms"] for k in knees])),
        "peak_torque_any": float(max(v["peak_torque"] for v in per_joint.values())),
        "frac_over_stall_knees": float(np.mean([k["torque_over_1.32_frac"] for k in knees])),
        "frac_over_stall_hips": float(np.mean([h["torque_over_1.32_frac"] for h in hips])),
        "per_joint": per_joint,
    }


def main() -> None:
    hip, knee = JOINTS.index("L1_hip"), JOINTS.index("L1_knee")
    results = {"steps": [], "sines": [], "champion": []}
    print(f"body {spec.morphology}  champion gait {params.frequency:.3f} Hz, offsets hip/knee row1 "
          f"{OFFSET[hip]:.2f}/{OFFSET[knee]:.2f} rad", flush=True)
    for servo in SERVOS:
        for gravity, load in ((False, "air"), (True, "standing")):
            sim = build(servo, gravity)
            for j in (hip, knee):
                for size in (1.0, -1.0):
                    r = step_test(sim, j, size)
                    r.update(servo=servo, load=load)
                    results["steps"].append(r)
                    print(f"STEP {servo:9s} {load:8s} {r['joint']:8s} {size:+.0f} rad: "
                          f"t63={r['t63']} t90={r['t90']} at0.1s={r['frac_0.1s']:.2f} "
                          f"at0.3s={r['frac_0.3s']:.2f} at1s={r['frac_1s']:.2f} final={r['final_frac']:.2f} "
                          f"over={r['overshoot']:.2f} peakT={r['peak_torque']:.2f} Nm "
                          f"peakV={r['peak_speed']:.1f} rad/s", flush=True)
                for hz in (0.8, float(params.frequency)):
                    r = sine_test(sim, j, hz, 1.0)
                    r.update(servo=servo, load=load)
                    results["sines"].append(r)
                    print(f"SINE {servo:9s} {load:8s} {r['joint']:8s} {hz:.2f} Hz 1 rad: gain={r['gain']:.2f} "
                          f"p2p={r['p2p_ratio']:.2f} lag={r['lag_deg']:.0f} deg = {r['lag_ms']:.0f} ms "
                          f"shift={r['mean_shift_rad']:+.2f} rad peakT={r['peak_torque']:.2f} Nm", flush=True)
    for servo in SERVOS:
        r = champion_test(servo)
        results["champion"].append(r)
        print(f"CHAMPION fast-l-robust under {servo}: fitness {r['fitness']:.2f}, 3 m {r['time_to_3m']}, "
              f"legs {r['min_leg_gap']}, hip ratio {r['hip_ratio_mean']:.2f} lag {r['hip_lag_ms_mean']:.0f} ms, "
              f"knee ratio {r['knee_ratio_mean']:.2f} lag {r['knee_lag_ms_mean']:.0f} ms, "
              f"peak torque {r['peak_torque_any']:.2f} Nm, knees>1.32 {r['frac_over_stall_knees']:.1%}, "
              f"hips>1.32 {r['frac_over_stall_hips']:.1%}", flush=True)
    (OUT / "servo_check.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()

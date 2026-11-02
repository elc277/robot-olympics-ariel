"""Write a stored champion as a small self-contained gait file for the robot.

    uv run python -m bridge.export runs/<run> -o gaits/<name>.json
    uv run python -m bridge.export runs/<run> -o gaits/<name>.json --steering-gain 2

Runs on the Mac (imports hexapod); the file is read by ``bridge.gait`` on the Pi.
It holds every parameter as an exact float (JSON's shortest repr round trip), the
control settings the runtime needs, and where it came from. Reads ``runs/`` only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from bridge.gait import JOINT_NAMES, OSCILLATOR, SCHEMA_VERSION, canonical_checksum
from hexapod.controller import MODULAR_CONTROLLERS, encoding_for
from hexapod.evolve import EvalSpec
from hexapod.simulation import HexapodSim

ROOT = Path(__file__).resolve().parents[1]
# ARIEL's hinge is kp = kv = 1: such a gait lags the command by about a second.
SOFT_SERVO_KP = 1.0

SOFT_WARNING = (
    "TRAINED ON THE SOFT ARIEL SERVO (kp {kp:g}). SOFT-SERVO GAITS DO NOT TRANSFER: joints executed "
    "13-29 % of the commanded swing in training; under a stiff servo they exceed the 1.5 m lane on "
    "6-7 of 7 courses and break the leg rule (improvement review 31 Oct, real-robot path, levers "
    "3 and 5). Do not use this gait as a race or bring-up candidate."
)


def _display_path(run_dir: Path) -> str:
    """The run as the project names it (lexically: ``runs`` is a symlink)."""
    absolute = run_dir.absolute()
    try:
        return str(absolute.relative_to(ROOT))
    except ValueError:
        return str(absolute)


def _refuse_foreign(record: dict, best_path: Path) -> None:
    if record.get("algorithm") == "neat":
        msg = f"{best_path} is a NEAT run: the gait export supports the CPG and the CMA-ES per-leg networks"
        raise ValueError(msg)
    if "weights" in record or "ppo" in record or record.get("method") == "ppo":
        msg = (f"{best_path} is a PPO run, a comparison baseline: the gait export supports the "
               f"CPG and the CMA-ES per-leg networks")
        raise ValueError(msg)
    spec = record.get("spec")
    controller = spec.get("controller") if isinstance(spec, dict) else None
    if controller is not None and controller != OSCILLATOR and controller not in MODULAR_CONTROLLERS:
        supported = ", ".join((OSCILLATOR, *MODULAR_CONTROLLERS))
        msg = f"{best_path}: controller {controller!r} cannot be exported, only {supported}"
        raise ValueError(msg)


def _parameters(controller: str, params) -> dict:  # noqa: ANN001 - GaitParams or NeuralParams
    if controller == OSCILLATOR:
        return {
            "frequency": float(params.frequency), "duty": float(params.duty),
            "leg_phase": params.leg_phase.tolist(), "knee_lag": params.knee_lag.tolist(),
            "amplitude": params.amplitude.tolist(), "offset": params.offset.tolist(),
        }
    return {
        "w_in": params.w_in.tolist(), "b_in": params.b_in.tolist(),
        "w_out": params.w_out.tolist(), "b_out": params.b_out.tolist(),
        "frequency": params.frequency, "time_constant": params.time_constant,
    }


def build_payload(run_dir: Path, *, steering_gain: float | None = None) -> tuple[dict, list[str]]:
    """The content of the gait file of a run's champion, and its warnings.

    ``steering_gain`` overrides the trained gain the way an experiment does
    (``replace(spec.sim, steering_gain=...)``, CPG only); the record of what was
    trained stays as stored.

    Raises
    ------
    ValueError
        No or an invalid ``best.json``, or a controller that cannot be exported.
    """
    best_path = Path(run_dir) / "best.json"
    try:
        raw = best_path.read_bytes()  # one read: hash and parse the same bytes, a run may rewrite it
    except OSError as error:
        msg = f"{best_path} not found - is {run_dir} an evolution run? ({error})"
        raise ValueError(msg) from error
    try:
        record = json.loads(raw)
    except ValueError as error:
        msg = f"{best_path} is not a valid champion record ({error!r})"
        raise ValueError(msg) from error
    if not isinstance(record, dict):
        msg = f"{best_path} is not a valid champion record (not a JSON object)"
        raise ValueError(msg)
    _refuse_foreign(record, best_path)
    try:
        spec = EvalSpec.from_dict(record["spec"])
        controller = spec.controller
        fitness = float(record["fitness"])
        params = encoding_for(controller, spec.symmetry).decode(
            np.asarray(record["genome"], dtype=float))
    except (KeyError, TypeError, ValueError) as error:
        msg = f"{best_path} is not a valid champion record ({error!r})"
        raise ValueError(msg) from error

    gain = spec.sim.steering_gain if steering_gain is None else float(steering_gain)
    if gain and controller != OSCILLATOR:
        msg = (f"steering needs a CPG, {controller} is a network: it reads the gyroscope and "
               f"has to learn to steer itself")
        raise ValueError(msg)
    sim_config = replace(spec.sim, steering_gain=gain)  # validates the range
    control_dt = HexapodSim(spec.morphology, spec.terrains[0], sim_config).control_dt

    sim = spec.sim
    validated = bool(record.get("validation_scenarios") or record.get("validation_frictions"))
    soft = sim.servo_kp <= SOFT_SERVO_KP
    warnings = []
    if soft:
        warnings.append(SOFT_WARNING.format(kp=sim.servo_kp))
    if not validated:
        warnings.append(f"fitness {fitness:+.3f} is a training score: this run has no validation set")
    if record.get("in_progress"):
        warnings.append("this run is still training: its champion may change after this export")
    if gain != sim.steering_gain:
        warnings.append(f"steering gain {gain:g} is not what the run trained under "
                        f"({sim.steering_gain:g}): that combination was never trained or validated")

    payload = {
        "schema_version": SCHEMA_VERSION,
        "controller": controller,
        "joint_order": list(JOINT_NAMES),
        "control_dt": control_dt,
        "max_joint_speed": sim.max_joint_speed,
        "steering_gain": gain,
        "soft_start": sim.soft_start,
        "variant": (MODULAR_CONTROLLERS[controller]._asdict()
                    if controller in MODULAR_CONTROLLERS else None),
        "parameters": _parameters(controller, params),
        "morphology": spec.morphology.to_dict(),
        "servo": {
            "soft": soft,
            "kp": sim.servo_kp, "kv": sim.servo_kv, "torque_limit": sim.servo_torque_limit,
            "armature": sim.servo_armature, "frictionloss": sim.servo_frictionloss,
            "max_joint_speed": sim.max_joint_speed, "control_delay": sim.control_delay,
            "payload_mass": sim.payload_mass,
            "calibration": None if spec.calibration is None else spec.calibration.source,
        },
        "warnings": warnings,
        "source": {
            "run": _display_path(Path(run_dir)),
            "best_json_sha256": hashlib.sha256(raw).hexdigest(),
            "fitness": fitness,
            "fitness_kind": "validated" if validated else "training",
            "terrains": [terrain.name for terrain in spec.terrains],
            "generations_completed": record.get("generations_completed"),
            "in_progress": bool(record.get("in_progress")),
            "steering_gain_trained": sim.steering_gain,
            "spec": record["spec"],  # as stored: what bridge.dryrun rebuilds the simulator from
        },
    }
    payload["checksum"] = canonical_checksum(payload)
    return payload, warnings


def write_payload(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1, allow_nan=False) + "\n")


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path, help="the run, e.g. runs/race-ds-legs-forever")
    parser.add_argument("-o", "--output", type=Path, required=True, help="gaits/<name>.json")
    parser.add_argument("--steering-gain", type=float, default=None,
                        help="override the trained gyro steering gain (CPG only)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        payload, warnings = build_payload(args.run_dir, steering_gain=args.steering_gain)
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    write_payload(payload, args.output)
    for warning in warnings:
        loud = warning.startswith("TRAINED ON THE SOFT")
        bar = "!" * 78
        print(f"{bar}\nWARNING: {warning}\n{bar}" if loud else f"warning: {warning}", file=sys.stderr)
    source, servo = payload["source"], payload["servo"]
    print(f"{args.output}: {payload['controller']}, {source['run']}, {source['fitness_kind']} fitness "
          f"{source['fitness']:+.3f} on {', '.join(source['terrains'])}, servo kp {servo['kp']:g} "
          f"kv {servo['kv']:g} stall {servo['torque_limit']}, steering {payload['steering_gain']:g}, "
          f"{args.output.stat().st_size} bytes")
    print("A gait file is not a walk: nothing here has run on the robot.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

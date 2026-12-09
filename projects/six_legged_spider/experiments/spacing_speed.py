"""Leg spacing and speed: which body walks 3 m fastest without the legs
hitting each other?

    uv run python experiments/spacing_speed.py            # evolve, then summarise
    uv run python experiments/spacing_speed.py --summary  # summarise without evolving

Every run evolves on linoleum, carpet and rugged carpet for 100 generations
(seed 42, population 24, 15 s rollouts) with the body-clearance rule (2 cm)
and the leg-gap rule (legs of one side at least 1 cm apart). The grid:

* servo: ARIEL's soft default, ``experiments/datasheet_servo.json`` (a stiff
  servo shaped like the SER0019 datasheet) or ``experiments/geared_servo.json``
  (the same plus gearbox inertia and friction); both assumptions until measured
* body: 0 or 1 brick in the upper leg (thigh) x 0, 1 or 2 spine spacer bricks
  (leg rows 0.15, 0.25 or 0.35 m apart), plus the 45 degree knee with 1 spacer,
  with and without the longer thigh

Runs go to ``runs/speed-<servo>-<body>``; finished runs are skipped and
stopped ones resumed, so the script can be stopped (Ctrl-C) and started
again. The summary races every champion over 3 m (30 s) on the three floors
under BOTH servo models, so champions evolved with one servo are also timed
with the other. Unfinished runs are marked PARTIAL.
"""

import argparse
import json
import pickle
import signal
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hexapod.calibration import Calibration, load_calibration  # noqa: E402
from hexapod.report import champion_results  # noqa: E402
from hexapod.simulation import LEG_GAP_RANGE  # noqa: E402

SERVOS = {
    "ariel": None,
    "datasheet": "experiments/datasheet_servo.json",
    "geared": "experiments/geared_servo.json",  # datasheet + gearbox inertia/friction
}
ARIEL_SERVO = Calibration(  # races a datasheet champion under ARIEL's servo
    sim={"servo_kp": 1.0, "servo_kv": 1.0, "servo_torque_limit": None,
         "servo_armature": 0.0, "servo_frictionloss": 0.0},
    terrain_friction={}, source="ARIEL default servo",
)
BODIES = {  # name: evolve options
    "thigh0-spine0": ["--upper-leg-bricks", "0", "--spine-spacer-bricks", "0"],
    "thigh0-spine1": ["--upper-leg-bricks", "0", "--spine-spacer-bricks", "1"],
    "thigh0-spine2": ["--upper-leg-bricks", "0", "--spine-spacer-bricks", "2"],
    "thigh1-spine0": ["--upper-leg-bricks", "1", "--spine-spacer-bricks", "0"],
    "thigh1-spine1": ["--upper-leg-bricks", "1", "--spine-spacer-bricks", "1"],
    "thigh1-spine2": ["--upper-leg-bricks", "1", "--spine-spacer-bricks", "2"],
    "knee45-spine1": ["--knee-rotation", "45", "--spine-spacer-bricks", "1"],
    "knee45-thigh1-spine1": ["--knee-rotation", "45", "--upper-leg-bricks", "1",
                             "--spine-spacer-bricks", "1"],
    "knee45-thigh1-spine2": ["--knee-rotation", "45", "--upper-leg-bricks", "1",
                             "--spine-spacer-bricks", "2"],
    "knee45-thigh2-spine1": ["--knee-rotation", "45", "--upper-leg-bricks", "2",
                             "--spine-spacer-bricks", "1"],
    "knee45-thigh2-spine2": ["--knee-rotation", "45", "--upper-leg-bricks", "2",
                             "--spine-spacer-bricks", "2"],
    "knee45-thigh3-spine2": ["--knee-rotation", "45", "--upper-leg-bricks", "3",
                             "--spine-spacer-bricks", "2"],
    "knee45-thigh2-spine3": ["--knee-rotation", "45", "--upper-leg-bricks", "2",
                             "--spine-spacer-bricks", "3"],
    "knee45-thigh3-spine3": ["--knee-rotation", "45", "--upper-leg-bricks", "3",
                             "--spine-spacer-bricks", "3"],
    "thigh2-spine2": ["--upper-leg-bricks", "2", "--spine-spacer-bricks", "2"],
}
FLOORS = ["linoleum", "carpet", "rugged_carpet"]
RACE_SECONDS = 30.0


def run_dir(servo: str, body: str, seed: int) -> Path:
    suffix = "" if seed == 42 else f"-seed{seed}"
    return ROOT / "runs" / f"speed-{servo}-{body}{suffix}"


def finished(path: Path) -> bool:
    """Done: best.json says so, or the checkpoint already holds every
    generation (the final save of best.json was cut short)."""
    best = path / "best.json"
    if best.exists() and json.loads(best.read_text()).get("finished", False):
        return True
    checkpoint, config = path / "checkpoint.pkl", path / "config.json"
    if not (checkpoint.exists() and config.exists()):
        return False
    target = json.loads(config.read_text())["evolution"]["generations"]
    state = pickle.loads(checkpoint.read_bytes())  # noqa: S301 - our own file
    return target is not None and state.generation + 1 >= target


def _run_child(command: list[str]) -> None:
    """Run hexapod.evolve; a Ctrl-C reaches it directly and it saves before
    exiting, so this process must not kill it in the meantime."""
    ignored = (signal.SIGINT, signal.SIGHUP)
    previous = {sig: signal.signal(sig, signal.SIG_IGN) for sig in ignored}
    try:
        code = subprocess.run(command, cwd=ROOT, check=False).returncode
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    if code == 130:  # stopped by the user; the run saved itself
        print("Stopped. Start the script again to continue.", flush=True)
        raise SystemExit(130)
    if code != 0:
        raise subprocess.CalledProcessError(code, command)


def evolve(servo: str, body: str, seed: int, generations: int) -> None:
    path = run_dir(servo, body, seed)
    if finished(path):
        print(f"skip {path.name} (finished)", flush=True)
        return
    if (path / "checkpoint.pkl").exists():  # stopped part-way: continue it
        print(f"\n=== {path.name}: resume", flush=True)
        _run_child([sys.executable, "-m", "hexapod.evolve", "--resume", str(path)])
        return
    command = [
        sys.executable, "-m", "hexapod.evolve", "--name", path.name, "--overwrite",
        "--terrains", *FLOORS, "--generations", str(generations), "--seed", str(seed),
        # The grid keeps the original leg rule (after the stand-up second) so
        # every body is judged the same way.
        "--min-leg-gap", "0.01", "--no-legs-from-start", *BODIES[body],
    ]
    if SERVOS[servo]:
        command += ["--calibration", SERVOS[servo]]
    print(f"\n=== {path.name}: {' '.join(command[2:])}", flush=True)
    _run_child(command)


def _race(path: Path, calibration: Calibration | None) -> dict:
    """3 m times and the worst leg gap / body clearance over the floors that
    did not fail (a diverged rollout measures nothing)."""
    results = champion_results(path, FLOORS, RACE_SECONDS, calibration)
    ok = [r for r in results.values() if not r.failed]  # gaps/clearance need a full rollout
    gaps = [r.min_leg_gap for r in ok if r.min_leg_gap is not None]
    return {
        **{f"t3m_{f}": results[f].time_to_3m for f in FLOORS},
        # Walking off the end of the 40 m bumpy floor after finishing 3 m
        # still counts as a finish (the time is kept); other failures do not.
        "failed": [
            f"{f} (off the floor after 3 m)" if results[f].off_terrain and results[f].time_to_3m
            else f
            for f in FLOORS if results[f].failed
        ],
        "min_leg_gap_cm": min(gaps) * 100 if gaps else None,
        "min_clearance_cm": min(r.min_clearance for r in ok) * 100 if ok else None,
        "legs_too_close": max((r.legs_too_close for r in ok), default=0.0),
        "body_too_low": max((r.body_too_low for r in ok), default=0.0),
    }


def summarise(seeds: list[int]) -> list[dict]:
    servo_files = {
        "ariel": ARIEL_SERVO,
        **{name: load_calibration(ROOT / path) for name, path in SERVOS.items() if path},
    }
    rows = []
    for servo in SERVOS:
        for body in BODIES:
            for seed in seeds:
                path = run_dir(servo, body, seed)
                if not (path / "best.json").exists():
                    continue
                record = json.loads((path / "best.json").read_text())
                rows.append({
                    "run": path.name, "servo": servo, "body": body, "seed": seed,
                    "finished": finished(path),
                    "generations": record.get("generations_completed"),
                    "fitness": record["fitness"],
                    "frequency_hz": record["gait"]["frequency_hz"],
                    # Raced under each servo model (its own one is the
                    # run's stored setting, applied again here).
                    "race": {name: _race(path, cal) for name, cal in servo_files.items()},
                })
    return rows


def show(rows: list[dict]) -> None:
    def t(value: float | None) -> str:
        return "DNF" if value is None else f"{value:.1f}"

    def cm(value: float | None) -> str:
        if value is None:
            return "-"
        return f">{LEG_GAP_RANGE * 100:g}" if value >= LEG_GAP_RANGE * 100 else f"{value:.1f}"

    for raced in SERVOS:
        print(f"\nRaced with the {raced} servo (30 s, time to 3 m in s; legs/body cm = "
              "smallest gap; * = evolved with this servo)")
        print(f"{'run':34s} {'fit':>6s} {'Hz':>5s} {'lino':>6s} {'carpet':>7s} "
              f"{'rugged':>7s} {'legs cm':>8s} {'body cm':>8s}")
        for r in sorted(rows, key=lambda r: (r["servo"] != raced, -r["fitness"])):
            race = r["race"][raced]
            flags = (
                ("" if r["finished"] else f" PARTIAL(gen {r['generations']})")
                + "".join(f" FAILED({f})" for f in race["failed"])
                + ("" if race["legs_too_close"] == 0 else " LEGS")
                + ("" if race["body_too_low"] == 0 else " LOW")
            )
            mark = "*" if r["servo"] == raced else " "
            print(f"{mark}{r['run']:33s} {r['fitness']:6.3f} {r['frequency_hz']:5.2f} "
                  f"{t(race['t3m_linoleum']):>6s} {t(race['t3m_carpet']):>7s} "
                  f"{t(race['t3m_rugged_carpet']):>7s} {cm(race['min_leg_gap_cm']):>8s} "
                  f"{cm(race['min_clearance_cm']):>8s}{flags}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--summary", action="store_true",
                        help="summarise without evolving (unfinished runs are marked PARTIAL)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--servos", nargs="+", choices=sorted(SERVOS), default=list(SERVOS))
    parser.add_argument("--bodies", nargs="+", choices=list(BODIES), default=list(BODIES))
    parser.add_argument("--generations", type=int, default=100)
    args = parser.parse_args()
    if not args.summary:
        for seed in args.seeds:
            for servo in args.servos:
                for body in args.bodies:
                    evolve(servo, body, seed, args.generations)
    rows = summarise(args.seeds)
    show(rows)
    out = ROOT / "experiments" / "results"
    out.mkdir(exist_ok=True)
    (out / "spacing_speed.json").write_text(json.dumps(rows, indent=2))
    print(f"\nSaved {out / 'spacing_speed.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

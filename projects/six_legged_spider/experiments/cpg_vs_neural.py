"""CPG against neural network: which controller walks the same body fastest?

    uv run python experiments/cpg_vs_neural.py            # evolve, then summarise
    uv run python experiments/cpg_vs_neural.py --summary  # summarise only

Body: 45 degree knee + 1 thigh brick + 1 spine spacer (the body of
``runs/fast-steer``). Every run evolves for 300 generations on linoleum,
carpet and rugged carpet (population 24, 15 s rollouts, body >= 2 cm, legs
>= 1 cm apart after the stand-up second, ARIEL's servo), so each controller
gets the same budget:

* ``oscillator``: the CPG, 19 genes (seeds 42, 1)
* ``neural``: a 16-neuron network reading the IMU, its previous command and a
  clock, 541 genes (seeds 42, 1, 2)
* ``neural-noclock``: the same without a clock, 508 genes (seeds 42, 1)

Round 2 tests the network's two handicaps as a 2 x 2: standing start or a
start that walks like the CPG's tripod prior (``--start tripod``), and full or
diagonal CMA-ES (``--cma-diagonal``, sep-CMA-ES, for many genes).

Round 3 shares one small network (8 hidden units, 179 genes) between all six
legs (``--controller neural-legs``): each leg sees the IMU mirrored to its
side, its own and its neighbours' previous commands, its row and the clock at
its tripod phase.

Round 4 takes the tripod rules out one at a time (all standing starts,
diagonal CMA-ES, which did best in round 3), from the most built-in timing to
none:
* ``neural-legs`` with a standing start (tripod clocks only, 179 genes);
* ``neural-legs-alternate``: left legs on one clock, right legs half a cycle
  later, mirror-symmetric (179 genes): exactly the bilateral CPG's built-in
  timing, so the rows must find theirs;
* ``neural-legs-sync``: one clock for all legs plus a side input (187 genes);
* ``neural-legs-noclock``: no clock, side input (170 genes);
* ``neural-legs-leaky``: no clock, side input, and commands that follow the
  network with an evolved time constant (171 genes), a slow state from which
  a rhythm can grow (the round-1 clockless networks flickered at 8-21 Hz);
* ``neural-legs-contact``: no clock, side input and a switch under each foot
  (202 genes; the real robot has no foot switches yet, so this asks whether
  to add them).
The CPG keeps all its tripod rules (left/right half cycle, mirror symmetry,
tripod start), so the fair comparisons are between the rungs.

Round 5 continues copies of finished runs to 800 generations (the CPG as a
plateau check), so the 300-generation runs above stay as they are. A run that
CMA-ES ends early because it has converged counts as finished (CONVERGED@N).

The summary's "fast %" is the share of the champion's command power above
5 Hz (carpet, after the first second): a high value means the commands
flicker faster than the servos can follow.

Caveats for the write-up:
* From 300 genes up, pycma adapts the step size with TPA instead of CSA, so
  the 541/508-gene networks use TPA while the 179-gene modular network and the
  19-gene CPG use CSA. TPA usually makes faster progress in a short run, so
  this favours the large networks over the modular one.
* The CPG starts from a hand-made walking tripod gait; the networks start from
  standing still unless they use ``--start tripod`` (round 2 and 3; the tripod
  start walks about as far as the CPG prior).
* At about 500 genes and population 24, default (full) CMA-ES learns almost
  no covariance in 300 generations, so the network arms are effectively a
  step-size-adapted isotropic search, while the 19-gene CPG gets full
  covariance adaptation. Read the result as "controller + default CMA-ES on
  an equal budget".
* Random networks near the prior do not oscillate without a clock (their
  recurrent loop is contracting), so the no-clock arm has to find a rhythm
  from scratch.

The summary gives each run's best fitness after 100, 200 and 300 generations
and races its champion over 3 m (30 s) on all four floors (rule breaks in the
race are flagged LEGS / LOW).
"""

import argparse
import csv
import json
import os
import pickle
import shutil
import signal
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from hexapod.controller import encoding_for, make_controller  # noqa: E402
from hexapod.replay import load_champion, terrain_for  # noqa: E402
from hexapod.report import champion_results  # noqa: E402
from hexapod.simulation import HexapodSim  # noqa: E402

BODY = ["--knee-rotation", "45", "--upper-leg-bricks", "1", "--spine-spacer-bricks", "1"]
FLOORS = ["linoleum", "carpet", "rugged_carpet"]
RACE_FLOORS = ["flat", *FLOORS]
GENERATIONS = 300
RUNS = {  # name: (controller, seed, extra evolve options)
    "cvn-cpg": ("oscillator", 42, []),
    "cvn-cpg-seed1": ("oscillator", 1, []),
    "cvn-neural": ("neural", 42, []),
    "cvn-neural-seed1": ("neural", 1, []),
    "cvn-neural-seed2": ("neural", 2, []),
    "cvn-noclock": ("neural-noclock", 42, []),
    "cvn-noclock-seed1": ("neural-noclock", 1, []),
    # Round 2: the network's two handicaps, as a 2 x 2 (start x CMA-ES variant)
    "cvn-neural-diag": ("neural", 42, ["--cma-diagonal"]),
    "cvn-neural-diag-seed1": ("neural", 1, ["--cma-diagonal"]),
    "cvn-neural-tripod": ("neural", 42, ["--start", "tripod"]),
    "cvn-neural-tripod-seed1": ("neural", 1, ["--start", "tripod"]),
    "cvn-neural-tripod-diag": ("neural", 42, ["--start", "tripod", "--cma-diagonal"]),
    "cvn-neural-tripod-diag-seed1": ("neural", 1, ["--start", "tripod", "--cma-diagonal"]),
    # Round 3: one small network shared by all six legs (179 genes)
    "cvn-legs-tripod": ("neural-legs", 42, ["--start", "tripod"]),
    "cvn-legs-tripod-seed1": ("neural-legs", 1, ["--start", "tripod"]),
    "cvn-legs-tripod-diag": ("neural-legs", 42, ["--start", "tripod", "--cma-diagonal"]),
    "cvn-legs-tripod-diag-seed1": ("neural-legs", 1, ["--start", "tripod", "--cma-diagonal"]),
    # Round 4: no tripod rules (standing start; tripod clocks only in the first)
    "cvn-legs-stand-diag": ("neural-legs", 42, ["--cma-diagonal"]),
    "cvn-legs-stand-diag-seed1": ("neural-legs", 1, ["--cma-diagonal"]),
    "cvn-sync-diag": ("neural-legs-sync", 42, ["--cma-diagonal"]),
    "cvn-sync-diag-seed1": ("neural-legs-sync", 1, ["--cma-diagonal"]),
    "cvn-legs-noclock-diag": ("neural-legs-noclock", 42, ["--cma-diagonal"]),
    "cvn-legs-noclock-diag-seed1": ("neural-legs-noclock", 1, ["--cma-diagonal"]),
    "cvn-contact-diag": ("neural-legs-contact", 42, ["--cma-diagonal"]),
    "cvn-contact-diag-seed1": ("neural-legs-contact", 1, ["--cma-diagonal"]),
    "cvn-alternate-diag": ("neural-legs-alternate", 42, ["--cma-diagonal"]),
    "cvn-alternate-diag-seed1": ("neural-legs-alternate", 1, ["--cma-diagonal"]),
    "cvn-leaky-diag": ("neural-legs-leaky", 42, ["--cma-diagonal"]),
    "cvn-leaky-diag-seed1": ("neural-legs-leaky", 1, ["--cma-diagonal"]),
}
LONG_GENERATIONS = 800
EXTENDED = {  # Round 5: copy -> source run, continued to LONG_GENERATIONS
    "cvn-cpg-800": "cvn-cpg",
    "cvn-legs-tripod-diag-800": "cvn-legs-tripod-diag",
    "cvn-legs-tripod-diag-seed1-800": "cvn-legs-tripod-diag-seed1",
    "cvn-legs-stand-diag-800": "cvn-legs-stand-diag",
    "cvn-legs-stand-diag-seed1-800": "cvn-legs-stand-diag-seed1",
    # matched budgets: the better CPG seed and the best rungs without tripod clocks
    "cvn-cpg-seed1-800": "cvn-cpg-seed1",
    "cvn-alternate-diag-800": "cvn-alternate-diag",
    "cvn-alternate-diag-seed1-800": "cvn-alternate-diag-seed1",
    "cvn-contact-diag-800": "cvn-contact-diag",
    "cvn-contact-diag-seed1-800": "cvn-contact-diag-seed1",
}
FLICKER_HZ = 5.0


def status(path: Path) -> str:
    """``"done"`` (the checkpoint holds every generation), ``"converged"``
    (CMA-ES ended the run early: best.json was saved neither stopped by hand
    nor mid-run) or ``"open"`` (not started, running, stopped or killed)."""
    checkpoint, config, best = path / "checkpoint.pkl", path / "config.json", path / "best.json"
    if not (checkpoint.exists() and config.exists()):
        return "open"
    target = json.loads(config.read_text())["evolution"]["generations"]
    state = pickle.loads(checkpoint.read_bytes())  # noqa: S301 - our own file
    if target is not None and state.generation + 1 >= target:
        return "done"
    if best.exists():
        record = json.loads(best.read_text())
        if not (record.get("finished", False) or record.get("interrupted", True)
                or record.get("in_progress", True)):
            return "converged"
    return "open"


def finished(path: Path) -> bool:
    return status(path) != "open"


def run_child(command: list[str]) -> None:
    """Run hexapod.evolve; Ctrl-C reaches it directly and it saves first. A
    SIGTERM sent to this script is passed on, so the child is never left
    running on its own (a restart would then resume the same run twice)."""
    previous = {s: signal.signal(s, signal.SIG_IGN) for s in (signal.SIGINT, signal.SIGHUP)}
    child = subprocess.Popen(command, cwd=ROOT)  # noqa: S603 - our own command line
    previous[signal.SIGTERM] = signal.signal(
        signal.SIGTERM, lambda signum, frame: child.send_signal(signum))
    try:
        code = child.wait()
    finally:
        for s, handler in previous.items():
            signal.signal(s, handler)
    if code == 130:
        print("Stopped. Start the script again to continue.", flush=True)
        raise SystemExit(130)
    if code != 0:
        raise subprocess.CalledProcessError(code, command)


def evolve(name: str, controller: str, seed: int, extra: list[str]) -> None:
    path = ROOT / "runs" / name
    if finished(path):
        print(f"skip {name} (finished)", flush=True)
        return
    if (path / "checkpoint.pkl").exists():
        print(f"\n=== {name}: resume", flush=True)
        run_child([sys.executable, "-m", "hexapod.evolve", "--resume", str(path)])
        return
    command = [
        sys.executable, "-m", "hexapod.evolve", "--name", name, "--overwrite",
        "--controller", controller, "--terrains", *FLOORS, "--generations", str(GENERATIONS),
        "--seed", str(seed), "--min-leg-gap", "0.01", "--no-legs-from-start", *BODY, *extra,
    ]
    print(f"\n=== {name}: {' '.join(command[2:])}", flush=True)
    run_child(command)


def extend(name: str, source: str) -> None:
    """Continue a copy of a finished run to ``LONG_GENERATIONS``."""
    path, origin = ROOT / "runs" / name, ROOT / "runs" / source
    if not path.exists():
        if not finished(origin):
            print(f"skip {name} ({source} has not finished)", flush=True)
            return
        # Copy next to it and rename, so a stop mid-copy leaves no broken run;
        # the copy is marked unfinished until its own final save.
        partial = path.with_name(path.name + ".partial")
        shutil.rmtree(partial, ignore_errors=True)
        shutil.copytree(origin, partial)
        record = json.loads((partial / "best.json").read_text())
        record.update(finished=False, in_progress=True)
        (partial / "best.json").write_text(json.dumps(record, indent=2))
        os.replace(partial, path)
    state = pickle.loads((path / "checkpoint.pkl").read_bytes())  # noqa: S301 - our own file
    if state.generation + 1 >= LONG_GENERATIONS or status(path) == "converged":
        print(f"skip {name} (finished)", flush=True)
        return
    print(f"\n=== {name}: {source} continued to {LONG_GENERATIONS} generations", flush=True)
    run_child([sys.executable, "-m", "hexapod.evolve", "--resume", str(path),
               "--generations", str(LONG_GENERATIONS)])


def all_runs() -> dict[str, tuple[str, int, list[str]]]:
    return {**RUNS, **{name: RUNS[source] for name, source in EXTENDED.items()}}


def champion_by_generation(
    path: Path, generations: tuple[int, ...], converged: bool = False,
) -> dict[int, float | None]:
    """Champion fitness after each of ``generations``; a run that converged
    before one of them keeps its last champion there."""
    with (path / "history.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    target = json.loads((path / "config.json").read_text())["evolution"]["generations"]
    return {
        g: float(rows[g - 1]["champion"]) if len(rows) >= g
        else float(rows[-1]["champion"]) if converged and target is not None and g <= target
        else None
        for g in generations
    }


class _Recorder:
    """Passes everything through to a controller and keeps what it sends."""

    def __init__(self, inner) -> None:  # noqa: ANN001 - any controller
        self.inner, self.sent = inner, []

    def __getattr__(self, name: str):  # noqa: ANN204
        return getattr(self.inner, name)

    def __call__(self, t: float) -> np.ndarray:
        command = np.asarray(self.inner(t), dtype=float)
        self.sent.append(command)
        return command


def command_flicker(path: Path, floor: str = "carpet") -> float:
    """Share of the champion's command power above ``FLICKER_HZ`` after the
    first second (mean removed per joint)."""
    spec, genome = load_champion(path)
    params = encoding_for(spec.controller, spec.symmetry).decode(genome)
    sim = HexapodSim(spec.morphology, terrain_for(spec, floor, None), spec.sim)
    recorder = _Recorder(make_controller(spec.controller, params, sim.control_dt))
    sim.rollout(recorder, 15.0)
    sent = np.array(recorder.sent)[round(1.0 / sim.control_dt):]
    power = np.abs(np.fft.rfft(sent - sent.mean(axis=0), axis=0)) ** 2
    hz = np.fft.rfftfreq(len(sent), sim.control_dt)
    total = power[hz > 0].sum()
    return float(power[hz > FLICKER_HZ].sum() / total) if total > 0 else 0.0


def summarise() -> list[dict]:
    rows = []
    for name, (controller, seed, extra) in all_runs().items():
        path = ROOT / "runs" / name
        if not (path / "best.json").exists():
            continue
        record = json.loads((path / "best.json").read_text())
        results = champion_results(path, RACE_FLOORS, 30.0)
        ok = [r for r in results.values() if not r.failed]
        state = status(path)
        with (path / "history.csv").open() as handle:
            generations = sum(1 for _ in handle) - 1
        rows.append({
            "run": name, "controller": controller, "seed": seed, "options": extra,
            "genes": len(record["genome"]), "finished": state != "open",
            "converged_at": generations if state == "converged" else None,
            "fitness": record["fitness"],
            "fitness_at": champion_by_generation(path, (100, 200, 300, LONG_GENERATIONS),
                                                 converged=state == "converged"),
            "fast_command_share": command_flicker(path),
            "t3m": {f: results[f].time_to_3m for f in RACE_FLOORS},
            "lateral_30s": {f: results[f].lateral for f in RACE_FLOORS},
            "min_leg_gap_cm": min(r.min_leg_gap for r in ok) * 100 if ok else None,
            "min_clearance_cm": min(r.min_clearance for r in ok) * 100 if ok else None,
            "legs_too_close": max((r.legs_too_close for r in ok), default=0.0),
            "body_too_low": max((r.body_too_low for r in ok), default=0.0),
            "failed": [f for f in RACE_FLOORS if results[f].failed],
        })
    return rows


def show(rows: list[dict]) -> None:
    def t(v: float | None) -> str:
        return "DNF" if v is None else f"{v:.1f}"

    def f(v: float | None) -> str:
        return "-" if v is None else f"{v:.2f}"

    print(f"\n{'run':30s} {'controller':21s} {'genes':>5s} {'fit@100':>7s} {'@200':>6s} "
          f"{'@300':>6s} {'@800':>6s}  3 m: flat / lino / carpet / rugged (30 s race)   "
          "legs cm (>=1)  body cm (>=2)  fast %")
    for r in rows:
        at = r["fitness_at"]
        times = " / ".join(t(r["t3m"][fl]) for fl in RACE_FLOORS)
        flags = (("" if r["finished"] else " PARTIAL")
                 + ("" if r["converged_at"] is None else f" CONVERGED@{r['converged_at']}")
                 + "".join(f" FAILED({x})" for x in r["failed"])
                 + (" LEGS" if r["legs_too_close"] > 0 else "")
                 + (" LOW" if r["body_too_low"] > 0 else ""))
        print(f"{r['run']:30s} {r['controller']:21s} {r['genes']:5d} {f(at[100]):>7s} "
              f"{f(at[200]):>6s} {f(at[300]):>6s} {f(at[LONG_GENERATIONS]):>6s}  {times:>38s}   "
              f"{f(r['min_leg_gap_cm']):>7s} {f(r['min_clearance_cm']):>8s} "
              f"{100 * r['fast_command_share']:>12.0f}{flags}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--summary", action="store_true", help="summarise without evolving")
    args = parser.parse_args()
    if not args.summary:
        for name, (controller, seed, extra) in RUNS.items():
            evolve(name, controller, seed, extra)
        for name, source in EXTENDED.items():
            extend(name, source)
    rows = summarise()
    show(rows)
    out = ROOT / "experiments" / "results"
    out.mkdir(exist_ok=True)
    (out / "cpg_vs_neural.json").write_text(json.dumps(rows, indent=2))
    print(f"\nSaved {out / 'cpg_vs_neural.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

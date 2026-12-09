"""Keep evolving a network until you stop it.

    .venv/bin/python experiments/train_forever.py cvn-contact-diag-seed1-800 --workers 5

Continues a copy of a finished run (``runs/<source>`` -> ``runs/<name>``,
default name: the source without ``-800``, plus ``-forever``), so the source
stays as it is. CMA-ES is never restarted from a random network (the
``--forever`` mode of ``hexapod.evolve`` does that after 30 generations
without a 1 cm gain, which throws a slowly improving network back to
nothing). Instead, when the search has found no new best for ``--stall``
generations (default 500), or CMA-ES has converged, a new search starts from
the best network so far with a fresh, wider step size (``hexapod.evolve
--branch-from``, step size 0.1, a new seed each time): ``runs/<name>-b1``,
``-b2``, ... It never ends by itself.

With ``--new``, the source run is created first (or resumed, if it was
stopped before it finished) from the ``hexapod.evolve`` options that follow:

    .venv/bin/python experiments/train_forever.py race24-legs --workers 4 --new \
        --controller neural-legs --cma-diagonal --generations 300 --terrains flat ...

``--no-forever`` stops once that source run is finished (for a CPG that
settles anyway).

Stop it (each run saves its checkpoint first):
    Ctrl-C in its terminal, or
    pkill -TERM -f experiments/train_forever.py
Start the same command again to continue exactly where it stopped.
"""

import argparse
import csv
import json
import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

from cpg_vs_neural import status  # noqa: E402

FOREVER = 10_000_000  # a generation target no run reaches (years at ~2 s each)
GAIN = 0.0005  # a new best must beat the old one by this much (fitness, m)
CHECK_SECONDS = 60  # default: how often a running search is checked for a stall
BRANCH_SEED = 1000  # branch k searches with seed BRANCH_SEED + k


class Stop(Exception):
    """You asked the supervisor to stop."""


_child: subprocess.Popen | None = None
_stopping = False


def _on_stop(signum: int, frame: object) -> None:  # noqa: ARG001
    global _stopping
    _stopping = True
    if _child is not None and _child.poll() is None:
        _child.send_signal(signal.SIGINT)  # the child saves, then exits


def lineage(name: str) -> list[Path]:
    """The run and its branches, oldest first, as far as they exist."""
    runs, k = [], 0
    while True:
        path = ROOT / "runs" / (name if k == 0 else f"{name}-b{k}")
        if not path.exists():
            return runs
        runs.append(path)
        k += 1


def champions(run: Path) -> list[float]:
    """The run's champion fitness after each of its generations."""
    if not (run / "history.csv").exists():
        return []
    with (run / "history.csv").open() as handle:
        return [float(row["champion"]) for row in csv.DictReader(handle)]


def best_run(runs: list[Path]) -> tuple[Path, float]:
    """The run holding the best network of the whole lineage."""
    scored = [(max(champions(run), default=-float("inf")), run) for run in runs]
    fitness, run = max(scored, key=lambda pair: pair[0])
    return run, fitness


def stalled_for(runs: list[Path]) -> int:
    """Generations the current run has gone without a new lineage best."""
    current = runs[-1]
    best = max((max(champions(run), default=-float("inf")) for run in runs[:-1]),
               default=-float("inf"))
    history = champions(current)
    last_gain = 0
    for generation, champion in enumerate(history, start=1):
        if champion > best + GAIN:
            best, last_gain = champion, generation
    return len(history) - last_gain


def start_copy(source: Path, target: Path) -> None:
    """Copy next to the target and rename, so a stop mid-copy leaves no
    broken run; the copy is marked unfinished until its own final save."""
    partial = target.with_name(target.name + ".partial")
    shutil.rmtree(partial, ignore_errors=True)
    shutil.copytree(source, partial)
    record = json.loads((partial / "best.json").read_text())
    record.update(finished=False, in_progress=True)
    (partial / "best.json").write_text(json.dumps(record, indent=2))
    os.replace(partial, target)


def evolve(
    args: list[str], run: Path, watch: str | None, stall: int = 0,
    check: float = CHECK_SECONDS,
) -> None:
    """Run hexapod.evolve on ``run`` until it ends, or until the lineage
    ``watch`` (if given) has gone ``stall`` generations without a new best;
    then stop it gracefully. Only ``run``'s own history counts (a new branch
    has none until its first generation is saved)."""
    global _child
    _child = subprocess.Popen([sys.executable, "-m", "hexapod.evolve", *args], cwd=ROOT)  # noqa: S603
    try:
        while True:
            try:
                code = _child.wait(timeout=check)
                break
            except subprocess.TimeoutExpired:
                runs = [] if watch is None else lineage(watch)
                if (not _stopping and runs and runs[-1] == run and champions(run)
                        and stalled_for(runs) >= stall):
                    print(f"--- no new best in {stall} generations: stopping this search",
                          flush=True)
                    _child.send_signal(signal.SIGINT)
                    _child.wait()
                    return
    finally:
        _child = None
    if _stopping:
        raise Stop
    if code not in (0, 130):
        raise subprocess.CalledProcessError(code, args)
    if code == 130:  # stopped from outside the supervisor, e.g. Ctrl-C in the terminal
        raise Stop


def branch(
    runs: list[Path], name: str, workers: list[str], stall: int, check: float, reason: str,
) -> None:
    origin, fitness = best_run(runs)
    k = len(runs)
    target = f"{name}-b{k}"
    print(f"=== {target}: {reason}; new search from the best network so far "
          f"({origin.name}, {fitness:.3f})", flush=True)
    evolve(["--branch-from", str(origin), "--name", target, "--generations", str(FOREVER),
            "--stall-generations", "0", "--seed", str(BRANCH_SEED + k), *workers],
           run=ROOT / "runs" / target, watch=name, stall=stall, check=check)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", help="run in runs/ to continue (created first with --new)")
    parser.add_argument("--name", help="name of the continued run (default: <source>-forever)")
    parser.add_argument("--workers", type=int, default=5, help="evaluation processes (default 5)")
    parser.add_argument("--stall", type=int, default=500,
                        help="generations without a new best before a new search (default 500)")
    parser.add_argument("--check-seconds", type=float, default=CHECK_SECONDS,
                        help=f"how often to check for a stall (default {CHECK_SECONDS})")
    parser.add_argument("--no-forever", action="store_true",
                        help="stop once the source run is finished")
    parser.add_argument("--new", nargs=argparse.REMAINDER, metavar="EVOLVE_OPTIONS",
                        help="create the source run with these hexapod.evolve options "
                             "(must come last)")
    args = parser.parse_args()
    source = ROOT / "runs" / args.source
    name = args.name or args.source.removesuffix("-800") + "-forever"
    workers = ["--workers", str(args.workers)]
    if not (args.new or (source / "checkpoint.pkl").exists()):
        print(f"error: {source} has no checkpoint (give --new to create it)", file=sys.stderr)
        return 2
    # SIGHUP is left alone: started with nohup it stays ignored, here and in
    # hexapod.evolve's children, so closing a terminal does not stop training.
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, _on_stop)

    try:
        if not (source / "checkpoint.pkl").exists():
            print(f"=== {args.source}: new run", flush=True)
            again = ["--overwrite"] if source.exists() else []  # a first generation cut short
            evolve(["--name", args.source, *again, *args.new, *workers], run=source, watch=None)
        elif status(source) == "open":
            print(f"=== {args.source}: continuing to its own target", flush=True)
            evolve(["--resume", str(source), *workers], run=source, watch=None)
        if args.no_forever:
            print(f"=== {args.source}: finished", flush=True)
            return 0
        while not _stopping:
            runs = lineage(name)
            if not runs:
                print(f"=== {name}: continuing a copy of {args.source}", flush=True)
                start_copy(source, ROOT / "runs" / name)
                continue
            current = runs[-1]
            if len(runs) > 1 and not (current / "checkpoint.pkl").exists():
                # A branch stopped before its first generation was saved: drop it.
                shutil.rmtree(current)
                continue
            if status(current) == "converged":
                branch(runs, name, workers, args.stall, args.check_seconds,
                       f"CMA-ES converged in {current.name}")
            elif stalled_for(runs) >= args.stall:
                branch(runs, name, workers, args.stall, args.check_seconds,
                       f"no new best in {args.stall} generations")
            else:
                print(f"=== {current.name}: continuing", flush=True)
                evolve(["--resume", str(current), "--generations", str(FOREVER), *workers],
                       run=current, watch=name, stall=args.stall, check=args.check_seconds)
    except Stop:
        pass
    print("Stopped. Start the same command again to continue.", flush=True)
    return 130


if __name__ == "__main__":
    raise SystemExit(main())

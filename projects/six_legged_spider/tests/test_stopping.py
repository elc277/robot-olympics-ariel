"""Stopping and resuming a run at awkward moments, in-process and for real.

The in-process tests raise KeyboardInterrupt at chosen points (what Ctrl-C
does); the process tests start the real CLI and send it real signals.
"""

import csv
import json
import os
import pickle
import signal
import subprocess
import sys
import time
from pathlib import Path

from dataclasses import replace

import cma
import pytest

from hexapod import evolve as evolve_module
from hexapod.evolve import (
    CHECKPOINT,
    CourseRandomization,
    EvalSpec,
    EvaluationPool,
    EvolutionConfig,
    Randomization,
    evolve,
    resume,
)
from hexapod.morphology import MORPHOLOGIES
from hexapod.terrain import TERRAINS

PROJECT = Path(__file__).resolve().parents[1]
FLAT = EvalSpec(morphology=MORPHOLOGIES["short"], terrains=(TERRAINS["flat"],))
COURSE = EvalSpec(morphology=MORPHOLOGIES["short"], terrains=(TERRAINS["course"],))
SEARCH_COLUMNS = ("generation", "evaluations", "best", "mean", "worst", "best_ever",
                  "sigma", "restart", "popsize")


def _search(run_dir: Path) -> list[dict]:
    with (run_dir / "history.csv").open() as handle:
        return [{k: row[k] for k in SEARCH_COLUMNS} for row in csv.DictReader(handle)]


def _stop_on_nth(monkeypatch: pytest.MonkeyPatch, owner: object, name: str, n: int,
                 *, after: bool = False) -> None:
    """Raise KeyboardInterrupt on the n-th call of owner.name (before or after it runs)."""
    original = getattr(owner, name)
    calls = {"n": 0}

    def wrapped(*args: object, **kwargs: object):  # noqa: ANN202
        calls["n"] += 1
        if calls["n"] == n and not after:
            raise KeyboardInterrupt
        result = original(*args, **kwargs)
        if calls["n"] == n and after:
            raise KeyboardInterrupt
        return result

    monkeypatch.setattr(owner, name, wrapped)


# --- in-process: the search continues exactly, whatever the stop point ------ #

RESTARTING = EvolutionConfig(generations=16, stall_generations=5, popsize=4, seed=5)
# The same search on the randomised course (course_design.md T31): the
# course draws come from the pickled RunState.friction_rng and the course
# block from config.json, so a resume must continue the same stream.
COURSE_RESTARTING = replace(
    RESTARTING, randomization=Randomization(samples=1, course=CourseRandomization()),
)
# (spec, config, straight-run fixture, EvaluationPool.evaluate call to stop
# at): with randomisation every generation makes two calls (the rollouts
# and the champion check), so the course stops at generation 12 too.
SETUPS = {
    "flat": (FLAT, RESTARTING, "straight_run", 13),
    "course": (COURSE, COURSE_RESTARTING, "course_straight_run", 25),
}


@pytest.fixture(scope="module")
def straight_run(tmp_path_factory: pytest.TempPathFactory) -> Path:
    run_dir = tmp_path_factory.mktemp("straight") / "run"
    evolve(FLAT, RESTARTING, run_dir)
    return run_dir


@pytest.fixture(scope="module")
def course_straight_run(tmp_path_factory: pytest.TempPathFactory) -> Path:
    run_dir = tmp_path_factory.mktemp("course-straight") / "run"
    evolve(COURSE, COURSE_RESTARTING, run_dir)
    return run_dir


@pytest.mark.parametrize(
    ("owner", "name", "n", "after"),
    [
        (EvaluationPool, "evaluate", 9, False),  # during a generation's rollouts
        (cma.CMAEvolutionStrategy, "tell", 5, True),  # after tell, before ask
        (evolve_module, "_new_cma", 2, False),  # inside the first restart
        (evolve_module, "_plot_history", 1, False),  # while writing fitness.png
    ],
    ids=["mid-generation", "after-tell", "inside-restart", "while-plotting"],
)
def test_stop_anywhere_then_resume_continues_the_same_search(  # noqa: PLR0913
    straight_run: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    owner: object,
    name: str,
    n: int,
    after: bool,  # noqa: FBT001
) -> None:
    run_dir = tmp_path / "split"
    with monkeypatch.context() as patch:
        _stop_on_nth(patch, owner, name, n, after=after)
        stopped = evolve(FLAT, RESTARTING, run_dir)
    assert stopped["interrupted"] is True
    assert not stopped["finished"]
    resumed = resume(run_dir)
    assert resumed["finished"] is True
    assert _search(run_dir) == _search(straight_run)


def test_stop_during_the_champion_check_loses_no_generation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = EvolutionConfig(
        generations=6, popsize=4, seed=4, friction_range=(0.3, 1.2), friction_samples=1,
    )
    evolve(FLAT, config, tmp_path / "straight")
    # Calls alternate: generation rollouts, then the champion check.
    with monkeypatch.context() as patch:
        _stop_on_nth(patch, EvaluationPool, "evaluate", 6)  # champion check of gen 2
        evolve(FLAT, config, tmp_path / "split")
    resume(tmp_path / "split")
    assert _search(tmp_path / "split") == _search(tmp_path / "straight")


@pytest.mark.parametrize("setup", list(SETUPS), ids=list(SETUPS))
def test_resume_in_a_new_process_continues_the_same_search(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, setup: str,
) -> None:
    """pycma keys its solution archive by Python hash values, which differ
    per process; after a restart genomes leave [-1, 1] and the archive
    matters. On the randomised course the draws must continue exactly too."""
    spec, config, fixture, stop_call = SETUPS[setup]
    straight_run = request.getfixturevalue(fixture)
    restart_at = next(
        int(row["generation"]) for row in _search(straight_run) if row["restart"] == "1"
    )
    assert restart_at < 12
    run_dir = tmp_path / "split"
    with monkeypatch.context() as patch:
        _stop_on_nth(patch, EvaluationPool, "evaluate", stop_call)
        evolve(spec, config, run_dir)
    assert len(_search(run_dir)) == 12, "stopped during generation 12's rollouts"
    code = f"from pathlib import Path; from hexapod.evolve import resume; resume(Path({str(run_dir)!r}))"
    for hash_seed in ("0", "12345"):
        env = {**os.environ, "PYTHONHASHSEED": hash_seed, "PYTHONPATH": str(PROJECT)}
        checkpoint = (run_dir / CHECKPOINT).read_bytes()
        history = (run_dir / "history.csv").read_bytes()
        subprocess.run([sys.executable, "-c", code], env=env, cwd=tmp_path, check=True,
                       capture_output=True)
        assert _search(run_dir) == _search(straight_run), f"PYTHONHASHSEED={hash_seed}"
        (run_dir / CHECKPOINT).write_bytes(checkpoint)  # try again from the same point
        (run_dir / "history.csv").write_bytes(history)


def test_history_csv_is_rebuilt_from_the_checkpoint_on_resume(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    evolve(FLAT, EvolutionConfig(generations=3, popsize=4, seed=2), run_dir)
    with (run_dir / "history.csv").open("a") as handle:  # e.g. a row written just before a kill
        handle.write("2,99,0,0,0,0,0,0,0,0,0,4,0,0,0,0\n")
    resume(run_dir, generations=4)
    generations = [row["generation"] for row in _search(run_dir)]
    assert generations == ["0", "1", "2", "3"]


def test_stop_during_the_final_check_of_a_finished_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    run_dir = tmp_path / "run"
    with monkeypatch.context() as patch:
        _stop_on_nth(patch, evolve_module, "_select_champion", 1)
        record = evolve(FLAT, EvolutionConfig(generations=3, popsize=4, seed=2), run_dir)
    assert record["interrupted"] is True
    assert record["finished"] is True
    evolve_module._print_champion(record, run_dir)  # noqa: SLF001
    out = capsys.readouterr().out
    assert "Continue with" not in out
    assert "--generations N" in out
    with pytest.raises(ValueError, match="already has 3 generations"):
        resume(run_dir)


def test_stop_before_the_first_generation_leaves_nothing_behind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    args = ["--out", str(tmp_path), "--name", "early", "--popsize", "4", "--workers", "1",
            "--forever"]
    with monkeypatch.context() as patch:
        _stop_on_nth(patch, EvaluationPool, "evaluate", 1)
        assert evolve_module.main(args) == 130
    assert "nothing was saved" in capsys.readouterr().err
    assert not (tmp_path / "early" / "config.json").exists()
    with monkeypatch.context() as patch:  # the same command works straight away
        _stop_on_nth(patch, EvaluationPool, "evaluate", 3)
        assert evolve_module.main(args) == 130
    assert (tmp_path / "early" / "best.json").exists()


def test_resume_keeps_the_runs_worker_count_unless_told(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    evolve(FLAT, EvolutionConfig(generations=2, popsize=4, seed=2, workers=1), run_dir)
    resume(run_dir, generations=3)
    assert json.loads((run_dir / "config.json").read_text())["evolution"]["workers"] == 1
    resume(run_dir, generations=4, workers=64)  # clamped to the population
    assert json.loads((run_dir / "config.json").read_text())["evolution"]["workers"] == 4


def test_cli_rejects_zero_generations(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    args = ["--out", str(tmp_path), "--name", "z", "--generations", "0", "--workers", "1"]
    assert evolve_module.main(args) == 2
    assert "generations" in capsys.readouterr().err


# --- real processes and real signals ---------------------------------------- #


def _start(args: list[str], cwd: Path) -> subprocess.Popen:
    env = {**os.environ, "PYTHONPATH": str(PROJECT)}
    return subprocess.Popen(
        [sys.executable, "-m", "hexapod.evolve", *args], cwd=cwd, env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True,
    )


def _wait_for_rows(run_dir: Path, rows: int, timeout: float = 180) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        history = run_dir / "history.csv"
        if history.exists() and len(history.read_text().splitlines()) > rows:
            return
        time.sleep(0.2)
    pytest.fail(f"no {rows} generations after {timeout} s")


def _group_alive(pgid: int) -> list[str]:
    found = subprocess.run(["pgrep", "-g", str(pgid)], capture_output=True, text=True)
    return found.stdout.split()


def _wait_group_gone(pgid: int, timeout: float = 20) -> list[str]:
    deadline = time.time() + timeout
    while time.time() < deadline and _group_alive(pgid):
        time.sleep(0.2)
    return _group_alive(pgid)


RUN_ARGS = ["--name", "live", "--popsize", "4", "--workers", "2", "--forever",
            "--stall-generations", "5"]


@pytest.mark.parametrize("second_stop", [False, True], ids=["one-ctrl-c", "double-ctrl-c"])
def test_ctrl_c_stops_a_real_run_cleanly(tmp_path: Path, second_stop: bool) -> None:  # noqa: FBT001
    proc = _start(["--out", str(tmp_path), *RUN_ARGS], tmp_path)
    _wait_for_rows(tmp_path / "live", 2)
    os.killpg(proc.pid, signal.SIGINT)  # what Ctrl-C in a terminal does
    if second_stop:
        time.sleep(0.2)
        os.killpg(proc.pid, signal.SIGINT)
    output, _ = proc.communicate(timeout=60)
    assert proc.returncode == 130, output
    assert "Traceback" not in output
    assert not _wait_group_gone(proc.pid)
    saved = json.loads((tmp_path / "live" / "best.json").read_text())
    assert saved["interrupted"] is True
    assert saved["in_progress"] is False
    assert pickle.loads((tmp_path / "live" / CHECKPOINT).read_bytes()).history  # noqa: S301


def test_kill_stops_a_real_run_like_ctrl_c(tmp_path: Path) -> None:
    proc = _start(["--out", str(tmp_path), *RUN_ARGS], tmp_path)
    _wait_for_rows(tmp_path / "live", 2)
    proc.send_signal(signal.SIGTERM)  # `kill PID`: the main process only
    output, _ = proc.communicate(timeout=60)
    assert proc.returncode == 130, output
    assert not _wait_group_gone(proc.pid)
    assert json.loads((tmp_path / "live" / "best.json").read_text())["in_progress"] is False


def test_workers_exit_when_the_main_process_is_killed_hard(tmp_path: Path) -> None:
    proc = _start(["--out", str(tmp_path), *RUN_ARGS], tmp_path)
    run_dir = tmp_path / "live"
    _wait_for_rows(run_dir, 2)
    proc.kill()  # SIGKILL: no chance to clean up
    proc.communicate(timeout=30)
    assert not _wait_group_gone(proc.pid), "worker processes were left running"
    # The checkpoint is intact and the run resumes where it was.
    resumed = _start(["--resume", str(run_dir)], tmp_path)
    rows_before = len(_search(run_dir))
    _wait_for_rows(run_dir, rows_before + 1)
    os.killpg(resumed.pid, signal.SIGINT)
    output, _ = resumed.communicate(timeout=60)
    assert resumed.returncode == 130, output
    generations = [int(row["generation"]) for row in _search(run_dir)]
    assert generations == list(range(len(generations)))

"""Evolve the hexapod gait with CMA-ES, run through ARIEL's EA engine.

    uv run python -m hexapod.evolve --name flat-short --terrains flat
    uv run python -m hexapod.evolve --name marathon --forever     # until Ctrl-C
    uv run python -m hexapod.evolve --resume runs/marathon        # continue later

CMA-ES (``cma``) proposes genomes, ARIEL's ``EA`` drives the generations and
logs every individual to SQLite, and a pool of worker processes evaluates the
genomes in MuJoCo. Each evaluation is one rollout of at least 15 simulated
seconds per terrain.

Outputs in ``runs/<name>/``: ``config.json``, ``history.csv``, ``best.json``
(best gait so far, rewritten whenever it improves), ``fitness.png``,
``checkpoint.pkl`` (for ``--resume``) and ARIEL's ``database.db`` (one
``database-<n>.db`` per resumed session).
"""

# No `from __future__ import annotations` here: ARIEL's EAOperation validates
# the operator signatures against the real Population class.

import argparse
import contextlib
import csv
import io
import json
import math
import multiprocessing as mp
import numbers
import os
import pickle
import signal
import sqlite3
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, fields, replace
from pathlib import Path

import cma
import numpy as np
from ariel.ec import EA, EAOperation, Individual, Population
from cma.utilities.utils import SolutionDict

from hexapod.controller import (
    CONTROLLERS,
    MODULAR_CONTROLLERS,
    NEURAL_CONTROLLERS,
    SYMMETRIES,
    GaitEncoding,
    NaCPGController,
    NeuralEncoding,
    encoding_for,
    make_controller,
)
from hexapod.morphology import MORPHOLOGIES, NUM_JOINTS, HexapodConfig, joint_names
from hexapod.calibration import Calibration, load_calibration
from hexapod.simulation import (
    MAX_SWITCH_DEBOUNCE,
    MAX_SWITCH_DELAY_STEPS,
    MAX_SWITCH_FLIP,
    MAX_SWITCH_GAP_M,
    MAX_SWITCH_THRESHOLD_N,
    MIN_EVAL_SECONDS,
    NOMINAL,
    STAND_UP_SECONDS,
    HexapodSim,
    Scenario,
    DEFAULT_RULES_PENALTY,
    SimConfig,
    check_duration,
)
from hexapod.terrain import (
    BUMP_BODY,
    BUMP_PATTERNS,
    COURSE_END_M,
    COURSE_START_CLEAR_M,
    MAX_BUMP_SOFTNESS_MM,
    MAX_RAMP_TOP_M,
    MAX_SECTION_HEIGHT_M,
    MAX_STEP_M,
    SECTION_LENGTH_RANGE_M,
    TERRAINS,
    Terrain,
    course_layout,
)

AGGREGATES = ("mean", "min")
RANDOM_FRICTION_TERRAIN = Terrain("random_friction")  # flat, friction set per rollout


@dataclass(frozen=True)
class EvalSpec:
    """Everything needed to score a genome: body, terrains, controller.

    ``sim`` and ``terrains`` already hold any calibrated values;
    ``calibration`` records the file they came from, so floors the run was
    not evolved on can be calibrated the same way later.
    """

    morphology: HexapodConfig
    terrains: tuple[Terrain, ...]
    sim: SimConfig = SimConfig()
    controller: str = "oscillator"
    symmetry: str = "bilateral"
    duration: float = MIN_EVAL_SECONDS
    aggregate: str = "mean"
    calibration: Calibration | None = None

    def terrain(self, name: str) -> Terrain:
        """The run's own version of a floor, or the preset with the run's
        calibration applied."""
        own = next((t for t in self.terrains if t.name == name), None)
        if own is not None:
            return own
        preset = TERRAINS[name]
        return preset if self.calibration is None else self.calibration.apply_to_terrain(preset)

    def __post_init__(self) -> None:
        check_duration(self.duration, self.terrains)
        names = [terrain.name for terrain in self.terrains]
        if len(set(names)) != len(names):
            msg = f"terrains must be distinct, got {names}"
            raise ValueError(msg)
        if self.controller not in CONTROLLERS:
            msg = f"controller must be one of {CONTROLLERS}, got {self.controller!r}"
            raise ValueError(msg)
        if self.controller in NEURAL_CONTROLLERS:
            if self.symmetry != "none":
                msg = (f"the {self.controller} controller has no symmetry setting; "
                       f"use symmetry 'none', got {self.symmetry!r}")
                raise ValueError(msg)
            if self.sim.steering_gain or self.sim.soft_start:
                msg = ("steering and soft start shape a CPG's gait parameters; the neural "
                       "controller reads the gyroscope and has to learn to steer itself")
                raise ValueError(msg)
        if self.aggregate not in AGGREGATES:
            msg = f"aggregate must be one of {AGGREGATES}, got {self.aggregate!r}"
            raise ValueError(msg)

    def to_dict(self) -> dict:
        return {
            "morphology": self.morphology.to_dict(),
            "terrains": [t.to_dict() for t in self.terrains],
            "sim": self.sim.to_dict(),
            "controller": self.controller,
            "symmetry": self.symmetry,
            "duration": self.duration,
            "aggregate": self.aggregate,
            "calibration": None if self.calibration is None else self.calibration.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "EvalSpec":
        calibration = data.get("calibration")  # absent in runs made before it was stored
        return cls(
            morphology=HexapodConfig(**data["morphology"]),
            terrains=tuple(Terrain.from_dict(t) for t in data["terrains"]),
            sim=SimConfig(**data["sim"]),
            controller=data["controller"],
            symmetry=data["symmetry"],
            duration=data["duration"],
            aggregate=data["aggregate"],
            calibration=None if calibration is None else Calibration.from_dict(calibration),
        )


class Evaluator:
    """Scores genomes on the terrains of an ``EvalSpec`` (one per process)."""

    def __init__(self, spec: EvalSpec) -> None:
        self.spec = spec
        self.encoding = encoding_for(spec.controller, spec.symmetry)
        self._sims = {
            t.name: HexapodSim(spec.morphology, t, spec.sim) for t in spec.terrains
        }
        self._random_sim: HexapodSim | None = None
        self._bump_sims: dict[tuple[str, int], HexapodSim] = {}
        self._command_low = np.full(NUM_JOINTS, np.nan)
        self._command_high = np.full(NUM_JOINTS, np.nan)

    def _sim_for(self, terrain_name: str, bump_seed: int | None) -> HexapodSim:
        """The terrain's simulator, or one with another bump layout."""
        sim = self._sims[terrain_name]
        if not bump_seed or sim.terrain.relief <= 0:
            return sim
        key = (terrain_name, bump_seed)
        if key not in self._bump_sims:
            terrain = replace(sim.terrain, seed=sim.terrain.seed + bump_seed)
            self._bump_sims[key] = HexapodSim(self.spec.morphology, terrain, self.spec.sim)
        return self._bump_sims[key]

    def _rollout(
        self, sim: HexapodSim, genome: np.ndarray, scenario: Scenario = NOMINAL,
    ) -> dict:
        params = self.encoding.decode(genome)
        controller = make_controller(self.spec.controller, params, sim.control_dt)
        result = sim.rollout(controller, self.spec.duration, scenario=scenario).to_dict()
        low, high = sim.command_range
        self._command_low = np.fmin(self._command_low, low)
        self._command_high = np.fmax(self._command_high, high)
        return result

    def evaluate(
        self,
        genome: np.ndarray,
        random_frictions: tuple[float, ...] = (),
        scenarios: tuple[Scenario, ...] = (),
    ) -> dict:
        """Roll the genome out on every terrain, plus one flat floor per
        entry of ``random_frictions``, and aggregate the fitnesses.

        With ``scenarios`` (domain randomisation), every terrain and every
        random-friction floor is rolled out once per scenario instead of once
        under the nominal conditions (``friction_scale`` then multiplies the
        drawn friction).

        ``command_range`` in the result is the (min, max) target each servo
        was actually sent over all rollouts, after the range clip and the slew
        limit and after the start-up ramp (``None`` if every rollout failed
        before the ramp was over).
        """
        self._command_low = np.full(NUM_JOINTS, np.nan)
        self._command_high = np.full(NUM_JOINTS, np.nan)
        results = {}
        for name, sim in self._sims.items():
            if not scenarios:
                results[name] = self._rollout(sim, genome)
            for i, scenario in enumerate(scenarios):
                results[f"{name}#{i}"] = self._rollout(
                    self._sim_for(name, scenario.bump_seed), genome, scenario,
                )
        if random_frictions and self._random_sim is None:
            self._random_sim = HexapodSim(
                self.spec.morphology, RANDOM_FRICTION_TERRAIN, self.spec.sim,
            )
        for i, friction in enumerate(random_frictions):
            self._random_sim.set_friction(friction)
            # Indexed, so equal draws stay separate rollouts in the average.
            name = f"friction[{i}]={friction:.3f}"
            if not scenarios:
                results[name] = self._rollout(self._random_sim, genome)
            for j, scenario in enumerate(scenarios):
                results[f"{name}#{j}"] = self._rollout(self._random_sim, genome, scenario)

        if not results:
            msg = "Nothing to evaluate: no terrains and no random frictions"
            raise ValueError(msg)
        fitnesses = [r["fitness"] for r in results.values()]
        aggregate = min(fitnesses) if self.spec.aggregate == "min" else np.mean(fitnesses)
        command_range = {
            joint: _finite_or_none([self._command_low[i], self._command_high[i]])
            for i, joint in enumerate(joint_names())
        }
        return {
            "fitness": float(aggregate),
            "terrains": results,
            "command_range": command_range,
        }


def _finite_or_none(values: list[float]) -> list[float] | None:
    return [float(v) for v in values] if np.all(np.isfinite(values)) else None


# --- worker process plumbing (top-level so it pickles under macOS "spawn") ---
_EVALUATOR: Evaluator | None = None


def _exit_when_orphaned(parent: int) -> None:
    while True:
        time.sleep(1.0)
        if os.getppid() != parent:  # the main process died without shutting us down
            os._exit(0)


def _init_worker(spec: EvalSpec) -> None:
    global _EVALUATOR  # noqa: PLW0603 - one evaluator per worker process
    # Ctrl-C reaches the whole process group; the main process handles it and
    # shuts the pool down, so workers must not die mid-task printing tracebacks.
    # (They are also spawned with SIGINT ignored, see EvaluationPool.evaluate.)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    threading.Thread(target=_exit_when_orphaned, args=(os.getppid(),), daemon=True).start()
    if spec.controller == "nacpg":
        import torch  # noqa: PLC0415

        torch.set_num_threads(1)
    _EVALUATOR = Evaluator(spec)


def _evaluate_job(job: tuple[list[float], tuple[float, ...], tuple[Scenario, ...]]) -> dict:
    genome, random_frictions, scenarios = job
    return _EVALUATOR.evaluate(np.asarray(genome), random_frictions, scenarios)


def _merge_scenario_parts(parts: list[dict], terrain_names: list[str], aggregate: str) -> dict:
    """Combine the results of one genome evaluated on each scenario alone
    (``parts[i]`` on scenario ``i``, keyed ``name#0``) into the result of one
    ``Evaluator.evaluate`` call on all of them: the ``terrains`` dict in its
    terrain-major, scenario-minor order, the same ``np.mean`` / ``min`` over
    that order (bit-identical) and the union of the command ranges."""
    results = {
        f"{name}#{i}": part["terrains"][f"{name}#0"]
        for name in terrain_names
        for i, part in enumerate(parts)
    }
    if not results:
        msg = "Nothing to evaluate: no terrains and no random frictions"
        raise ValueError(msg)
    fitnesses = [r["fitness"] for r in results.values()]
    merged = min(fitnesses) if aggregate == "min" else np.mean(fitnesses)
    command_range = {}
    for joint in joint_names():
        ranges = [p["command_range"][joint] for p in parts if p["command_range"][joint] is not None]
        command_range[joint] = (
            [min(low for low, _ in ranges), max(high for _, high in ranges)] if ranges else None
        )
    return {
        "fitness": float(merged),
        "terrains": results,
        "command_range": command_range,
    }


class EvaluationPool:
    """Evaluates batches of genomes, in-process or across worker processes."""

    def __init__(self, spec: EvalSpec, workers: int) -> None:
        self._executor: ProcessPoolExecutor | None = None
        self._local: Evaluator | None = None
        # What _merge_scenario_parts needs to rebuild one Evaluator's answer.
        self._terrain_names = list(dict.fromkeys(t.name for t in spec.terrains))
        self._aggregate = spec.aggregate
        if workers > 1:
            self._executor = ProcessPoolExecutor(
                max_workers=workers,
                mp_context=mp.get_context("spawn"),
                initializer=_init_worker,
                initargs=(spec,),
            )
        else:
            self._local = Evaluator(spec)

    def evaluate(
        self,
        genomes: list[np.ndarray],
        random_frictions: tuple[float, ...] = (),
        scenarios: tuple[Scenario, ...] = (),
    ) -> list[dict]:
        if self._local is not None:
            return [self._local.evaluate(g, random_frictions, scenarios) for g in genomes]
        if len(genomes) == 1 and len(scenarios) > 1 and not random_frictions:
            # A champion check: one genome on the whole validation set. As
            # one job it would run serially on one worker for about as long
            # as the generation took on all of them, so it is split into one
            # job per scenario and the parts are merged into exactly what
            # Evaluator.evaluate would have returned (course_design.md task 9).
            genome = np.asarray(genomes[0]).tolist()
            parts = self._map([(genome, (), (scenario,)) for scenario in scenarios])
            return [_merge_scenario_parts(parts, self._terrain_names, self._aggregate)]
        return self._map([(np.asarray(g).tolist(), random_frictions, scenarios) for g in genomes])

    def _map(
        self, jobs: list[tuple[list[float], tuple[float, ...], tuple[Scenario, ...]]],
    ) -> list[dict]:
        # Worker processes are started while jobs are submitted. Starting them
        # with Ctrl-C ignored keeps a stop during their start-up (imports take
        # a second or two) from printing a traceback per worker.
        with _stop_signals_ignored(signal.SIGINT, signal.SIGHUP):
            results = self._executor.map(_evaluate_job, jobs)
        return list(results)

    def close(self) -> None:
        executor, self._executor = self._executor, None
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)


STOP_SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)


@contextlib.contextmanager
def _stop_signals_ignored(*signals: signal.Signals):  # noqa: ANN202
    """Ignore the given signals inside the block (main thread only)."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    previous = {sig: signal.signal(sig, signal.SIG_IGN) for sig in signals}
    try:
        yield
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def _raise_keyboard_interrupt(signum: int, frame: object) -> None:  # noqa: ARG001
    raise KeyboardInterrupt


@contextlib.contextmanager
def graceful_stops():  # noqa: ANN201
    """Inside the block, Ctrl-C, ``kill`` (SIGTERM) and a closed terminal
    (SIGHUP) all stop a run the same graceful way. Also re-enables Ctrl-C for
    runs started in the background, which inherit it ignored."""
    handlers = {
        signal.SIGINT: signal.default_int_handler,
        signal.SIGTERM: _raise_keyboard_interrupt,
        signal.SIGHUP: _raise_keyboard_interrupt,
    }
    previous = {sig: signal.signal(sig, handler) for sig, handler in handlers.items()}
    try:
        yield
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def _band(
    owner: str, name: str, value: object, low: float, high: float, *, optional: bool,
) -> tuple[float, float] | None:
    """``value`` as a ``(lo, hi)`` tuple of floats within ``[low, high]`` (or
    ``None`` when allowed), else ``ValueError`` naming ``name``."""
    if value is None and optional:
        return None
    try:
        lo, hi = (float(v) for v in value)  # type: ignore[union-attr]
    except (TypeError, ValueError):
        msg = f"{owner} {name} must be a LOW HIGH pair, got {value!r}"
        raise ValueError(msg) from None
    if any(isinstance(v, bool) for v in value) or not (  # type: ignore[union-attr]
        math.isfinite(lo) and math.isfinite(hi) and low <= lo <= hi <= high
    ):
        msg = (f"{owner} {name} must satisfy {low:g} <= LOW <= HIGH <= {high:g}, "
               f"got {value!r}")
        raise ValueError(msg)
    return (lo, hi)


def _is_pairs(value: object) -> bool:
    """True for a non-empty sequence of sequences: the per-surface band form
    ``((lo0, hi0), (lo1, hi1), ...)`` (surface_design.md 2.3)."""
    if isinstance(value, str | bytes | dict) or not hasattr(value, "__iter__"):
        return False
    items = list(value)
    return bool(items) and all(
        not isinstance(item, str | bytes | dict) and hasattr(item, "__iter__") for item in items
    )


def _surface_bands(
    owner: str, name: str, value: object, low: float, high: float, sections: int,
    *, positive: bool = False,
) -> tuple | None:
    """A band as ``_band`` gives it (``(lo, hi)`` or ``None``), or one such
    pair per surface index, ``sections`` of them, as a tuple of pairs; with
    ``positive`` every LOW must be > 0."""
    if value is None:
        return None
    per_surface = _is_pairs(value)
    if per_surface:
        pairs = tuple(_band(owner, name, pair, low, high, optional=False) for pair in value)
        if len(pairs) != sections:
            msg = (f"{owner} {name} needs one LOW HIGH pair per surface ({sections}), "
                   f"got {len(pairs)}: {value!r}")
            raise ValueError(msg)
    else:
        pairs = (_band(owner, name, value, low, high, optional=False),)
    if positive and any(pair[0] <= 0 for pair in pairs):
        msg = f"{owner} {name} must satisfy 0 < LOW <= HIGH <= {high:g}, got {value!r}"
        raise ValueError(msg)
    return pairs if per_surface else pairs[0]


def _band_list(band: tuple | None) -> list | None:
    """A band for JSON: ``[lo, hi]``, ``[[lo0, hi0], ...]`` or ``None``."""
    if band is None:
        return None
    return [list(pair) for pair in band] if isinstance(band[0], tuple) else list(band)


def _section_height_band(owner: str, value: object, sections: int) -> tuple | None:
    """``section_height`` as a tuple of one ``(lo, hi)`` or ``None`` per
    surface index (``None`` for the field: no draws at all), else
    ``ValueError`` naming the field."""
    if value is None:
        return None
    if (isinstance(value, str | bytes | dict) or not hasattr(value, "__iter__")
            or len(tuple(value)) != sections):
        msg = (f"{owner} section_height needs one LOW HIGH pair or null per surface "
               f"({sections}), got {value!r}")
        raise ValueError(msg)
    pairs = []
    for pair in value:
        if pair is not None and (isinstance(pair, str | bytes | dict)
                                 or not hasattr(pair, "__iter__")):
            msg = f"{owner} section_height needs LOW HIGH pairs or null, got {value!r}"
            raise ValueError(msg)
        pairs.append(_band(owner, "section_height", pair, 0.0, MAX_SECTION_HEIGHT_M, optional=True))
    if all(pair is None for pair in pairs):
        msg = f"{owner} section_height has no band in it: leave the field null"
        raise ValueError(msg)
    return tuple(pairs)


# The block fields task S4 added (surface_design.md 3.2, 4.4, 4.6), written by
# ``to_dict`` only when non-default, so old blocks keep their eight keys.
_SURFACE_BLOCK_FIELDS = (
    "ramp_offset", "ramp_top", "bump_shift", "bump_softness", "keep_first", "section_height",
)


@dataclass(frozen=True)
class CourseRandomization:
    """Per-rollout perturbations of a course terrain (course_design.md 3.4).

    Drawn after the old-style draws of a generation and only when a
    ``Randomization`` carries this block, so runs without it keep their
    streams. ``shuffle`` permutes the section order (one permutation per
    ``sections`` scenarios, rotated in between, so every surface sits in
    every slot once per block); ``friction`` / ``torsional`` are absolute
    bands per surface (``None`` = nominal x ``friction_scale`` / nominal),
    one ``(lo, hi)`` for every surface or one pair per surface index (the
    real course's bands, surface_design.md 2.3: one vectorised draw either
    way, the same floats when the pairs are equal); a ramp is placed in a
    systematic share ``ramp_probability`` of the scenarios (exactly floor or
    ceil of K p per draw of K), its angle, run and foot position drawn from
    the three bands. Rolling friction and the carpet step are not randomised.

    The surface fields (surface_design.md 3.2, 4.4, 4.6) extend the tail,
    each only when set: ``ramp_offset`` and ``ramp_top`` bands for a tied
    ramp's foot (m into its section) and its flat top (m), drawn whether or
    not the ramp is on, like run and foot; ``bump_shift`` moves the bumpy
    mat by up to one pitch along and across the course and turns it half
    round in half of the rollouts; ``bump_softness`` is a band of mm of
    bump-apex penetration under the S12 probe (a 12 N brick corner) beyond
    the rigid build's own (0 = the defaults, continuous above it). On a course
    whose ramp is tied to a section (``Terrain.ramp_in``) the ``ramp_at``
    band is still drawn, stored and ignored (the stream stays pure);
    ``hexapod.evolve`` prints a note.

    S14: with ``shuffle``, ``keep_first`` holds the nominal first section in
    slot 0 and permutes only the others, from the same permutation draws
    (the number and order of draws do not change, and every scenario but its
    ``course_order`` stays as it was), each permutation's rest rotated over
    ``sections - 1`` scenarios so that every later slot sees every other
    surface equally often: 6 and 6 of 12 with three sections, always.
    ``section_height`` holds one ``(lo, hi)`` band or ``None`` per surface
    index, drawn after every other draw of the randomisation, so a band
    changes no other number.
    """

    sections: int = 3  # must equal the course terrain's section count (preflight)
    shuffle: bool = True
    friction: tuple | None = (0.3, 1.2)  # sliding band: (lo, hi), or one pair per surface
    torsional: tuple | None = (0.005, 0.05)
    ramp_probability: float = 0.5  # share of scenarios with a ramp; 0 = never (no draws)
    ramp_angle: tuple[float, float] = (5.0, 15.0)  # deg
    ramp_run: tuple[float, float] = (0.3, 0.5)  # m per side
    ramp_at: tuple[float, float] = (1.0, 2.0)  # m from the start line to the foot
    ramp_offset: tuple[float, float] | None = None  # m into the tied section; None = nominal
    ramp_top: tuple[float, float] | None = None  # m of flat top; None = nominal (needs a plateau)
    bump_shift: bool = False  # shift and flip the bumpy mat per rollout
    bump_softness: tuple[float, float] | None = None  # mm of apex penetration beyond rigid; None = rigid
    keep_first: bool = False  # the shuffle keeps slot 0 on the nominal first section
    section_height: tuple | None = None  # m, one (lo, hi) or None per surface index; None = no draws

    def __post_init__(self) -> None:
        owner = "randomization course"
        if (isinstance(self.sections, bool) or not isinstance(self.sections, int)
                or self.sections < 1):
            msg = f"{owner} sections must be an integer >= 1, got {self.sections!r}"
            raise ValueError(msg)
        for name in ("shuffle", "bump_shift", "keep_first"):
            if not isinstance(getattr(self, name), bool):
                msg = f"{owner} {name} must be true or false, got {getattr(self, name)!r}"
                raise ValueError(msg)
        p = self.ramp_probability
        if (isinstance(p, bool) or not isinstance(p, int | float) or not math.isfinite(p)
                or not 0 <= p <= 1):
            msg = f"{owner} ramp_probability must be in [0, 1], got {p!r}"
            raise ValueError(msg)
        bands = {
            "friction": _surface_bands(owner, "friction", self.friction, 0.0, 3.0,
                                       self.sections, positive=True),
            "torsional": _surface_bands(owner, "torsional", self.torsional, 0.0, 1.0,
                                        self.sections),
            "ramp_angle": _band(owner, "ramp_angle", self.ramp_angle, 0.0, 30.0, optional=False),
            "ramp_run": _band(owner, "ramp_run", self.ramp_run, 0.05, 5.0, optional=False),
            "ramp_at": _band(owner, "ramp_at", self.ramp_at, COURSE_START_CLEAR_M, COURSE_END_M,
                             optional=False),
            "ramp_offset": _band(owner, "ramp_offset", self.ramp_offset, 0.0,
                                 SECTION_LENGTH_RANGE_M[1], optional=True),
            "ramp_top": _band(owner, "ramp_top", self.ramp_top, 0.0, MAX_RAMP_TOP_M,
                              optional=True),
            "bump_softness": _band(owner, "bump_softness", self.bump_softness, 0.0,
                                   MAX_BUMP_SOFTNESS_MM, optional=True),
            "section_height": _section_height_band(owner, self.section_height, self.sections),
        }
        top_high = 0.0 if bands["ramp_top"] is None else bands["ramp_top"][1]
        if bands["ramp_at"][1] + 2 * bands["ramp_run"][1] + top_high > COURSE_END_M:
            plateau = " + ramp_top HIGH" if bands["ramp_top"] is not None else ""
            got = f"{self.ramp_at!r} / {self.ramp_run!r}"
            got += f" / {self.ramp_top!r}" if bands["ramp_top"] is not None else ""
            msg = (f"{owner}: ramp_at HIGH + 2 x ramp_run HIGH{plateau} must stay within "
                   f"{COURSE_END_M:g} m of the start, got {got}")
            raise ValueError(msg)
        for name, band in bands.items():
            object.__setattr__(self, name, band)

    def to_dict(self) -> dict:
        """The eight pre-S4 keys always (a per-surface band as a list of
        pairs); the surface fields only when not at their defaults."""
        data = {
            "sections": self.sections, "shuffle": self.shuffle,
            "friction": _band_list(self.friction),
            "torsional": _band_list(self.torsional),
            "ramp_probability": self.ramp_probability,
            "ramp_angle": list(self.ramp_angle), "ramp_run": list(self.ramp_run),
            "ramp_at": list(self.ramp_at),
        }
        for field_ in fields(self):
            if field_.name not in _SURFACE_BLOCK_FIELDS:
                continue
            value = getattr(self, field_.name)
            if value == field_.default:
                continue
            if field_.name == "section_height":
                data[field_.name] = [None if pair is None else list(pair) for pair in value]
            else:
                data[field_.name] = value if isinstance(value, bool) else _band_list(value)
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "CourseRandomization":
        return cls(**data)


# The real course's block (surface_design.md 2.3, 3.1, 4.4, 4.6): one sliding
# band per surface in TERRAINS["lab"]'s order (cardboard, turf, bumpmat), one
# torsional band for all three, the 10 deg incline always on (8-12 deg,
# 0.45-0.55 m per side; the ramp_at band is drawn and ignored, since the lab
# course ties its ramp to the turf), the mat shifted and flipped, and squeezed
# by 0-1.5 mm, per rollout. Used by heldout's lab block (seed 2028) and by
# replay / report ``--random-course`` on ``lab`` (task S5).
LAB_COURSE_BLOCK = CourseRandomization(
    friction=((0.25, 0.50), (0.25, 0.60), (0.45, 1.00)),
    torsional=(0.005, 0.03),
    ramp_probability=1.0, ramp_angle=(8.0, 12.0), ramp_run=(0.45, 0.55),
    bump_shift=True, bump_softness=(0.0, 1.5),
)
# The race course's block (S14): the lab block's values on TERRAINS["race"]'s
# order (bumpmat, cardboard, turf), the mat always first (the user, 30 Oct), and
# the turf's firm top drawn at 6-14 mm (assumption: the user measured 14 mm
# unloaded, the 8 mm nominal is ours, and the S6a probe shows 2-3 mm stalls
# unhardened gaits); cardboard and mat stay nominal.
RACE_COURSE_BLOCK = CourseRandomization(
    friction=((0.45, 1.00), (0.25, 0.50), (0.25, 0.60)),
    torsional=(0.005, 0.03),
    ramp_probability=1.0, ramp_angle=(8.0, 12.0), ramp_run=(0.45, 0.55),
    bump_shift=True, bump_softness=(0.0, 1.5),
    keep_first=True, section_height=(None, None, (0.006, 0.014)),
)
# The block a random course of a course preset is drawn from (a preset
# without an entry uses the default block).
COURSE_BLOCKS: dict[str, CourseRandomization] = {
    "lab": LAB_COURSE_BLOCK, "race": RACE_COURSE_BLOCK,
}


def _count_band(
    owner: str, name: str, value: object, low: int, high: int,
) -> tuple[int, int] | None:
    """``value`` as a ``(lo, hi)`` tuple of whole numbers within
    ``[low, high]`` (``None`` allowed), else ``ValueError`` naming ``name``."""
    if value is None:
        return None
    try:
        lo, hi = value  # type: ignore[misc]
    except (TypeError, ValueError):
        msg = f"{owner} {name} must be a LOW HIGH pair of whole numbers, got {value!r}"
        raise ValueError(msg) from None
    if any(isinstance(v, bool) or not isinstance(v, numbers.Integral) for v in (lo, hi)) or not (
        low <= lo <= hi <= high
    ):
        msg = (f"{owner} {name} must be whole numbers with {low} <= LOW <= HIGH <= {high}, "
               f"got {value!r}")
        raise ValueError(msg)
    return (int(lo), int(hi))


@dataclass(frozen=True)
class SwitchRandomization:
    """Per-rollout realism of the foot switches (surface_design.md 6), the
    bands the ``switch_*`` fields of a ``Scenario`` are drawn from: a reading
    delay in control steps, a normal-force threshold in N, a mounting
    offset in m (``switch_gap``), a per-sample flip probability (with its
    seed, drawn with it) and a debounce in samples. Drawn after the course
    tail and only when a ``Randomization`` carries this block, each band
    only when set (``None`` = the field stays ideal), so every run without
    it keeps its stream. The defaults are the design's bands until the
    sensor is measured (FILL-Q9); a block needs a controller that reads
    the switches (``preflight``).
    """

    delay: tuple[int, int] | None = (0, 2)  # control steps, inclusive
    threshold: tuple[float, float] | None = (0.5, 3.0)  # N
    gap: tuple[float, float] | None = (0.0, 0.005)  # m proud of the brick's edge
    flip: tuple[float, float] | None = (0.0, 0.02)  # per-sample flip probability
    debounce: tuple[int, int] | None = (1, 2)  # samples, inclusive

    def __post_init__(self) -> None:
        owner = "randomization switches"
        bands = {
            "delay": _count_band(owner, "delay", self.delay, 0, MAX_SWITCH_DELAY_STEPS),
            "threshold": _band(owner, "threshold", self.threshold, 0.0, MAX_SWITCH_THRESHOLD_N,
                               optional=True),
            "gap": _band(owner, "gap", self.gap, 0.0, MAX_SWITCH_GAP_M, optional=True),
            "flip": _band(owner, "flip", self.flip, 0.0, MAX_SWITCH_FLIP, optional=True),
            "debounce": _count_band(owner, "debounce", self.debounce, 1, MAX_SWITCH_DEBOUNCE),
        }
        for name, band in bands.items():
            object.__setattr__(self, name, band)

    def to_dict(self) -> dict:
        return {field_.name: _band_list(getattr(self, field_.name)) for field_ in fields(self)}

    @classmethod
    def from_dict(cls, data: dict) -> "SwitchRandomization":
        return cls(**data)


@dataclass(frozen=True)
class Randomization:
    """Domain randomisation around the nominal (calibrated) conditions.

    Every generation draws ``samples`` scenarios, and every genome of that
    generation is rolled out under the same scenarios on every terrain and
    random-friction floor (common random numbers): no genome ranks higher
    just because it drew easier conditions. Champions are re-checked on a
    fixed set, the nominal conditions plus ``samples`` fixed draws, so a lucky
    generation cannot crown one either.

    Training scores of different generations are not comparable (other
    draws), so restarts and branch starting points use the fixed set too;
    ``best``/``best_ever`` in ``history.csv`` stay training-draw scores.
    The start phase shifts a CPG's or a clocked network's clock; networks
    without a clock (``neural-noclock``, ``neural-legs-noclock``,
    ``neural-legs-contact``) have none, so it does not apply there.

    ``course`` adds the course perturbations (section order, per-surface
    friction bands, a ramp) to every draw, after the six draws above
    (course_design.md 4.1); without it the stream is exactly the old one.
    ``validation_samples`` sizes the fixed validation set (``None`` =
    ``samples``, as before). ``switches`` adds the foot-switch draws
    (surface_design.md 6) after the course tail, and is written to
    config.json only when set.
    """

    samples: int = 3
    friction: float = 0.2  # +- fraction of the terrain friction
    servo_strength: float = 0.15  # +- fraction of servo gains and torque limit
    delay: float = 0.03  # s of extra latency, drawn from [0, delay]
    payload: float = 0.2  # kg of extra mass on the core, drawn from [0, payload]
    start_phase: bool = True  # start the gait anywhere in its cycle
    bump_seeds: int = 3  # rugged terrains use one of this many bump layouts
    course: CourseRandomization | None = None  # None = no course draws (every old config)
    validation_samples: int | None = None  # fixed validation draws; None = samples
    switches: SwitchRandomization | None = None  # None = ideal foot switches (every old config)

    def __post_init__(self) -> None:
        if not isinstance(self.samples, int) or not 1 <= self.samples <= 50:
            msg = f"randomization samples must be in [1, 50], got {self.samples!r}"
            raise ValueError(msg)
        for name, high in (("friction", 0.9), ("servo_strength", 0.9), ("delay", 1.0),
                           ("payload", 5.0)):
            value = getattr(self, name)
            if not (isinstance(value, int | float) and math.isfinite(value) and 0 <= value <= high):
                msg = f"randomization {name} must be in [0, {high:g}], got {value!r}"
                raise ValueError(msg)
        if not isinstance(self.bump_seeds, int) or self.bump_seeds < 1:
            msg = f"randomization bump_seeds must be >= 1, got {self.bump_seeds!r}"
            raise ValueError(msg)
        if isinstance(self.course, dict):  # config.json
            object.__setattr__(self, "course", CourseRandomization.from_dict(self.course))
        if self.course is not None and not isinstance(self.course, CourseRandomization):
            msg = f"randomization course must be a course block or null, got {self.course!r}"
            raise ValueError(msg)
        if self.validation_samples is not None and (
            isinstance(self.validation_samples, bool)
            or not isinstance(self.validation_samples, int)
            or not 1 <= self.validation_samples <= 50
        ):
            msg = (f"randomization validation_samples must be in [1, 50], "
                   f"got {self.validation_samples!r}")
            raise ValueError(msg)
        if isinstance(self.switches, dict):  # config.json
            object.__setattr__(self, "switches", SwitchRandomization.from_dict(self.switches))
        if self.switches is not None and not isinstance(self.switches, SwitchRandomization):
            msg = f"randomization switches must be a switch block or null, got {self.switches!r}"
            raise ValueError(msg)

    def draw(self, rng: np.random.Generator, count: int) -> tuple[Scenario, ...]:
        """``count`` scenarios from ``rng``: the six old-style draws per
        scenario first (the pre-course stream, verbatim), then the course
        draws of course_design.md 4.1 when ``course`` is set, then the
        foot-switch draws of surface_design.md 6 when ``switches`` is set,
        then the section heights of S14 when the course block has a band.
        The number of draws depends on the configuration only, never on
        the outcomes."""
        scenarios = tuple(
            Scenario(
                friction_scale=float(1 + rng.uniform(-self.friction, self.friction)),
                servo_scale=float(1 + rng.uniform(-self.servo_strength, self.servo_strength)),
                extra_delay=float(rng.uniform(0, self.delay)),
                extra_payload=float(rng.uniform(0, self.payload)),
                phase=float(rng.uniform(0, 1)) if self.start_phase else 0.0,
                bump_seed=int(rng.integers(self.bump_seeds)),
            )
            for _ in range(count)
        )
        if self.course is not None:
            scenarios = self._draw_course(rng, scenarios)
        if self.switches is not None:
            scenarios = self._draw_switches(rng, scenarios)
        if self.course is not None and self.course.section_height is not None:
            scenarios = self._draw_section_heights(rng, scenarios)
        return scenarios

    def _draw_course(
        self, rng: np.random.Generator, scenarios: tuple[Scenario, ...],
    ) -> tuple[Scenario, ...]:
        course = self.course
        n = course.sections
        # Systematic ramp sampling: one phase per call, then scenario i gets
        # a ramp when (u + i / K) mod 1 < p, so a draw of K scenarios holds
        # exactly floor(K p) or ceil(K p) ramps.
        u_ramp = float(rng.uniform()) if course.ramp_probability > 0 else 0.0
        base: tuple[int, ...] = tuple(range(n))
        rest: tuple[int, ...] = ()  # keep_first: what follows slot 0, rotated over n - 1 scenarios
        drawn = []
        for i, scenario in enumerate(scenarios):
            fields: dict = {}
            if course.shuffle:
                if i % n == 0:  # one permutation per n scenarios, rotated in between
                    base = tuple(int(k) for k in rng.permutation(n))
                if course.keep_first:
                    if n > 1 and i % (n - 1) == 0:
                        rest = tuple(k for k in base if k != 0)
                    fields["course_order"] = (
                        0, *(rest[(k + i) % (n - 1)] for k in range(n - 1)),
                    )
                else:
                    fields["course_order"] = tuple(base[(k + i % n) % n] for k in range(n))
            if course.friction is not None:
                fields["course_friction"] = tuple(
                    float(v) for v in _draw_band(rng, course.friction, n)
                )
            if course.torsional is not None:
                fields["course_torsional"] = tuple(
                    float(v) for v in _draw_band(rng, course.torsional, n)
                )
            if course.ramp_probability > 0:  # the three draws are made whether or not it is on
                angle = float(rng.uniform(*course.ramp_angle))
                run = float(rng.uniform(*course.ramp_run))
                at = float(rng.uniform(*course.ramp_at))
                on = ((u_ramp + i / len(scenarios)) % 1.0) < course.ramp_probability
                fields.update(ramp_angle_deg=angle if on else 0.0, ramp_run=run, ramp_at=at)
            # Steps 12-15 (surface_design.md 3.2, 4.4, 4.6), in field order,
            # each only when configured; the offset and top draws are made
            # whether or not the ramp is on, like run and foot.
            if course.ramp_offset is not None:
                fields["ramp_offset"] = float(rng.uniform(*course.ramp_offset))
            if course.ramp_top is not None:
                fields["ramp_top"] = float(rng.uniform(*course.ramp_top))
            if course.bump_shift:
                u, v = (float(x) for x in rng.uniform(0, 1, 2))
                fields["bump_shift"] = (u, v, int(rng.integers(2)))
            if course.bump_softness is not None:
                fields["bump_softness"] = float(rng.uniform(*course.bump_softness))
            drawn.append(replace(scenario, **fields))
        return tuple(drawn)

    def _draw_section_heights(
        self, rng: np.random.Generator, scenarios: tuple[Scenario, ...],
    ) -> tuple[Scenario, ...]:
        """The height tail (S14): per scenario, one draw per surface with a
        band, in surface order; the other surfaces stay ``None`` (nominal)."""
        bands = self.course.section_height
        return tuple(
            replace(scenario, section_heights=tuple(
                None if band is None else float(rng.uniform(*band)) for band in bands
            ))
            for scenario in scenarios
        )

    def _draw_switches(
        self, rng: np.random.Generator, scenarios: tuple[Scenario, ...],
    ) -> tuple[Scenario, ...]:
        """The switch tail (surface_design.md 6): per scenario, in field
        order, each band only when set; whole numbers from inclusive bands;
        the seed of the flips drawn right after the flip rate, whatever it
        came out as."""
        block = self.switches
        drawn = []
        for scenario in scenarios:
            fields: dict = {}
            if block.delay is not None:
                fields["switch_delay_steps"] = int(rng.integers(block.delay[0], block.delay[1] + 1))
            if block.threshold is not None:
                fields["switch_threshold"] = float(rng.uniform(*block.threshold))
            if block.gap is not None:
                fields["switch_gap"] = float(rng.uniform(*block.gap))
            if block.flip is not None:
                fields["switch_flip"] = float(rng.uniform(*block.flip))
                fields["switch_seed"] = int(rng.integers(2**32))
            if block.debounce is not None:
                fields["switch_debounce"] = int(
                    rng.integers(block.debounce[0], block.debounce[1] + 1),
                )
            drawn.append(replace(scenario, **fields))
        return tuple(drawn)

    def to_dict(self) -> dict:
        """The nine pre-S9 keys always; ``switches`` only when set."""
        data = {
            "samples": self.samples, "friction": self.friction,
            "servo_strength": self.servo_strength, "delay": self.delay,
            "payload": self.payload, "start_phase": self.start_phase,
            "bump_seeds": self.bump_seeds,
            "course": None if self.course is None else self.course.to_dict(),
            "validation_samples": self.validation_samples,
        }
        if self.switches is not None:
            data["switches"] = self.switches.to_dict()
        return data


def _draw_band(rng: np.random.Generator, band: tuple, n: int) -> np.ndarray:
    """``n`` values of a band: ``uniform(lo, hi, n)`` for one ``(lo, hi)``, or
    one vectorised ``uniform(lows, highs)`` for the per-surface form (the
    same n draws, and the same floats when the pairs are equal)."""
    if isinstance(band[0], tuple):
        return rng.uniform([low for low, _ in band], [high for _, high in band])
    return rng.uniform(*band, n)


def random_course(seed: int, block: CourseRandomization | None = None) -> Scenario:
    """A fixed random course (section order, frictions, maybe a ramp) under
    otherwise nominal conditions, for replay / report ``--random-course``:
    ``block`` (the default course block when ``None``; a course preset's
    own is ``COURSE_BLOCKS[name]``, surface_design.md 5.3) drawn once from
    its own generator. The default block's draw is what it always was."""
    randomization = Randomization(
        friction=0, servo_strength=0, delay=0, payload=0, start_phase=False, bump_seeds=1,
        course=CourseRandomization() if block is None else block,
    )
    scenario = randomization.draw(np.random.default_rng([seed, 3]), 1)[0]
    return replace(scenario, bump_seed=None)


def on_own_sections(scenario: Scenario, terrain: Terrain) -> Scenario:
    """A scenario drawn on a course preset's section order (a ``random_course``
    of ``COURSE_BLOCKS``, a held-out block), as the same physical course on
    ``terrain``, the run's own version of that preset, whose order
    ``--course-order`` may have changed. Section order and per-surface values
    are indices, so they move by section name: the same surface in the same
    slot with the same numbers. The scenario itself comes back when there is
    nothing to move (a plain floor, the preset's own order, no surface named).

    Raises
    ------
    ValueError
        ``terrain`` is a preset with its own block by surface but holds other
        surfaces: the bands have nowhere right to land. (The generic course's
        block is one band for all, so other surfaces keep its index-wise draw.)
    """
    preset = TERRAINS.get(terrain.name)
    if preset is None or not (terrain.is_course and preset.is_course) or not (
        scenario.course_order or scenario.course_friction or scenario.course_torsional
        or scenario.section_heights
    ):
        return scenario
    drawn = [section.name for section in preset.sections]
    own = [section.name for section in terrain.sections]
    if own == drawn:
        return scenario
    if sorted(own) != sorted(drawn):
        if terrain.name not in COURSE_BLOCKS:
            return scenario
        msg = (f"terrain {terrain.name!r}: its random courses are drawn per surface of the "
               f"preset ({', '.join(drawn)}), but this course has {', '.join(own)}: the bands "
               f"would land on the wrong surfaces")
        raise ValueError(msg)
    source = [drawn.index(name) for name in own]
    return replace(
        scenario,
        course_order=tuple(own.index(drawn[index]) for index in scenario.course_order),
        course_friction=tuple(scenario.course_friction[i] for i in source)
        if scenario.course_friction else (),
        course_torsional=tuple(scenario.course_torsional[i] for i in source)
        if scenario.course_torsional else (),
        section_heights=tuple(scenario.section_heights[i] for i in source)
        if scenario.section_heights else scenario.section_heights,
    )


MAX_POPSIZE_FACTOR = 8  # restarts double the population up to this factor
STALL_TOLERANCE = 0.01  # m: smaller gains do not count as progress for restarts
DEFAULT_STALL_GENERATIONS = 30  # restart trigger when running until stopped


@dataclass(frozen=True)
class EvolutionConfig:
    """CMA-ES settings.

    ``generations=None`` runs until stopped with Ctrl-C.

    ``stall_generations`` switches on restarts (IPOP-CMA-ES, Auger & Hansen
    2005): when the current CMA-ES instance has not improved its best fitness
    by ``STALL_TOLERANCE`` for that many generations, or CMA-ES reports
    convergence, a new instance starts from a random genome with twice the
    population (at most ``MAX_POPSIZE_FACTOR`` x ``popsize``). The overall
    champion is kept across restarts. Without it, a run ends early when CMA-ES
    converges. With randomised friction or conditions, "improved" means the
    validated score of the generation's best gait, not its training score.

    ``friction_range`` switches on friction randomisation: every generation
    draws ``friction_samples`` sliding-friction values from the range and each
    genome gets one extra flat-floor rollout per value. The draws are shared
    by the whole generation so the ranking inside it stays fair.
    """

    generations: int | None = 100
    popsize: int = 24
    sigma0: float = 0.25
    seed: int = 42
    workers: int = 1
    friction_range: tuple[float, float] | None = None
    friction_samples: int = 2
    stall_generations: int | None = None
    randomization: Randomization | None = None
    start: str = "prior"  # "tripod": a clocked network starts walking like the CPG prior
    cma_diagonal: bool = False  # sep-CMA-ES: adapt one scale per gene (for many genes)

    def __post_init__(self) -> None:
        if (
            (self.generations is not None and self.generations < 1)
            or self.popsize < 2
            or self.workers < 1
        ):
            msg = "Need generations >= 1, popsize >= 2 and workers >= 1"
            raise ValueError(msg)
        if self.stall_generations is not None and self.stall_generations < 5:
            msg = f"stall_generations must be >= 5, got {self.stall_generations}"
            raise ValueError(msg)
        if self.start not in ("prior", "tripod"):
            msg = f"start must be 'prior' or 'tripod', got {self.start!r}"
            raise ValueError(msg)
        if not isinstance(self.cma_diagonal, bool):
            msg = f"cma_diagonal must be true or false, got {self.cma_diagonal!r}"
            raise ValueError(msg)
        if self.generations is None and self.stall_generations is None:
            msg = "Running until stopped needs restarts: set stall_generations"
            raise ValueError(msg)
        if not isinstance(self.seed, int) or isinstance(self.seed, bool) or not (
            1 <= self.seed < 2**32
        ):
            msg = (
                "seed must be between 1 and 2**32 - 1 "
                f"(pycma treats 0 as 'pick a random seed'), got {self.seed}"
            )
            raise ValueError(msg)
        if not math.isfinite(self.sigma0) or self.sigma0 <= 0:
            msg = f"sigma0 must be a positive finite number, got {self.sigma0}"
            raise ValueError(msg)
        if self.friction_range is not None:
            low, high = self.friction_range
            if not (math.isfinite(low) and math.isfinite(high) and 0 < low <= high):
                msg = f"friction range must satisfy 0 < LOW <= HIGH, got {low} {high}"
                raise ValueError(msg)
            if self.friction_samples < 1:
                msg = f"friction_samples must be >= 1, got {self.friction_samples}"
                raise ValueError(msg)

    def to_dict(self) -> dict:
        return {
            "generations": self.generations,
            "popsize": self.popsize,
            "sigma0": self.sigma0,
            "seed": self.seed,
            "workers": self.workers,
            "friction_range": self.friction_range,
            "friction_samples": self.friction_samples,
            "stall_generations": self.stall_generations,
            "randomization": None if self.randomization is None else self.randomization.to_dict(),
            "start": self.start,
            "cma_diagonal": self.cma_diagonal,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "EvolutionConfig":
        fields = dict(data)
        if fields.get("friction_range") is not None:
            fields["friction_range"] = tuple(fields["friction_range"])
        if fields.get("randomization") is not None:
            fields["randomization"] = Randomization(**fields["randomization"])
        return cls(**fields)


HISTORY_COLUMNS = (
    "generation",
    "evaluations",
    "best",
    "mean",
    "median",
    "worst",
    "std",
    "best_ever",
    "champion",
    "sigma",
    "restart",
    "popsize",
    "best_forward",
    "best_lateral",
    "best_yaw",
    "seconds",
)


def _mean_over_terrains(result: dict, key: str) -> float:
    return float(np.mean([r[key] for r in result["terrains"].values()]))


STALE_OUTPUTS = ("best.json", "history.csv", "fitness.png", "checkpoint.pkl")
# Modular networks without tripod timing built in (no tripod start for them).
_FREE_TIMING = tuple(kind for kind, variant in MODULAR_CONTROLLERS.items()
                     if variant.clock != "tripod" or variant.leaky)
# The controllers that read the foot switches (a switch randomisation needs one).
_SWITCH_CONTROLLERS = tuple(kind for kind, variant in MODULAR_CONTROLLERS.items()
                            if variant.contacts)
CHECKPOINT = "checkpoint.pkl"


def preflight(spec: EvalSpec, config: EvolutionConfig) -> None:
    """Fail before anything is written if the run cannot work.

    Raises
    ------
    ValueError
        If there is nothing to walk on, the morphology's hinge rotations
        leave a joint unable to do its job, a switch randomisation block has
        no controller that reads the foot switches, a course randomisation
        block has no course terrain (or one with another section count) to
        act on, its surface bands do not fit the course
        (``_check_block_on_course``), or a course terrain of the spec cannot
        be built.
    """
    if not spec.terrains and config.friction_range is None:
        msg = "Give at least one terrain or a friction range"
        raise ValueError(msg)
    if config.start == "tripod" and spec.controller in ("neural-noclock", *_FREE_TIMING):
        msg = ("a tripod start needs a tripod clock; use --controller neural or neural-legs "
               f"({spec.controller} starts standing and finds its own timing)")
        raise ValueError(msg)
    switches = None if config.randomization is None else config.randomization.switches
    if switches is not None and spec.controller not in _SWITCH_CONTROLLERS:
        msg = (f"randomization switches needs a controller that reads the foot switches "
               f"({', '.join(_SWITCH_CONTROLLERS)}); {spec.controller} reads none, so the "
               f"draws would change nothing")
        raise ValueError(msg)
    courses = [terrain for terrain in spec.terrains if terrain.is_course]
    block = None if config.randomization is None else config.randomization.course
    if block is not None:
        if not courses:
            msg = (f"--randomize-course needs --terrains course (a course terrain with "
                   f"{block.sections} sections) to act on")
            raise ValueError(msg)
        for terrain in courses:
            if len(terrain.sections) != block.sections:
                msg = (f"randomization course sections ({block.sections}) must equal the "
                       f"sections of terrain {terrain.name!r} ({len(terrain.sections)}); "
                       f"--randomize-course needs --terrains course with {block.sections} sections")
                raise ValueError(msg)
            _check_block_on_course(block, terrain)
    HexapodSim(spec.morphology, config=spec.sim)
    for terrain in courses:  # a bad course fails here, before config.json exists
        HexapodSim(spec.morphology, terrain, spec.sim)


def _check_block_on_course(block: CourseRandomization, terrain: Terrain) -> None:
    """The surface bands of a course block against the course they act on
    (surface_design.md 3.2, 4.4, 4.6): ``Terrain`` checks its nominal values,
    this the band maxima.

    Raises
    ------
    ValueError
        A ``ramp_top`` band without a nominal plateau (the plateau box is
        built only then); ``bump_shift`` / ``bump_softness`` on a course
        without a bumpy mat section; a ``ramp_offset`` band on a course whose
        ramp is not tied to a section, or past the section length; a ramp
        that, at the band maxima, leaves the course: from the last slot for
        a tied ramp (every section order is drawn), from ``ramp_at`` HIGH
        for an absolute one; a shuffle that would start the robot on a tied
        ramp where the course forbids it (S14: a start offset without
        ``keep_first``, or ``keep_first`` holding the ramp's section in slot
        0); a ``section_height`` band that sinks a mat's slab below z = 0.
    """
    owner = f"randomization course on terrain {terrain.name!r}"
    if block.ramp_top is not None and terrain.ramp_top <= 0:
        msg = (f"{owner}: a ramp_top band needs a nominal plateau, since the ramp_top box is "
               f"built only then (--ramp-top M)")
        raise ValueError(msg)
    if (block.bump_shift or block.bump_softness is not None) and not any(
        section.bumps for section in terrain.sections
    ):
        given = " / ".join(flag for flag, on in (
            ("--bump-shift", block.bump_shift),
            ("--bump-softness", block.bump_softness is not None),
        ) if on)
        msg = (f"{owner}: {given} needs a course with a bumpy mat section (bumps set); "
               f"{terrain.name!r} has none")
        raise ValueError(msg)
    if block.ramp_offset is not None:
        if not terrain.ramp_in:
            msg = (f"{owner}: a ramp_offset band needs a ramp tied to a section (--ramp-in); "
                   f"{terrain.name!r} places its ramp at an absolute foot (--ramp)")
            raise ValueError(msg)
        if block.ramp_offset[1] > terrain.section_length:
            msg = (f"{owner}: ramp_offset HIGH ({block.ramp_offset[1]:g} m) exceeds the section "
                   f"length ({terrain.section_length:g} m)")
            raise ValueError(msg)
    if block.shuffle and terrain.ramp_in:
        ramp_first = terrain.sections[0].name == terrain.ramp_in
        if block.keep_first and ramp_first:
            msg = (f"{owner}: keep_first holds {terrain.ramp_in!r}, the ramp's section, in slot 0, "
                   f"so every rollout would start on the ramp")
            raise ValueError(msg)
        ramps = block.ramp_probability > 0 or terrain.ramp_angle_deg != 0
        if terrain.start_offset > 0 and not block.keep_first and ramps:
            msg = (f"{owner}: the shuffle would draw {terrain.ramp_in!r}, the ramp's section, "
                   f"into slot 0 under the robot (start_offset {terrain.start_offset:g} m): "
                   f"add --course-keep-first (the first section stays where it is) or "
                   f"--no-course-shuffle")
            raise ValueError(msg)
    for section, band in zip(terrain.sections, block.section_height or (), strict=False):
        if band is not None and section.bumps:
            thickness = BUMP_PATTERNS[section.bumps].strip_thickness
            if band[0] < thickness:
                msg = (f"{owner}: the section_height band of {section.name!r} must stay at or "
                       f"above its strip_thickness ({thickness:g} m), got {band[0]:g}")
                raise ValueError(msg)
    drawn = block.ramp_probability > 0  # else the nominal ramp is what every rollout gets
    run_high = block.ramp_run[1] if drawn else terrain.ramp_run
    top_high = terrain.ramp_top if block.ramp_top is None else block.ramp_top[1]
    if terrain.ramp_in:
        offset_high = terrain.ramp_offset if block.ramp_offset is None else block.ramp_offset[1]
        foot_high = (len(terrain.sections) - 1) * terrain.section_length + offset_high
        where = f"foot at {foot_high:g} m when {terrain.ramp_in!r} is drawn into the last slot"
    else:
        foot_high = block.ramp_at[1] if drawn else terrain.ramp_at
        where = f"foot at {foot_high:g} m"
    # A tied foot counts from slot 0's start, as this limit does; an absolute
    # one from the start line, on a course that ends a start offset earlier.
    end = COURSE_END_M if terrain.ramp_in else COURSE_END_M - terrain.start_offset
    if foot_high + 2 * run_high + top_high > end:
        plateau = f" + {top_high:g} m top" if top_high else ""
        msg = (f"{owner}: the ramp at the band maxima ({where}, 2 x {run_high:g} m{plateau}) "
               f"must stay within {end:g} m of the start")
        raise ValueError(msg)


@dataclass
class RunState:
    """Everything a run needs to continue after a stop.

    Pickled to ``checkpoint.pkl`` after every generation, at the point where
    the generation has been evaluated but CMA-ES has not yet been told.
    """

    es: cma.CMAEvolutionStrategy
    popsize: int
    friction_rng: np.random.Generator
    restart_rng: np.random.Generator
    asked: list[np.ndarray] = field(default_factory=list)
    fitnesses: list[float] = field(default_factory=list)
    generation: int = 0
    evaluations: int = 0
    restarts: int = 0
    instance_best: float = -np.inf
    instance_best_generation: int = 0
    best: dict = field(default_factory=lambda: {"fitness": -np.inf})
    champion: dict | None = None
    final_generation: list[tuple[float, np.ndarray]] = field(default_factory=list)
    history: list[dict] = field(default_factory=list)
    session: int = 1
    elapsed: float = 0.0


def _new_cma(
    x0: np.ndarray, sigma0: float, popsize: int, seed: int, *, diagonal: bool = False,
) -> cma.CMAEvolutionStrategy:
    options = {"popsize": popsize, "seed": seed, "bounds": [-1.0, 1.0], "verbose": -9}
    if diagonal:
        options["CMA_diagonal"] = True  # sep-CMA-ES for the whole run
    return cma.CMAEvolutionStrategy(x0, sigma0, options)


def _write_atomic(path: Path, payload: bytes) -> None:
    """Replace ``path`` in one step, so readers never see a half-written file."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(payload)
    os.replace(tmp, path)


def evolve(
    spec: EvalSpec,
    config: EvolutionConfig,
    run_dir: Path,
    *,
    start_genome: np.ndarray | None = None,
    lineage: dict | None = None,
) -> dict:
    """Run CMA-ES and return the champion record written to ``best.json``.

    CMA-ES starts at ``start_genome`` (default: the tripod prior). ``lineage``
    is stored in ``config.json`` as ``branched_from``.

    ``history.csv``, ``best.json`` (best gait so far) and ``checkpoint.pkl``
    are updated after every generation, so a run can be watched with
    ``hexapod.replay`` while it goes and continued with ``resume``. On Ctrl-C
    the best gait found so far is still validated and saved, with
    ``interrupted`` set in the record.
    """
    preflight(spec, config)
    run_dir.mkdir(parents=True, exist_ok=True)
    # A re-used directory must not keep the previous run's results around if
    # this run dies early.
    stale = [run_dir / name for name in STALE_OUTPUTS]
    stale += [*run_dir.glob("*.mp4"), *run_dir.glob("database-*.db")]
    for path in stale:
        path.unlink(missing_ok=True)
    saved = {"spec": spec.to_dict(), "evolution": config.to_dict()}
    if lineage is not None:
        saved["branched_from"] = lineage
    (run_dir / "config.json").write_text(json.dumps(saved, indent=2))
    with (run_dir / "history.csv").open("w", newline="") as handle:
        csv.DictWriter(handle, fieldnames=HISTORY_COLUMNS).writeheader()

    encoding = encoding_for(spec.controller, spec.symmetry)
    if start_genome is not None:
        start = np.clip(start_genome, -1.0, 1.0)
    elif config.start == "tripod" and hasattr(encoding, "tripod_prior"):
        start = encoding.tripod_prior()
    else:
        start = encoding.prior()  # for the CPG this already is the tripod gait
    if start.shape != (encoding.size,):
        msg = f"start genome has {start.size} genes, the {spec.symmetry} encoding needs {encoding.size}"
        raise ValueError(msg)
    state = RunState(
        es=_new_cma(start, config.sigma0, config.popsize, config.seed,
                    diagonal=config.cma_diagonal),
        popsize=config.popsize,
        friction_rng=np.random.default_rng(config.seed),
        restart_rng=np.random.default_rng([config.seed, 1]),
    )
    try:
        return _run(spec, config, run_dir, state, resumed=False)
    except KeyboardInterrupt:
        if not (run_dir / CHECKPOINT).exists():
            # Stopped before the first generation finished: nothing worth
            # keeping, so leave the directory as if the run never started.
            for name in ("config.json", "history.csv", "database.db"):
                (run_dir / name).unlink(missing_ok=True)
        raise


KEEP = "keep"  # resume(): keep the run's own generation target


def _useful_workers(workers: int, config: EvolutionConfig) -> int:
    """More workers than genomes per generation would only sit idle."""
    largest = config.popsize * (MAX_POPSIZE_FACTOR if config.stall_generations else 1)
    return max(1, min(workers, largest))


def _rekey_solution_archives(es: cma.CMAEvolutionStrategy) -> None:
    """Rebuild pycma's solution archives after unpickling in a new process.

    pycma finds the genotype behind each solution it handed out through
    ``SolutionDict`` archives keyed by ``hash(x.tobytes())``. Python salts
    bytes hashes per process, so in a resumed process every lookup would miss
    and CMA-ES would continue from slightly different genotypes. The archives
    keep the original arrays, so the keys can be recomputed.
    """
    for archive in vars(es).values():
        if not isinstance(archive, SolutionDict):
            continue
        unhashed = archive._unhashed_keys  # noqa: SLF001
        new_key = {old: archive.key(x) for old, x in unhashed.items()}
        archive.data = {new_key.get(k, k): v for k, v in archive.data.items()}
        archive.data_with_same_key = {
            new_key.get(k, k): v for k, v in archive.data_with_same_key.items()
        }
        archive._unhashed_keys = {new_key[k]: x for k, x in unhashed.items()}  # noqa: SLF001


def _restore_global_rng(es: cma.CMAEvolutionStrategy) -> None:
    """Hand pycma back the global numpy RNG with the state it was saved in.

    pycma samples with ``np.random.randn`` (the global RNG, seeded by its
    ``seed`` option). Pickling turns that into a private copy, but from 300
    genes up pycma's step-size rule (TPA) also draws from the global RNG
    directly, so after a resume the two streams no longer interleave as in
    an uninterrupted run. Making the copy global again restores that.
    """
    rng = getattr(es.sm.randn, "__self__", None)
    if isinstance(rng, np.random.RandomState) and rng is not np.random.mtrand._rand:  # noqa: SLF001
        np.random.set_state(rng.get_state())  # noqa: NPY002 - pycma's own RNG
        es.sm.randn = es.opts["randn"] = np.random.randn  # noqa: NPY002


def resume(
    run_dir: Path,
    *,
    generations: int | None | str = KEEP,
    workers: int | None = None,
) -> dict:
    """Continue a stopped (or finished) run from its last checkpoint.

    ``generations`` is the new total generation target (``None`` = until
    stopped); by default the run's own target is kept.

    Raises
    ------
    ValueError
        If there is no checkpoint, or the target is already reached.
    """
    checkpoint = run_dir / CHECKPOINT
    if not checkpoint.exists():
        msg = f"{checkpoint} not found - nothing to resume in {run_dir}"
        raise ValueError(msg)
    saved = json.loads((run_dir / "config.json").read_text())
    spec = EvalSpec.from_dict(saved["spec"])
    config = EvolutionConfig.from_dict(saved["evolution"])
    changes: dict = {}
    if generations != KEEP:
        changes["generations"] = generations
        if generations is None and config.stall_generations is None:
            changes["stall_generations"] = DEFAULT_STALL_GENERATIONS
    config = replace(config, **changes)
    if workers is not None:
        config = replace(config, workers=_useful_workers(workers, config))

    state: RunState = pickle.loads(checkpoint.read_bytes())  # noqa: S301 - our own file
    _rekey_solution_archives(state.es)
    _restore_global_rng(state.es)
    if config.generations is not None and state.generation + 1 >= config.generations:
        msg = (
            f"{run_dir} already has {state.generation + 1} generations; pass a "
            "larger generation target or run until stopped"
        )
        raise ValueError(msg)
    preflight(spec, config)
    saved["evolution"] = config.to_dict()
    (run_dir / "config.json").write_text(json.dumps(saved, indent=2))
    state.session += 1
    return _run(spec, config, run_dir, state, resumed=True)


def _run(  # noqa: C901, PLR0915 - the generation loop keeps its state in closures
    spec: EvalSpec,
    config: EvolutionConfig,
    run_dir: Path,
    state: RunState,
    *,
    resumed: bool,
) -> dict:
    encoding = encoding_for(spec.controller, spec.symmetry)
    pool = EvaluationPool(spec, config.workers)
    # history.csv is a view of the checkpoint: rebuilt here, so a run killed
    # between writing a row and saving the checkpoint leaves no duplicates.
    _write_history(run_dir, state.history)
    history_file = (run_dir / "history.csv").open("a", newline="")
    history_writer = csv.DictWriter(history_file, fieldnames=HISTORY_COLUMNS)
    session_start = time.perf_counter()
    elapsed_before = state.elapsed

    def draw_frictions() -> tuple[float, ...]:
        if config.friction_range is None:
            return ()
        low, high = config.friction_range
        draws = state.friction_rng.uniform(low, high, config.friction_samples)
        return tuple(float(f) for f in draws)

    def draw_scenarios() -> tuple[Scenario, ...]:
        if config.randomization is None:
            return ()
        return config.randomization.draw(state.friction_rng, config.randomization.samples)

    def ask() -> list[Individual]:
        state.asked = list(state.es.ask())
        state.fitnesses = []
        return [_individual(slot, genome) for slot, genome in enumerate(state.asked)]

    def update_champion(genome: np.ndarray, training_result: dict) -> tuple[bool, float]:
        """Keep best.json on the best gait so far, scored on the fixed
        validation set (the training set itself unless conditions are
        random). Returns whether it is a new champion, and its score."""
        result = training_result
        if _randomised(config):
            result = pool.evaluate(
                [genome], validation_frictions(config), validation_scenarios(config),
            )[0]
        if state.champion is not None and result["fitness"] <= state.champion["fitness"]:
            return False, result["fitness"]
        state.champion = _champion_record(
            spec, config, encoding, genome, result, f"generation {state.generation}",
            {f"generation {state.generation}": result["fitness"]}, state.best,
        )
        _write_champion(run_dir, state, in_progress=True)
        return True, result["fitness"]

    def evaluate(population: Population) -> Population:
        todo = sorted(population.unevaluated, key=lambda ind: ind.tags["slot"])
        frictions = draw_frictions()
        results = pool.evaluate(
            [state.asked[ind.tags["slot"]] for ind in todo], frictions, draw_scenarios(),
        )
        for ind, result in zip(todo, results, strict=True):
            ind.fitness = result["fitness"]
            ind.tags = {
                "forward": _mean_over_terrains(result, "forward"),
                "lateral": _mean_over_terrains(result, "lateral"),
                "yaw": _mean_over_terrains(result, "yaw"),
                "restart": state.restarts,
            }

        fitnesses = np.array([r["fitness"] for r in results])
        state.fitnesses = [float(f) for f in fitnesses]
        top = int(np.argmax(fitnesses))
        top_genome = state.asked[todo[top].tags["slot"]]
        if fitnesses[top] > state.best["fitness"]:
            state.best = {
                "fitness": float(fitnesses[top]),
                "genome": top_genome.tolist(),
                "generation": state.generation,
                "result": results[top],
            }
        state.final_generation = [
            (float(f), state.asked[ind.tags["slot"]])
            for f, ind in zip(fitnesses, todo, strict=True)
        ]
        state.evaluations += len(todo)
        new_champion, score = update_champion(top_genome, results[top])
        # Progress for the restart trigger: with random conditions only the
        # validated score compares across generations.
        if score > state.instance_best + STALL_TOLERANCE:
            state.instance_best = float(score)
            state.instance_best_generation = state.generation

        seconds = elapsed_before + time.perf_counter() - session_start
        row = {
            "generation": state.generation,
            "evaluations": state.evaluations,
            "best": float(fitnesses[top]),
            "mean": float(fitnesses.mean()),
            "median": float(np.median(fitnesses)),
            "worst": float(fitnesses.min()),
            "std": float(fitnesses.std()),
            "best_ever": state.best["fitness"],
            "champion": state.champion["fitness"],
            "sigma": float(state.es.sigma),
            "restart": state.restarts,
            "popsize": state.popsize,
            "best_forward": _mean_over_terrains(results[top], "forward"),
            "best_lateral": _mean_over_terrains(results[top], "lateral"),
            "best_yaw": _mean_over_terrains(results[top], "yaw"),
            "seconds": seconds,
        }
        state.history.append(row)
        state.elapsed = seconds
        _save_checkpoint(run_dir, state)  # the generation is complete from here on
        history_writer.writerow(row)
        history_file.flush()
        print(
            f"gen {row['generation']:5d}  best {row['best']:+.3f}  "
            f"mean {row['mean']:+.3f}  champion {row['champion']:+.3f}  "
            f"sigma {row['sigma']:.3f}  restart {state.restarts} pop {state.popsize}  "
            f"[{row['seconds']:.0f} s]" + ("  * new champion" if new_champion else ""),
            flush=True,
        )
        if state.generation % 10 == 0:
            _plot_history(state.history, run_dir / "fitness.png")
        return population

    def restart_due() -> str | None:
        if config.stall_generations is None:
            return None
        if state.es.stop():
            return "CMA-ES converged"
        stalled = state.generation - state.instance_best_generation
        if stalled >= config.stall_generations:
            return f"no {STALL_TOLERANCE * 100:g} cm gain in {stalled} generations"
        return None

    def restart(reason: str) -> None:
        state.restarts += 1
        state.popsize = min(
            config.popsize * 2**state.restarts, config.popsize * MAX_POPSIZE_FACTOR,
        )
        start = state.restart_rng.uniform(-1.0, 1.0, encoding.size)
        seed = (config.seed + state.restarts - 1) % (2**32 - 1) + 1
        state.es = _new_cma(start, config.sigma0, state.popsize, seed,
                            diagonal=config.cma_diagonal)
        state.instance_best = -np.inf
        state.instance_best_generation = state.generation + 1
        print(
            f"restart {state.restarts}: {reason}; new CMA-ES from a random gait "
            f"with population {state.popsize}",
            flush=True,
        )

    def cma_update(population: Population) -> Population:
        parents = sorted(population.alive, key=lambda ind: ind.tags["slot"])
        if len(parents) != len(state.asked):
            msg = f"Expected {len(state.asked)} evaluated parents, found {len(parents)}"
            raise RuntimeError(msg)
        reason = restart_due()
        if reason is None:
            # CMA-ES minimises; the fitness is a distance to maximise.
            state.es.tell(state.asked, [-ind.fitness for ind in parents])
        for ind in parents:
            ind.alive = False
        if reason is not None:
            restart(reason)
        state.generation += 1
        population.extend(ask())
        return population

    operations = [EAOperation(cma_update), EAOperation(evaluate)]
    interrupted = False
    saving = contextlib.ExitStack()  # once a stop is saving, further stops are ignored
    try:
        try:
            if resumed:
                print(
                    f"Resuming after generation {state.generation} "
                    f"(restart {state.restarts}, population {state.popsize})",
                    flush=True,
                )
                parents = [
                    _individual(slot, genome, fitness)
                    for slot, (genome, fitness) in enumerate(
                        zip(state.asked, state.fitnesses, strict=True),
                    )
                ]
                ea = EA(
                    Population(parents),
                    operations,
                    num_steps=0,
                    first_generation_id=state.generation,
                    is_maximisation=True,
                    quiet=True,
                    db_file_path=run_dir / f"database-{state.session}.db",
                    db_handling="delete",
                )
            else:
                ea = EA(
                    evaluate(Population(ask())),
                    operations,
                    num_steps=0,
                    is_maximisation=True,
                    quiet=True,
                    db_file_path=run_dir / "database.db",
                    db_handling="delete",
                )
            while config.generations is None or state.generation + 1 < config.generations:
                ea.step()
                if config.stall_generations is None and state.es.stop():
                    print(f"CMA-ES converged, stopping early: {state.es.stop()}", flush=True)
                    break
        except KeyboardInterrupt:
            if not state.history:
                raise
            saving.enter_context(_stop_signals_ignored(*STOP_SIGNALS))
            interrupted = True
            print(
                "\nStopping: saving the best gait found so far (a few seconds)...",
                flush=True,
            )
            pool.close()
            pool = EvaluationPool(spec, workers=1)
        try:
            record = _select_champion(spec, config, encoding, pool, state)
        except KeyboardInterrupt:
            saving.enter_context(_stop_signals_ignored(*STOP_SIGNALS))
            interrupted = True
            print("\nStopping: saving the best gait so far without re-checking it", flush=True)
            record = state.champion or _training_champion(spec, encoding, state.best)

        if interrupted:
            # The stop can land anywhere, e.g. between telling CMA-ES and
            # asking it, or inside a restart. Continue from the last complete
            # generation, which is exactly what the checkpoint holds.
            state = pickle.loads((run_dir / CHECKPOINT).read_bytes())  # noqa: S301
        finished = config.generations is not None and state.generation + 1 >= config.generations
        record = {
            **record,
            "interrupted": interrupted,
            "finished": finished,
            "generations_completed": len(state.history),
            "restarts": state.history[-1]["restart"],
        }
        state.champion = record
        _write_champion(run_dir, state, in_progress=False)
        _save_checkpoint(run_dir, state)
        _write_history(run_dir, state.history)
        _plot_history(state.history, run_dir / "fitness.png")
        return record
    finally:
        pool.close()
        history_file.close()
        saving.close()


def _individual(slot: int, genome: np.ndarray, fitness: float | None = None) -> Individual:
    ind = Individual()
    ind.genotype = np.asarray(genome).tolist()  # JSON column: never a numpy array
    ind.tags = {"slot": slot}
    if fitness is not None:
        ind.fitness = fitness
    return ind


def _save_checkpoint(run_dir: Path, state: RunState) -> None:
    _write_atomic(run_dir / CHECKPOINT, pickle.dumps(state))


def _write_history(run_dir: Path, history: list[dict]) -> None:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=HISTORY_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(history)
    _write_atomic(run_dir / "history.csv", buffer.getvalue().encode())


def _write_champion(run_dir: Path, state: RunState, *, in_progress: bool) -> None:
    record = {
        **state.champion,
        "in_progress": in_progress,
        "generations_completed": len(state.history),
        "restarts": state.history[-1]["restart"] if state.history else 0,
    }
    record.setdefault("interrupted", False)
    _write_atomic(run_dir / "best.json", json.dumps(record, indent=2).encode())


def _randomised(config: EvolutionConfig) -> bool:
    """Training scores of different generations are not comparable."""
    return config.friction_range is not None or config.randomization is not None


def validation_scenarios(config: EvolutionConfig) -> tuple[Scenario, ...]:
    """Fixed scenarios champions are compared on: nominal plus fixed draws."""
    if config.randomization is None:
        return ()
    randomization = config.randomization
    fixed = randomization.draw(
        np.random.default_rng([config.seed, 2]),
        randomization.validation_samples or randomization.samples,
    )
    return (NOMINAL, *fixed)


def validation_frictions(config: EvolutionConfig) -> tuple[float, ...]:
    """Fixed friction values for the final comparison (low, middle, high)."""
    if config.friction_range is None:
        return ()
    low, high = config.friction_range
    return (float(low), float((low + high) / 2), float(high))


def _select_champion(
    spec: EvalSpec,
    config: EvolutionConfig,
    encoding: GaitEncoding,
    pool: EvaluationPool,
    state: RunState,
) -> dict:
    """Re-score the candidate champions on one fixed validation set.

    With randomised friction the training fitness of different generations is
    not comparable, so the best-ever genome, the best of the last generation,
    the current CMA-ES mean and the running champion are re-evaluated side by
    side.
    """
    candidates = {
        "best_ever": np.asarray(state.best["genome"]),
        "final_generation_best": max(state.final_generation, key=lambda pair: pair[0])[1],
        "cma_mean": np.clip(state.es.result.xfavorite, -1.0, 1.0),
    }
    if state.champion is not None:
        candidates["running_champion"] = np.asarray(state.champion["genome"])
    results = pool.evaluate(
        list(candidates.values()), validation_frictions(config), validation_scenarios(config),
    )
    scores = {name: r["fitness"] for name, r in zip(candidates, results, strict=True)}
    winner = max(scores, key=scores.get)
    return _champion_record(
        spec, config, encoding, candidates[winner], results[list(candidates).index(winner)],
        winner, scores, state.best,
    )


def _champion_record(  # noqa: PLR0913
    spec: EvalSpec,
    config: EvolutionConfig,
    encoding: GaitEncoding,
    genome: np.ndarray,
    result: dict,
    source: str,
    candidate_fitness: dict[str, float],
    best: dict,
) -> dict:
    return {
        "fitness": result["fitness"],
        "source": source,
        "candidate_fitness": candidate_fitness,
        "best_training_fitness": best["fitness"],
        "best_training_generation": best["generation"],
        "validation_frictions": list(validation_frictions(config)),
        "validation_scenarios": [s.to_dict() for s in validation_scenarios(config)],
        "genome": np.asarray(genome).tolist(),
        "gene_names": encoding.gene_names,
        # Nominal gait parameters, before the +-90 degree clip and the slew
        # limit; executed_command_range is what the servos were really sent.
        "gait": _gait_record(spec, encoding, np.asarray(genome)),
        "executed_command_range": result["command_range"],
        "terrains": result["terrains"],
        "spec": spec.to_dict(),
    }


def _gait_record(
    spec: EvalSpec, encoding: GaitEncoding | NeuralEncoding, genome: np.ndarray,
) -> dict:
    """Decoded gait as the controller runs it (NaCPG caps the frequency)."""
    gait = encoding.decode(genome).to_dict()
    if spec.controller == "nacpg":
        gait["frequency_hz"] = min(gait["frequency_hz"], NaCPGController.MAX_LOCKED_HZ)
    return gait


def _training_champion(spec: EvalSpec, encoding: GaitEncoding, best: dict) -> dict:
    """Champion record from the best training evaluation, without re-scoring."""
    record = _champion_record(
        spec, EvolutionConfig(), encoding, np.asarray(best["genome"]), best["result"],
        "best_ever (not re-validated)", {"best_ever": best["fitness"]}, best,
    )
    record["fitness"] = best["fitness"]
    return record


def _plot_history(history: list[dict], path: Path) -> None:
    import matplotlib as mpl  # noqa: PLC0415

    mpl.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    generations = [row["generation"] for row in history]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(generations, [row["best"] for row in history], label="best of generation")
    ax.plot(generations, [row["mean"] for row in history], label="population mean")
    ax.plot(generations, [row["best_ever"] for row in history], "--", label="best ever")
    ax.set_xlabel("generation")
    ax.set_ylabel("fitness (m, forward minus drift penalties)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


DEFAULT_MIN_LEG_GAP = 0.01  # m between neighbouring legs, for new runs
DEFAULT_SPEC = EvalSpec(
    morphology=MORPHOLOGIES["short"],
    terrains=(TERRAINS["flat"],),
    sim=SimConfig(min_leg_gap=DEFAULT_MIN_LEG_GAP, leg_gap_from_start=True),
)
BRANCH_SIGMA0 = 0.1  # a branch searches close to the gait it starts from
STEP_SECTION = "carpet"  # the course section --course-step raises (the carpet edge)
DEFAULT_STEERING_GAIN = 2.0


def _parse_args(argv: list[str] | None) -> argparse.Namespace:  # noqa: PLR0915
    parser = argparse.ArgumentParser(
        description="Evolve a walking gait for the six-legged ARIEL spider (CMA-ES).",
    )
    parser.add_argument("--name", help="run name (default: derived from the settings)")
    parser.add_argument("--out", type=Path, default=Path("runs"),
                        help="folder for runs (default: runs)")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing run")
    origin = parser.add_mutually_exclusive_group()
    origin.add_argument("--resume", type=Path, metavar="RUN_DIR",
                        help="continue a stopped run; its settings come from its config.json "
                             "(only --workers, --generations and --forever apply)")
    origin.add_argument("--branch-from", type=Path, metavar="RUN_DIR",
                        help="start a new run from another run's best gait; settings you do "
                             "not give are copied from that run (except the run length and "
                             "--workers)")
    parser.add_argument("--from-generation", type=int, metavar="G",
                        help="with --branch-from: start from the best gait found up to "
                             "generation G (read from ARIEL's database; for a randomised "
                             "parent the top candidates are re-scored on its validation set) "
                             "instead of the champion")
    parser.add_argument("--calibration", type=Path, metavar="FILE",
                        help="measured servo, mass and friction values "
                             "(see calibration.example.json)")

    body = parser.add_argument_group("morphology")
    body.add_argument("--morphology", choices=sorted(MORPHOLOGIES),
                      help="body preset (default: short)")
    body.add_argument("--upper-leg-bricks", type=int, help="override the preset")
    body.add_argument("--lower-leg-bricks", type=int, help="override the preset")
    body.add_argument("--hip-rotation", type=int, help="override the preset (degrees)")
    body.add_argument("--knee-rotation", type=int, help="override the preset (degrees)")
    body.add_argument("--spine-spacer-bricks", type=int, help="override the preset")
    body.add_argument("--min-clearance", type=float,
                      help="metres the body must stay above the floor, 0 = only no touching "
                           "(default: 0.02)")
    body.add_argument("--min-leg-gap", type=_leg_gap_arg, metavar="M|off",
                      help="metres neighbouring legs must stay apart, 0 = only no touching, "
                           f"off = not checked (default for new runs: {DEFAULT_MIN_LEG_GAP:g})")
    body.add_argument("--legs-from-start", action=argparse.BooleanOptionalAction,
                      help="check the leg gap from t = 0, including the stand-up (default for "
                           "new runs; a branch keeps its parent's setting)")
    body.add_argument("--rules-until", type=_leg_gap_arg, metavar="M|off",
                      help="judge the body and leg rules only up to the first step the core is "
                           "this many metres ahead (the whole rollout if it never gets there); "
                           "distance still pays over the whole rollout; off drops an inherited "
                           "setting (default: off, the rules cover the whole rollout)")
    body.add_argument("--rules-penalty", type=float, metavar="X",
                      help="with --rules-until: what a breach costs, as a multiple of the old "
                           f"flat and fraction costs (default: {DEFAULT_RULES_PENALTY:g})")
    body.add_argument("--foot-friction-scale", type=float,
                      help="foot material: foot friction = terrain friction x this (default: 1)")

    world = parser.add_argument_group("terrain")
    world.add_argument("--terrains", nargs="*", choices=sorted(TERRAINS),
                       help="floors to evaluate on (default: flat)")
    world.add_argument("--randomize-friction", nargs=2, type=float, metavar=("LOW", "HIGH"),
                       help="also roll out on flat floors with friction drawn from this range")
    world.add_argument("--friction-samples", type=int,
                       help="random-friction rollouts per genome per generation (default: 2)")
    world.add_argument("--aggregate", choices=AGGREGATES,
                       help="how to combine the per-terrain fitnesses (default: mean)")
    world.add_argument("--ramp", nargs=3, type=float, metavar=("DEG", "RUN", "AT"),
                       help="nominal ramp of the course: slope in degrees (0 = none), "
                            "horizontal run of each side in m and the distance from the "
                            "start line to its foot in m (needs --terrains course)")
    world.add_argument("--course-step", type=float, metavar="M",
                       help="height of the course's carpet section above the others, in "
                            f"metres (at most {MAX_STEP_M:g}; needs --terrains course)")
    world.add_argument("--ramp-in", nargs=4, metavar=("SECTION", "DEG", "RUN", "OFFSET"),
                       help="nominal ramp tied to a section of the course: the section's "
                            "name, the slope in degrees (0 = none), the horizontal run of "
                            "each side in m and the foot's distance from the start of that "
                            "section's slot in m; the ramp follows the section under every "
                            "section order (needs --terrains course; --ramp places the foot "
                            "at an absolute distance instead and clears the tie)")
    world.add_argument("--ramp-top", type=float, metavar="M",
                       help="flat top between the up and the down slope of the nominal "
                            f"ramp, in metres (0 = none, at most {MAX_RAMP_TOP_M:g}; needs "
                            "--terrains course)")
    world.add_argument("--course-order", nargs="+", metavar="NAME",
                       help="nominal section order of the course (every section named "
                            "once); with a course randomisation this switches the shuffle "
                            "off unless --course-shuffle is given")
    world.add_argument("--section-height", nargs=2, action="append", metavar=("NAME", "M"),
                       help="height of the named course section above the others, in "
                            f"metres (at most {MAX_STEP_M:g}; repeatable; needs --terrains "
                            "course)")
    world.add_argument("--bumps", metavar="PATTERN|off",
                       help="bump pattern of the course's section named "
                            f"{BUMP_BODY} ({', '.join(BUMP_PATTERNS)}) or off for a flat mat")
    world.add_argument("--bump-strips", metavar="across|along",
                       help=f"the {BUMP_BODY} section's strips across the course (default) "
                            "or along it")
    world.add_argument("--bump-patches", type=int, metavar="N",
                       help=f"occurrences of the {BUMP_BODY} section's slot that carry bump "
                            "geometry (default 2)")
    world.add_argument("--bump-seed", type=int, metavar="N",
                       help=f"seed of the {BUMP_BODY} section's bump layout (default 2027)")

    real = parser.add_argument_group("robustness and the real robot")
    ea_extra = parser.add_argument_group("search")
    ea_extra.add_argument("--start", choices=("prior", "tripod"),
                          help="where CMA-ES starts: the encoding's prior (default; a standing "
                               "network, or the tripod gait for a CPG) or, for neural and "
                               "neural-legs, a network that walks like the tripod prior")
    ea_extra.add_argument("--cma-diagonal", action=argparse.BooleanOptionalAction,
                          help="sep-CMA-ES: learn one step size per gene instead of the full "
                               "covariance (faster for hundreds of genes, e.g. neural)")
    real.add_argument("--randomize", action="store_true",
                      help="domain randomisation: every generation, roll each genome out under "
                           "the same few perturbed conditions (friction, servo strength, delay, "
                           "payload, start phase, bump layout)")
    real.add_argument("--randomize-samples", type=int, metavar="K",
                      help="perturbed rollouts per terrain and genome (default: 3)")
    real.add_argument("--validation-samples", type=int, metavar="K",
                      help="size of the fixed set of conditions champions are checked on "
                           "(default: the same as --randomize-samples; needs --randomize)")
    real.add_argument("--randomize-course", action=argparse.BooleanOptionalAction,
                      help="also shuffle the course's sections, draw each surface's friction "
                           "from a band and place a ramp in half of the rollouts (implies "
                           "--randomize; needs --terrains course); --no-randomize-course "
                           "drops the course randomisation a branch would inherit")
    real.add_argument("--course-shuffle", action=argparse.BooleanOptionalAction,
                      help="permute the section order per rollout (default: yes)")
    real.add_argument("--course-friction", nargs="+", metavar=("LOW", "HIGH"),
                      help="band the sliding friction of every course surface is drawn from "
                           "(default: 0.3 1.2), or 'off' for the nominal value x the "
                           "--randomize friction scale")
    real.add_argument("--course-torsional", nargs="+", metavar=("LOW", "HIGH"),
                      help="band for the torsional friction of every course surface "
                           "(default: 0.005 0.05), or 'off' for the nominal values")
    real.add_argument("--course-friction-of", nargs=3, action="append",
                      metavar=("NAME", "LOW", "HIGH"),
                      help="sliding friction band of one course surface, by section name "
                           "(repeatable); surfaces not named keep the --course-friction band")
    real.add_argument("--course-torsional-of", nargs=3, action="append",
                      metavar=("NAME", "LOW", "HIGH"),
                      help="torsional friction band of one course surface, by section name "
                           "(repeatable); surfaces not named keep the --course-torsional band")
    real.add_argument("--course-keep-first", action=argparse.BooleanOptionalAction,
                      help="the shuffle keeps the course's first section in slot 0 and permutes "
                           "only the others (the real course starts on the mat; needs the "
                           "shuffle; default: no)")
    real.add_argument("--section-height-of", nargs=3, action="append",
                      metavar=("NAME", "LOW", "HIGH"),
                      help="band for the height of one course surface, by section name, in m "
                           f"(repeatable, at most {MAX_SECTION_HEIGHT_M:g}; surfaces not named "
                           "stay nominal; a branch's inherited bands follow their surfaces)")
    real.add_argument("--ramp-probability", type=float, metavar="P",
                      help="share of the randomised rollouts with a ramp (default: 0.5)")
    real.add_argument("--ramp-angle", nargs=2, type=float, metavar=("LOW", "HIGH"),
                      help="band for the ramp slope in degrees (default: 5 15)")
    real.add_argument("--ramp-run", nargs=2, type=float, metavar=("LOW", "HIGH"),
                      help="band for the horizontal run of each ramp side in m (default: 0.3 0.5)")
    real.add_argument("--ramp-at", nargs=2, type=float, metavar=("LOW", "HIGH"),
                      help="band for the distance from the start line to the ramp's foot in m "
                           "(default: 1 2; drawn and ignored when the ramp is tied to a "
                           "section with --ramp-in)")
    real.add_argument("--ramp-offset", nargs="+", metavar=("LOW", "HIGH"),
                      help="band for a tied ramp's foot, in m from the start of its "
                           "section's slot (needs --ramp-in), or 'off'")
    real.add_argument("--ramp-top-band", nargs="+", metavar=("LOW", "HIGH"),
                      help="band for the ramp's flat top in m (needs a nominal --ramp-top), "
                           "or 'off'")
    real.add_argument("--bump-shift", action=argparse.BooleanOptionalAction,
                      help="shift the bumpy mat by up to one pitch along and across the "
                           "course and turn it half round in half of the rollouts")
    real.add_argument("--bump-softness", nargs="+", metavar=("LOW", "HIGH"),
                      help="band for the mat's squeeze, in mm of bump-apex penetration beyond "
                           f"the rigid build's own (0-{MAX_BUMP_SOFTNESS_MM:g}; 0 = rigid; the "
                           "unit is the S12 probe, a 0.055 kg brick loaded to 12 N, not the "
                           "lab's brick + bottle under gravity, which reads ~0.1 x on this "
                           "scale), or 'off'")
    real.add_argument("--soft-start", type=float, metavar="S",
                      help="ramp the gait up over S seconds")
    real.add_argument("--steering", type=float, nargs="?", const=DEFAULT_STEERING_GAIN,
                      metavar="GAIN",
                      help="gyroscope steering: correct the heading by lengthening one side's "
                           f"stride (default gain {DEFAULT_STEERING_GAIN:g})")
    real.add_argument("--measure-from", type=float, metavar="S",
                      help="count distance and drift from where the robot is after S seconds "
                           "(along the original heading), so a fall forward at the start "
                           "earns nothing")

    brain = parser.add_argument_group("controller")
    brain.add_argument("--controller", choices=CONTROLLERS,
                       help="oscillator (CPG, default), nacpg (ARIEL's CPG network), neural "
                            "(network reading the IMU and its previous command, with a clock), "
                            "neural-noclock (the same without a clock), neural-legs (one "
                            "small network shared by all six legs, each leg's clock at its "
                            "tripod phase) or, with less timing built in, "
                            "neural-legs-alternate (left and right half a cycle apart), "
                            "neural-legs-sync (one clock for all legs), neural-legs-noclock "
                            "(no clock), neural-legs-leaky (no clock, commands with an evolved "
                            "time constant) or neural-legs-contact (no clock, foot switches)")
    brain.add_argument("--symmetry", choices=SYMMETRIES,
                       help="bilateral (19 genes, default), none (37) or tripod (7)")

    ea = parser.add_argument_group("evolution")
    ea.add_argument("--duration", type=float,
                    help=f"simulated seconds per rollout (minimum and default {MIN_EVAL_SECONDS:g})")
    length = ea.add_mutually_exclusive_group()
    length.add_argument("--generations", type=int,
                        help="total generations (default 100; with --resume: the run's own)")
    length.add_argument("--forever", action="store_true",
                        help="run until stopped with Ctrl-C (restarts CMA-ES when it stalls)")
    ea.add_argument("--stall-generations", type=int,
                    help="restart CMA-ES with a doubled population after this many "
                         f"generations without a {STALL_TOLERANCE * 100:g} cm gain; 0 = no "
                         f"restarts (default {DEFAULT_STALL_GENERATIONS} with --forever, "
                         "a branch's parent's setting, otherwise off)")
    ea.add_argument("--popsize", type=int, help="genomes per generation (default: 24)")
    ea.add_argument("--sigma0", type=float,
                    help=f"initial CMA-ES step size (default: 0.25; {BRANCH_SIGMA0:g} for a branch)")
    ea.add_argument("--seed", type=int, help="random seed (default: 42)")
    ea.add_argument("--workers", type=int,
                    help="evaluation processes (default: CPU cores - 2; with --resume: "
                         "the run's own)")
    return parser.parse_args(argv)


def _leg_gap_arg(text: str) -> float | str:
    if text == "off":
        return text
    try:
        return float(text)
    except ValueError:
        msg = f"expected metres or 'off', got {text!r}"
        raise argparse.ArgumentTypeError(msg) from None


def _rules_from_args(args: argparse.Namespace, sim: SimConfig) -> SimConfig:
    """The rules window of a run: the flags on what a branch inherited."""
    until, strength = args.rules_until, args.rules_penalty
    if until == "off":
        if strength is not None:
            msg = "--rules-penalty needs --rules-until (it was switched off)"
            raise ValueError(msg)
        return replace(sim, rules_until_m=None, rules_penalty=DEFAULT_RULES_PENALTY)
    until = _given(until, sim.rules_until_m)
    if strength is not None and until is None:
        msg = "--rules-penalty needs --rules-until"
        raise ValueError(msg)
    return replace(sim, rules_until_m=until, rules_penalty=_given(strength, sim.rules_penalty))


def _given(value, fallback):  # noqa: ANN001, ANN202
    return fallback if value is None else value


def _spec_from_args(args: argparse.Namespace, base: EvalSpec) -> EvalSpec:
    morphology = base.morphology if args.morphology is None else MORPHOLOGIES[args.morphology]
    overrides = {
        "upper_leg_bricks": args.upper_leg_bricks,
        "lower_leg_bricks": args.lower_leg_bricks,
        "hip_rotation_deg": args.hip_rotation,
        "knee_rotation_deg": args.knee_rotation,
        "spine_spacer_bricks": args.spine_spacer_bricks,
    }
    morphology = replace(morphology, **{k: v for k, v in overrides.items() if v is not None})
    calibration = base.calibration  # a branch keeps its parent's calibration
    terrains = base.terrains
    if args.terrains is not None:
        terrains = tuple(base.terrain(name) for name in args.terrains)
    sim = base.sim
    if args.calibration is not None:
        calibration = load_calibration(args.calibration)
        sim = calibration.apply_to_sim(sim)
        terrains = tuple(calibration.apply_to_terrain(terrain) for terrain in terrains)
    flags = {
        "min_body_clearance": args.min_clearance,
        "foot_friction_scale": args.foot_friction_scale,
        "soft_start": args.soft_start,
        "steering_gain": args.steering,
        "measure_from": args.measure_from,
        "leg_gap_from_start": args.legs_from_start,
    }
    sim = replace(sim, **{k: v for k, v in flags.items() if v is not None})
    terrains = _course_from_args(args, terrains)
    controller = _given(args.controller, base.controller)
    symmetry = _given(args.symmetry, base.symmetry)
    if controller in NEURAL_CONTROLLERS and args.symmetry is None:
        symmetry = "none"  # the network has no symmetry setting
    if args.min_leg_gap is not None:
        sim = replace(sim, min_leg_gap=None if args.min_leg_gap == "off" else args.min_leg_gap)
    sim = _rules_from_args(args, sim)
    return EvalSpec(
        morphology=morphology,
        terrains=terrains,
        sim=sim,
        controller=controller,
        symmetry=symmetry,
        duration=_given(args.duration, base.duration),
        aggregate=_given(args.aggregate, base.aggregate),
        calibration=calibration,
    )


# The flags that edit a course terrain, in the order they are applied: the
# section order first, then the sections' own fields, then the ramp.
_TERRAIN_FLAGS = (
    "course_order", "section_height", "bumps", "bump_strips", "bump_patches", "bump_seed",
    "ramp", "ramp_in", "ramp_top", "course_step",
)
_BUMP_FLAGS = ("bumps", "bump_strips", "bump_patches", "bump_seed")


def _flag(argument: str) -> str:
    return f"--{argument.replace('_', '-')}"


def _number(flag: str, text: str) -> float:
    try:
        return float(text)
    except ValueError:
        msg = f"{flag} expects a number, got {text!r}"
        raise ValueError(msg) from None


def _course_from_args(
    args: argparse.Namespace, terrains: tuple[Terrain, ...],
) -> tuple[Terrain, ...]:
    """The terrain flags (``_TERRAIN_FLAGS``) applied to every course terrain
    (the ranges are checked by ``Terrain``); any of them needs a course to
    act on."""
    given = [argument for argument in _TERRAIN_FLAGS if getattr(args, argument) is not None]
    if not given:
        return terrains
    if args.ramp is not None and args.ramp_in is not None:
        msg = ("--ramp (an absolute foot) and --ramp-in (a foot tied to a section) exclude "
               "each other")
        raise ValueError(msg)
    if not any(terrain.is_course for terrain in terrains):
        msg = f"{_flag(given[0])} needs --terrains course (a course terrain to put it on)"
        raise ValueError(msg)
    return tuple(
        _course_with_flags(args, terrain) if terrain.is_course else terrain for terrain in terrains
    )


def _course_with_flags(args: argparse.Namespace, course: Terrain) -> Terrain:
    if args.course_order is not None:
        course = _with_order(course, args.course_order)
    for name, height in args.section_height or ():
        course = _with_section(course, name, "--section-height",
                               height=_number("--section-height", height))
    bump_fields: dict = {}
    if args.bumps is not None:
        if args.bumps != "off" and args.bumps not in BUMP_PATTERNS:
            msg = (f"--bumps must name a bump pattern ({', '.join(BUMP_PATTERNS)}) or be off, "
                   f"got {args.bumps!r}")
            raise ValueError(msg)
        bump_fields["bumps"] = "" if args.bumps == "off" else args.bumps
    for argument in _BUMP_FLAGS[1:]:
        if getattr(args, argument) is not None:
            bump_fields[argument] = getattr(args, argument)
    if bump_fields:
        flags = " / ".join(_flag(argument) for argument in _BUMP_FLAGS
                           if getattr(args, argument) is not None)
        course = _with_section(course, BUMP_BODY, flags, **bump_fields)
    if args.ramp is not None:  # an absolute foot: the tie and its offset go
        angle, run, at = args.ramp
        course = replace(course, ramp_angle_deg=angle, ramp_run=run, ramp_at=at, ramp_in="",
                         ramp_offset=0.0)
    if args.ramp_in is not None:
        section, *numbers = args.ramp_in
        angle, run, offset = (_number("--ramp-in", text) for text in numbers)
        course = replace(course, ramp_in=section, ramp_angle_deg=angle, ramp_run=run,
                         ramp_offset=offset)
    if args.ramp_top is not None:
        course = replace(course, ramp_top=args.ramp_top)
    if args.course_step is not None:
        course = _with_step(course, args.course_step)
    return course


def _with_order(course: Terrain, names: list[str]) -> Terrain:
    """The course with its sections in the order ``names`` (every section once)."""
    have = [section.name for section in course.sections]
    if sorted(names) != sorted(have):
        msg = (f"--course-order must name every section of the course {course.name!r} once "
               f"({', '.join(have)}), got {' '.join(names)}")
        raise ValueError(msg)
    by_name = {section.name: section for section in course.sections}
    return course.with_sections(tuple(by_name[name] for name in names))


def _with_section(course: Terrain, name: str, flag: str, **changes: object) -> Terrain:
    """The course with the section called ``name`` replaced field by field."""
    names = [section.name for section in course.sections]
    if name not in names:
        msg = (f"{flag} needs a section named {name!r} on the course {course.name!r} "
               f"(it has {names})")
        raise ValueError(msg)
    return course.with_sections(tuple(
        replace(section, **changes) if section.name == name else section
        for section in course.sections
    ))


def _with_step(course: Terrain, step: float) -> Terrain:
    """The course with its carpet section ``step`` metres above the others."""
    names = [section.name for section in course.sections]
    if STEP_SECTION not in names:
        msg = (f"--course-step needs a section named {STEP_SECTION!r} on the course "
               f"{course.name!r} (it has {names})")
        raise ValueError(msg)
    return course.with_sections(tuple(
        replace(section, height=step) if section.name == STEP_SECTION else section
        for section in course.sections
    ))


def _band_arg(flag: str, values: list[str]) -> tuple[float, float] | None:
    """``LOW HIGH`` as a tuple, ``off`` as ``None``; anything else is an error."""
    if values == ["off"]:
        return None
    try:
        low, high = (float(value) for value in values)
    except ValueError:  # not two values, or not numbers
        msg = f"{flag} expects LOW HIGH or off, got {' '.join(values)!r}"
        raise ValueError(msg) from None
    return (low, high)


# Course randomisation flags that imply --randomize-course: (argument, field).
_COURSE_BAND_FLAGS = (
    ("course_shuffle", "shuffle"), ("course_friction", "friction"),
    ("course_torsional", "torsional"), ("ramp_probability", "ramp_probability"),
    ("ramp_angle", "ramp_angle"), ("ramp_run", "ramp_run"), ("ramp_at", "ramp_at"),
    ("ramp_offset", "ramp_offset"), ("ramp_top_band", "ramp_top"),
    ("bump_shift", "bump_shift"), ("bump_softness", "bump_softness"),
    ("course_keep_first", "keep_first"),
)
_OPTIONAL_BANDS = ("friction", "torsional", "ramp_offset", "ramp_top", "bump_softness")
# The per-surface band flags (NAME LOW HIGH, repeatable): (argument, field).
_PER_SURFACE_FLAGS = (
    ("course_friction_of", "friction"), ("course_torsional_of", "torsional"),
    ("section_height_of", "section_height"),
)


def _course_block_from_args(args: argparse.Namespace) -> dict:
    """The ``CourseRandomization`` fields given on the command line."""
    fields = {}
    for argument, field in _COURSE_BAND_FLAGS:
        value = getattr(args, argument)
        if value is None:
            continue
        if field in _OPTIONAL_BANDS:
            value = _band_arg(_flag(argument), value)
        elif isinstance(value, list):
            value = tuple(value)
        fields[field] = value
    return fields


def _course_section_names(terrains: tuple[Terrain, ...], flag: str) -> tuple[str, ...]:
    """The section names a per-surface flag resolves against: those of the
    spec's course terrain(s), which must agree."""
    courses = [terrain for terrain in terrains if terrain.is_course]
    if not courses:
        msg = f"{flag} needs --terrains course (a course whose sections it names)"
        raise ValueError(msg)
    names = tuple(section.name for section in courses[0].sections)
    for course in courses[1:]:
        other = tuple(section.name for section in course.sections)
        if other != names:
            msg = (f"{flag} names sections, but the course terrains disagree on them: "
                   f"{courses[0].name!r} has {names}, {course.name!r} has {other}")
            raise ValueError(msg)
    return names


def _per_surface_band(
    flag: str, scalar_flag: str | None, entries: list[list[str]], band: tuple | None,
    names: tuple[str, ...],
) -> tuple:
    """``band`` (the scalar or per-surface band every surface starts from) with
    the ``NAME LOW HIGH`` entries of ``flag`` set on their surfaces. Without a
    ``scalar_flag`` the surfaces not named simply have no band."""
    if band is None:
        pairs: list = [None] * len(names)
    elif scalar_flag is None or isinstance(band[0], tuple):
        pairs = list(band)
    else:
        pairs = [band] * len(names)
    seen: set[str] = set()
    for name, low, high in entries:
        if name not in names:
            msg = f"{flag}: {name!r} is not a section of the course ({', '.join(names)})"
            raise ValueError(msg)
        if name in seen:
            msg = f"{flag} names {name!r} twice"
            raise ValueError(msg)
        seen.add(name)
        pairs[names.index(name)] = _band_arg(flag, [low, high])
    unnamed = [name for name, pair in zip(names, pairs, strict=True) if pair is None]
    if unnamed and scalar_flag is not None:
        msg = (f"{flag} names {', '.join(sorted(seen))} only; with {scalar_flag} off the other "
               f"surfaces ({', '.join(unnamed)}) have no band: name every surface or give "
               f"{scalar_flag} LOW HIGH")
        raise ValueError(msg)
    return tuple(pairs)


def _inherited_section_names(parent_terrains: tuple[Terrain, ...]) -> tuple[str, ...] | None:
    """The section names an inherited per-surface band is indexed by: those
    of the parent's course terrain (``None`` without one, or with several
    that disagree, which the CLI never writes)."""
    names = {tuple(section.name for section in terrain.sections)
             for terrain in parent_terrains if terrain.is_course}
    return next(iter(names)) if len(names) == 1 else None


def _followed_band(
    flag: str, band: tuple, parent_names: tuple[str, ...], names: tuple[str, ...],
    entries: list[list[str]],
) -> tuple | None:
    """An inherited per-surface ``band`` (one pair per section of the
    parent's course, in its order ``parent_names``) on the sections ``names``
    of this run's course: the same pairs when the order is the same, the
    pairs moved with their surfaces when the course is reordered
    (``--course-order``; surface_design.md 2.3 indexes the pairs by surface,
    5.2 reorders the sections), and nothing when the course has other
    surfaces and the ``NAME LOW HIGH`` ``entries`` of ``flag`` name them all.

    Raises
    ------
    ValueError
        The pairs name surfaces this course does not have and the flags do
        not cover every surface: no band can be attached to the right one.
    """
    if tuple(parent_names) == tuple(names):
        return band
    if sorted(parent_names) == sorted(names):
        by_name = dict(zip(parent_names, band, strict=True))
        return tuple(by_name[name] for name in names)
    if {entry[0] for entry in entries} >= set(names):
        return None
    alternative = ("" if flag == "--section-height-of"
                   else f", or {flag.removesuffix('-of')} LOW HIGH (or off)")
    msg = (f"the inherited {flag} band is given per section of the parent's course "
           f"({', '.join(parent_names)}), which the course of this run ({', '.join(names)}) "
           f"does not have: give {flag} NAME LOW HIGH for every section{alternative}")
    raise ValueError(msg)


def _randomization_from_args(
    args: argparse.Namespace, base: Randomization | None, terrains: tuple[Terrain, ...] = (),
    parent_terrains: tuple[Terrain, ...] = (),
) -> Randomization | None:
    """``--randomize`` and its settings on top of ``base`` (a branch's parent's).

    ``--randomize-course`` and every course band flag imply ``--randomize``;
    the bands replace on the inherited or default course block, the
    per-surface flags (``--course-friction-of NAME LOW HIGH``, resolved
    against the course terrain's sections in ``terrains``) on the surface
    they name; an inherited per-surface band (indexed by the sections of
    the parent's course, ``parent_terrains``) follows its surfaces by name
    onto this run's course (``_followed_band``); ``--no-randomize-course``
    drops an inherited block; ``--course-order`` switches an existing
    block's shuffle off unless ``--course-shuffle`` says otherwise;
    ``--validation-samples`` needs a randomisation to size the validation
    set of.
    """
    course_fields = _course_block_from_args(args)
    per_surface = {field: getattr(args, argument) for argument, field in _PER_SURFACE_FLAGS
                   if getattr(args, argument) is not None}
    if args.randomize_course is False and (course_fields or per_surface):
        given = ", ".join(
            [_flag(argument) for argument, field in _COURSE_BAND_FLAGS if field in course_fields]
            + [_flag(argument) for argument, field in _PER_SURFACE_FLAGS if field in per_surface],
        )
        msg = f"--no-randomize-course contradicts {given}"
        raise ValueError(msg)
    wants_course = args.randomize_course is True or bool(course_fields) or bool(per_surface)
    randomization = base
    if args.randomize or args.randomize_samples is not None or wants_course:
        randomization = randomization or Randomization()
        if args.randomize_samples is not None:
            randomization = replace(randomization, samples=args.randomize_samples)
    if args.randomize_course is False and randomization is not None and randomization.course:
        randomization = replace(randomization, course=None)
    if wants_course:
        block = replace(randomization.course or CourseRandomization(), **course_fields)
        randomization = replace(randomization, course=block)
    if randomization is not None and randomization.course is not None:
        block = randomization.course
        parent_names = _inherited_section_names(parent_terrains)
        on_course = any(terrain.is_course for terrain in terrains)
        for argument, field in _PER_SURFACE_FLAGS:
            flag = _flag(argument)
            band = getattr(block, field)
            entries = per_surface.get(field, [])
            # A per-surface band here is inherited (the scalar flags give pairs
            # of floats; section_height is always per surface): its pairs are
            # the parent's course's, by index.
            per_surface_band = band is not None and (
                field == "section_height" or isinstance(band[0], tuple)
            )
            if per_surface_band and parent_names is not None and on_course:
                names = _course_section_names(terrains, f"the inherited {flag} band")
                band = _followed_band(flag, band, parent_names, names, entries)
            if entries:
                names = _course_section_names(terrains, flag)
                scalar_flag = None if field == "section_height" else flag.removesuffix("-of")
                band = _per_surface_band(flag, scalar_flag, entries, band, names)
            block = replace(block, **{field: band})
        randomization = replace(randomization, course=block)
    if (args.course_order is not None and args.course_shuffle is None
            and randomization is not None and randomization.course is not None):
        randomization = replace(randomization, course=replace(randomization.course, shuffle=False))
    if args.course_keep_first and not randomization.course.shuffle:
        msg = ("--course-keep-first needs the shuffle whose first slot it keeps: drop "
               "--no-course-shuffle, or add --course-shuffle to --course-order")
        raise ValueError(msg)
    if args.validation_samples is not None:
        if randomization is None:
            msg = ("--validation-samples sizes the validation set of a randomised run: "
                   "add --randomize (a branch keeps its parent's randomisation)")
            raise ValueError(msg)
        randomization = replace(randomization, validation_samples=args.validation_samples)
    return randomization


def _config_from_args(
    args: argparse.Namespace, base: EvolutionConfig, *, branching: bool,
    terrains: tuple[Terrain, ...] = (), parent_terrains: tuple[Terrain, ...] = (),
) -> EvolutionConfig:
    """``terrains`` (the spec's, already carrying the terrain flags) resolve
    the per-surface band flags' section names; ``parent_terrains`` (the
    parent's, for a branch) are what an inherited per-surface band of
    ``base`` is indexed by."""
    stall = _given(args.stall_generations, base.stall_generations if branching else None)
    if stall == 0:
        stall = None  # explicitly no restarts
    elif stall is None and args.forever:
        stall = DEFAULT_STALL_GENERATIONS
    randomization = _randomization_from_args(args, base.randomization, terrains,
                                             parent_terrains)
    config = EvolutionConfig(
        generations=None if args.forever else _given(args.generations, 100),
        stall_generations=stall,
        popsize=_given(args.popsize, base.popsize),
        sigma0=_given(args.sigma0, BRANCH_SIGMA0 if branching else base.sigma0),
        seed=_given(args.seed, base.seed),
        workers=_given(args.workers, _default_workers()),
        friction_range=(
            tuple(args.randomize_friction) if args.randomize_friction else base.friction_range
        ),
        friction_samples=_given(args.friction_samples, base.friction_samples),
        randomization=randomization,
        start=_given(args.start, base.start),
        cma_diagonal=_given(args.cma_diagonal, base.cma_diagonal),
    )
    return replace(config, workers=_useful_workers(config.workers, config))


BRANCH_CANDIDATES = 8  # top training scores re-scored for a randomised parent


def branch_origin(
    parent: Path, from_generation: int | None = None, workers: int = 1,
) -> tuple[np.ndarray, dict]:
    """Genome a branch starts from: the parent's champion, or the best gait
    the parent had found by ``from_generation`` (from ARIEL's databases).

    A randomised parent's training scores come from conditions redrawn every
    generation, so the top ``BRANCH_CANDIDATES`` of them are re-scored on the
    parent's fixed validation set (with ``workers`` processes) and the best
    of those is taken. ``parent_fitness_kind`` in the lineage says which kind
    of score ``parent_fitness`` is.

    Raises
    ------
    ValueError
        If the parent has no champion, or no evaluated gait by that generation.
    """
    best_path = parent / "best.json"
    if from_generation is None and not best_path.exists():
        msg = f"{best_path} not found - {parent} has no champion to branch from"
        raise ValueError(msg)
    if not (parent / "config.json").exists():
        msg = f"{parent / 'config.json'} not found - {parent} is not an evolution run"
        raise ValueError(msg)
    saved = json.loads((parent / "config.json").read_text())
    parent_config = EvolutionConfig.from_dict(saved["evolution"])
    kind = "validated" if _randomised(parent_config) else "training"
    if from_generation is None:
        record = json.loads(best_path.read_text())
        return np.asarray(record["genome"], dtype=float), {
            "run": str(parent),
            "start": "champion",
            "parent_generations": record.get("generations_completed"),
            "parent_fitness": record["fitness"],
            "parent_fitness_kind": kind,
        }
    rows, last = [], -1
    for database in sorted(parent.glob("database*.db")):
        with contextlib.closing(sqlite3.connect(database)) as connection:
            rows += connection.execute(
                "SELECT genotype_, fitness_, time_of_birth FROM individual "
                "WHERE fitness_ IS NOT NULL AND time_of_birth <= ? "
                "ORDER BY fitness_ DESC LIMIT ?",
                (from_generation, BRANCH_CANDIDATES),
            ).fetchall()
            newest = connection.execute(
                "SELECT MAX(time_of_birth) FROM individual WHERE fitness_ IS NOT NULL",
            ).fetchone()[0]
        last = max(last, -1 if newest is None else newest)
    if from_generation > last:
        msg = f"{parent} has no generation {from_generation} (last evaluated: {last})"
        raise ValueError(msg)
    if not rows:
        msg = f"{parent} has no evaluated gait up to generation {from_generation}"
        raise ValueError(msg)
    rows.sort(key=lambda row: row[1], reverse=True)
    genomes = [
        np.asarray(json.loads(g) if isinstance(g, str) else g, dtype=float) for g, _, _ in rows
    ]
    scores = [row[1] for row in rows]
    if kind == "validated":
        genomes, rows = genomes[:BRANCH_CANDIDATES], rows[:BRANCH_CANDIDATES]
        pool = EvaluationPool(EvalSpec.from_dict(saved["spec"]), min(workers, len(genomes)))
        try:
            results = pool.evaluate(
                genomes, validation_frictions(parent_config), validation_scenarios(parent_config),
            )
        finally:
            pool.close()
        scores = [result["fitness"] for result in results]
    pick = int(np.argmax(scores))
    return genomes[pick], {
        "run": str(parent),
        "start": f"best gait up to generation {from_generation}",
        "parent_generation": rows[pick][2],
        "parent_fitness": float(scores[pick]),
        "parent_fitness_kind": kind,
    }


def _changes(before: dict, after: dict, prefix: str = "") -> dict:
    """Flattened {setting: [before, after]} for every setting that differs."""
    changed = {}
    for key in sorted(set(before) | set(after)):
        old, new = before.get(key), after.get(key)
        if isinstance(old, dict) and isinstance(new, dict):
            changed.update(_changes(old, new, f"{prefix}{key}."))
        elif old != new:
            changed[f"{prefix}{key}"] = [old, new]
    return changed


def _rules_text(result: dict) -> str:
    """The rule half of a champion's line: the whole rollout's numbers, or
    with a rules window (``SimConfig.rules_until_m``) what the score judged."""
    if result.get("rules_until_m") is None:
        return (
            f"body >= {result['min_clearance'] * 100:.1f} cm above the floor"
            + (f" (too low {percent(result['body_too_low'])} of the time)"
               if result["body_too_low"] > 0 else "")
            + ("" if result.get("min_leg_gap") is None else
               f", legs >= {result['min_leg_gap'] * 100:.1f} cm apart"
               + (f" (too close {percent(result['legs_too_close'])} of the time)"
                  if result.get("legs_too_close", 0) > 0 else ""))
        )
    lowest, closest = result["window_min_clearance"], result["window_min_leg_gap"]
    return (
        f"up to {result['rules_until_m']:g} m"
        + ("" if result["window_reached"] else " (never reached: whole rollout)")
        + ": " + ("no body step" if lowest is None else f"body >= {lowest * 100:.1f} cm")
        + (f" (too low {percent(result['window_body_too_low'])})"
           if result["window_body_too_low"] > 0 else "")
        + ("" if closest is None else f", legs >= {closest * 100:.1f} cm apart"
           + (f" (too close {percent(result['window_legs_too_close'])})"
              if result["window_legs_too_close"] > 0 else ""))
        + f"; whole rollout: body >= {result['min_clearance'] * 100:.1f} cm"
        + ("" if result.get("min_leg_gap") is None else
           f", legs >= {result['min_leg_gap'] * 100:.1f} cm")
    )


def _print_champion(record: dict, run_dir: Path) -> None:
    print(f"\nChampion ({record['source']}): fitness {record['fitness']:+.3f}")
    for terrain, result in record["terrains"].items():
        measured = result["duration"] - result.get("measured_from", 0.0)
        print(
            f"  {terrain:>16s}: forward {result['forward']:+.3f} m in "
            f"{measured:.1f} s ({result['speed'] * 100:.1f} cm/s), "
            f"lateral {result['lateral']:+.3f} m, yaw {np.degrees(result['yaw']):+.1f} deg, "
            + _rules_text(result),
        )
    print(f"Saved to {run_dir / 'best.json'}")
    if record["interrupted"] and not record["finished"]:
        print(f"Continue with: python -m hexapod.evolve --resume {run_dir}")
    elif record["interrupted"]:
        print(
            "All generations were done; the final re-check of the champion was cut "
            f"short. Extend the run with: python -m hexapod.evolve --resume {run_dir} "
            "--generations N (or --forever)",
        )


def _resume_main(args: argparse.Namespace) -> int:
    generations: int | None | str = KEEP
    if args.forever:
        generations = None
    elif args.generations is not None:
        generations = args.generations
    try:
        with graceful_stops():
            record = resume(args.resume, generations=generations, workers=args.workers)
    except (ValueError, OSError, pickle.UnpicklingError, KeyError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nStopped before resuming; nothing changed.", file=sys.stderr)
        return 130
    _print_champion(record, args.resume)
    return 130 if record["interrupted"] else 0


def main(argv: list[str] | None = None) -> int:  # noqa: PLR0911, PLR0912
    args = _parse_args(argv)
    if args.resume is not None:
        return _resume_main(args)
    if args.start is not None and args.branch_from is not None:
        print("error: --start does not apply to a branch (it starts from the parent's gait)",
              file=sys.stderr)
        return 2
    if args.from_generation is not None and args.branch_from is None:
        print("error: --from-generation needs --branch-from", file=sys.stderr)
        return 2
    start_genome = lineage = None
    try:
        if args.branch_from is not None:
            parent = json.loads((args.branch_from / "config.json").read_text())
            base_spec = EvalSpec.from_dict(parent["spec"])
            base_config = EvolutionConfig.from_dict(parent["evolution"])
            spec = _spec_from_args(args, base_spec)
            neural = {spec.controller, base_spec.controller} & set(NEURAL_CONTROLLERS)
            if neural and spec.controller != base_spec.controller:
                msg = (
                    f"a branch cannot change --controller ({base_spec.controller} -> "
                    f"{spec.controller}): the genomes would not fit"
                )
                raise ValueError(msg)
            if spec.symmetry != base_spec.symmetry:
                msg = (
                    f"a branch cannot change --symmetry ({base_spec.symmetry} -> "
                    f"{spec.symmetry}): the genomes would not fit"
                )
                raise ValueError(msg)
            config = _config_from_args(args, base_config, branching=True,
                                       terrains=spec.terrains,
                                       parent_terrains=base_spec.terrains)
            start_genome, origin = branch_origin(
                args.branch_from, args.from_generation, workers=config.workers,
            )
            lineage = {
                **origin,
                "changes": _changes(
                    {"spec": base_spec.to_dict(), "evolution": base_config.to_dict()},
                    {"spec": spec.to_dict(), "evolution": config.to_dict()},
                ),
            }
        else:
            spec = _spec_from_args(args, DEFAULT_SPEC)
            config = _config_from_args(args, EvolutionConfig(), branching=False,
                                       terrains=spec.terrains)
        preflight(spec, config)
    except (ValueError, OverflowError, OSError, KeyError, json.JSONDecodeError,
            sqlite3.Error) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nStopped before the run started; nothing was saved.", file=sys.stderr)
        return 130

    if args.name:
        name = args.name
    elif args.branch_from is not None:
        name = f"{args.branch_from.name}-branch"
    else:
        terrain_label = "+".join(t.name for t in spec.terrains) or "random"
        name = f"{args.morphology or 'short'}-{terrain_label}-{spec.controller}-s{config.seed}"
    run_dir = args.out / name
    if args.branch_from is not None and run_dir.resolve() == args.branch_from.resolve():
        print("error: a branch cannot overwrite its own parent; pass a different --name",
              file=sys.stderr)
        return 2
    if (run_dir / "config.json").exists() and not args.overwrite:
        print(f"error: {run_dir} already holds a run; pass --overwrite or a new --name",
              file=sys.stderr)
        return 2
    try:
        run_dir.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        print(f"error: cannot create {run_dir}: {error}", file=sys.stderr)
        return 2

    per_floor = config.randomization.samples if config.randomization else 1
    floors = len(spec.terrains) + (config.friction_samples if config.friction_range else 0)
    rollouts = floors * per_floor
    # Under randomisation every champion is re-checked on the fixed set.
    checks = (len(spec.terrains) + len(validation_frictions(config))) * max(
        1, len(validation_scenarios(config)),
    )
    check_note = f" (+{checks} per champion check)" if _randomised(config) else ""
    length = (
        "until Ctrl-C" if config.generations is None else f"x {config.generations} generations"
    )
    sim = spec.sim
    if sim.rules_until_m is not None and sim.min_leg_gap is not None and not sim.leg_gap_from_start:
        print(f"Note: the leg rule starts after {STAND_UP_SECONDS:g} s here, about a quarter of a "
              f"3 s race: pass --legs-from-start to judge the first second too.", flush=True)
    if lineage is not None:
        print(f"Branching from {lineage['run']} ({lineage['start']}, "
              f"{lineage['parent_fitness_kind']} fitness {lineage['parent_fitness']:+.3f}); "
              f"changed: {', '.join(lineage['changes']) or 'nothing'}", flush=True)
    print(
        f"Evolving {encoding_size(spec)} genes | pop {config.popsize} {length} | "
        f"{rollouts} rollout(s) of {spec.duration:g} s per genome{check_note} | "
        f"{config.workers} worker(s) -> {run_dir}",
        flush=True,
    )
    for note in (*_course_band_notes(spec, config), *_tied_ramp_notes(spec, config),
                 *_slope_start_notes(spec, config)):
        print(note, flush=True)
    if config.stall_generations is not None:
        print(
            f"Restarts CMA-ES after {config.stall_generations} generations without a "
            f"{STALL_TOLERANCE * 100:g} cm gain (population doubles, up to "
            f"{config.popsize * MAX_POPSIZE_FACTOR}). best.json always holds the best "
            "gait so far.",
            flush=True,
        )
    try:
        with graceful_stops():
            record = evolve(spec, config, run_dir, start_genome=start_genome, lineage=lineage)
    except KeyboardInterrupt:
        print("\nStopped before the first generation finished; nothing was saved.",
              file=sys.stderr)
        return 130
    _print_champion(record, run_dir)
    return 130 if record["interrupted"] else 0


def _course_band_notes(spec: EvalSpec, config: EvolutionConfig) -> list[str]:
    """One line per course terrain under a course block with per-surface
    bands: which band each named surface is drawn from, as the block attaches
    them to this course's sections (surface_design.md 2.3, S14)."""
    block = None if config.randomization is None else config.randomization.course
    if block is None:
        return []
    per_surface = {
        field: band for field, band in (("friction", block.friction),
                                        ("torsional", block.torsional),
                                        ("height", block.section_height))
        if band is not None and (field == "height" or isinstance(band[0], tuple))
    }
    if not per_surface and not (block.keep_first and block.shuffle):
        return []

    def words(field: str, band: tuple | None, unit: str = "") -> list[str]:
        return [] if band is None else [f"{field} {band[0]:g}-{band[1]:g}{unit}"]

    shared = [f"{field} {band[0]:g}-{band[1]:g}"
              for field, band in (("friction", block.friction), ("torsional", block.torsional))
              if band is not None and field not in per_surface]
    every = f" All sections: {', '.join(shared)}." if shared else ""
    notes = []
    for terrain in spec.terrains:
        if not terrain.is_course:
            continue
        parts = []
        for i, section in enumerate(terrain.sections):
            bands = []
            for field in ("friction", "torsional"):
                band = per_surface.get(field)
                bands += words(field, band[i] if band else None)
            height = per_surface.get("height")
            bands += words("height", height[i] if height else None, " m")
            parts.append(f"{section.name} {', '.join(bands) or 'nominal'}")
        order = ""
        if block.keep_first and block.shuffle:
            order = f" (slot 0 keeps {terrain.sections[0].name}, the others shuffled)"
        notes.append(f"Course bands of {terrain.name!r}{order}: {'; '.join(parts)}.{every}")
    return notes


def _tied_ramp_notes(spec: EvalSpec, config: EvolutionConfig) -> list[str]:
    """One line per course terrain whose ramp is tied to a section while the
    course block draws ``ramp_at``: the draw is made and stored, and ignored
    by the layout (surface_design.md 3.2)."""
    block = None if config.randomization is None else config.randomization.course
    if block is None or block.ramp_probability <= 0:
        return []
    low, high = block.ramp_at
    notes = []
    for terrain in spec.terrains:
        if not terrain.is_course or not terrain.ramp_in:
            continue
        foot = (f"{terrain.ramp_offset:g} m" if block.ramp_offset is None
                else f"{block.ramp_offset[0]:g}-{block.ramp_offset[1]:g} m, drawn")
        orders = ("under every drawn section order" if block.shuffle
                  else "in the nominal section order")
        notes.append(
            f"Note: the ramp of {terrain.name!r} is tied to its {terrain.ramp_in!r} section "
            f"(foot {foot} into it, {orders}): the ramp_at band "
            f"{low:g}-{high:g} m is drawn into every scenario and ignored.",
        )
    return notes


def _slope_start_notes(spec: EvalSpec, config: EvolutionConfig) -> list[str]:
    """One line per course terrain whose ramp is tied to a section, saying
    how many validation scenarios start on the slope: the ramp's foot nearer
    to the start line than the robot's front reaches in the spawn pose
    (``HexapodSim.front_reach``, measured on the model), so the robot drops
    onto the ramp at t = 0 (surface_design.md 3.3, risk 9.1). An absolute
    foot is at least ``COURSE_START_CLEAR_M`` ahead, beyond any body, so only
    a tied ramp can start under the robot. Without a randomisation the
    nominal course is every rollout, noted when it starts on the slope."""
    tied = [terrain for terrain in spec.terrains if terrain.is_course and terrain.ramp_in]
    if not tied:
        return []
    reach = HexapodSim(spec.morphology, config=spec.sim).front_reach()
    scenarios = validation_scenarios(config)
    why = (f"the ramp's foot is nearer than {reach:.2f} m to the start line, under the "
           f"robot's front, so it drops onto the ramp at t = 0 (surface_design.md 3.3)")
    notes = []
    for terrain in tied:
        def on_slope(scenario: Scenario, terrain: Terrain = terrain) -> bool:
            ramp = course_layout(terrain, scenario).ramp
            return ramp is not None and ramp[2] < reach

        if scenarios:
            count = sum(on_slope(scenario) for scenario in scenarios)
            notes.append(f"Note: {count} of {len(scenarios)} validation scenarios of "
                         f"{terrain.name!r} start on the slope: {why}.")
        elif on_slope(NOMINAL):
            notes.append(f"Note: every rollout of {terrain.name!r} starts on the slope: {why}.")
    return notes


def percent(fraction: float) -> str:
    """A fraction as a percentage that never reads 0% when it is not zero."""
    if 0 < fraction < 0.001:
        return "<0.1%"
    return f"{fraction:.1%}"


def _default_workers() -> int:
    return max(1, (os.cpu_count() or 2) - 2)


def encoding_size(spec: EvalSpec) -> int:
    return encoding_for(spec.controller, spec.symmetry).size


if __name__ == "__main__":
    # Re-enter through the real module name, so checkpoints pickle
    # hexapod.evolve.RunState rather than __main__.RunState.
    from hexapod.evolve import main as _main

    raise SystemExit(_main())

"""Evolve the per-leg network with NEAT, run through ARIEL's EA engine.

    .venv/bin/python -m hexapod.neat --name neat-tripod --variant tripod --generations 300
    .venv/bin/python -m hexapod.neat --name neat-contact --variant contact --forever
    .venv/bin/python -m hexapod.neat --resume runs/neat-tripod --generations 500
    .venv/bin/python -m hexapod.neat --race runs/neat-tripod

NEAT (NeuroEvolution of Augmenting Topologies, Stanley & Miikkulainen 2002)
evolves the weights *and* the wiring of the network that ``PerLegController``
runs on every leg, where the CMA-ES runs (``--controller neural-legs*``) only
tune the weights of a fixed 8-unit hidden layer. Every genome starts as the
smallest network that does anything: each input wired straight to the hip and
the knee output, no hidden units, knee bias set so the robot stands. Hidden
units and connections are added by mutation and kept only when they pay off;
speciation protects a new structure until its weights are tuned.

A genome is ARIEL's NEAT representation
(``ariel.body_phenotypes.robogen_lite.cppn_neat``: ``Genome``, ``Node``,
``Connection``, ``to_dict``/``from_dict``), subclassed as ``NeatGenome`` to
fix what ARIEL's version gets wrong for this use (see its docstring). For a
rollout it is compiled once into numpy arrays (``Phenotype``) that evaluate
all six legs in one pass per layer.

Variants (``--variant``) are the inputs of the CMA-ES modular networks they
are compared with (``VARIANTS``): ``tripod`` = ``neural-legs`` (each leg's
clock at its tripod phase; the clock frequency is an evolved gene, 0.8 Hz at
the start), ``contact`` = ``neural-legs-contact`` (no clock, side input, foot
switches), and ``alternate``, ``sync``, ``noclock``. All start standing.

Evaluation is the protocol of the CMA-ES runs ``runs/cvn-*``
(``experiments/cpg_vs_neural.py``): body 45 degree knee + 1 thigh brick + 1
spine spacer, one 15 s rollout on each of linoleum, carpet and rugged carpet,
body >= 2 cm, legs >= 1 cm apart after the stand-up second, ARIEL's servo;
fitness = mean of the three. Rollouts are deterministic, so a genome copied
unchanged (an elite) keeps its score instead of being rolled out again.

Each generation is two ARIEL ``EAOperation`` steps: ``reproduce`` (stagnant
species removed, offspring shared out by fitness sharing, elites copied,
crossover and mutation) and ``evaluate`` (rollouts across worker processes,
speciation, champion, history, checkpoint). ARIEL's ``Individual``s carry the
genome as a JSON dict (``NeatGenome.to_dict``) and are logged to SQLite.

Outputs in ``runs/<name>/``: ``config.json``, ``history.csv`` (one row per
generation; ``evaluations`` counts rollouts, ``hidden_nodes``,
``enabled_connections`` and ``frequency`` describe the champion),
``best.json`` (champion: genome, per-floor results), ``fitness.png``,
``checkpoint.pkl`` (for ``--resume``, saved after every generation) and
ARIEL's ``database.db`` (``database-<n>.db`` per resumed session; about
6 kB per new genome, more as networks grow, so roughly 0.6 MB per generation
at population 100).

``hexapod.replay`` and ``hexapod.report`` read CMA-ES champions only; use
``--race`` here to race a NEAT champion over 3 m.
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
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import NamedTuple

import numpy as np
from ariel.body_phenotypes.robogen_lite.cppn_neat.activations import ACTIVATION_FUNCTIONS
from ariel.body_phenotypes.robogen_lite.cppn_neat.connection import Connection
from ariel.body_phenotypes.robogen_lite.cppn_neat.genome import Genome
from ariel.body_phenotypes.robogen_lite.cppn_neat.node import Node
from ariel.ec import EA, EAOperation, Individual, Population

from hexapod.controller import (
    _RANGES,
    HIP,
    KNEE,
    MODULAR_CONTROLLERS,
    STANDING_KNEE,
    ModularNeuralEncoding,
    ModularVariant,
    PerLegController,
)
from hexapod.evolve import (
    KEEP,
    STOP_SIGNALS,
    _default_workers,
    _exit_when_orphaned,
    _mean_over_terrains,
    _stop_signals_ignored,
    _write_atomic,
    graceful_stops,
    percent,
)
from hexapod.morphology import HexapodConfig
from hexapod.simulation import (
    MIN_EVAL_SECONDS,
    HexapodSim,
    RolloutResult,
    SimConfig,
    check_duration,
)
from hexapod.terrain import TERRAINS, Terrain

# --- what is evolved and how it is scored ----------------------------------- #

# NEAT variant -> the CMA-ES modular network with the same inputs.
VARIANTS: dict[str, str] = {
    "tripod": "neural-legs",
    "alternate": "neural-legs-alternate",
    "sync": "neural-legs-sync",
    "noclock": "neural-legs-noclock",
    "contact": "neural-legs-contact",
}
# The protocol of runs/cvn-* (experiments/cpg_vs_neural.py).
PROTOCOL_BODY = HexapodConfig(upper_leg_bricks=1, knee_rotation_deg=45, spine_spacer_bricks=1)
PROTOCOL_FLOORS = ("linoleum", "carpet", "rugged_carpet")
PROTOCOL_TERRAINS = tuple(TERRAINS[name] for name in PROTOCOL_FLOORS)
PROTOCOL_SIM = SimConfig(min_leg_gap=0.01, leg_gap_from_start=False)
RACE_FLOORS = ("flat", *PROTOCOL_FLOORS)
RACE_SECONDS = 30.0

OUTPUT_ACTIVATION = "tanh"  # outputs in [-1, 1], i.e. +-pi/2 rad, as for CMA-ES
NEW_NODE_ACTIVATION = "tanh"  # ~identity near 0: a split barely changes the network
HIDDEN_ACTIVATIONS = tuple(ACTIVATION_FUNCTIONS)  # tanh, sigmoid, sin, gaussian, relu
# tanh(bias) * pi/2 = STANDING_KNEE: with all weights 0 the robot stands.
STANDING_KNEE_BIAS = float(np.arctanh(STANDING_KNEE / (np.pi / 2)))
FREQUENCY_LOW, FREQUENCY_HIGH, FREQUENCY_START = _RANGES["frequency"]  # Hz


def variant_of(variant: str) -> ModularVariant:
    """The inputs (clock, side, contacts) of a NEAT variant."""
    if variant not in VARIANTS:
        msg = f"variant must be one of {tuple(VARIANTS)}, got {variant!r}"
        raise ValueError(msg)
    return MODULAR_CONTROLLERS[VARIANTS[variant]]


def input_names(variant: str) -> tuple[str, ...]:
    """Per-leg inputs of a variant, in network input order."""
    return ModularNeuralEncoding(**variant_of(variant)._asdict()).input_names


def _sigmoid(x: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):  # exp(-x) -> inf gives 0, as it should
        return 1.0 / (1.0 + np.exp(-x))


def _gaussian(x: np.ndarray) -> np.ndarray:
    return np.exp(-(x**2))


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, x)


# ARIEL's activation functions (math, one float at a time), vectorised.
NUMPY_ACTIVATIONS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "sigmoid": _sigmoid,
    "tanh": np.tanh,
    "sin": np.sin,
    "gaussian": _gaussian,
    "relu": _relu,
}
if set(NUMPY_ACTIVATIONS) != set(ACTIVATION_FUNCTIONS):
    msg = f"ARIEL's activations changed: {sorted(ACTIVATION_FUNCTIONS)}"
    raise ImportError(msg)


def _is_number(value: object) -> bool:
    """A finite real number, but not a bool (JSON true would pass as 1)."""
    return (isinstance(value, numbers.Real) and not isinstance(value, bool | np.bool_)
            and math.isfinite(value))


def _is_whole(value: object, low: int) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= low


# --- settings ------------------------------------------------------------- #

_PROBABILITIES = (
    "crossover_rate", "interspecies_rate", "disabled_inherit_rate", "weight_mutation_rate",
    "weight_replace_rate", "bias_mutation_rate", "bias_replace_rate", "add_connection_rate",
    "add_node_rate", "toggle_rate", "activation_rate", "frequency_mutation_rate",
    "frequency_replace_rate",
)
_NON_NEGATIVE = (
    "excess_coefficient", "disjoint_coefficient", "weight_coefficient", "initial_weight_std",
    "weight_power", "replace_std", "bias_power", "frequency_power",
)
_POSITIVE = ("weight_limit", "initial_threshold", "min_threshold")


@dataclass(frozen=True)
class NeatConfig:
    """NEAT settings. Stored in ``config.json``, so a resumed run keeps them.

    ``generations=None`` runs until stopped. The defaults are the rates of
    Stanley & Miikkulainen (2002) where they gave one: weights of 80% of the
    children mutated (90% of those weights perturbed, 10% replaced), 3% add
    node, 5% add connection, 75% crossover, 0.1% interspecies crossover, a
    gene disabled in either parent stays disabled 75% of the time, species
    champions of >= 5 members copied unchanged, c1 = c2 = 1, c3 = 0.4. The
    compatibility threshold is steered towards ``target_species`` instead of
    fixed (their 3.0 suits sparse genomes; these start with ~40 connections,
    and the distance divides by the genome size).

    The paper gives no perturbation sizes for this weight scale. Mutating
    every weight and bias of a standing network (10% replaced from
    N(0, 0.3)) with a std of 0.2 / 0.1 / 0.05 broke the body or leg rule in
    79% / 58% / 25% of 24 children on flat, so 0.05 it is; replacements and
    new connections make the bigger jumps. A replaced bias is drawn around
    the node's starting bias (the knee output's is the standing bias), so a
    replacement does not put the body on the floor.
    """

    generations: int | None = 100
    popsize: int = 100
    seed: int = 42
    workers: int = 1
    target_species: int = 8
    # Compatibility distance and the threshold steered to target_species.
    excess_coefficient: float = 1.0
    disjoint_coefficient: float = 1.0
    weight_coefficient: float = 0.4
    initial_threshold: float = 0.3
    threshold_adjust: float = 0.1  # fraction per generation
    min_threshold: float = 0.01
    # Reproduction.
    stagnation_generations: int = 20  # a species this long without a new best dies
    elitism_min_size: int = 5  # species this big keep their champion unchanged
    keep_champion: bool = True  # the population's best genome is always kept unchanged
    survival_threshold: float = 0.2  # top fraction of a species that breeds
    crossover_rate: float = 0.75
    interspecies_rate: float = 0.001
    disabled_inherit_rate: float = 0.75
    # Mutation (weights and biases are clipped to +-weight_limit).
    initial_weight_std: float = 0.1
    weight_limit: float = 5.0
    weight_mutation_rate: float = 0.8  # chance that a child's weights are mutated
    weight_replace_rate: float = 0.1  # ... and then each weight is replaced, not perturbed
    weight_power: float = 0.05  # std of a perturbation
    replace_std: float = 0.3  # std of a new weight (replacement or new connection)
    bias_mutation_rate: float = 0.7
    bias_replace_rate: float = 0.1
    bias_power: float = 0.05
    add_connection_rate: float = 0.05
    add_node_rate: float = 0.03
    toggle_rate: float = 0.01  # enable or disable one connection
    activation_rate: float = 0.05  # change one hidden node's activation function
    frequency_mutation_rate: float = 0.8  # clock gene (Hz), mutated like a weight
    frequency_replace_rate: float = 0.1
    frequency_power: float = 0.05  # Hz

    def __post_init__(self) -> None:  # noqa: C901 - one check per setting
        if self.generations is not None and not _is_whole(self.generations, 1):
            msg = f"generations must be a whole number >= 1, got {self.generations!r}"
            raise ValueError(msg)
        for name, low in (("popsize", 2), ("workers", 1), ("target_species", 1),
                          ("stagnation_generations", 1), ("elitism_min_size", 1), ("seed", 0)):
            if not _is_whole(getattr(self, name), low):
                msg = f"{name} must be a whole number >= {low}, got {getattr(self, name)!r}"
                raise ValueError(msg)
        for name in _PROBABILITIES:
            value = getattr(self, name)
            if not (_is_number(value) and 0 <= value <= 1):
                msg = f"{name} must be in [0, 1], got {value!r}"
                raise ValueError(msg)
        for name in _NON_NEGATIVE:
            if not (_is_number(getattr(self, name)) and getattr(self, name) >= 0):
                msg = f"{name} must be a finite number >= 0, got {getattr(self, name)!r}"
                raise ValueError(msg)
        for name in _POSITIVE:
            if not (_is_number(getattr(self, name)) and getattr(self, name) > 0):
                msg = f"{name} must be a positive finite number, got {getattr(self, name)!r}"
                raise ValueError(msg)
        if not (_is_number(self.survival_threshold) and 0 < self.survival_threshold <= 1):
            msg = f"survival_threshold must be in (0, 1], got {self.survival_threshold!r}"
            raise ValueError(msg)
        if not (_is_number(self.threshold_adjust) and 0 <= self.threshold_adjust < 1):
            msg = f"threshold_adjust must be in [0, 1), got {self.threshold_adjust!r}"
            raise ValueError(msg)
        if not isinstance(self.keep_champion, bool):
            msg = f"keep_champion must be true or false, got {self.keep_champion!r}"
            raise ValueError(msg)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "NeatConfig":
        """Settings missing from an older config.json take their defaults."""
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


@dataclass(frozen=True)
class NeatSpec:
    """Everything needed to score a genome: variant, body, floors, servo.

    The defaults are the protocol of the CMA-ES runs it is compared with.
    """

    variant: str
    morphology: HexapodConfig = PROTOCOL_BODY
    terrains: tuple[Terrain, ...] = PROTOCOL_TERRAINS
    sim: SimConfig = PROTOCOL_SIM
    duration: float = MIN_EVAL_SECONDS

    def __post_init__(self) -> None:
        variant_of(self.variant)
        if not self.terrains:
            msg = "Give at least one terrain"
            raise ValueError(msg)
        names = [terrain.name for terrain in self.terrains]
        if len(set(names)) != len(names):
            msg = f"terrains must be distinct, got {names}"
            raise ValueError(msg)
        check_duration(self.duration, self.terrains)
        if self.sim.soft_start or self.sim.steering_gain:
            msg = ("steering and soft start shape a CPG's gait parameters; the network reads "
                   "the gyroscope and has to learn to steer itself")
            raise ValueError(msg)

    def to_dict(self) -> dict:
        return {
            "variant": self.variant,
            "morphology": self.morphology.to_dict(),
            "terrains": [t.to_dict() for t in self.terrains],
            "sim": self.sim.to_dict(),
            "duration": self.duration,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "NeatSpec":
        return cls(
            variant=data["variant"],
            morphology=HexapodConfig(**data["morphology"]),
            terrains=tuple(Terrain(**t) for t in data["terrains"]),
            sim=SimConfig(**data["sim"]),
            duration=data.get("duration", MIN_EVAL_SECONDS),
        )


# --- genome --------------------------------------------------------------- #


@dataclass
class InnovationTracker:
    """Hands out node ids and innovation numbers (part of the run state).

    Within one generation the same structural change gets the same numbers
    wherever it happens: a connection between the same two nodes the same
    innovation number, a split of the same connection the same node id (and
    the same two innovation numbers). ``new_generation`` forgets them, as in
    the original NEAT.
    """

    next_node: int
    next_innovation: int
    connections: dict[tuple[int, int], int] = field(default_factory=dict)  # this generation
    splits: dict[int, tuple[int, int, int]] = field(default_factory=dict)  # this generation

    @classmethod
    def start(cls, inputs: int) -> "InnovationTracker":
        """After the minimal genomes: input nodes, 2 outputs, 2 * inputs connections."""
        return cls(next_node=inputs + 2, next_innovation=2 * inputs)

    def new_generation(self) -> None:
        self.connections.clear()
        self.splits.clear()

    def connection(self, in_id: int, out_id: int) -> int:
        """Innovation number of a new connection ``in_id -> out_id``."""
        key = (in_id, out_id)
        if key not in self.connections:
            self.connections[key] = self.next_innovation
            self.next_innovation += 1
        return self.connections[key]

    def split(self, innovation: int, in_id: int, out_id: int) -> tuple[int, int, int]:
        """(new node, innovation of ``in -> node``, of ``node -> out``) for a
        split of connection ``innovation`` (``in_id -> out_id``)."""
        if innovation not in self.splits:
            node = self.next_node
            self.next_node += 1
            self.splits[innovation] = (node, self.connection(in_id, node),
                                       self.connection(node, out_id))
        return self.splits[innovation]


class NeatGenome(Genome):
    """ARIEL's NEAT genome, fixed for evolving a controller.

    Nodes ``0 .. inputs - 1`` are the inputs (``input_names`` order), nodes
    ``inputs + HIP`` and ``inputs + KNEE`` the hip and knee outputs (tanh),
    hidden nodes come after. Connections are keyed by innovation number and
    kept sorted by it. ``frequency`` is the clock gene (Hz) of a clocked
    variant and ``None`` without a clock.

    What it fixes in ARIEL's ``Genome``:

    * ``crossover`` left ``less_fit_parent`` unset (a crash) when the other
      parent was fitter, and could inherit disjoint genes from both parents,
      which can close a cycle. Here structure comes from the fitter parent
      only, matching genes from either, and a gene disabled in either parent
      stays disabled with ``disabled_inherit_rate``.
    * ``_mutate_add_connection`` could close a cycle through hidden nodes;
      here a connection is only added if the target cannot already reach the
      source (through any connection, enabled or not, so re-enabling one
      later is always safe too).
    * There was no weight or bias mutation, no enable toggle and no
      activation change; they are here, plus the clock frequency gene.
    * ``copy`` returned a plain ``Genome``; everything used the global
      ``random`` module. Here everything takes a ``numpy`` Generator.
    * ``activate`` is pure Python, one node and one input vector at a time;
      ``compile`` builds a ``Phenotype`` that evaluates all legs at once.
    """

    def __init__(
        self,
        nodes: dict[int, Node],
        connections: dict[int, Connection],
        fitness: float = 0.0,
        frequency: float | None = None,
    ) -> None:
        super().__init__(nodes, connections, fitness)
        self.frequency = frequency

    # ------------------------------------------------------------------ #
    # Construction and serialisation
    # ------------------------------------------------------------------ #
    @classmethod
    def minimal(
        cls,
        inputs: int,
        rng: np.random.Generator,
        weight_std: float = 0.1,
        frequency: float | None = None,
    ) -> "NeatGenome":
        """Every input wired to both outputs, no hidden nodes, weights drawn
        from N(0, ``weight_std``), knee bias set to stand (``STANDING_KNEE``).
        Innovation ``2 * input + output`` for every genome of a run."""
        nodes = {i: Node(i, "input", None, 0.0) for i in range(inputs)}
        nodes[inputs + HIP] = Node(inputs + HIP, "output", OUTPUT_ACTIVATION, 0.0)
        nodes[inputs + KNEE] = Node(inputs + KNEE, "output", OUTPUT_ACTIVATION, STANDING_KNEE_BIAS)
        weights = np.zeros((inputs, 2))
        if weight_std > 0:
            weights = rng.normal(0.0, weight_std, (inputs, 2))
        connections = {}
        for i in range(inputs):
            for output in (HIP, KNEE):
                innovation = 2 * i + output
                connections[innovation] = Connection(
                    i, inputs + output, float(weights[i, output]), True, innovation,
                )
        return cls(nodes, connections, 0.0, frequency)

    @classmethod
    def random(cls, *args: object, **kwargs: object) -> "NeatGenome":  # noqa: ARG003
        msg = ("NeatGenome.random would draw from the global random module and start "
               "with sigmoid outputs; use NeatGenome.minimal(inputs, rng)")
        raise TypeError(msg)

    def copy(self) -> "NeatGenome":
        return NeatGenome(
            {key: node.copy() for key, node in self.nodes.items()},
            {key: conn.copy() for key, conn in self.connections.items()},
            self.fitness,
            self.frequency,
        )

    def to_dict(self) -> dict:
        """ARIEL's record plus the clock gene; JSON-safe."""
        record = super().to_dict()
        record["frequency"] = self.frequency
        return record

    @classmethod
    def from_dict(cls, data: dict, fitness: float = 0.0) -> "NeatGenome":
        """Rebuild and check a genome written by ``to_dict``.

        Raises
        ------
        ValueError
            If the record is not a well-formed feed-forward NEAT genome.
        """
        try:
            genome = super().from_dict(data)
            genome.frequency = data.get("frequency")
        except (KeyError, TypeError, ValueError, AttributeError) as error:
            msg = f"not a NEAT genome record ({error!r})"
            raise ValueError(msg) from error
        genome.nodes = dict(sorted(genome.nodes.items()))
        genome.connections = dict(sorted(genome.connections.items()))
        genome.fitness = fitness
        genome.validate()
        return genome

    def validate(self) -> None:  # noqa: C901, PLR0912 - one check per rule
        """Raise ``ValueError`` unless this is a well-formed genome: inputs
        ``0 .. n-1``, two tanh outputs after them, known hidden activations,
        finite numbers, connections between existing nodes that never leave
        an output or enter an input, no duplicates and no cycle."""
        inputs = sorted(k for k, node in self.nodes.items() if node.typ == "input")
        n = len(inputs)
        if n == 0 or inputs != list(range(n)):
            msg = f"the input nodes must be 0 .. n-1, got {inputs}"
            raise ValueError(msg)
        outputs = sorted(k for k, node in self.nodes.items() if node.typ == "output")
        if outputs != [n + HIP, n + KNEE]:
            msg = f"the outputs must be nodes {n + HIP} (hip) and {n + KNEE} (knee), got {outputs}"
            raise ValueError(msg)
        for key, node in self.nodes.items():
            if node._id != key:  # noqa: SLF001 - ARIEL's attribute name
                msg = f"node {key} is stored with id {node._id}"  # noqa: SLF001
                raise ValueError(msg)
            if node.typ not in ("input", "hidden", "output"):
                msg = f"node {key} has unknown type {node.typ!r}"
                raise ValueError(msg)
            if node.typ == "output" and node.activation != OUTPUT_ACTIVATION:
                msg = f"output node {key} must use {OUTPUT_ACTIVATION}, got {node.activation!r}"
                raise ValueError(msg)
            if node.typ == "hidden" and node.activation not in ACTIVATION_FUNCTIONS:
                msg = f"hidden node {key} has unknown activation {node.activation!r}"
                raise ValueError(msg)
            if node.typ != "input" and not _is_number(node.bias):
                msg = f"node {key} has a non-finite bias {node.bias!r}"
                raise ValueError(msg)
        pairs = set()
        for innovation, conn in self.connections.items():
            if conn.innov_id != innovation:
                msg = f"connection {innovation} is stored with innovation {conn.innov_id}"
                raise ValueError(msg)
            if conn.in_id not in self.nodes or conn.out_id not in self.nodes:
                msg = f"connection {innovation} joins unknown nodes {conn.in_id} -> {conn.out_id}"
                raise ValueError(msg)
            if self.nodes[conn.in_id].typ == "output" or self.nodes[conn.out_id].typ == "input":
                msg = f"connection {innovation} leaves an output or enters an input"
                raise ValueError(msg)
            if not _is_number(conn.weight) or not isinstance(conn.enabled, bool):
                msg = f"connection {innovation} has a bad weight or enabled flag"
                raise ValueError(msg)
            if (conn.in_id, conn.out_id) in pairs:
                msg = f"connection {conn.in_id} -> {conn.out_id} appears twice"
                raise ValueError(msg)
            pairs.add((conn.in_id, conn.out_id))
        if self.frequency is not None and not _is_number(self.frequency):
            msg = f"frequency must be a finite number or None, got {self.frequency!r}"
            raise ValueError(msg)
        successors = self._successors()
        for node in self.nodes:
            if node in self._downstream(successors, successors[node]):
                msg = f"the connections form a cycle through node {node}"
                raise ValueError(msg)

    # ------------------------------------------------------------------ #
    # Structure
    # ------------------------------------------------------------------ #
    @property
    def inputs(self) -> int:
        return sum(1 for node in self.nodes.values() if node.typ == "input")

    @property
    def hidden_nodes(self) -> int:
        return sum(1 for node in self.nodes.values() if node.typ == "hidden")

    @property
    def enabled_connections(self) -> int:
        return sum(1 for conn in self.connections.values() if conn.enabled)

    def _successors(self) -> dict[int, list[int]]:
        """Targets of every connection, enabled or not, per node."""
        successors: dict[int, list[int]] = {key: [] for key in self.nodes}
        for conn in self.connections.values():
            successors[conn.in_id].append(conn.out_id)
        return successors

    @staticmethod
    def _downstream(successors: dict[int, list[int]], start: list[int]) -> set[int]:
        """Every node reachable from the nodes in ``start`` (included)."""
        seen, stack = set(start), list(start)
        while stack:
            for target in successors[stack.pop()]:
                if target not in seen:
                    seen.add(target)
                    stack.append(target)
        return seen

    def _open_pairs(self) -> list[tuple[int, int]]:
        """(source, target) pairs a new feed-forward connection may join:
        source an input or hidden node, target a hidden node or output, not
        connected yet, and the target cannot reach the source (no cycle)."""
        successors = self._successors()
        existing = {(conn.in_id, conn.out_id) for conn in self.connections.values()}
        sources = [k for k, node in self.nodes.items() if node.typ != "output"]
        pairs = []
        for target, node in self.nodes.items():
            if node.typ == "input":
                continue
            downstream = self._downstream(successors, [target])
            pairs += [(source, target) for source in sources
                      if source not in downstream and (source, target) not in existing]
        return pairs

    # ------------------------------------------------------------------ #
    # Mutation
    # ------------------------------------------------------------------ #
    def mutate(  # type: ignore[override] - reproducible, all mutation kinds
        self, rng: np.random.Generator, tracker: InnovationTracker, config: NeatConfig,
    ) -> None:
        """Apply each kind of mutation with its rate from ``config``."""
        if rng.random() < config.add_node_rate:
            self._mutate_add_node(rng, tracker)
        if rng.random() < config.add_connection_rate:
            self._mutate_add_connection(rng, tracker, config)
        if rng.random() < config.weight_mutation_rate:
            self._mutate_weights(rng, config)
        if rng.random() < config.bias_mutation_rate:
            self._mutate_biases(rng, config)
        if rng.random() < config.toggle_rate:
            self._mutate_enabled(rng)
        if rng.random() < config.activation_rate:
            self._mutate_activation(rng)
        if self.frequency is not None and rng.random() < config.frequency_mutation_rate:
            self._mutate_frequency(rng, config)
        # Innovations handed out earlier this generation can be smaller.
        self.nodes = dict(sorted(self.nodes.items()))
        self.connections = dict(sorted(self.connections.items()))

    def _mutate_add_connection(  # type: ignore[override]
        self, rng: np.random.Generator, tracker: InnovationTracker, config: NeatConfig,
    ) -> None:
        """Join two unconnected nodes, feed-forward only (no-op if none can be)."""
        pairs = self._open_pairs()
        if not pairs:
            return
        in_id, out_id = pairs[rng.integers(len(pairs))]
        innovation = tracker.connection(in_id, out_id)
        weight = float(np.clip(rng.normal(0.0, config.replace_std),
                               -config.weight_limit, config.weight_limit))
        self.connections[innovation] = Connection(in_id, out_id, weight, True, innovation)

    def _mutate_add_node(  # type: ignore[override]
        self, rng: np.random.Generator, tracker: InnovationTracker,
    ) -> None:
        """Split an enabled connection ``a -> b`` into ``a -> new -> b``:
        weight 1 in, the old weight out, so the network barely changes."""
        enabled = [conn for conn in self.connections.values() if conn.enabled]
        if not enabled:
            return
        split = enabled[rng.integers(len(enabled))]
        node, first, second = tracker.split(split.innov_id, split.in_id, split.out_id)
        if node in self.nodes:  # cannot happen: one split per child and generation
            return
        split.enabled = False
        self.nodes[node] = Node(node, "hidden", NEW_NODE_ACTIVATION, 0.0)
        self.connections[first] = Connection(split.in_id, node, 1.0, True, first)
        self.connections[second] = Connection(node, split.out_id, split.weight, True, second)

    def _perturbed(  # noqa: PLR0913
        self, rng: np.random.Generator, values: list[float], replace_rate: float,
        power: float, config: NeatConfig, centres: float | list[float] = 0.0,
    ) -> list[float]:
        """Most values plus N(0, power), a few replaced by their centre plus
        N(0, replace_std)."""
        replaced = rng.random(len(values)) < replace_rate
        noise = rng.normal(0.0, 1.0, len(values))
        new = np.where(replaced, np.asarray(centres) + noise * config.replace_std,
                       np.asarray(values) + noise * power)
        return [float(v) for v in np.clip(new, -config.weight_limit, config.weight_limit)]

    def _mutate_weights(self, rng: np.random.Generator, config: NeatConfig) -> None:
        conns = list(self.connections.values())
        new = self._perturbed(rng, [c.weight for c in conns], config.weight_replace_rate,
                              config.weight_power, config)
        for conn, weight in zip(conns, new, strict=True):
            conn.weight = weight

    def _mutate_biases(self, rng: np.random.Generator, config: NeatConfig) -> None:
        """Perturb every bias; a replaced bias is drawn around the bias the
        node starts with. For the knee output that is the standing bias: a
        replacement around 0 would lower the body onto the floor (knee bias
        >= 0 breaks the body rule, -0.1 still stands)."""
        knee = self.inputs + KNEE
        nodes = [node for node in self.nodes.values() if node.typ != "input"]
        centres = [STANDING_KNEE_BIAS if node._id == knee else 0.0  # noqa: SLF001 - ARIEL's name
                   for node in nodes]
        new = self._perturbed(rng, [n.bias for n in nodes], config.bias_replace_rate,
                              config.bias_power, config, centres)
        for node, bias in zip(nodes, new, strict=True):
            node.bias = bias

    def _mutate_enabled(self, rng: np.random.Generator) -> None:
        """Enable or disable one connection (enabling never closes a cycle)."""
        conns = list(self.connections.values())
        if conns:
            conn = conns[rng.integers(len(conns))]
            conn.enabled = not conn.enabled

    def _mutate_activation(self, rng: np.random.Generator) -> None:
        hidden = [node for node in self.nodes.values() if node.typ == "hidden"]
        if hidden:
            node = hidden[rng.integers(len(hidden))]
            others = [name for name in HIDDEN_ACTIVATIONS if name != node.activation]
            node.activation = others[rng.integers(len(others))]

    def _mutate_frequency(self, rng: np.random.Generator, config: NeatConfig) -> None:
        if rng.random() < config.frequency_replace_rate:
            value = rng.uniform(FREQUENCY_LOW, FREQUENCY_HIGH)
        else:
            value = self.frequency + rng.normal(0.0, config.frequency_power)
        self.frequency = float(np.clip(value, FREQUENCY_LOW, FREQUENCY_HIGH))

    # ------------------------------------------------------------------ #
    # Crossover and speciation
    # ------------------------------------------------------------------ #
    def crossover(  # type: ignore[override]
        self, other: "NeatGenome", rng: np.random.Generator, config: NeatConfig,
    ) -> "NeatGenome":
        """Child of this genome and ``other`` (higher ``fitness`` = fitter;
        a tie goes to the smaller genome, then to this one).

        The child has exactly the fitter parent's genes, so its wiring is the
        fitter parent's (acyclic). Matching genes (same innovation, so the
        same two nodes) take their weight, bias, activation and clock from a
        random parent.
        """
        if (other.fitness, -len(other.connections)) > (self.fitness, -len(self.connections)):
            fitter, weaker = other, self
        else:
            fitter, weaker = self, other
        connections = {}
        for innovation, mine in fitter.connections.items():
            theirs = weaker.connections.get(innovation)
            child = (mine if theirs is None or rng.random() < 0.5 else theirs).copy()
            disabled = not mine.enabled or (theirs is not None and not theirs.enabled)
            child.enabled = not (disabled and rng.random() < config.disabled_inherit_rate)
            connections[innovation] = child
        nodes = {}
        for key, mine in fitter.nodes.items():
            theirs = weaker.nodes.get(key)
            nodes[key] = (mine if theirs is None or rng.random() < 0.5 else theirs).copy()
        frequency = fitter.frequency
        if frequency is not None and weaker.frequency is not None and rng.random() < 0.5:
            frequency = weaker.frequency
        return NeatGenome(nodes, connections, 0.0, frequency)

    def distance(self, other: "NeatGenome", config: NeatConfig) -> float:
        """Compatibility distance ``(c1 E + c2 D) / N + c3 W``: excess and
        disjoint connection genes over the larger genome's gene count, plus
        the mean weight difference of matching genes."""
        mine, theirs = self.connections, other.connections
        size = max(len(mine), len(theirs))
        if size == 0:
            return 0.0
        matching = sorted(mine.keys() & theirs.keys())
        unmatched = mine.keys() ^ theirs.keys()
        cutoff = min(max(mine, default=-1), max(theirs, default=-1))
        excess = sum(1 for innovation in unmatched if innovation > cutoff)
        disjoint = len(unmatched) - excess
        weights = (
            sum(abs(mine[k].weight - theirs[k].weight) for k in matching) / len(matching)
            if matching else 0.0
        )
        return ((config.excess_coefficient * excess + config.disjoint_coefficient * disjoint)
                / size + config.weight_coefficient * weights)

    # ------------------------------------------------------------------ #
    # Phenotype
    # ------------------------------------------------------------------ #
    def compile(self) -> "Phenotype":
        return Phenotype(self)

    def activate(self, inputs: list[float]) -> list[float]:
        """[hip, knee] for one input vector. Compiles the network on every
        call: for many calls, ``compile()`` once and reuse the phenotype.
        (``Genome.activate(genome, inputs)`` is ARIEL's reference version.)"""
        return self.compile().activate(np.asarray(inputs, dtype=float)[None, :])[0].tolist()


class _Layer(NamedTuple):
    start: int  # first value column it writes; it reads every column before it
    stop: int
    weights: np.ndarray  # (start, stop - start)
    bias: np.ndarray  # (stop - start,)
    activations: tuple[tuple[Callable[[np.ndarray], np.ndarray], np.ndarray], ...]


class Phenotype:
    """A genome compiled into numpy arrays, evaluating many legs at once.

    Only the nodes the outputs depend on (through enabled connections) are
    kept. They are grouped into layers by depth (longest path from the
    inputs), so each layer is one matrix product over every column computed
    before it, then each activation function on its own nodes.
    """

    def __init__(self, genome: NeatGenome) -> None:  # noqa: C901 - one pass per step
        inputs = genome.inputs
        outputs = [inputs + HIP, inputs + KNEE]
        incoming: dict[int, list[Connection]] = {key: [] for key in genome.nodes}
        for conn in genome.connections.values():
            if conn.enabled:
                incoming[conn.out_id].append(conn)
        needed, stack = set(outputs), list(outputs)
        while stack:
            for conn in incoming[stack.pop()]:
                if genome.nodes[conn.in_id].typ != "input" and conn.in_id not in needed:
                    needed.add(conn.in_id)
                    stack.append(conn.in_id)

        # Depth in topological order (Kahn), which also catches cycles.
        successors: dict[int, list[int]] = {key: [] for key in needed}
        waiting = dict.fromkeys(needed, 0)
        for key in needed:
            for conn in incoming[key]:
                if conn.in_id in needed:
                    successors[conn.in_id].append(key)
                    waiting[key] += 1
        depth = dict.fromkeys(range(inputs), 0)
        ready = sorted(key for key in needed if waiting[key] == 0)
        while ready:
            key = ready.pop()
            depth[key] = 1 + max((depth[conn.in_id] for conn in incoming[key]), default=0)
            for target in successors[key]:
                waiting[target] -= 1
                if waiting[target] == 0:
                    ready.append(target)
        if any(key not in depth for key in needed):
            msg = "the enabled connections form a cycle"
            raise ValueError(msg)

        column = {key: key for key in range(inputs)}
        layers = []
        width = inputs
        for level in sorted({depth[key] for key in needed}):
            keys = sorted(key for key in needed if depth[key] == level)
            for j, key in enumerate(keys):
                column[key] = width + j
            weights = np.zeros((width, len(keys)))
            for j, key in enumerate(keys):
                for conn in incoming[key]:
                    weights[column[conn.in_id], j] += conn.weight
            by_function: dict[str, list[int]] = {}
            for j, key in enumerate(keys):
                by_function.setdefault(genome.nodes[key].activation, []).append(j)
            layers.append(_Layer(
                start=width,
                stop=width + len(keys),
                weights=weights,
                bias=np.array([genome.nodes[key].bias for key in keys], dtype=float),
                activations=tuple((NUMPY_ACTIVATIONS[name], np.array(positions))
                                  for name, positions in sorted(by_function.items())),
            ))
            width += len(keys)
        self.inputs = inputs
        self.hidden = len(needed) - len(outputs)  # hidden nodes that affect the outputs
        self.frequency = genome.frequency
        self._layers = tuple(layers)
        self._width = width
        self._outputs = np.array([column[key] for key in outputs])

    def activate(self, inputs: np.ndarray) -> np.ndarray:
        """(rows, inputs) -> (rows, 2) hip and knee outputs in [-1, 1]."""
        inputs = np.asarray(inputs, dtype=float)
        if inputs.ndim != 2 or inputs.shape[1] != self.inputs:
            msg = f"expected inputs of shape (rows, {self.inputs}), got {inputs.shape}"
            raise ValueError(msg)
        values = np.empty((inputs.shape[0], self._width))
        values[:, : self.inputs] = inputs
        for layer in self._layers:
            before = values[:, : layer.start] @ layer.weights + layer.bias
            out = values[:, layer.start : layer.stop]  # a view: writes go into values
            for function, positions in layer.activations:
                out[:, positions] = function(before[:, positions])
        return values[:, self._outputs]


class NeatController(PerLegController):
    """``PerLegController`` running a compiled NEAT network on all six legs
    at once (the variant decides the inputs; see ``VARIANTS``)."""

    def __init__(self, phenotype: Phenotype, variant: str, control_dt: float = 0.02) -> None:
        modular = variant_of(variant)
        expected = len(input_names(variant))
        if phenotype.inputs != expected:
            msg = (f"the {variant} variant gives each leg {expected} inputs, "
                   f"the network has {phenotype.inputs}")
            raise ValueError(msg)
        self.phenotype = phenotype
        self.variant = variant
        super().__init__(phenotype.frequency, None, clock=modular.clock, side=modular.side,
                         contacts=modular.contacts, leaky=False, control_dt=control_dt)

    def network(self, inputs: np.ndarray) -> np.ndarray:
        return self.phenotype.activate(inputs)


# --- evaluation (worker processes) ------------------------------------------ #


class NeatEvaluator:
    """Scores genome records on the terrains of a ``NeatSpec`` (one per process)."""

    def __init__(self, spec: NeatSpec) -> None:
        self.spec = spec
        self._sims = {t.name: HexapodSim(spec.morphology, t, spec.sim) for t in spec.terrains}

    def evaluate(self, genome: dict) -> dict:
        """One rollout per terrain; fitness = their mean."""
        phenotype = NeatGenome.from_dict(genome).compile()
        results = {}
        for name, sim in self._sims.items():
            controller = NeatController(phenotype, self.spec.variant, sim.control_dt)
            results[name] = sim.rollout(controller, self.spec.duration).to_dict()
        fitness = float(np.mean([result["fitness"] for result in results.values()]))
        return {"fitness": fitness, "terrains": results}


_EVALUATOR: NeatEvaluator | None = None


def _init_worker(spec: NeatSpec) -> None:
    global _EVALUATOR  # noqa: PLW0603 - one evaluator per worker process
    # The main process handles Ctrl-C and shuts the pool down (see
    # hexapod.evolve._init_worker).
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    threading.Thread(target=_exit_when_orphaned, args=(os.getppid(),), daemon=True).start()
    _EVALUATOR = NeatEvaluator(spec)


def _evaluate_job(genome: dict) -> dict:
    return _EVALUATOR.evaluate(genome)


class NeatPool:
    """Evaluates batches of genome records, in-process or across workers."""

    def __init__(self, spec: NeatSpec, workers: int) -> None:
        self._executor: ProcessPoolExecutor | None = None
        self._local: NeatEvaluator | None = None
        if workers > 1:
            self._executor = ProcessPoolExecutor(
                max_workers=workers,
                mp_context=mp.get_context("spawn"),
                initializer=_init_worker,
                initargs=(spec,),
            )
        else:
            self._local = NeatEvaluator(spec)

    def evaluate(self, genomes: list[dict]) -> list[dict]:
        if self._local is not None:
            return [self._local.evaluate(genome) for genome in genomes]
        # Workers start while the jobs are submitted; with Ctrl-C ignored a
        # stop during their start-up prints no traceback per worker.
        with _stop_signals_ignored(signal.SIGINT, signal.SIGHUP):
            results = self._executor.map(_evaluate_job, genomes)
        return list(results)

    def close(self) -> None:
        executor, self._executor = self._executor, None
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)


# --- population, species and the run state ---------------------------------- #


@dataclass
class Member:
    """A genome of the current population and its evaluation."""

    key: int
    genome: NeatGenome
    born: int
    parents: tuple[int, ...] = ()
    result: dict | None = None  # NeatEvaluator.evaluate
    species: int | None = None

    @property
    def fitness(self) -> float:
        if self.result is None:
            msg = f"genome {self.key} has not been evaluated"
            raise ValueError(msg)
        return self.result["fitness"]


@dataclass
class Species:
    key: int
    created: int
    representative: NeatGenome
    members: list[int] = field(default_factory=list)  # genome keys
    fitness: float = -math.inf  # best member of the current generation
    best_fitness: float = -math.inf  # best ever, for the stagnation rule
    last_improved: int = 0


@dataclass
class RunState:
    """Everything a run needs to continue after a stop.

    Pickled to ``checkpoint.pkl`` after every generation, once it has been
    evaluated and sorted into species and before it reproduces.
    """

    rng: np.random.Generator
    tracker: InnovationTracker
    threshold: float
    population: list[Member]  # sorted by key
    species: dict[int, Species] = field(default_factory=dict)
    next_genome_key: int = 0
    next_species_key: int = 0
    generation: int = 0
    evaluations: int = 0  # rollouts
    champion: dict | None = None
    history: list[dict] = field(default_factory=list)
    session: int = 1
    elapsed: float = 0.0


def _minimal_genome(variant: str, rng: np.random.Generator, weight_std: float) -> NeatGenome:
    """A standing start for the variant (with the clock gene if it has a clock)."""
    frequency = FREQUENCY_START if variant_of(variant).clock is not None else None
    return NeatGenome.minimal(len(input_names(variant)), rng, weight_std, frequency)


def new_state(spec: NeatSpec, config: NeatConfig) -> RunState:
    """Generation 0: ``popsize`` minimal standing networks."""
    rng = np.random.default_rng(config.seed)
    population = [
        Member(key, _minimal_genome(spec.variant, rng, config.initial_weight_std), born=0)
        for key in range(config.popsize)
    ]
    return RunState(
        rng=rng,
        tracker=InnovationTracker.start(len(input_names(spec.variant))),
        threshold=config.initial_threshold,
        population=population,
        next_genome_key=config.popsize,
    )


def speciate(state: RunState, config: NeatConfig) -> float:
    """Sort the evaluated population into species and steer the threshold.

    As in Stanley & Miikkulainen (2002): every genome joins the oldest
    species whose representative (a random member of it in the previous
    generation) is within the threshold, or founds a new species; species
    left without members die. Then the threshold moves by
    ``threshold_adjust`` towards ``target_species``. Because the oldest
    species come first, a higher threshold lets them absorb younger ones, so
    the count follows the threshold both ways. Returns the threshold used.
    """
    threshold = state.threshold
    placed: dict[int, list[Member]] = {key: [] for key in state.species}
    for member in state.population:
        for key, group in placed.items():  # oldest first
            if state.species[key].representative.distance(member.genome, config) < threshold:
                group.append(member)
                break
        else:
            new = state.next_species_key
            state.next_species_key += 1
            state.species[new] = Species(new, state.generation, member.genome)
            placed[new] = [member]

    survivors = {}
    for key, group in placed.items():
        if not group:
            continue
        species = state.species[key]
        species.members = [m.key for m in group]
        for member in group:
            member.species = key
        species.fitness = max(m.fitness for m in group)
        if species.fitness > species.best_fitness:
            species.best_fitness = species.fitness
            species.last_improved = state.generation
        species.representative = group[state.rng.integers(len(group))].genome  # for next time
        survivors[key] = species
    state.species = survivors
    if len(survivors) < config.target_species:
        state.threshold = max(config.min_threshold, threshold * (1 - config.threshold_adjust))
    elif len(survivors) > config.target_species:
        state.threshold = threshold * (1 + config.threshold_adjust)
    return threshold


def allocate(shares: list[float], total: int) -> list[int]:
    """Split ``total`` in proportion to ``shares`` (largest remainders get
    the rounding; ties go to the earlier share)."""
    shares = np.asarray(shares, dtype=float)
    exact = total * shares / shares.sum()
    counts = np.floor(exact).astype(int)
    order = sorted(range(len(shares)), key=lambda i: (-(exact[i] - counts[i]), i))
    for i in order[: total - int(counts.sum())]:
        counts[i] += 1
    return [int(c) for c in counts]


def reproduce(state: RunState, config: NeatConfig) -> tuple[list[Member], set[int]]:
    """The next generation (``popsize`` members, sorted by key) and the keys
    of the elites in it (copied unchanged, already evaluated).

    Species that have not improved for ``stagnation_generations`` die,
    except the one holding the population's best genome. The others share
    the offspring in proportion to their mean fitness, shifted so that the
    worst genome scores 0 (explicit fitness sharing: sum of f / species
    size; fitnesses can be negative). A species of at least
    ``elitism_min_size`` keeps its champion, and with ``keep_champion`` the
    population's best genome is always kept (as in Stanley's NEAT code); the
    rest are children of each species' top ``survival_threshold``
    (crossover with ``crossover_rate``, rarely with another species, then
    mutation).
    """
    state.tracker.new_generation()
    members = {m.key: m for m in state.population}
    for member in state.population:
        member.genome.fitness = member.fitness  # crossover picks the fitter parent by it
    top = max(state.population, key=lambda m: (m.fitness, -m.key))
    best = state.species[top.species]
    species = list(state.species.values())
    alive = [s for s in species if s is best
             or state.generation - s.last_improved < config.stagnation_generations]
    low = min(m.fitness for m in state.population)
    shares = [float(np.mean([members[k].fitness - low for k in s.members])) for s in alive]
    counts = allocate(shares if sum(shares) > 0 else [1.0] * len(alive), config.popsize)
    if config.keep_champion and counts[alive.index(best)] == 0:
        largest = max(range(len(counts)), key=lambda i: (counts[i], -i))
        counts[largest] -= 1
        counts[alive.index(best)] = 1

    ranked = {s.key: sorted(s.members, key=lambda k: (-members[k].fitness, k)) for s in alive}
    breeders = {
        key: keys[: max(min(2, len(keys)), math.ceil(config.survival_threshold * len(keys)))]
        for key, keys in ranked.items()
    }
    offspring: list[Member] = []
    elites: set[int] = set()
    for s, count in zip(alive, counts, strict=True):
        children = count
        if count > 0 and (len(s.members) >= config.elitism_min_size
                          or (config.keep_champion and s is best)):
            elite = members[ranked[s.key][0]]  # for the best species: the population's best
            offspring.append(elite)
            elites.add(elite.key)
            children -= 1
        offspring += [_child(state, config, s, alive, breeders, members) for _ in range(children)]
    state.species = {s.key: s for s, count in zip(alive, counts, strict=True) if count > 0}
    return sorted(offspring, key=lambda m: m.key), elites


def _child(  # noqa: PLR0913
    state: RunState,
    config: NeatConfig,
    species: Species,
    alive: list[Species],
    breeders: dict[int, list[int]],
    members: dict[int, Member],
) -> Member:
    rng = state.rng
    pool = breeders[species.key]
    mother = members[pool[rng.integers(len(pool))]]
    if rng.random() < config.crossover_rate:
        others = [s for s in alive if s.key != species.key]
        if others and rng.random() < config.interspecies_rate:
            pool = breeders[others[rng.integers(len(others))].key]
        father = members[pool[rng.integers(len(pool))]]
        genome = mother.genome.crossover(father.genome, rng, config)
        parents = (mother.key, father.key)
    else:
        genome = mother.genome.copy()
        parents = (mother.key,)
    genome.mutate(rng, state.tracker, config)
    key = state.next_genome_key
    state.next_genome_key += 1
    return Member(key, genome, born=state.generation + 1, parents=parents)


# --- the run -------------------------------------------------------------- #

HISTORY_COLUMNS = (
    "generation",
    "evaluations",  # rollouts so far
    "best",
    "mean",
    "median",
    "worst",
    "champion",
    "species",
    "threshold",  # the compatibility threshold this generation was sorted with
    "hidden_nodes",  # of the champion
    "enabled_connections",  # of the champion
    "mean_hidden_nodes",  # of the population
    "frequency",  # champion's clock in Hz (empty without a clock)
    "best_forward",
    "best_lateral",
    "best_yaw",
    "seconds",
)
CHECKPOINT = "checkpoint.pkl"
STALE_OUTPUTS = ("best.json", "history.csv", "fitness.png", CHECKPOINT)


def preflight(spec: NeatSpec) -> None:
    """Fail before anything is written if the run cannot work.

    Raises
    ------
    ValueError
        If the morphology's hinge rotations leave a joint unable to do its
        job. (The settings check themselves in ``NeatSpec``/``NeatConfig``.)
    """
    sim = HexapodSim(spec.morphology, config=spec.sim)
    genome = _minimal_genome(spec.variant, np.random.default_rng(0), 0.0)
    NeatController(genome.compile(), spec.variant, sim.control_dt)


def evolve(spec: NeatSpec, config: NeatConfig, run_dir: Path) -> dict:
    """Run NEAT and return the champion record written to ``best.json``.

    ``history.csv``, ``best.json`` and ``checkpoint.pkl`` are updated after
    every generation, so the run can be raced while it goes and continued
    with ``resume``. On Ctrl-C the run stops after saving the last complete
    generation, with ``interrupted`` set in the record.
    """
    preflight(spec)
    run_dir.mkdir(parents=True, exist_ok=True)
    # A re-used directory must not keep the previous run's results around if
    # this run dies early.
    stale = [run_dir / name for name in STALE_OUTPUTS]
    stale += [*run_dir.glob("*.mp4"), *run_dir.glob("database*.db")]
    for path in stale:
        path.unlink(missing_ok=True)
    saved = {
        "algorithm": "neat",
        "spec": spec.to_dict(),
        "neat": config.to_dict(),
        "inputs": list(input_names(spec.variant)),
    }
    (run_dir / "config.json").write_text(json.dumps(saved, indent=2))
    with (run_dir / "history.csv").open("w", newline="") as handle:
        csv.DictWriter(handle, fieldnames=HISTORY_COLUMNS).writeheader()
    try:
        return _run(spec, config, run_dir, new_state(spec, config), resumed=False)
    except KeyboardInterrupt:
        if not (run_dir / CHECKPOINT).exists():
            # Stopped before the first generation finished: leave the
            # directory as if the run never started (half-written files too).
            for name in ("config.json", "database.db", *STALE_OUTPUTS):
                (run_dir / name).unlink(missing_ok=True)
                (run_dir / f"{name}.tmp").unlink(missing_ok=True)
        raise


def resume(
    run_dir: Path,
    *,
    generations: int | None | str = KEEP,
    workers: int | None = None,
) -> dict:
    """Continue a stopped (or finished) run exactly from its last checkpoint.

    ``generations`` is the new total generation target (``None`` = until
    stopped); by default the run's own target is kept.

    Raises
    ------
    ValueError
        If there is no NEAT checkpoint, or the target is already reached.
    """
    checkpoint = run_dir / CHECKPOINT
    if not checkpoint.exists():
        msg = f"{checkpoint} not found - nothing to resume in {run_dir}"
        raise ValueError(msg)
    saved = json.loads((run_dir / "config.json").read_text())
    if saved.get("algorithm") != "neat":
        msg = f"{run_dir} is not a NEAT run (resume CMA-ES runs with hexapod.evolve)"
        raise ValueError(msg)
    spec = NeatSpec.from_dict(saved["spec"])
    config = NeatConfig.from_dict(saved["neat"])
    if generations != KEEP:
        config = replace(config, generations=generations)
    if workers is not None:
        config = replace(config, workers=max(1, min(workers, config.popsize)))
    state = pickle.loads(checkpoint.read_bytes())  # noqa: S301 - our own file
    if not isinstance(state, RunState):
        msg = f"{checkpoint} is not a NEAT checkpoint"
        raise ValueError(msg)
    if config.generations is not None and state.generation + 1 >= config.generations:
        msg = (f"{run_dir} already has {state.generation + 1} generations; pass a larger "
               "generation target or run until stopped")
        raise ValueError(msg)
    preflight(spec)
    saved["neat"] = config.to_dict()
    (run_dir / "config.json").write_text(json.dumps(saved, indent=2))
    state.session += 1
    return _run(spec, config, run_dir, state, resumed=True)


def _run(  # noqa: C901, PLR0915 - the generation loop keeps its state in closures
    spec: NeatSpec,
    config: NeatConfig,
    run_dir: Path,
    state: RunState,
    *,
    resumed: bool,
) -> dict:
    pool = NeatPool(spec, config.workers)
    # history.csv is a view of the checkpoint: rebuilt here, so a run killed
    # between writing a row and saving the checkpoint leaves no duplicates.
    _write_history(run_dir, state.history)
    history_file = (run_dir / "history.csv").open("a", newline="")
    history_writer = csv.DictWriter(history_file, fieldnames=HISTORY_COLUMNS)
    session_start = time.perf_counter()
    elapsed_before = state.elapsed

    def reproduce_step(population: Population) -> Population:
        parents = sorted(population.alive, key=lambda ind: ind.tags["key"])
        if [ind.tags["key"] for ind in parents] != [m.key for m in state.population]:
            msg = "ARIEL's population does not match the run state"
            raise RuntimeError(msg)
        offspring, elites = reproduce(state, config)
        for ind in parents:
            if ind.tags["key"] not in elites:
                ind.alive = False
        state.generation += 1
        state.population = offspring
        population.extend([_individual(m) for m in offspring if m.key not in elites])
        return population

    def evaluate_step(population: Population) -> Population:
        members = {m.key: m for m in state.population}
        todo = sorted(population.unevaluated, key=lambda ind: ind.tags["key"])
        results = pool.evaluate([ind.genotype for ind in todo])
        for ind, result in zip(todo, results, strict=True):
            members[ind.tags["key"]].result = result
            ind.fitness = result["fitness"]
        state.evaluations += len(todo) * len(spec.terrains)
        threshold = speciate(state, config)
        for ind in population.alive:
            ind.tags = {"species": members[ind.tags["key"]].species}

        top = max(state.population, key=lambda m: (m.fitness, -m.key))
        new_champion = state.champion is None or top.fitness > state.champion["fitness"]
        if new_champion:
            state.champion = _champion_record(spec, top, state.generation)
        fitnesses = np.array([m.fitness for m in state.population])
        seconds = elapsed_before + time.perf_counter() - session_start
        row = {
            "generation": state.generation,
            "evaluations": state.evaluations,
            "best": float(top.fitness),
            "mean": float(fitnesses.mean()),
            "median": float(np.median(fitnesses)),
            "worst": float(fitnesses.min()),
            "champion": state.champion["fitness"],
            "species": len(state.species),
            "threshold": threshold,
            "hidden_nodes": state.champion["hidden_nodes"],
            "enabled_connections": state.champion["enabled_connections"],
            "mean_hidden_nodes": float(np.mean([m.genome.hidden_nodes for m in state.population])),
            "frequency": state.champion["frequency_hz"],
            "best_forward": _mean_over_terrains(top.result, "forward"),
            "best_lateral": _mean_over_terrains(top.result, "lateral"),
            "best_yaw": _mean_over_terrains(top.result, "yaw"),
            "seconds": seconds,
        }
        state.history.append(row)
        state.elapsed = seconds
        # The generation is complete once this checkpoint exists. Nothing
        # else is written before it: a stop up to here (first generation:
        # no checkpoint yet) leaves only files `evolve` cleans up.
        _save_checkpoint(run_dir, state)
        if new_champion:
            _write_champion(run_dir, state, in_progress=True)
        history_writer.writerow(row)
        history_file.flush()
        print(
            f"gen {row['generation']:5d}  best {row['best']:+.3f}  mean {row['mean']:+.3f}  "
            f"champion {row['champion']:+.3f}  species {row['species']:2d} "
            f"(threshold {threshold:.3f})  hidden {row['mean_hidden_nodes']:.1f} "
            f"(champion {row['hidden_nodes']})  [{seconds:.0f} s]"
            + ("  * new champion" if new_champion else ""),
            flush=True,
        )
        if state.generation % 10 == 0:
            _plot_history(state.history, run_dir / "fitness.png")
        return population

    operations = [EAOperation(reproduce_step), EAOperation(evaluate_step)]
    interrupted = False
    saving = contextlib.ExitStack()  # once a stop is saving, further stops are ignored
    try:
        try:
            if resumed:
                print(f"Resuming after generation {state.generation} "
                      f"({len(state.species)} species)", flush=True)
                ea = EA(
                    Population([_individual(m) for m in state.population]),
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
                    evaluate_step(Population([_individual(m) for m in state.population])),
                    operations,
                    num_steps=0,
                    is_maximisation=True,
                    quiet=True,
                    db_file_path=run_dir / "database.db",
                    db_handling="delete",
                )
            while config.generations is None or state.generation + 1 < config.generations:
                ea.step()
        except KeyboardInterrupt:
            # The file, not state.history: the stop may have landed while
            # the first checkpoint was being written.
            if not (run_dir / CHECKPOINT).exists():
                raise
            saving.enter_context(_stop_signals_ignored(*STOP_SIGNALS))
            interrupted = True
            print("\nStopping: saving the last complete generation...", flush=True)
            # The stop can land anywhere (mid-reproduction, mid-rollouts);
            # the checkpoint holds the last complete generation.
            state = pickle.loads((run_dir / CHECKPOINT).read_bytes())  # noqa: S301
        else:
            saving.enter_context(_stop_signals_ignored(*STOP_SIGNALS))  # finish the final save
        finished = config.generations is not None and state.generation + 1 >= config.generations
        record = {
            **state.champion,
            "interrupted": interrupted,
            "finished": finished,
            "generations_completed": len(state.history),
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


def _individual(member: Member) -> Individual:
    ind = Individual()
    ind.genotype = member.genome.to_dict()  # JSON column: a plain dict
    ind.tags = {"key": member.key, "born": member.born, "parents": list(member.parents)}
    if member.result is not None:
        ind.fitness = member.result["fitness"]
    return ind


def _champion_record(spec: NeatSpec, member: Member, generation: int) -> dict:
    genome = member.genome
    return {
        "algorithm": "neat",
        "fitness": member.fitness,
        "generation": generation,
        "genome_key": member.key,
        "born": member.born,
        "species": member.species,
        "variant": spec.variant,
        "compared_with": VARIANTS[spec.variant],
        "hidden_nodes": genome.hidden_nodes,
        "enabled_connections": genome.enabled_connections,
        "frequency_hz": genome.frequency,
        "input_names": list(input_names(spec.variant)),
        "genome": genome.to_dict(),
        "terrains": member.result["terrains"],
        "spec": spec.to_dict(),
    }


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
    }
    record.setdefault("interrupted", False)
    _write_atomic(run_dir / "best.json", json.dumps(record, indent=2).encode())


def _plot_history(history: list[dict], path: Path) -> None:
    import matplotlib as mpl  # noqa: PLC0415

    mpl.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    generations = [row["generation"] for row in history]
    fig, (fitness, size) = plt.subplots(2, 1, figsize=(7, 6), sharex=True,
                                        gridspec_kw={"height_ratios": [2, 1]})
    fitness.plot(generations, [row["best"] for row in history], label="best of generation")
    fitness.plot(generations, [row["mean"] for row in history], label="population mean")
    fitness.plot(generations, [row["champion"] for row in history], "--", label="champion")
    fitness.set_ylabel("fitness (m, forward minus penalties)")
    fitness.legend()
    fitness.grid(alpha=0.3)
    size.plot(generations, [row["species"] for row in history], label="species")
    size.plot(generations, [row["mean_hidden_nodes"] for row in history],
              label="hidden nodes (population mean)")
    size.plot(generations, [row["hidden_nodes"] for row in history], "--",
              label="hidden nodes (champion)")
    size.set_xlabel("generation")
    size.legend()
    size.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --- race ----------------------------------------------------------------- #


def load_champion(run_dir: Path) -> tuple[NeatSpec, NeatGenome, dict]:
    """Spec, champion genome and champion record of a NEAT run.

    Raises
    ------
    ValueError
        If ``best.json`` is missing or is not a valid NEAT champion record.
    """
    best_path = run_dir / "best.json"
    if not best_path.exists():
        msg = f"{best_path} not found - is {run_dir} a NEAT run with a finished generation?"
        raise ValueError(msg)
    try:
        record = json.loads(best_path.read_text())
        if record.get("algorithm") != "neat":
            msg = f"{run_dir} is not a NEAT run (race CMA-ES runs with hexapod.report --race)"
            raise ValueError(msg)
        spec = NeatSpec.from_dict(record["spec"])
        genome = NeatGenome.from_dict(record["genome"])
        NeatController(genome.compile(), spec.variant)
    except (KeyError, TypeError, AttributeError, OSError, json.JSONDecodeError) as error:
        msg = f"{best_path} is not a valid NEAT champion record ({error!r})"
        raise ValueError(msg) from error
    return spec, genome, record


def race(
    run_dir: Path, floors: tuple[str, ...] = RACE_FLOORS, duration: float = RACE_SECONDS,
) -> dict[str, RolloutResult]:
    """Roll the champion out on each floor (``duration`` s, legs measured),
    with the run's body and servo; ``time_to_3m`` is the race clock."""
    spec, genome, _ = load_champion(run_dir)
    phenotype = genome.compile()
    results = {}
    for name in floors:
        terrain = next((t for t in spec.terrains if t.name == name), None) or TERRAINS[name]
        sim = HexapodSim(spec.morphology, terrain, spec.sim)
        controller = NeatController(phenotype, spec.variant, sim.control_dt)
        results[name] = sim.rollout(controller, duration, measure_legs=True)
    return results


def _print_race(run_dir: Path, record: dict, results: dict[str, RolloutResult]) -> None:
    print(f"Race over 3 m: {run_dir} (NEAT {record['variant']}, champion of generation "
          f"{record['generation']}, fitness {record['fitness']:+.3f}, "
          f"{record['hidden_nodes']} hidden nodes); {RACE_SECONDS:g} s per floor")
    print(f"{'floor':>14s} {'3 m in':>8s} {'forward':>9s} {'lateral':>9s} "
          f"{'legs >= cm':>11s} {'body >= cm':>11s}")
    for name, result in results.items():
        time_3m = "DNF" if result.time_to_3m is None else f"{result.time_to_3m:.1f} s"
        legs = "-" if result.min_leg_gap is None else f"{result.min_leg_gap * 100:.1f}"
        flags = "  FAILED" if result.failed else ""
        if result.legs_too_close > 0:
            flags += f"  LEGS ({percent(result.legs_too_close)} of the time)"
        if result.body_too_low > 0:
            flags += f"  LOW ({percent(result.body_too_low)} of the time)"
        print(f"{name:>14s} {time_3m:>8s} {result.forward:>+8.2f}m {result.lateral:>+8.2f}m "
              f"{legs:>11s} {result.min_clearance * 100:>11.1f}{flags}")


# --- command line --------------------------------------------------------- #

DEFAULT_GENERATIONS = 100


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evolve the per-leg network of the six-legged ARIEL spider with NEAT "
                    "(weights and topology), on the CMA-ES runs' protocol (runs/cvn-*).",
    )
    origin = parser.add_mutually_exclusive_group()
    origin.add_argument("--resume", type=Path, metavar="RUN_DIR",
                        help="continue a stopped NEAT run exactly (only --workers, "
                             "--generations and --forever apply)")
    origin.add_argument("--race", type=Path, metavar="RUN_DIR",
                        help="race the run's champion over 3 m on flat, linoleum, carpet and "
                             f"rugged carpet ({RACE_SECONDS:g} s each) and print the table")
    parser.add_argument("--name", help="run name (default: neat-<variant>-s<seed>)")
    parser.add_argument("--variant", choices=tuple(VARIANTS),
                        help="the network's inputs (required for a new run): tripod (each "
                             "leg's clock at its tripod phase, as neural-legs), contact (no "
                             "clock, foot switches, as neural-legs-contact), or alternate / "
                             "sync / noclock")
    parser.add_argument("--out", type=Path, default=Path("runs"),
                        help="folder for runs (default: runs)")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing run")
    length = parser.add_mutually_exclusive_group()
    length.add_argument("--generations", type=int,
                        help=f"total generations (default {DEFAULT_GENERATIONS}; with --resume: "
                             "the run's own)")
    length.add_argument("--forever", action="store_true", help="run until stopped with Ctrl-C")
    parser.add_argument("--popsize", type=int, help="genomes per generation (default: 100)")
    parser.add_argument("--target-species", type=int,
                        help="number of species the threshold is steered to (default: 8)")
    parser.add_argument("--seed", type=int, help="random seed (default: 42)")
    parser.add_argument("--workers", type=int,
                        help="evaluation processes (default: CPU cores - 2; with --resume: "
                             "the run's own)")
    return parser.parse_args(argv)


def _error(message: object) -> int:
    print(f"error: {message}", file=sys.stderr)
    return 2


def _print_champion(record: dict, run_dir: Path) -> None:
    frequency = record["frequency_hz"]
    print(f"\nChampion (generation {record['generation']}): fitness {record['fitness']:+.3f}, "
          f"{record['hidden_nodes']} hidden nodes, {record['enabled_connections']} connections"
          + ("" if frequency is None else f", clock {frequency:.2f} Hz"))
    for terrain, result in record["terrains"].items():
        print(
            f"  {terrain:>16s}: forward {result['forward']:+.3f} m in {result['duration']:.1f} s, "
            f"lateral {result['lateral']:+.3f} m, yaw {np.degrees(result['yaw']):+.1f} deg, "
            f"body >= {result['min_clearance'] * 100:.1f} cm"
            + ("" if result.get("min_leg_gap") is None
               else f", legs >= {result['min_leg_gap'] * 100:.1f} cm apart"),
        )
    print(f"Saved to {run_dir / 'best.json'}; race it with: "
          f"python -m hexapod.neat --race {run_dir}")
    if record["interrupted"] and not record["finished"]:
        print(f"Continue with: python -m hexapod.neat --resume {run_dir}")


def _resume_main(args: argparse.Namespace) -> int:
    generations: int | None | str = KEEP
    if args.forever:
        generations = None
    elif args.generations is not None:
        generations = args.generations
    try:
        if args.workers is not None and args.workers < 1:
            return _error(f"workers must be >= 1, got {args.workers}")
        with graceful_stops():
            record = resume(args.resume, generations=generations, workers=args.workers)
    except (ValueError, OSError, pickle.UnpicklingError, KeyError, EOFError,
            json.JSONDecodeError) as error:
        return _error(error)
    except KeyboardInterrupt:
        print("\nStopped before resuming; nothing changed.", file=sys.stderr)
        return 130
    _print_champion(record, args.resume)
    return 130 if record["interrupted"] else 0


def main(argv: list[str] | None = None) -> int:  # noqa: PLR0911
    args = _parse_args(argv)
    new_run_options = {"--name": args.name, "--variant": args.variant, "--popsize": args.popsize,
                       "--seed": args.seed, "--target-species": args.target_species}
    if args.race is not None or args.resume is not None:
        given = [flag for flag, value in new_run_options.items() if value is not None]
        if args.race is not None:
            given += [flag for flag, value in (("--generations", args.generations),
                                               ("--workers", args.workers)) if value is not None]
            given += ["--forever"] if args.forever else []
        given += ["--overwrite"] if args.overwrite else []
        if given:
            mode = "--race" if args.race is not None else "--resume"
            return _error(f"{', '.join(given)} cannot be combined with {mode}")
    if args.race is not None:
        try:
            _, _, record = load_champion(args.race)
            results = race(args.race)
        except ValueError as error:
            return _error(error)
        _print_race(args.race, record, results)
        return 0
    if args.resume is not None:
        return _resume_main(args)

    if args.variant is None:
        return _error("--variant is required for a new run")
    try:
        spec = NeatSpec(variant=args.variant)
        defaults = NeatConfig()
        generations = DEFAULT_GENERATIONS if args.generations is None else args.generations
        config = NeatConfig(
            generations=None if args.forever else generations,
            popsize=defaults.popsize if args.popsize is None else args.popsize,
            seed=defaults.seed if args.seed is None else args.seed,
            workers=_default_workers() if args.workers is None else args.workers,
            target_species=(defaults.target_species if args.target_species is None
                            else args.target_species),
        )
        config = replace(config, workers=min(config.workers, config.popsize))
        preflight(spec)
    except ValueError as error:
        return _error(error)
    except KeyboardInterrupt:
        print("\nStopped before the run started; nothing was saved.", file=sys.stderr)
        return 130

    run_dir = args.out / (args.name or f"neat-{args.variant}-s{config.seed}")
    if (run_dir / "config.json").exists() and not args.overwrite:
        return _error(f"{run_dir} already holds a run; pass --overwrite or a new --name")
    try:
        run_dir.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        return _error(f"cannot create {run_dir}: {error}")

    length = "until Ctrl-C" if config.generations is None else f"x {config.generations} generations"
    print(
        f"NEAT, {args.variant} variant ({len(input_names(args.variant))} inputs per leg, "
        f"compared with {VARIANTS[args.variant]}) | pop {config.popsize} {length} | "
        f"{len(spec.terrains)} rollouts of {spec.duration:g} s per genome | "
        f"{config.workers} worker(s) -> {run_dir}",
        flush=True,
    )
    try:
        with graceful_stops():
            record = evolve(spec, config, run_dir)
    except KeyboardInterrupt:
        print("\nStopped before the first generation finished; nothing was saved.",
              file=sys.stderr)
        return 130
    _print_champion(record, run_dir)
    return 130 if record["interrupted"] else 0


if __name__ == "__main__":
    # Re-enter through the real module name, so checkpoints pickle
    # hexapod.neat.RunState rather than __main__.RunState.
    from hexapod.neat import main as _main

    raise SystemExit(_main())

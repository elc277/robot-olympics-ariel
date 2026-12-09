"""NEAT for the per-leg network (hexapod.neat): genome, phenotype, speciation,
the ARIEL-driven run with its checkpoints, and the command line.

Rollouts run on ARIEL's flat floor with tiny populations except in the CLI
test, which uses the real protocol (three floors) for two genomes per
generation.
"""

import csv
import json
import random
import sqlite3
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from ariel.body_phenotypes.robogen_lite.cppn_neat.connection import Connection
from ariel.body_phenotypes.robogen_lite.cppn_neat.genome import Genome
from ariel.body_phenotypes.robogen_lite.cppn_neat.node import Node

from hexapod import neat
from hexapod.controller import (
    HIP,
    KNEE,
    MODULAR_CONTROLLERS,
    STANDING_KNEE,
    ModularNeuralEncoding,
    make_controller,
)
from hexapod.neat import (
    HISTORY_COLUMNS,
    VARIANTS,
    InnovationTracker,
    Member,
    NeatConfig,
    NeatController,
    NeatGenome,
    NeatPool,
    NeatSpec,
    Species,
    allocate,
    evolve,
    input_names,
    new_state,
    reproduce,
    resume,
    speciate,
)
from hexapod.simulation import FAILURE_FITNESS, HexapodSim, SimConfig
from hexapod.terrain import TERRAINS

PROJECT = Path(__file__).resolve().parents[1]
FLAT = NeatSpec("tripod", terrains=(TERRAINS["flat"],))
# Mutation rates high enough to grow hidden nodes of every kind quickly.
GROWING = NeatConfig(add_node_rate=0.5, add_connection_rate=0.8, activation_rate=0.5,
                     toggle_rate=0.3, weight_power=0.5)
SMALL_RUN = NeatConfig(generations=4, popsize=6, seed=3, workers=1, add_node_rate=0.3,
                       add_connection_rate=0.3, target_species=2)
SEARCH_COLUMNS = tuple(column for column in HISTORY_COLUMNS if column != "seconds")


def _grown(variant: str, rounds: int = 60, seed: int = 1) -> NeatGenome:
    """A genome after ``rounds`` generations of fast structural mutation."""
    rng = np.random.default_rng(seed)
    genome = neat._minimal_genome(variant, rng, 0.3)  # noqa: SLF001
    tracker = InnovationTracker.start(genome.inputs)
    for _ in range(rounds):
        tracker.new_generation()
        genome.mutate(rng, tracker, GROWING)
    return genome


def _synthetic_fitness(state: neat.RunState, inputs: np.ndarray, target: np.ndarray) -> None:
    """Score every unevaluated member by how well it fits ``target`` (no MuJoCo)."""
    for member in state.population:
        if member.result is None:
            error = np.mean((member.genome.compile().activate(inputs) - target) ** 2)
            member.result = {"fitness": float(-10 * error), "terrains": {}}


def _history(run_dir: Path) -> list[dict]:
    with (run_dir / "history.csv").open() as handle:
        return [{k: row[k] for k in SEARCH_COLUMNS} for row in csv.DictReader(handle)]


# --- variants and the standing start --------------------------------------- #


def test_variants_read_the_same_inputs_as_the_cma_networks() -> None:
    for variant, controller in VARIANTS.items():
        modular = ModularNeuralEncoding(**MODULAR_CONTROLLERS[controller]._asdict())
        assert input_names(variant) == modular.input_names
        genome = neat._minimal_genome(variant, np.random.default_rng(0), 0.1)  # noqa: SLF001
        assert genome.inputs == modular.inputs
        assert (genome.hidden_nodes, len(genome.connections)) == (0, 2 * modular.inputs)
        assert (genome.frequency is None) == (modular.clock is None)
    assert input_names("tripod")[-2:] == ("clock_sin", "clock_cos")
    assert "own_foot" in input_names("contact") and "clock_sin" not in input_names("contact")
    tripod = neat._minimal_genome("tripod", np.random.default_rng(0), 0.1)  # noqa: SLF001
    assert tripod.frequency == 0.8


@pytest.mark.parametrize("variant", ["tripod", "contact"])
def test_a_minimal_network_starts_standing(variant: str) -> None:
    assert np.tanh(neat.STANDING_KNEE_BIAS) * np.pi / 2 == pytest.approx(STANDING_KNEE, abs=1e-12)
    genome = neat._minimal_genome(variant, np.random.default_rng(0), 0.0)  # noqa: SLF001
    sim = HexapodSim(FLAT.morphology, TERRAINS["flat"], SimConfig())
    controller = NeatController(genome.compile(), variant, sim.control_dt)
    commands = []
    result = sim.rollout(controller, on_step=lambda s: commands.append(controller._command.copy()))
    standing = np.tile([0.0, STANDING_KNEE], 6)
    np.testing.assert_allclose(commands[0], standing, atol=1e-9)
    np.testing.assert_allclose(commands[-1], standing, atol=1e-9)
    # The same start as the CMA-ES network it is compared with (on this body,
    # standing up moves the core back about 7 cm).
    kind = VARIANTS[variant]
    encoding = ModularNeuralEncoding(**MODULAR_CONTROLLERS[kind]._asdict())
    cma = sim.rollout(make_controller(kind, encoding.decode(encoding.prior()), sim.control_dt))
    assert result.forward == pytest.approx(cma.forward, abs=1e-9)
    assert abs(result.forward) < 0.1 and result.lateral == pytest.approx(0.0, abs=1e-6)


# --- genome and phenotype --------------------------------------------------- #


@pytest.mark.parametrize("variant", ["tripod", "contact"])
def test_the_compiled_network_matches_ariels_activate(variant: str) -> None:
    genome = _grown(variant)
    # A hidden node that feeds nothing and one that has no inputs: both must
    # be handled like ARIEL does (the second outputs activation(bias)).
    knee = genome.inputs + 1
    top = max(genome.connections) + 1
    dangling, sourceless = max(genome.nodes) + 1, max(genome.nodes) + 2
    genome.nodes[dangling] = Node(dangling, "hidden", "sin", 0.3)
    genome.nodes[sourceless] = Node(sourceless, "hidden", "gaussian", 0.7)
    genome.connections[top] = Connection(0, dangling, 0.9, True, top)
    genome.connections[top + 1] = Connection(sourceless, knee, -0.8, True, top + 1)
    genome.validate()
    activations = {node.activation for node in genome.nodes.values() if node.typ == "hidden"}
    assert activations == set(neat.HIDDEN_ACTIVATIONS)
    assert genome.hidden_nodes >= 8 and genome.enabled_connections < len(genome.connections)

    phenotype = genome.compile()
    rng = np.random.default_rng(2)
    for _ in range(5):
        legs = rng.uniform(-1.5, 1.5, (6, genome.inputs))
        fast = phenotype.activate(legs)
        reference = np.array([Genome.activate(genome, list(row)) for row in legs])
        np.testing.assert_allclose(fast, reference, rtol=0, atol=1e-12)
        assert np.all(np.abs(fast) <= 1.0)
    assert genome.activate(list(legs[0])) == pytest.approx(list(reference[0]), abs=1e-12)


def test_mutation_and_crossover_keep_the_network_feed_forward() -> None:
    rng = np.random.default_rng(4)
    tracker = InnovationTracker.start(19)
    population = [neat._minimal_genome("tripod", rng, 0.1) for _ in range(10)]  # noqa: SLF001
    for _ in range(40):
        tracker.new_generation()
        for genome in population:
            genome.fitness = float(rng.normal())
        children = []
        for _ in population:
            mother, father = (population[i] for i in rng.integers(len(population), size=2))
            child = mother.crossover(father, rng, GROWING)
            child.mutate(rng, tracker, GROWING)
            child.validate()  # also checks for cycles over every connection
            children.append(child)
        population = children
    for genome in population:
        everything = genome.copy()
        for conn in everything.connections.values():
            conn.enabled = True  # re-enabling any gene must stay feed-forward
        everything.get_node_ordering()  # ARIEL's own check raises on a cycle
        everything.compile()
    assert max(g.hidden_nodes for g in population) >= 3


def test_a_replaced_bias_is_drawn_around_the_nodes_starting_bias() -> None:
    # Around 0 the knee output would lower the body onto the floor (bias >= 0
    # breaks the body rule); around the standing bias it keeps standing.
    genome = _grown("tripod", rounds=30)
    knee, hip = genome.inputs + KNEE, genome.inputs + HIP
    hidden = [k for k, node in genome.nodes.items() if node.typ == "hidden"]
    assert hidden
    rng = np.random.default_rng(0)
    replace = NeatConfig(bias_replace_rate=1.0)
    biases: dict[int, list[float]] = {key: [] for key in (knee, hip, *hidden)}
    for _ in range(2000):
        child = genome.copy()
        child._mutate_biases(rng, replace)  # noqa: SLF001
        for key, values in biases.items():
            values.append(child.nodes[key].bias)
    assert np.mean(biases[knee]) == pytest.approx(neat.STANDING_KNEE_BIAS, abs=0.03)
    assert np.mean(biases[hip]) == pytest.approx(0.0, abs=0.03)
    assert np.mean([biases[k] for k in hidden]) == pytest.approx(0.0, abs=0.03)
    assert np.std(biases[knee]) == pytest.approx(replace.replace_std, abs=0.03)
    # Perturbation (no replacement) stays around the parent's own bias.
    child = genome.copy()
    child._mutate_biases(rng, NeatConfig(bias_replace_rate=0.0))  # noqa: SLF001
    assert child.nodes[knee].bias == pytest.approx(genome.nodes[knee].bias, abs=0.3)


def test_crossover_takes_its_structure_from_the_fitter_parent_either_way() -> None:
    rng = np.random.default_rng(5)
    tracker = InnovationTracker.start(19)
    a = neat._minimal_genome("tripod", rng, 0.1)  # noqa: SLF001
    b = a.copy()
    for _ in range(15):
        tracker.new_generation()
        a.mutate(rng, tracker, GROWING)
        b.mutate(rng, tracker, GROWING)
    assert set(a.connections) != set(b.connections)
    for fitter, weaker in ((a, b), (b, a)):
        fitter.fitness, weaker.fitness = 1.0, FAILURE_FITNESS
        children = (fitter.crossover(weaker, rng, GROWING), weaker.crossover(fitter, rng, GROWING))
        for child in children:
            assert set(child.connections) == set(fitter.connections)
            assert set(child.nodes) == set(fitter.nodes)
            for innovation, conn in child.connections.items():
                options = {fitter.connections[innovation].weight}
                if innovation in weaker.connections:
                    options.add(weaker.connections[innovation].weight)
                assert conn.weight in options
            child.validate()

    # A gene disabled in either parent stays disabled 75% of the time.
    a.fitness, b.fitness = 1.0, 0.0
    shared = sorted(set(a.connections) & set(b.connections))[0]
    a.connections[shared].enabled, b.connections[shared].enabled = False, True
    disabled = [not a.crossover(b, rng, NeatConfig()).connections[shared].enabled
                for _ in range(400)]
    assert 0.68 < np.mean(disabled) < 0.82


def test_the_same_innovation_gets_the_same_numbers_within_a_generation() -> None:
    base = neat._minimal_genome("tripod", np.random.default_rng(0), 0.1)  # noqa: SLF001
    tracker = InnovationTracker.start(19)
    assert (tracker.next_node, tracker.next_innovation) == (21, 38)
    first, second = base.copy(), base.copy()
    first._mutate_add_node(np.random.default_rng(7), tracker)  # noqa: SLF001
    second._mutate_add_node(np.random.default_rng(7), tracker)  # same connection split
    assert set(first.nodes) == set(second.nodes) == {*base.nodes, 21}
    assert set(first.connections) == set(second.connections) == {*base.connections, 38, 39}
    first._mutate_add_connection(np.random.default_rng(8), tracker, NeatConfig())  # noqa: SLF001
    second._mutate_add_connection(np.random.default_rng(8), tracker, NeatConfig())  # noqa: SLF001
    assert set(first.connections) == set(second.connections) == {*base.connections, 38, 39, 40}
    assert tracker.next_innovation == 41

    tracker.new_generation()  # the same split in a later generation is a new innovation
    third = base.copy()
    third._mutate_add_node(np.random.default_rng(7), tracker)  # noqa: SLF001
    assert set(third.nodes) == {*base.nodes, 22}
    assert set(third.connections) == {*base.connections, 41, 42}


def test_nothing_uses_the_global_random_module(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("the global random module was used")

    for name in ("random", "choice", "uniform", "sample", "shuffle", "gauss", "randint"):
        monkeypatch.setattr(random, name, forbidden)
    inputs = np.random.default_rng(0).uniform(-1, 1, (32, 19))
    target = np.tanh(inputs @ np.random.default_rng(1).normal(0, 0.3, (19, 2)))

    def run(seed: int) -> list[dict]:
        config = NeatConfig(popsize=20, seed=seed, target_species=3, add_node_rate=0.3,
                            add_connection_rate=0.3)
        state = new_state(FLAT, config)
        for _ in range(6):
            _synthetic_fitness(state, inputs, target)
            speciate(state, config)
            state.population, _ = reproduce(state, config)
            state.generation += 1
        return [m.genome.to_dict() for m in state.population]

    assert run(11) == run(11)
    assert run(11) != run(12)


def test_compatibility_distance_counts_excess_disjoint_and_weights() -> None:
    def genome(weights: dict[int, float]) -> NeatGenome:
        return NeatGenome({}, {k: Connection(0, 1, w, True, k) for k, w in weights.items()})

    a = genome({0: 0.5, 1: -0.2, 2: 1.0, 3: 0.0, 5: 0.3})
    b = genome({0: 0.1, 1: -0.2, 2: 0.0, 4: 0.7, 6: 0.0, 7: 0.0})
    # matching 0, 1, 2 (|dw| 0.4, 0, 1); disjoint 3, 4, 5; excess 6, 7; N = 6
    expected = (1.0 * 2 + 1.0 * 3) / 6 + 0.4 * (1.4 / 3)
    assert a.distance(b, NeatConfig()) == pytest.approx(expected)
    assert b.distance(a, NeatConfig()) == pytest.approx(expected)
    assert a.distance(a, NeatConfig()) == 0.0


def test_genome_records_round_trip_and_bad_ones_are_rejected() -> None:
    genome = _grown("tripod", rounds=20)
    record = json.loads(json.dumps(genome.to_dict()))
    assert NeatGenome.from_dict(record).to_dict() == genome.to_dict()
    assert NeatGenome.from_dict(record).frequency == genome.frequency

    hidden = next(k for k, n in genome.nodes.items() if n.typ == "hidden")
    cyclic = json.loads(json.dumps(record))
    source = next(c["in_id"] for c in cyclic["connections"] if c["out_id"] == hidden)
    if source < genome.inputs:  # close the loop through the hidden node itself
        source = hidden
    cyclic["connections"].append({"in_id": hidden, "out_id": source, "weight": 0.1,
                                  "enabled": False, "innov_id": 10_000})
    with pytest.raises(ValueError, match="cycle|appears twice"):
        NeatGenome.from_dict(cyclic)
    sigmoid_output = json.loads(json.dumps(record))
    sigmoid_output["nodes"][str(genome.inputs)]["activation"] = "sigmoid"
    with pytest.raises(ValueError, match="must use tanh"):
        NeatGenome.from_dict(sigmoid_output)
    with pytest.raises(ValueError, match="not a NEAT genome"):
        NeatGenome.from_dict({"nodes": []})
    with pytest.raises(TypeError, match="minimal"):
        NeatGenome.random(19, 2, 21, 0)


def test_the_controller_runs_both_variants_deterministically() -> None:
    sim = HexapodSim(FLAT.morphology, TERRAINS["flat"], SimConfig(min_leg_gap=0.01))
    for variant in ("tripod", "contact"):
        phenotype = _grown(variant, rounds=30).compile()
        runs = []
        for _ in range(2):
            commands = []
            controller = NeatController(phenotype, variant, sim.control_dt)
            result = sim.rollout(controller, on_step=lambda s, c=controller: commands.append(
                c._command.copy()))
            runs.append((result, np.array(commands)))
        assert runs[0][0] == runs[1][0]
        np.testing.assert_array_equal(runs[0][1], runs[1][1])
        assert np.all(np.abs(runs[0][1]) <= np.pi / 2 + 1e-12)
    with pytest.raises(ValueError, match="inputs"):
        NeatController(_grown("tripod", rounds=2).compile(), "contact")
    with_clock = _grown("noclock", rounds=2)
    with_clock.frequency = 0.8
    with pytest.raises(ValueError, match="without a clock must have none"):
        NeatController(with_clock.compile(), "noclock")


# --- speciation and reproduction ------------------------------------------- #


def test_offspring_are_shared_out_by_adjusted_fitness() -> None:
    assert allocate([1.0, 1.0, 2.0], 8) == [2, 2, 4]
    assert allocate([1.0, 1.0, 1.0], 10) == [4, 3, 3]
    shares = np.random.default_rng(0).uniform(0, 1, 7)
    assert sum(allocate(list(shares), 100)) == 100


def _hand_made_state(stagnant: set[int]) -> tuple[neat.RunState, NeatConfig]:
    """12 genomes in three species of four: species 0 all failed (-1),
    species 1 at 0.5, species 2 the best (1.0, member 8 slightly higher)."""
    config = NeatConfig(popsize=12, seed=1, stagnation_generations=20)
    state = new_state(FLAT, config)
    state.generation = 25
    fitness = [FAILURE_FITNESS] * 4 + [0.5] * 4 + [1.1, 1.0, 1.0, 1.0]
    for member, value in zip(state.population, fitness, strict=True):
        member.result = {"fitness": value, "terrains": {}}
        member.species = member.key // 4
    for key in range(3):
        keys = list(range(4 * key, 4 * key + 4))
        state.species[key] = Species(
            key, 0, state.population[keys[0]].genome, members=keys,
            fitness=max(fitness[k] for k in keys), best_fitness=max(fitness[k] for k in keys),
            last_improved=0 if key in stagnant else 25,
        )
    return state, config


def test_stagnant_species_die_but_the_best_one_is_kept() -> None:
    state, config = _hand_made_state(stagnant={1})
    champion = state.population[8]
    offspring, elites = reproduce(state, config)
    # Species 0 scores 0 after the shift (gets nothing), species 1 is stagnant.
    assert set(state.species) == {2}
    assert len(offspring) == 12 and elites == {8}
    assert offspring[0] is champion  # copied unchanged, score kept
    assert all(m.born == 26 and m.result is None for m in offspring[1:])

    state, config = _hand_made_state(stagnant={1, 2})
    reproduce(state, config)
    assert set(state.species) == {2}  # stagnant, but it holds the best genome

    state, config = _hand_made_state(stagnant=set())
    offspring, elites = reproduce(state, config)
    assert set(state.species) == {1, 2}
    assert elites == {8}  # species of 4 < 5 keep no champion, the population's best is kept
    # Mean shifted fitness 1.5 vs 2.025: 12 * 1.5 / 3.525 = 5.1 -> 5 and 7 children,
    # bred from each species' top two (survival threshold 20%, at least 2).
    mothers = [m.parents[0] for m in offspring if m.parents]
    assert sum(1 for k in mothers if 4 <= k < 8) == 5 and set(mothers) <= {4, 5, 8, 9}


def test_speciation_steers_towards_the_target_number_of_species() -> None:
    config = NeatConfig(popsize=60, seed=2, target_species=5, add_node_rate=0.1,
                        add_connection_rate=0.2, weight_power=0.2)
    state = new_state(FLAT, config)
    inputs = np.random.default_rng(0).uniform(-1, 1, (32, 19))
    target = np.tanh(inputs @ np.random.default_rng(1).normal(0, 0.5, (19, 2)))
    counts, thresholds, best = [], [], []
    for _ in range(50):
        _synthetic_fitness(state, inputs, target)
        thresholds.append(speciate(state, config))
        counts.append(len(state.species))
        best.append(max(m.fitness for m in state.population))
        assert sorted(k for s in state.species.values() for k in s.members) == sorted(
            m.key for m in state.population)
        state.population, _ = reproduce(state, config)
        state.generation += 1
        assert len(state.population) == config.popsize
    assert counts[0] == 1  # everyone starts alike, so the threshold drops ...
    assert thresholds[1] < thresholds[0]
    rising = [i for i, c in enumerate(counts[:-1]) if c > config.target_species]
    assert all(thresholds[i + 1] > thresholds[i] for i in rising)  # ... and rises above target
    assert 3 <= np.mean(counts[25:]) <= 8 and config.target_species in counts
    assert all(later >= earlier for earlier, later in zip(best, best[1:]))  # champion kept
    assert best[-1] > best[0]


# --- runs, checkpoints and resuming ----------------------------------------- #


@pytest.fixture(scope="module")
def straight_run(tmp_path_factory: pytest.TempPathFactory) -> Path:
    run_dir = tmp_path_factory.mktemp("neat") / "straight"
    evolve(FLAT, SMALL_RUN, run_dir)
    return run_dir


def test_a_run_writes_its_outputs(straight_run: Path) -> None:
    for name in ("config.json", "history.csv", "best.json", "fitness.png", "checkpoint.pkl",
                 "database.db"):
        assert (straight_run / name).exists(), name
    rows = _history(straight_run)
    assert [int(row["generation"]) for row in rows] == [0, 1, 2, 3]
    assert int(rows[0]["evaluations"]) == SMALL_RUN.popsize  # one floor: rollouts = genomes
    assert all(int(b["evaluations"]) - int(a["evaluations"]) < SMALL_RUN.popsize
               for a, b in zip(rows, rows[1:]))  # elites keep their score
    assert all(float(row["champion"]) >= float(row["best"]) for row in rows)

    saved = json.loads((straight_run / "config.json").read_text())
    assert saved["algorithm"] == "neat" and NeatSpec.from_dict(saved["spec"]) == FLAT
    assert NeatConfig.from_dict(saved["neat"]) == SMALL_RUN
    record = json.loads((straight_run / "best.json").read_text())
    assert record["finished"] and not record["interrupted"] and not record["in_progress"]
    assert record["fitness"] == pytest.approx(float(rows[-1]["champion"]))
    assert set(record["terrains"]) == {"flat"}
    assert record["terrains"]["flat"]["fitness"] == pytest.approx(record["fitness"])
    champion = NeatGenome.from_dict(record["genome"])
    assert champion.hidden_nodes == record["hidden_nodes"] == int(rows[-1]["hidden_nodes"])

    with sqlite3.connect(straight_run / "database.db") as db:
        genotypes = db.execute("SELECT genotype_, tags_ FROM individual").fetchall()
    assert len(genotypes) == int(rows[-1]["evaluations"])  # one row per genome ever
    genotype, tags = (json.loads(column) for column in genotypes[-1])
    assert NeatGenome.from_dict(genotype).to_dict() == genotype and "species" in tags


def _stop_on_nth(monkeypatch: pytest.MonkeyPatch, owner: object, name: str, n: int) -> None:
    """Raise KeyboardInterrupt (what Ctrl-C does) right after the n-th call."""
    original = getattr(owner, name)
    calls = {"n": 0}

    def wrapped(*args: object, **kwargs: object):  # noqa: ANN202
        result = original(*args, **kwargs)
        calls["n"] += 1
        if calls["n"] == n:
            raise KeyboardInterrupt
        return result

    monkeypatch.setattr(owner, name, wrapped)


def test_a_stopped_run_resumes_exactly(
    straight_run: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_dir = tmp_path / "split"
    with monkeypatch.context() as patch:
        _stop_on_nth(patch, NeatPool, "evaluate", 3)  # during generation 2's rollouts
        stopped = evolve(FLAT, SMALL_RUN, run_dir)
    assert stopped["interrupted"] and not stopped["finished"]
    assert len(_history(run_dir)) == 2  # generation 2 was not complete
    resumed = resume(run_dir)
    assert resumed["finished"] and not resumed["interrupted"]
    assert _history(run_dir) == _history(straight_run)
    assert (run_dir / "database-2.db").exists()


def test_a_run_stopped_between_steps_resumes_exactly_in_a_new_process(
    straight_run: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_dir = tmp_path / "split"
    with monkeypatch.context() as patch:
        _stop_on_nth(patch, neat, "reproduce", 2)  # after reproducing, before evaluating
        evolve(FLAT, SMALL_RUN, run_dir)
    assert len(_history(run_dir)) == 2
    subprocess.run([sys.executable, "-m", "hexapod.neat", "--resume", str(run_dir),
                    "--workers", "1"], cwd=PROJECT, check=True, capture_output=True)
    assert _history(run_dir) == _history(straight_run)


TINY_RUN = NeatConfig(generations=3, popsize=2, seed=3, workers=1)


def _stop_while_writing_the_checkpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ctrl-C after checkpoint.pkl.tmp is written, before it replaces checkpoint.pkl."""
    original = neat._write_atomic  # noqa: SLF001

    def wrapped(path: Path, payload: bytes) -> None:
        if path.name == neat.CHECKPOINT:
            path.with_name(path.name + ".tmp").write_bytes(payload)
            raise KeyboardInterrupt
        original(path, payload)

    monkeypatch.setattr(neat, "_write_atomic", wrapped)


def test_a_stop_before_the_first_checkpoint_leaves_no_run_behind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Before the checkpoint (champion found, row being built) ...
    run_dir = tmp_path / "before"
    with monkeypatch.context() as patch:
        _stop_on_nth(patch, neat, "_mean_over_terrains", 1)
        with pytest.raises(KeyboardInterrupt):
            evolve(FLAT, TINY_RUN, run_dir)
    assert list(run_dir.iterdir()) == []
    # ... and while it is being written: no crash, nothing half-written left.
    run_dir = tmp_path / "during"
    with monkeypatch.context() as patch:
        _stop_while_writing_the_checkpoint(patch)
        with pytest.raises(KeyboardInterrupt):
            evolve(FLAT, TINY_RUN, run_dir)
    assert list(run_dir.iterdir()) == []


def test_a_stop_right_after_the_first_checkpoint_saves_that_generation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_dir = tmp_path / "after"
    with monkeypatch.context() as patch:
        _stop_on_nth(patch, neat, "_save_checkpoint", 1)  # before best.json and the row
        record = evolve(FLAT, TINY_RUN, run_dir)
    assert record["interrupted"] and record["generations_completed"] == 1
    assert json.loads((run_dir / "best.json").read_text())["fitness"] == record["fitness"]
    assert len(_history(run_dir)) == 1


def test_cli_stop_during_the_first_checkpoint_frees_the_name(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    argv = ["--name", "zz-stop", "--variant", "tripod", "--generations", "2", "--popsize", "2",
            "--workers", "1", "--out", str(tmp_path)]
    with monkeypatch.context() as patch:
        _stop_while_writing_the_checkpoint(patch)
        assert neat.main(argv) == 130
    assert "nothing was saved" in capsys.readouterr().err
    assert list((tmp_path / "zz-stop").iterdir()) == []  # no config.json: the name is free
    assert neat.main(["--resume", str(tmp_path / "zz-stop")]) == 2
    assert "nothing to resume" in capsys.readouterr().err


def test_serial_and_parallel_evaluation_agree() -> None:
    genomes = [_grown("tripod", rounds=k, seed=k).to_dict() for k in (5, 25)]
    serial, parallel = NeatPool(FLAT, 1), NeatPool(FLAT, 2)
    try:
        assert parallel.evaluate(genomes) == serial.evaluate(genomes)
    finally:
        parallel.close()
        serial.close()


# --- command line --------------------------------------------------------- #


def test_cli_new_run_resume_and_race(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run_dir = tmp_path / "zz-cli"
    assert neat.main(["--name", "zz-cli", "--variant", "contact", "--generations", "2",
                      "--popsize", "3", "--workers", "2", "--out", str(tmp_path)]) == 0
    saved = json.loads((run_dir / "config.json").read_text())
    assert NeatSpec.from_dict(saved["spec"]) == NeatSpec("contact")  # the cvn-* protocol
    assert [t["name"] for t in saved["spec"]["terrains"]] == ["linoleum", "carpet",
                                                            "rugged_carpet"]
    assert neat.main(["--resume", str(run_dir), "--generations", "3", "--workers", "1"]) == 0
    rows = _history(run_dir)
    assert len(rows) == 3 and int(rows[0]["evaluations"]) == 3 * 3
    assert rows[0]["frequency"] == ""  # no clock in the contact variant
    capsys.readouterr()
    assert neat.main(["--race", str(run_dir)]) == 0
    table = capsys.readouterr().out
    for floor in ("flat", "linoleum", "carpet", "rugged_carpet"):
        assert f"{floor:>14s}" in table
    assert "3 m in" in table and "legs >= cm" in table


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--name", "x"], "--variant is required"),
        (["--name", "x", "--variant", "tripod", "--popsize", "1"], "popsize"),
        (["--name", "x", "--variant", "tripod", "--generations", "0"], "generations"),
        (["--name", "x", "--variant", "tripod", "--seed", "-1"], "seed"),
        (["--name", "x", "--variant", "tripod", "--target-species", "0"], "target_species"),
        (["--resume", "nowhere"], "nothing to resume"),
        (["--race", "nowhere"], "not found"),
        (["--resume", "nowhere", "--variant", "tripod"], "cannot be combined"),
        (["--race", "nowhere", "--generations", "5"], "cannot be combined"),
    ],
)
def test_cli_rejects_bad_input_before_writing_anything(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], argv: list[str], message: str,
) -> None:
    argv = [str(tmp_path / a) if a == "nowhere" else a for a in argv]
    assert neat.main([*argv, "--out", str(tmp_path)] if "--name" in argv else argv) == 2
    assert message in capsys.readouterr().err
    assert not (tmp_path / "x").exists()


def test_cli_does_not_overwrite_or_misread_other_runs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    existing = tmp_path / "taken"
    existing.mkdir()
    (existing / "config.json").write_text("{}")
    assert neat.main(["--name", "taken", "--variant", "tripod", "--out", str(tmp_path)]) == 2
    assert "already holds a run" in capsys.readouterr().err
    (existing / "best.json").write_text(json.dumps({"fitness": 1.0, "genome": [0.0]}))
    assert neat.main(["--race", str(existing)]) == 2  # a CMA-ES champion is not a NEAT one
    assert "not a NEAT run" in capsys.readouterr().err


def test_settings_are_checked_and_old_configs_load() -> None:
    for bad in ({"popsize": 1}, {"weight_replace_rate": 1.5}, {"keep_champion": "yes"},
                {"survival_threshold": 0.0}, {"threshold_adjust": 1.0}, {"workers": True},
                {"weight_limit": float("nan")}):
        with pytest.raises(ValueError):
            NeatConfig(**bad)
    with pytest.raises(ValueError, match="variant"):
        NeatSpec("neural-legs-leaky")
    with pytest.raises(ValueError, match="steer"):
        NeatSpec("tripod", sim=SimConfig(steering_gain=2.0))
    with pytest.raises(ValueError, match="at least 15"):
        NeatSpec("tripod", duration=10.0)
    assert NeatConfig.from_dict({"popsize": 50, "future_setting": 1}) == NeatConfig(popsize=50)
    with pytest.raises(ValueError, match="not been evaluated"):
        _ = Member(0, NeatGenome({}, {}), born=0).fitness

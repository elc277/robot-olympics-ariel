"""The neural-network controller, the non-CPG alternative."""

import json
from pathlib import Path

import numpy as np
import pytest

from hexapod import evolve as evolve_module
from hexapod import replay
import mujoco

from hexapod.controller import (
    GYRO_SCALE,
    HEADING_SCALE,
    NEURAL_SENSORS,
    STANDING_KNEE,
    TILT_SCALE,
    NeuralController,
    NeuralEncoding,
    encoding_for,
    make_controller,
)
from hexapod.evolve import EvalSpec, EvolutionConfig, evolve
from hexapod.morphology import MORPHOLOGIES, NUM_JOINTS
from hexapod.simulation import HexapodSim, Scenario, SimConfig
from hexapod.terrain import TERRAINS


@pytest.mark.parametrize(("clock", "inputs"), [(True, NEURAL_SENSORS + 2), (False, NEURAL_SENSORS)])
def test_encoding_sizes_and_names(clock: bool, inputs: int) -> None:
    encoding = NeuralEncoding(clock)
    assert encoding.inputs == inputs
    expected = 16 * inputs + 16 + NUM_JOINTS * 16 + NUM_JOINTS + (1 if clock else 0)
    assert encoding.size == expected == len(set(encoding.gene_names))
    assert ("frequency" in encoding.gene_names) is clock


def test_prior_stands_still() -> None:
    encoding = NeuralEncoding()
    controller = NeuralController(encoding.decode(encoding.prior()))
    sim = HexapodSim()
    commands = []
    result = sim.rollout(controller, on_step=lambda s: commands.append(controller._command.copy()))
    standing = np.tile([0.0, STANDING_KNEE], 6)
    np.testing.assert_allclose(commands[0], standing, atol=1e-9)
    np.testing.assert_allclose(commands[-1], standing, atol=1e-9)
    assert abs(result.forward) < 0.01


def test_decode_rejects_bad_genomes() -> None:
    encoding = NeuralEncoding()
    with pytest.raises(ValueError, match="shape"):
        encoding.decode(np.zeros(5))
    bad = encoding.prior()
    bad[3] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        encoding.decode(bad)


def test_the_network_reads_the_imu() -> None:
    encoding = NeuralEncoding(clock=False)
    rng = np.random.default_rng(1)
    params = encoding.decode(rng.uniform(-1, 1, encoding.size))
    sim = HexapodSim()
    level, tilted = NeuralController(params), NeuralController(params)
    sim.rollout(level, 15.0)  # leaves the robot somewhere mid-walk
    level.reset()
    tilted.reset()
    level.observe(sim)
    tilted.observe(sim)
    tilted._sensors[:2] = [1.0, 0.0]  # leaning about 3 degrees sideways
    assert not np.allclose(level(0.0), tilted(0.0))


def test_neural_rollouts_are_deterministic_and_scored() -> None:
    encoding = NeuralEncoding()
    genome = np.random.default_rng(2).uniform(-1, 1, encoding.size)
    sim = HexapodSim(config=SimConfig(min_leg_gap=0.01))
    first = sim.rollout(make_controller("neural", encoding.decode(genome), sim.control_dt))
    second = sim.rollout(make_controller("neural", encoding.decode(genome), sim.control_dt))
    assert first == second
    assert first.min_leg_gap is not None


def test_encoding_for_picks_the_right_genome() -> None:
    assert encoding_for("neural", "none").size == NeuralEncoding(True).size
    assert encoding_for("neural-noclock", "none").size == NeuralEncoding(False).size
    assert encoding_for("oscillator", "bilateral").size == 19


@pytest.mark.parametrize(
    ("changes", "message"),
    [({"symmetry": "bilateral"}, "no symmetry setting"),
     ({"sim": SimConfig(steering_gain=2.0)}, "steer itself")],
)
def test_spec_rejects_cpg_only_settings(changes: dict, message: str) -> None:
    base = {"morphology": MORPHOLOGIES["short"], "terrains": (TERRAINS["flat"],),
            "controller": "neural", "symmetry": "none"}
    with pytest.raises(ValueError, match=message):
        EvalSpec(**{**base, **changes})


def test_evolve_replay_and_branch_a_neural_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    common = ["--out", str(tmp_path), "--generations", "2", "--popsize", "4", "--workers", "1"]
    assert evolve_module.main([*common, "--name", "net", "--controller", "neural"]) == 0
    saved = json.loads((tmp_path / "net" / "config.json").read_text())
    assert (saved["spec"]["controller"], saved["spec"]["symmetry"]) == ("neural", "none")
    record = json.loads((tmp_path / "net" / "best.json").read_text())
    assert len(record["genome"]) == NeuralEncoding(True).size
    assert record["gait"]["hidden"] == 16
    assert replay.main([str(tmp_path / "net"), "--terrains", "flat"]) == 0
    capsys.readouterr()

    # A branch keeps the network; switching to the CPG would not fit the genome.
    assert evolve_module.main(["--branch-from", str(tmp_path / "net"), "--name", "more",
                               *common]) == 0
    assert evolve_module.main(["--branch-from", str(tmp_path / "net"), "--name", "cpg",
                               "--controller", "oscillator", *common]) == 2
    assert "cannot change --controller" in capsys.readouterr().err
    assert evolve_module.main([*common, "--name", "steer", "--controller", "neural",
                               "--steering"]) == 2


def test_evolution_improves_a_neural_controller(tmp_path: Path) -> None:
    spec = EvalSpec(morphology=MORPHOLOGIES["short"], terrains=(TERRAINS["flat"],),
                    controller="neural", symmetry="none")
    record = evolve(spec, EvolutionConfig(generations=4, popsize=8, seed=3), tmp_path / "run")
    history = (tmp_path / "run" / "history.csv").read_text().splitlines()
    assert len(history) == 5  # header + 4 generations
    assert record["fitness"] > -1.0


def _imu_reading(tilt: float, yaw_rate: float, heading: float) -> np.ndarray:
    """What the network reads with the core tilted about its x axis, turning
    at yaw_rate and turned by heading since its first reading."""
    sim = HexapodSim()
    controller = NeuralController(NeuralEncoding().decode(NeuralEncoding().prior()))
    mujoco.mj_resetData(sim.model, sim.data)
    mujoco.mj_forward(sim.model, sim.data)
    controller.observe(sim)  # the start heading
    turn = np.array([np.cos(heading / 2), 0, 0, np.sin(heading / 2)])
    roll = np.array([np.cos(tilt / 2), np.sin(tilt / 2), 0, 0])
    quat = np.zeros(4)
    mujoco.mju_mulQuat(quat, turn, roll)
    sim.data.qpos[3:7] = quat
    sim.data.qvel[5] = yaw_rate  # free joint: angular velocity in the body frame
    mujoco.mj_forward(sim.model, sim.data)
    controller.observe(sim)
    return controller._sensors


def test_sensors_are_scaled_to_their_walking_range() -> None:
    level = _imu_reading(0.0, 0.0, 0.0)
    np.testing.assert_allclose(level, 0.0, atol=1e-9)
    reading = _imu_reading(TILT_SCALE / 2, GYRO_SCALE / 2, HEADING_SCALE / 2)
    assert abs(reading[1]) == pytest.approx(0.5, abs=0.01)  # sideways tilt
    assert reading[0] == pytest.approx(0.0, abs=1e-6)
    assert abs(reading[4]) == pytest.approx(0.5, abs=0.01)  # yaw rate (body z)
    assert reading[5] == pytest.approx(0.5, abs=0.01)  # heading change
    np.testing.assert_allclose(np.abs(_imu_reading(0.5, 5.0, 2.0)[[1, 4, 5]]), 1.0)  # clipped


def test_start_phase_shifts_the_clock_of_a_clocked_network_only() -> None:
    sim = HexapodSim()
    rng = np.random.default_rng(4)
    for kind, clock in (("neural", True), ("neural-noclock", False)):
        encoding = NeuralEncoding(clock)
        params = encoding.decode(rng.uniform(-1, 1, encoding.size))
        early = sim.rollout(make_controller(kind, params, sim.control_dt))
        late = sim.rollout(make_controller(kind, params, sim.control_dt),
                           scenario=Scenario(phase=0.5))
        assert (early != late) is clock


def test_tripod_start_walks_like_the_cpg_prior() -> None:
    from hexapod.controller import GaitEncoding, OscillatorController

    encoding = NeuralEncoding()
    start = encoding.tripod_prior()
    assert start.shape == (encoding.size,)
    assert np.all(np.abs(start) < 1.0)  # inside the gene bounds, so CMA-ES can move both ways
    network = NeuralController(encoding.decode(start))
    gait = GaitEncoding("bilateral")
    cpg = OscillatorController(gait.decode(gait.prior()))
    times = np.arange(0.0, 1.25, 0.02)
    sent = []
    for t in times:
        network._sensors[:] = 0.0  # the clock path alone sets the tripod rhythm
        sent.append(network(t))
    wanted = np.array([np.clip(cpg(t), -np.pi / 2, np.pi / 2) for t in times])
    assert np.sqrt(np.mean((np.array(sent) - wanted) ** 2)) < 0.15
    walked = HexapodSim().rollout(NeuralController(encoding.decode(start)))
    assert walked.forward > 0.15
    with pytest.raises(ValueError, match="clock"):
        NeuralEncoding(clock=False).tripod_prior()


def test_cli_tripod_start_and_diagonal_cma(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    starts = []
    original = evolve_module._new_cma

    def record(x0, sigma0, popsize, seed, **options):  # noqa: ANN001, ANN003, ANN202
        starts.append((np.array(x0), options))
        return original(x0, sigma0, popsize, seed, **options)

    monkeypatch.setattr(evolve_module, "_new_cma", record)
    common = ["--out", str(tmp_path), "--generations", "1", "--popsize", "4", "--workers", "1"]
    assert evolve_module.main([*common, "--name", "t", "--controller", "neural", "--start", "tripod",
                               "--cma-diagonal"]) == 0
    np.testing.assert_allclose(starts[0][0], NeuralEncoding().tripod_prior())
    assert starts[0][1] == {"diagonal": True}
    saved = json.loads((tmp_path / "t" / "config.json").read_text())["evolution"]
    assert (saved["start"], saved["cma_diagonal"]) == ("tripod", True)
    assert evolve_module.main([*common, "--name", "n", "--controller", "neural-noclock",
                               "--start", "tripod"]) == 2


def test_old_configs_load_without_the_new_search_options() -> None:
    config = EvolutionConfig.from_dict({"generations": 10, "popsize": 4, "sigma0": 0.25, "seed": 1,
                                         "workers": 1, "friction_range": None,
                                         "friction_samples": 2, "stall_generations": None})
    assert (config.start, config.cma_diagonal) == ("prior", False)


# --- the modular network: one small network shared by all six legs ------------- #


def test_modular_network_is_small_and_starts_like_the_cpg() -> None:
    from hexapod.controller import (
        GaitEncoding,
        ModularNeuralController,
        ModularNeuralEncoding,
        OscillatorController,
    )

    encoding = ModularNeuralEncoding()
    assert encoding.size == 8 * 19 + 8 + 2 * 8 + 2 + 1 == 179
    assert encoding_for("neural-legs", "none").size == 179
    controller = ModularNeuralController(encoding.decode(encoding.tripod_prior()))
    gait = GaitEncoding("bilateral")
    cpg = OscillatorController(gait.decode(gait.prior()))
    times = np.arange(0.0, 1.25, 0.02)
    sent = []
    for t in times:
        controller._sensors[:] = 0.0
        sent.append(controller(t))
    wanted = np.array([np.clip(cpg(t), -np.pi / 2, np.pi / 2) for t in times])
    assert np.sqrt(np.mean((np.array(sent) - wanted) ** 2)) < 0.15  # all six legs, tripod timing
    standing = ModularNeuralController(encoding.decode(encoding.prior()))
    standing._sensors[:] = 0.0
    np.testing.assert_allclose(standing(0.0), np.tile([0.0, STANDING_KNEE], 6), atol=1e-9)


def test_modular_network_is_mirror_symmetric() -> None:
    from hexapod.controller import _IMU_MIRROR, ModularNeuralController, ModularNeuralEncoding

    encoding = ModularNeuralEncoding()
    params = encoding.decode(np.random.default_rng(5).uniform(-1, 1, encoding.size))
    sensors = np.random.default_rng(6).uniform(-1, 1, 6)
    half_cycle = 0.5 / params.frequency
    left, right = ModularNeuralController(params), ModularNeuralController(params)
    left._sensors, right._sensors = sensors.copy(), _IMU_MIRROR * sensors
    seen_left, seen_right = left(0.3), right(0.3 + half_cycle)
    for row in range(3):  # Lk under the IMU equals Rk under the mirrored IMU, half a cycle on
        np.testing.assert_allclose(seen_left[2 * row : 2 * row + 2],
                                   seen_right[6 + 2 * row : 6 + 2 * row + 2], atol=1e-12)


def test_cli_runs_the_modular_network(tmp_path: Path) -> None:
    common = ["--out", str(tmp_path), "--generations", "1", "--popsize", "4", "--workers", "1"]
    assert evolve_module.main([*common, "--name", "legs", "--controller", "neural-legs",
                               "--start", "tripod"]) == 0
    record = json.loads((tmp_path / "legs" / "best.json").read_text())
    assert len(record["genome"]) == 179
    assert replay.main([str(tmp_path / "legs"), "--terrains", "flat"]) == 0


def test_tripod_start_walks_about_as_far_as_the_cpg_prior() -> None:
    from hexapod.controller import GaitEncoding, ModularNeuralEncoding, OscillatorController
    from hexapod.morphology import HexapodConfig

    body = HexapodConfig(upper_leg_bricks=1, knee_rotation_deg=45, spine_spacer_bricks=1)
    sim = HexapodSim(body, TERRAINS["linoleum"], SimConfig(min_leg_gap=0.01))
    gait = GaitEncoding("bilateral")
    cpg = sim.rollout(OscillatorController(gait.decode(gait.prior())))
    for kind, encoding in (("neural", NeuralEncoding()), ("neural-legs", ModularNeuralEncoding())):
        start = sim.rollout(make_controller(kind, encoding.decode(encoding.tripod_prior()),
                                            sim.control_dt))
        assert start.forward >= 0.9 * cpg.forward, kind


def test_a_large_network_resumes_exactly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """541 genes switch pycma to TPA, which draws from the global RNG."""
    import subprocess
    import sys

    spec = EvalSpec(morphology=MORPHOLOGIES["short"], terrains=(TERRAINS["flat"],),
                    controller="neural", symmetry="none")
    config = EvolutionConfig(generations=6, popsize=4, seed=8)
    evolve(spec, config, tmp_path / "straight")
    calls = {"n": 0}
    original = evolve_module.EvaluationPool.evaluate

    def stop(self, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003, ANN202
        calls["n"] += 1
        if calls["n"] == 4:
            raise KeyboardInterrupt
        return original(self, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(evolve_module.EvaluationPool, "evaluate", stop)
        evolve(spec, config, tmp_path / "split")
    # Resume in a new process, as after a real stop.
    root = Path(__file__).resolve().parents[1]
    subprocess.run([sys.executable, "-m", "hexapod.evolve", "--resume", str(tmp_path / "split"),
                    "--workers", "1"], cwd=root, check=True, capture_output=True)

    def best(run: Path) -> list[str]:
        return [line.split(",")[2] for line in (run / "history.csv").read_text().splitlines()]

    assert best(tmp_path / "split") == best(tmp_path / "straight")


def test_start_cannot_be_given_to_a_branch(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    common = ["--out", str(tmp_path), "--generations", "1", "--popsize", "4", "--workers", "1"]
    assert evolve_module.main([*common, "--name", "net", "--controller", "neural"]) == 0
    assert evolve_module.main(["--branch-from", str(tmp_path / "net"), "--name", "b",
                               "--start", "tripod", *common]) == 2
    assert "--start does not apply to a branch" in capsys.readouterr().err


# --- truly neural variants: no tripod timing built in --------------------------- #

FREE_VARIANTS = {  # controller: genes (8 hidden units, 2 outputs)
    "neural-legs-alternate": 8 * 19 + 8 + 2 * 8 + 2 + 1,  # left/right half a cycle apart
    "neural-legs-sync": 8 * 20 + 8 + 2 * 8 + 2 + 1,  # + side input, one clock for all legs
    "neural-legs-noclock": 8 * 18 + 8 + 2 * 8 + 2,  # + side input, no clock
    "neural-legs-leaky": 8 * 18 + 8 + 2 * 8 + 2 + 1,  # + side input, no clock, time constant
    "neural-legs-contact": 8 * 22 + 8 + 2 * 8 + 2,  # + side input and 4 foot switches, no clock
}
CLOCKED = ("neural-legs-alternate", "neural-legs-sync")
SIDED = ("neural-legs-sync", "neural-legs-noclock", "neural-legs-leaky", "neural-legs-contact")


def test_free_variants_sizes_and_the_old_layout() -> None:
    from hexapod.controller import ModularNeuralEncoding

    for kind, genes in FREE_VARIANTS.items():
        encoding = encoding_for(kind, "none")
        assert encoding.size == genes == len(set(encoding.gene_names)), kind
        assert ("frequency" in encoding.gene_names) is (kind in CLOCKED)
        assert ("time_constant" in encoding.gene_names) is (kind == "neural-legs-leaky")
    old = encoding_for("neural-legs", "none")  # unchanged, so its runs still decode
    assert old.size == 179
    assert old.gene_names == ModularNeuralEncoding().gene_names
    assert old.gene_names[18] == "w_in[0,18]" and old.gene_names[-1] == "frequency"


@pytest.mark.parametrize("kind", list(FREE_VARIANTS))
def test_free_variants_start_standing_and_have_no_tripod_start(kind: str) -> None:
    encoding = encoding_for(kind, "none")
    controller = make_controller(kind, encoding.decode(encoding.prior()), 0.02)
    sim = HexapodSim()
    commands = []
    sim.rollout(controller, on_step=lambda s: commands.append(controller._command.copy()))
    standing = np.tile([0.0, STANDING_KNEE], 6)
    # A leaky network moves 0.02 / 0.1 s = a fifth of the way per step.
    first = 0.2 if kind == "neural-legs-leaky" else 1.0
    np.testing.assert_allclose(commands[0], first * standing, atol=1e-9)
    np.testing.assert_allclose(commands[-1], standing, atol=1e-9)
    with pytest.raises(ValueError, match="tripod"):
        encoding.tripod_prior()


def _without_side_input(kind: str, seed: int):  # noqa: ANN202
    """A random network that ignores which side its leg is on."""
    encoding = encoding_for(kind, "none")
    params = encoding.decode(np.random.default_rng(seed).uniform(-1, 1, encoding.size))
    params.w_in[:, encoding.input_index("side")] = 0.0
    return params


@pytest.mark.parametrize("kind", SIDED)
def test_free_variants_give_both_sides_the_same_timing(kind: str) -> None:
    """No tripod phase: without the side input, Lk and Rk move together
    (under a mirrored IMU); the legacy network puts them half a cycle apart."""
    from hexapod.controller import _IMU_MIRROR

    params = _without_side_input(kind, 7)
    sensors = np.random.default_rng(8).uniform(-1, 1, 6)
    left = make_controller(kind, params, 0.02)
    right = make_controller(kind, params, 0.02)
    left._sensors, right._sensors = sensors.copy(), _IMU_MIRROR * sensors
    seen_left, seen_right = left(0.3), right(0.3)
    for row in range(3):
        np.testing.assert_allclose(seen_left[2 * row : 2 * row + 2],
                                   seen_right[6 + 2 * row : 6 + 2 * row + 2], atol=1e-12)
    legacy = encoding_for("neural-legs", "none")
    tripod = make_controller(
        "neural-legs", legacy.decode(np.random.default_rng(7).uniform(-1, 1, legacy.size)), 0.02)
    tripod._sensors[:] = 0.0
    first = tripod(0.3)
    assert not np.allclose(first[0:2], first[6:8])  # L1 and R1 half a cycle apart


def test_the_alternate_clock_keeps_only_the_left_right_half_cycle() -> None:
    """Like the bilateral CPG: mirror-symmetric, sides half a cycle apart,
    all legs of one side on the same clock (the rows must find their timing)."""
    from hexapod.controller import _IMU_MIRROR, ALTERNATE_PHASE

    kind = "neural-legs-alternate"
    encoding = encoding_for(kind, "none")
    params = encoding.decode(np.random.default_rng(12).uniform(-1, 1, encoding.size))
    left, right = make_controller(kind, params, 0.02), make_controller(kind, params, 0.02)
    np.testing.assert_allclose(left._leg_phase, ALTERNATE_PHASE)
    assert ALTERNATE_PHASE.tolist() == [0.0, 0.0, 0.0, np.pi, np.pi, np.pi]
    sensors = np.random.default_rng(13).uniform(-1, 1, 6)
    left._sensors, right._sensors = sensors.copy(), _IMU_MIRROR * sensors
    seen_left, seen_right = left(0.3), right(0.3 + 0.5 / params.frequency)
    for row in range(3):
        np.testing.assert_allclose(seen_left[2 * row : 2 * row + 2],
                                   seen_right[6 + 2 * row : 6 + 2 * row + 2], atol=1e-12)


def test_the_leaky_network_follows_its_output_with_its_time_constant() -> None:
    kind = "neural-legs-leaky"
    encoding = encoding_for(kind, "none")
    genome = encoding.prior()
    for gene, tau in ((-1.0, 0.02), (0.0, 0.1), (1.0, 0.5)):
        genome[-1] = gene
        params = encoding.decode(genome)
        assert params.time_constant == pytest.approx(tau)
        assert params.to_dict()["time_constant_s"] == pytest.approx(tau)
        controller = make_controller(kind, params, 0.02)
        controller._sensors[:] = 0.0
        standing = np.tile([0.0, STANDING_KNEE], 6)
        np.testing.assert_allclose(controller(0.0), min(1.0, 0.02 / tau) * standing, atol=1e-12)
    assert "time_constant_s" not in encoding_for("neural-legs", "none").decode(
        encoding_for("neural-legs", "none").prior()).to_dict()  # old best.json files unchanged


def test_the_side_input_lets_the_network_split_the_sides() -> None:
    encoding = encoding_for("neural-legs-sync", "none")
    params = encoding.decode(np.random.default_rng(9).uniform(-1, 1, encoding.size))
    controller = make_controller("neural-legs-sync", params, 0.02)
    controller._sensors[:] = 0.0
    seen = controller(0.3)
    assert not np.allclose(seen[0:2], seen[6:8])


def test_foot_contacts_read_the_floor_without_touching_the_physics() -> None:
    sim = HexapodSim()
    encoding = encoding_for("neural-legs-noclock", "none")
    standing = make_controller("neural-legs-noclock", encoding.decode(encoding.prior()), 0.02)
    seen = []
    plain = sim.rollout(standing, on_step=lambda s: seen.append(s.foot_contacts()))
    assert seen[-1].shape == (6,) and seen[-1].dtype == bool
    assert seen[-1].all()  # standing still: every foot on the floor
    mujoco.mj_resetData(sim.model, sim.data)
    sim.data.qpos[2] += 1.0  # lifted 1 m: no foot touches
    mujoco.mj_forward(sim.model, sim.data)
    assert not sim.foot_contacts().any()
    again = sim.rollout(standing, on_step=lambda s: s.foot_contacts())
    assert again == plain


def test_the_contact_network_reads_its_foot_switches() -> None:
    kind = "neural-legs-contact"
    encoding = encoding_for(kind, "none")
    params = encoding.decode(np.random.default_rng(10).uniform(-1, 1, encoding.size))
    sim = HexapodSim()
    mujoco.mj_resetData(sim.model, sim.data)
    mujoco.mj_forward(sim.model, sim.data)
    down, up = make_controller(kind, params, 0.02), make_controller(kind, params, 0.02)
    down.observe(sim)
    up.observe(sim)
    # Dropped from just above the floor: until a foot lands, the switches
    # read "down" like the real robot's, which starts on the floor.
    assert not sim.foot_contacts().any()
    np.testing.assert_array_equal(down._feet, 1.0)
    down._feet[:] = 1.0
    up._feet[:] = -1.0
    assert not np.allclose(down(0.0), up(0.0))
    first = sim.rollout(make_controller(kind, params, sim.control_dt))
    second = sim.rollout(make_controller(kind, params, sim.control_dt))
    assert first == second
    # Once landed, a lifted foot reads "up".
    sim.data.qpos[2] += 1.0
    mujoco.mj_forward(sim.model, sim.data)
    down._landed = True
    down.observe(sim)
    np.testing.assert_array_equal(down._feet, -1.0)


def test_only_the_clocked_variants_have_a_clock_to_shift() -> None:
    sim = HexapodSim()
    for kind in FREE_VARIANTS:
        encoding = encoding_for(kind, "none")
        params = encoding.decode(np.random.default_rng(11).uniform(-1, 1, encoding.size))
        early = sim.rollout(make_controller(kind, params, sim.control_dt))
        late = sim.rollout(make_controller(kind, params, sim.control_dt),
                           scenario=Scenario(phase=0.5))
        assert (early != late) is (kind in CLOCKED), kind


@pytest.mark.parametrize("kind", list(FREE_VARIANTS))
def test_cli_runs_the_free_variants(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], kind: str,
) -> None:
    common = ["--out", str(tmp_path), "--generations", "1", "--popsize", "4", "--workers", "1"]
    assert evolve_module.main([*common, "--name", "free", "--controller", kind]) == 0
    record = json.loads((tmp_path / "free" / "best.json").read_text())
    assert len(record["genome"]) == FREE_VARIANTS[kind]
    assert replay.main([str(tmp_path / "free"), "--terrains", "flat"]) == 0
    capsys.readouterr()
    assert evolve_module.main([*common, "--name", "t", "--controller", kind,
                               "--start", "tripod"]) == 2
    assert "tripod start" in capsys.readouterr().err

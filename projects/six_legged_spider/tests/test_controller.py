"""Genome decoding and the two CPG backends."""

import numpy as np
import pytest

from hexapod.controller import (
    HIP,
    KNEE,
    GaitEncoding,
    NaCPGController,
    OscillatorController,
    make_controller,
    nacpg_adjacency,
    stance_swing_warp,
)
from hexapod.morphology import LEG_NAMES, NUM_JOINTS, TRIPOD_A, TRIPOD_B


def _leg(name: str) -> int:
    return LEG_NAMES.index(name)


@pytest.mark.parametrize(("symmetry", "size"), [("bilateral", 19), ("none", 37)])
def test_genome_size(symmetry: str, size: int) -> None:
    encoding = GaitEncoding(symmetry)
    assert encoding.size == size == len(encoding.gene_names)
    assert len(set(encoding.gene_names)) == size


def test_unknown_symmetry_rejected() -> None:
    with pytest.raises(ValueError, match="symmetry"):
        GaitEncoding("radial")


@pytest.mark.parametrize("symmetry", ["bilateral", "none"])
def test_prior_is_a_tripod_gait(symmetry: str) -> None:
    encoding = GaitEncoding(symmetry)
    prior = encoding.prior()
    assert np.all(np.abs(prior) <= 1)
    params = encoding.decode(prior)

    phase_a = {params.leg_phase[_leg(leg)] for leg in TRIPOD_A}
    phase_b = {params.leg_phase[_leg(leg)] for leg in TRIPOD_B}
    assert phase_a == {0.0}
    assert phase_b == {np.pi}
    # Knees are biased downward so the prior stands on its feet.
    assert np.all(params.offset[:, KNEE] < 0)
    assert np.all(params.offset[:, HIP] == 0)


def test_tripod_legs_move_together_and_groups_in_antiphase() -> None:
    encoding = GaitEncoding("bilateral")
    params = encoding.decode(encoding.prior())
    controller = OscillatorController(params)
    period = 1 / params.frequency
    samples = np.array([
        controller(t).reshape(len(LEG_NAMES), 2)
        for t in np.linspace(0, period, 80, endpoint=False)
    ])

    hips = samples[:, :, HIP]
    for leg in TRIPOD_A[1:]:
        np.testing.assert_allclose(hips[:, _leg(leg)], hips[:, _leg("L1")])
    half = len(hips) // 2
    np.testing.assert_allclose(
        np.roll(hips[:, _leg("R1")], half), hips[:, _leg("L1")], atol=1e-9,
    )


def test_foot_is_lifted_while_the_leg_swings_forward() -> None:
    encoding = GaitEncoding("bilateral")
    params = encoding.decode(encoding.prior())
    controller = OscillatorController(params)
    dt = 1e-3
    times = np.arange(0, 1 / params.frequency, dt)
    leg = np.array([controller(t)[:2] for t in times])  # L1 hip, knee
    hip_velocity = np.gradient(leg[:, HIP], dt)
    knee = leg[:, KNEE] - params.offset[0, KNEE]

    swinging = hip_velocity > 0.05
    assert knee[swinging].mean() > 0 > knee[~swinging].mean()


def test_bilateral_genes_are_shared_between_sides() -> None:
    encoding = GaitEncoding("bilateral")
    rng = np.random.default_rng(0)
    params = encoding.decode(rng.uniform(-1, 1, encoding.size))
    for row in "123":
        left, right = _leg(f"L{row}"), _leg(f"R{row}")
        np.testing.assert_allclose(params.amplitude[left], params.amplitude[right])
        np.testing.assert_allclose(params.offset[left], params.offset[right])
        gap = params.leg_phase[right] - params.leg_phase[left]
        assert abs(gap) == pytest.approx(np.pi)


def test_decode_clips_out_of_range_genes() -> None:
    encoding = GaitEncoding("none")
    high = encoding.decode(np.full(encoding.size, 5.0))
    low = encoding.decode(np.full(encoding.size, -5.0))
    assert high.frequency == pytest.approx(2.0)
    assert low.frequency == pytest.approx(0.2)
    assert np.all(low.amplitude == 0)


def test_decode_rejects_wrong_length() -> None:
    with pytest.raises(ValueError, match="shape"):
        GaitEncoding("bilateral").decode(np.zeros(5))


@pytest.mark.parametrize("duty", [0.35, 0.5, 0.8])
def test_warp_gives_stance_the_duty_fraction(duty: float) -> None:
    theta = np.linspace(0, 2 * np.pi, 10_000, endpoint=False)
    psi = stance_swing_warp(theta, duty)
    assert np.mean(psi < np.pi) == pytest.approx(duty, abs=1e-3)
    assert np.all(np.diff(psi) > 0)
    assert psi.min() >= 0
    assert psi.max() < 2 * np.pi


def test_nacpg_adjacency_is_sparse_and_symmetric() -> None:
    adjacency = nacpg_adjacency()
    assert sorted(adjacency) == list(range(NUM_JOINTS))
    for node, neighbours in adjacency.items():
        assert node not in neighbours
        assert all(node in adjacency[n] for n in neighbours)
    assert max(len(n) for n in adjacency.values()) == 3


def test_nacpg_matches_the_oscillator_amplitude_and_offset() -> None:
    encoding = GaitEncoding("bilateral")
    params = encoding.decode(encoding.prior())
    dt = 0.02
    nacpg = make_controller("nacpg", params, dt)
    assert isinstance(nacpg, NaCPGController)
    trace = np.array([nacpg(k * dt) for k in range(500)])

    centre = (trace.max(axis=0) + trace.min(axis=0)) / 2
    swing = (trace.max(axis=0) - trace.min(axis=0)) / 2
    np.testing.assert_allclose(centre, params.offset.reshape(-1), atol=0.05)
    np.testing.assert_allclose(swing, params.amplitude.reshape(-1), rtol=0.1)

    nacpg.reset()
    again = np.array([nacpg(k * dt) for k in range(500)])
    np.testing.assert_array_equal(trace, again)


def test_make_controller_rejects_unknown_kind() -> None:
    encoding = GaitEncoding("bilateral")
    with pytest.raises(ValueError, match="controller"):
        make_controller("mlp", encoding.decode(encoding.prior()), 0.02)


# --- regression tests for defects found in review --------------------------- #


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_non_finite_genomes_are_rejected(bad: float) -> None:
    encoding = GaitEncoding("bilateral")
    genome = encoding.prior()
    genome[3] = bad
    with pytest.raises(ValueError, match="non-finite"):
        encoding.decode(genome)


def _up_crossings(signal: np.ndarray) -> int:
    centred = signal - (signal.max() + signal.min()) / 2
    return int(np.sum((centred[:-1] < 0) & (centred[1:] >= 0)))


def test_nacpg_stays_phase_locked_at_the_top_of_the_frequency_range() -> None:
    encoding = GaitEncoding("bilateral")
    genome = encoding.prior()
    genome[encoding.gene_names.index("frequency")] = 1.0  # 2 Hz requested
    params = encoding.decode(genome)
    assert params.frequency == pytest.approx(2.0)

    dt = 0.02
    nacpg = NaCPGController(params, dt)
    assert nacpg.frequency == NaCPGController.MAX_LOCKED_HZ
    trace = np.array([nacpg(k * dt) for k in range(750)])[150:]  # 12 s

    cycles = [_up_crossings(trace[:, joint]) for joint in range(NUM_JOINTS)]
    assert max(cycles) - min(cycles) <= 1, cycles  # hips and knees share a frequency
    assert np.mean(cycles) / 12.0 == pytest.approx(NaCPGController.MAX_LOCKED_HZ, rel=0.1)

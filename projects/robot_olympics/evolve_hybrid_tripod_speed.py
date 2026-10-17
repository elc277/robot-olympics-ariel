"""Stage-two speed evolution for the hybrid tripod/NA-CPG controller.

This script warm-starts from a validated ``best_hybrid_cpg.json``.  It uses
the controller and evaluator from ``evolve_hybrid_tripod_cpg.py``, widens the
frequency range gradually, and applies a stronger heading penalty.  The
warm-start controller is always saved as generation zero, so a run cannot
replace it with a worse result.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

import evolve_hybrid_tripod_cpg as hybrid


SCRIPT_DIRECTORY = Path(__file__).resolve().parent

DEFAULT_INITIAL_HYBRID = (
    SCRIPT_DIRECTORY
    / "hybrid_cpg_smoke_test_v1"
    / "best_hybrid_cpg.json"
)
DEFAULT_PHASE_GAIT = (
    SCRIPT_DIRECTORY
    / "tripod_speed_evolution_results"
    / "best_tripod_gait.json"
)
DEFAULT_NA_CPG = (
    SCRIPT_DIRECTORY
    / "na_cpg_stage2_30s_results"
    / "best_na_cpg.json"
)
DEFAULT_OUTPUT_DIRECTORY = (
    SCRIPT_DIRECTORY / "hybrid_cpg_speed_stage2_results"
)

# Stage two searches beyond the original range, but does so gradually.
# All scale values remain relative to the original validated phase gait.
FREQUENCY_SCALE_RANGE = (0.80, 2.00)
STRIDE_SCALE_RANGE = (0.80, 1.20)
LIFT_SCALE_RANGE = (0.80, 1.20)
RESIDUAL_GAIN_RANGE = (-1.0, 1.0)

# The stage-one value was 0.35.  A stronger value stops CMA-ES from accepting
# a small speed gain at the cost of a large turn over a three-metre race.
YAW_WEIGHT = 0.60

DEFAULT_GENERATIONS = 10
DEFAULT_POPULATION = 12
DEFAULT_SIGMA = 0.06
DEFAULT_SEED = 2027

TARGET_DISTANCE = 3.0
MAX_EVALUATION_TIME = 30.0
PROGRESS_WINDOW = 5.0

MINIMUM_STARTING_SPEED = 0.030
MAXIMUM_STARTING_COLLISION_FRACTION = 0.10


def load_json(path: Path, description: str) -> dict[str, Any]:
    """Load one required JSON checkpoint."""

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise SystemExit(f"Could not find {description}:\n  {path}") from error
    except json.JSONDecodeError as error:
        raise SystemExit(
            f"The {description} contains invalid JSON: {error}"
        ) from error

    if not isinstance(payload, dict):
        raise SystemExit(f"The {description} must contain a JSON object.")
    return payload


def normalize_checked(
    value: float,
    limits: tuple[float, float],
    name: str,
) -> float:
    """Normalize a physical parameter after checking the stage-two bounds."""

    lower, upper = limits
    if not math.isfinite(value) or not lower <= value <= upper:
        raise SystemExit(
            f"Warm-start parameter {name}={value!r} is outside "
            f"the stage-two range [{lower}, {upper}]."
        )
    return hybrid.normalize(value, limits)


def candidate_from_checkpoint(payload: dict[str, Any]) -> np.ndarray:
    """Convert saved physical hybrid parameters to normalized CMA values."""

    values = payload.get("hybrid_parameters")
    if not isinstance(values, dict):
        raise SystemExit(
            "The warm-start checkpoint has no hybrid_parameters object."
        )

    try:
        gains = [float(value) for value in values["residual_gains"]]
        candidate = np.array(
            [
                normalize_checked(
                    float(values["frequency_scale"]),
                    FREQUENCY_SCALE_RANGE,
                    "frequency_scale",
                ),
                normalize_checked(
                    float(values["front_stride_scale"]),
                    STRIDE_SCALE_RANGE,
                    "front_stride_scale",
                ),
                normalize_checked(
                    float(values["middle_stride_scale"]),
                    STRIDE_SCALE_RANGE,
                    "middle_stride_scale",
                ),
                normalize_checked(
                    float(values["rear_stride_scale"]),
                    STRIDE_SCALE_RANGE,
                    "rear_stride_scale",
                ),
                normalize_checked(
                    float(values["front_lift_scale"]),
                    LIFT_SCALE_RANGE,
                    "front_lift_scale",
                ),
                normalize_checked(
                    float(values["middle_lift_scale"]),
                    LIFT_SCALE_RANGE,
                    "middle_lift_scale",
                ),
                normalize_checked(
                    float(values["rear_lift_scale"]),
                    LIFT_SCALE_RANGE,
                    "rear_lift_scale",
                ),
                *(
                    normalize_checked(
                        gain,
                        RESIDUAL_GAIN_RANGE,
                        f"residual_gains[{index}]",
                    )
                    for index, gain in enumerate(gains)
                ),
            ],
            dtype=float,
        )
    except (KeyError, TypeError, ValueError) as error:
        raise SystemExit(
            f"Invalid hybrid_parameters in the warm start: {error}"
        ) from error

    if len(gains) != 12 or candidate.shape != (hybrid.PARAMETER_COUNT,):
        raise SystemExit(
            "The warm-start checkpoint must contain 12 residual gains "
            f"and {hybrid.PARAMETER_COUNT} total parameters."
        )
    if not np.all(np.isfinite(candidate)):
        raise SystemExit("The warm-start candidate contains non-finite values.")

    return candidate


def verify_phase_gait(
    warm_payload: dict[str, Any],
    phase_parameters: hybrid.gait.GaitParameters,
) -> None:
    """Ensure stage two uses the same phase gait as the warm start."""

    saved = warm_payload.get("baseline_phase_parameters")
    if not isinstance(saved, dict):
        raise SystemExit(
            "The warm-start checkpoint has no baseline_phase_parameters."
        )

    loaded = asdict(phase_parameters)
    if saved.keys() != loaded.keys() or any(
        not math.isclose(
            float(saved[name]),
            float(loaded[name]),
            rel_tol=1e-10,
            abs_tol=1e-12,
        )
        for name in loaded
    ):
        raise SystemExit(
            "The selected phase-gait JSON does not match the one used by "
            "the warm-start hybrid checkpoint."
        )


def verify_na_cpg(
    warm_payload: dict[str, Any],
    cpg_parameters: np.ndarray,
    cpg_seed: int,
) -> None:
    """Ensure stage two uses the same fixed NA-CPG signal generator."""

    saved_values = np.asarray(
        warm_payload.get("fixed_na_cpg_parameters", []),
        dtype=float,
    )
    saved_seed = int(warm_payload.get("cpg_seed", -1))

    if (
        saved_values.shape != cpg_parameters.shape
        or not np.allclose(saved_values, cpg_parameters, rtol=1e-10, atol=1e-12)
        or saved_seed != cpg_seed
    ):
        raise SystemExit(
            "The selected NA-CPG JSON does not match the fixed NA-CPG used "
            "by the warm-start hybrid checkpoint."
        )


def configure_stage_two() -> None:
    """Apply stage-two ranges and fitness weights to the shared evaluator."""

    hybrid.FREQUENCY_SCALE_RANGE = FREQUENCY_SCALE_RANGE
    hybrid.STRIDE_SCALE_RANGE = STRIDE_SCALE_RANGE
    hybrid.LIFT_SCALE_RANGE = LIFT_SCALE_RANGE
    hybrid.RESIDUAL_GAIN_RANGE = RESIDUAL_GAIN_RANGE
    hybrid.YAW_WEIGHT = YAW_WEIGHT


def parse_arguments() -> argparse.Namespace:
    """Parse command-line options for the medium stage-two search."""

    parser = argparse.ArgumentParser(
        description=(
            "Warm-start a speed-focused hybrid tripod/NA-CPG evolution."
        )
    )
    parser.add_argument(
        "--initial-hybrid",
        type=Path,
        default=DEFAULT_INITIAL_HYBRID,
        help="Validated best_hybrid_cpg.json used as generation zero.",
    )
    parser.add_argument(
        "--phase-gait",
        type=Path,
        default=DEFAULT_PHASE_GAIT,
        help="Original speed-optimized best_tripod_gait.json.",
    )
    parser.add_argument(
        "--na-cpg",
        type=Path,
        default=DEFAULT_NA_CPG,
        help="Fixed best_na_cpg.json used by the hybrid controller.",
    )
    parser.add_argument(
        "--generations",
        type=int,
        default=DEFAULT_GENERATIONS,
    )
    parser.add_argument(
        "--population",
        type=int,
        default=DEFAULT_POPULATION,
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--sigma", type=float, default=DEFAULT_SIGMA)
    parser.add_argument(
        "--target-distance",
        type=float,
        default=TARGET_DISTANCE,
    )
    parser.add_argument(
        "--max-evaluation-time",
        type=float,
        default=MAX_EVALUATION_TIME,
    )
    parser.add_argument(
        "--progress-window",
        type=float,
        default=PROGRESS_WINDOW,
    )
    parser.add_argument(
        "--minimum-starting-speed",
        type=float,
        default=MINIMUM_STARTING_SPEED,
    )
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=DEFAULT_OUTPUT_DIRECTORY,
    )

    arguments = parser.parse_args()
    if arguments.generations < 1:
        parser.error("--generations must be at least 1.")
    if arguments.population < 2:
        parser.error("--population must be at least 2.")
    if arguments.sigma <= 0.0:
        parser.error("--sigma must be positive.")
    if arguments.target_distance <= 0.0:
        parser.error("--target-distance must be positive.")
    if arguments.max_evaluation_time <= 0.0:
        parser.error("--max-evaluation-time must be positive.")
    if not 0.0 < arguments.progress_window <= arguments.max_evaluation_time:
        parser.error("--progress-window must be within the evaluation time.")
    if arguments.minimum_starting_speed <= 0.0:
        parser.error("--minimum-starting-speed must be positive.")
    return arguments


def main() -> None:
    """Validate the warm start, then run the medium stage-two experiment."""

    arguments = parse_arguments()
    configure_stage_two()

    warm_path = arguments.initial_hybrid.resolve()
    phase_path = arguments.phase_gait.resolve()
    cpg_path = arguments.na_cpg.resolve()
    output_directory = arguments.output_directory.resolve()

    hybrid.ensure_new_output_directory(output_directory)
    warm_payload = load_json(warm_path, "warm-start hybrid checkpoint")
    initial_candidate = candidate_from_checkpoint(warm_payload)

    baseline, phase_payload = hybrid.load_phase_gait(phase_path)
    cpg_parameters, cpg_seed, cpg_payload = hybrid.load_fixed_na_cpg(cpg_path)
    verify_phase_gait(warm_payload, baseline)
    verify_na_cpg(warm_payload, cpg_parameters, cpg_seed)

    saved_dt = cpg_payload.get("cpg_dt")
    if saved_dt is not None:
        hybrid.na_cpg.CPG_DT = float(saved_dt)

    hybrid.mujoco.set_mjcb_control(None)
    model = hybrid.gait.create_model()

    print(f"Loaded warm-start hybrid from: {warm_path}")
    print(f"Warm-start generation: {warm_payload.get('generation', 'unknown')}")
    print(f"Loaded phase gait from: {phase_path}")
    print(f"Phase gait generation: {phase_payload.get('generation', 'unknown')}")
    print(f"Loaded fixed NA-CPG from: {cpg_path}")
    print(f"NA-CPG generation: {cpg_payload.get('generation', 'unknown')}")
    print(f"Frequency-scale range: {FREQUENCY_SCALE_RANGE}")
    print(f"Heading penalty weight: {YAW_WEIGHT}")
    print(
        f"Race objective: {arguments.target_distance:.1f} m within "
        f"{arguments.max_evaluation_time:.1f} s"
    )

    print("\nRe-evaluating the warm-start controller...")
    initial_evaluation = hybrid.evaluate_candidate(
        model,
        initial_candidate,
        baseline,
        cpg_parameters,
        cpg_seed,
        arguments.target_distance,
        arguments.max_evaluation_time,
        arguments.progress_window,
    )
    hybrid.print_evaluation(
        "Stage-two generation-zero warm start",
        initial_evaluation,
    )

    starting_speed = hybrid.average_speed(initial_evaluation)
    if (
        initial_evaluation.fell
        or starting_speed < arguments.minimum_starting_speed
        or initial_evaluation.self_collision_fraction
        > MAXIMUM_STARTING_COLLISION_FRACTION
    ):
        raise SystemExit(
            "\nABORTED: the warm start did not reproduce safely.\n"
            f"Required speed: {arguments.minimum_starting_speed:.3f} m/s; "
            f"received: {starting_speed:.3f} m/s.\n"
            "Do not start the evolution until the paths and checkpoint "
            "compatibility are fixed."
        )

    print(
        "\nWarm-start gate passed. Starting speed-focused hybrid CMA-ES "
        f"with {arguments.population} candidates for "
        f"{arguments.generations} generations."
    )
    print(f"Results will be saved in: {output_directory}")

    hybrid.run_evolution(
        model=model,
        baseline=baseline,
        phase_path=phase_path,
        cpg_path=cpg_path,
        cpg_parameters=cpg_parameters,
        cpg_seed=cpg_seed,
        initial=initial_candidate,
        initial_evaluation=initial_evaluation,
        generations=arguments.generations,
        population_size=arguments.population,
        seed=arguments.seed,
        sigma=arguments.sigma,
        target_distance=arguments.target_distance,
        max_evaluation_time=arguments.max_evaluation_time,
        progress_window=arguments.progress_window,
        output_directory=output_directory,
    )


if __name__ == "__main__":
    main()

"""Continue timing optimization from a validated timed hybrid checkpoint.

This is a local refinement stage. It restores the best timing boundaries from
``best_timed_hybrid_cpg.json``, verifies that the associated hybrid controller
is unchanged, and starts a smaller-radius CMA-ES search around that solution.
The warm-start controller is always retained as generation zero.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

import evolve_hybrid_gait_timing as timing
import evolve_hybrid_tripod_cpg as hybrid
import sweep_hybrid_frequency as common


SCRIPT_DIRECTORY = Path(__file__).resolve().parent

DEFAULT_INITIAL_TIMING = (
    SCRIPT_DIRECTORY
    / "hybrid_timing_smoke_test_v1"
    / "best_timed_hybrid_cpg.json"
)
DEFAULT_INITIAL_HYBRID = (
    SCRIPT_DIRECTORY
    / "hybrid_middle_stride_safe_best"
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
DEFAULT_OUTPUT_DIRECTORY = SCRIPT_DIRECTORY / "hybrid_timing_stage2_results"

DEFAULT_GENERATIONS = 6
DEFAULT_POPULATION = 8
DEFAULT_SIGMA = 0.07
DEFAULT_SEED = 2029

TARGET_DISTANCE = 3.0
MAX_EVALUATION_TIME = 30.0
PROGRESS_WINDOW = 5.0
MINIMUM_STARTING_SPEED = 0.044


def timing_candidate_from_checkpoint(payload: dict[str, Any]) -> np.ndarray:
    """Encode saved physical timing boundaries in normalized CMA space."""

    values = payload.get("timing_parameters")
    if not isinstance(values, dict):
        raise SystemExit(
            "The timing checkpoint has no timing_parameters object."
        )

    try:
        candidate = np.array(
            [
                timing.normalize(
                    float(values["lift_start"]),
                    timing.LIFT_START_RANGE,
                ),
                timing.normalize(
                    float(values["lift_end"]),
                    timing.LIFT_END_RANGE,
                ),
                timing.normalize(
                    float(values["swing_end"]),
                    timing.SWING_END_RANGE,
                ),
                timing.normalize(
                    float(values["land_end"]),
                    timing.LAND_END_RANGE,
                ),
            ],
            dtype=float,
        )
    except (KeyError, TypeError, ValueError) as error:
        raise SystemExit(
            f"Invalid timing_parameters in the warm start: {error}"
        ) from error

    if candidate.shape != (timing.TIMING_PARAMETER_COUNT,):
        raise SystemExit(
            f"Expected {timing.TIMING_PARAMETER_COUNT} timing parameters."
        )
    if not np.all(np.isfinite(candidate)) or not np.all(
        (candidate >= 0.0) & (candidate <= 1.0)
    ):
        raise SystemExit(
            "The saved timing boundaries are outside the current ranges."
        )
    return candidate


def compare_numeric_structures(
    first: Any,
    second: Any,
    path: str,
) -> None:
    """Recursively verify matching numeric checkpoint structures."""

    if isinstance(first, dict) and isinstance(second, dict):
        if first.keys() != second.keys():
            raise SystemExit(f"Checkpoint mismatch at {path}: different keys.")
        for key in first:
            compare_numeric_structures(
                first[key],
                second[key],
                f"{path}.{key}",
            )
        return

    if isinstance(first, (list, tuple)) and isinstance(second, (list, tuple)):
        if len(first) != len(second):
            raise SystemExit(f"Checkpoint mismatch at {path}: different lengths.")
        for index, (left, right) in enumerate(zip(first, second)):
            compare_numeric_structures(
                left,
                right,
                f"{path}[{index}]",
            )
        return

    try:
        matches = math.isclose(
            float(first),
            float(second),
            rel_tol=1e-10,
            abs_tol=1e-12,
        )
    except (TypeError, ValueError) as error:
        raise SystemExit(
            f"Non-numeric checkpoint value at {path}."
        ) from error

    if not matches:
        raise SystemExit(
            f"Checkpoint mismatch at {path}: {first!r} != {second!r}."
        )


def verify_timing_checkpoint(
    timed_payload: dict[str, Any],
    hybrid_payload: dict[str, Any],
    cpg_parameters: np.ndarray,
    cpg_seed: int,
) -> None:
    """Verify that the timed and untimed checkpoints describe one controller."""

    timed_hybrid = timed_payload.get("fixed_hybrid_parameters")
    saved_hybrid = hybrid_payload.get("hybrid_parameters")
    if not isinstance(timed_hybrid, dict) or not isinstance(saved_hybrid, dict):
        raise SystemExit(
            "The timing or hybrid checkpoint is missing controller parameters."
        )
    compare_numeric_structures(
        timed_hybrid,
        saved_hybrid,
        "hybrid_parameters",
    )

    timed_phase = timed_payload.get("scaled_phase_parameters")
    saved_phase = hybrid_payload.get("scaled_phase_parameters")
    if not isinstance(timed_phase, dict) or not isinstance(saved_phase, dict):
        raise SystemExit(
            "The timing or hybrid checkpoint is missing phase parameters."
        )
    compare_numeric_structures(
        timed_phase,
        saved_phase,
        "scaled_phase_parameters",
    )

    timed_cpg = np.asarray(
        timed_payload.get("fixed_na_cpg_parameters", []),
        dtype=float,
    )
    timed_seed = int(timed_payload.get("cpg_seed", -1))
    if (
        timed_cpg.shape != cpg_parameters.shape
        or not np.allclose(timed_cpg, cpg_parameters, rtol=1e-10, atol=1e-12)
        or timed_seed != cpg_seed
    ):
        raise SystemExit(
            "The timing checkpoint does not use the selected fixed NA-CPG."
        )


def add_warm_start_metadata(
    output_directory: Path,
    initial_timing_path: Path,
) -> None:
    """Record the parent timing checkpoint in the final saved result."""

    checkpoint_path = output_directory / "best_timed_hybrid_cpg.json"
    payload = common.load_json(checkpoint_path, "continued timing checkpoint")
    payload["warm_start_timing"] = str(initial_timing_path)
    payload["optimization_stage"] = "timing_local_refinement"
    checkpoint_path.write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )


def parse_arguments() -> argparse.Namespace:
    """Parse local timing-refinement options."""

    parser = argparse.ArgumentParser(
        description=(
            "Continue headless gait-timing evolution from a saved checkpoint."
        )
    )
    parser.add_argument(
        "--initial-timing",
        type=Path,
        default=DEFAULT_INITIAL_TIMING,
        help="Best best_timed_hybrid_cpg.json from the timing smoke test.",
    )
    parser.add_argument(
        "--initial-hybrid",
        type=Path,
        default=DEFAULT_INITIAL_HYBRID,
        help="Collision-free hybrid checkpoint used by the timing run.",
    )
    parser.add_argument(
        "--phase-gait",
        type=Path,
        default=DEFAULT_PHASE_GAIT,
    )
    parser.add_argument(
        "--na-cpg",
        type=Path,
        default=DEFAULT_NA_CPG,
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
    parser.add_argument("--sigma", type=float, default=DEFAULT_SIGMA)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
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
    """Validate the timing warm start, then perform local refinement."""

    arguments = parse_arguments()
    timing.configure_evaluator()

    initial_timing_path = arguments.initial_timing.resolve()
    initial_hybrid_path = arguments.initial_hybrid.resolve()
    phase_path = arguments.phase_gait.resolve()
    cpg_path = arguments.na_cpg.resolve()
    output_directory = arguments.output_directory.resolve()
    timing.ensure_new_output_directory(output_directory)

    timed_payload = common.load_json(
        initial_timing_path,
        "warm-start timing checkpoint",
    )
    hybrid_payload = common.load_json(
        initial_hybrid_path,
        "collision-free hybrid checkpoint",
    )
    initial_timing = timing_candidate_from_checkpoint(timed_payload)
    controller_candidate = timing.fixed_hybrid_candidate(hybrid_payload)

    baseline, phase_payload = hybrid.load_phase_gait(phase_path)
    cpg_parameters, cpg_seed, cpg_payload = hybrid.load_fixed_na_cpg(cpg_path)
    common.verify_sources(
        hybrid_payload,
        baseline,
        cpg_parameters,
        cpg_seed,
    )
    verify_timing_checkpoint(
        timed_payload,
        hybrid_payload,
        cpg_parameters,
        cpg_seed,
    )

    saved_dt = cpg_payload.get("cpg_dt")
    if saved_dt is not None:
        hybrid.na_cpg.CPG_DT = float(saved_dt)

    hybrid.mujoco.set_mjcb_control(None)
    model = hybrid.gait.create_model()

    print(f"Loaded timing warm start from: {initial_timing_path}")
    print(f"Timing generation: {timed_payload.get('generation', 'unknown')}")
    print(f"Loaded fixed hybrid from: {initial_hybrid_path}")
    print(f"Phase gait generation: {phase_payload.get('generation', 'unknown')}")
    print(f"NA-CPG generation: {cpg_payload.get('generation', 'unknown')}")
    print(f"Local CMA-ES sigma: {arguments.sigma:.3f}")
    print(
        f"Race objective: {arguments.target_distance:.1f} m within "
        f"{arguments.max_evaluation_time:.1f} s"
    )
    print("This experiment is headless; no replay window will be opened.")

    print("\nRe-evaluating the saved timing controller...")
    initial_evaluation = timing.evaluate_timing(
        model,
        initial_timing,
        controller_candidate,
        baseline,
        cpg_parameters,
        cpg_seed,
        arguments.target_distance,
        arguments.max_evaluation_time,
        arguments.progress_window,
    )
    timing.print_evaluation(
        "Timing-refinement generation-zero warm start",
        timing.decode_timing(initial_timing),
        initial_evaluation,
    )

    starting_speed = timing.average_speed(initial_evaluation)
    if (
        initial_evaluation.fell
        or initial_evaluation.self_collision_fraction > 0.0
        or starting_speed < arguments.minimum_starting_speed
    ):
        raise SystemExit(
            "\nABORTED: the saved timing controller was not reproduced "
            "safely.\n"
            f"Required speed: {arguments.minimum_starting_speed:.3f} m/s; "
            f"received: {starting_speed:.3f} m/s."
        )

    print(
        "\nWarm-start gate passed. Starting local timing CMA-ES with "
        f"{arguments.population} candidates for "
        f"{arguments.generations} generations."
    )
    print(f"Results will be saved in: {output_directory}")

    timing.run_evolution(
        model=model,
        controller_candidate=controller_candidate,
        initial_timing=initial_timing,
        initial_evaluation=initial_evaluation,
        baseline=baseline,
        cpg_parameters=cpg_parameters,
        cpg_seed=cpg_seed,
        source_hybrid=initial_hybrid_path,
        phase_path=phase_path,
        cpg_path=cpg_path,
        hybrid_payload=hybrid_payload,
        generations=arguments.generations,
        population=arguments.population,
        sigma=arguments.sigma,
        seed=arguments.seed,
        target_distance=arguments.target_distance,
        max_evaluation_time=arguments.max_evaluation_time,
        progress_window=arguments.progress_window,
        output_directory=output_directory,
    )
    add_warm_start_metadata(output_directory, initial_timing_path)


if __name__ == "__main__":
    main()

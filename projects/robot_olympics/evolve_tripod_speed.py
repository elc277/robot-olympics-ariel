"""Refine the validated tripod gait for greater forward speed.

This script starts CMA-ES from the best gait produced by
``evolve_tripod_gait.py``. It uses wider search ranges and writes to a new
results directory, leaving the validated original result untouched.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

import evolve_tripod_gait as gait


SCRIPT_DIRECTORY = Path(__file__).resolve().parent

DEFAULT_INITIAL_GAIT = (
    SCRIPT_DIRECTORY
    / "tripod_evolution_results"
    / "best_tripod_gait.json"
)
DEFAULT_OUTPUT_DIRECTORY = (
    SCRIPT_DIRECTORY / "tripod_speed_evolution_results"
)

# Wider ranges for the speed-refinement phase. The previous best reached or
# approached several of its original upper limits.
FREQUENCY_RANGE = (0.12, 0.50)
STRIDE_RANGE = (0.15, 0.85)
RAISED_ANGLE_RANGE = (-0.90, -0.20)
FRONT_BASE_RANGE = (0.20, 0.90)
REAR_BASE_RANGE = (0.10, 0.80)


def configure_speed_search_ranges() -> None:
    """Make the original evaluator decode candidates with the wider ranges."""

    gait.FREQUENCY_RANGE = FREQUENCY_RANGE
    gait.STRIDE_RANGE = STRIDE_RANGE
    gait.RAISED_ANGLE_RANGE = RAISED_ANGLE_RANGE
    gait.FRONT_BASE_RANGE = FRONT_BASE_RANGE
    gait.REAR_BASE_RANGE = REAR_BASE_RANGE


def load_initial_parameters(path: Path) -> gait.GaitParameters:
    """Load the validated gait that will seed the speed search."""

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise SystemExit(
            "Could not find the validated gait file:\n"
            f"  {path}\n\n"
            "Run evolve_tripod_gait.py first, or provide its JSON file with "
            "--initial-gait."
        ) from error
    except json.JSONDecodeError as error:
        raise SystemExit(
            f"The validated gait file is not valid JSON: {path}\n{error}"
        ) from error

    values = payload.get("parameters")
    if not isinstance(values, dict):
        raise SystemExit(
            f"The result file has no 'parameters' object: {path}"
        )

    try:
        return gait.GaitParameters(**values)
    except (TypeError, ValueError) as error:
        raise SystemExit(
            f"The saved gait parameters are invalid: {error}"
        ) from error


def encode_parameters(parameters: gait.GaitParameters) -> np.ndarray:
    """Encode physical gait parameters into the normalized CMA-ES space."""

    candidate = np.array(
        [
            gait.normalize(parameters.frequency, FREQUENCY_RANGE),
            gait.normalize(parameters.front_stride, STRIDE_RANGE),
            gait.normalize(parameters.middle_stride, STRIDE_RANGE),
            gait.normalize(parameters.rear_stride, STRIDE_RANGE),
            gait.normalize(
                parameters.front_raised_angle,
                RAISED_ANGLE_RANGE,
            ),
            gait.normalize(
                parameters.middle_raised_angle,
                RAISED_ANGLE_RANGE,
            ),
            gait.normalize(
                parameters.rear_raised_angle,
                RAISED_ANGLE_RANGE,
            ),
            gait.normalize(parameters.front_base_angle, FRONT_BASE_RANGE),
            gait.normalize(parameters.rear_base_angle, REAR_BASE_RANGE),
        ],
        dtype=float,
    )

    if np.any(candidate < 0.0) or np.any(candidate > 1.0):
        raise SystemExit(
            "The initial gait falls outside the speed-search ranges. "
            "Widen the relevant range before starting evolution."
        )

    return candidate


def average_forward_speed(
    evaluation: gait.EvaluationResult,
) -> float:
    """Return average forward speed in metres per second."""

    if evaluation.walking_time <= 0.0:
        return 0.0

    return (
        evaluation.forward_displacement
        / evaluation.walking_time
    )


def write_history(
    output_directory: Path,
    history: list[dict[str, float | int]],
) -> None:
    """Write the speed-evolution history checkpoint."""

    destination = output_directory / "evolution_history.json"
    destination.write_text(
        json.dumps(history, indent=2),
        encoding="utf-8",
    )


def run_speed_evolution(
    model: mujoco.MjModel,
    initial_candidate: np.ndarray,
    initial_evaluation: gait.EvaluationResult,
    generations: int,
    population_size: int,
    seed: int,
    sigma: float,
    walk_duration: float,
    output_directory: Path,
) -> None:
    """Run a local CMA-ES search around the validated gait."""

    output_directory.mkdir(parents=True, exist_ok=True)

    strategy = gait.cma.CMAEvolutionStrategy(
        initial_candidate,
        sigma,
        {
            "bounds": [0.0, 1.0],
            "popsize": population_size,
            "seed": seed,
            "verb_disp": 0,
        },
    )

    # Generation zero is the validated gait. Keeping it as the initial best
    # guarantees that the new result can never be worse than the starting gait.
    best_candidate = initial_candidate.copy()
    best_evaluation = initial_evaluation

    gait.save_best_result(
        output_directory=output_directory,
        generation=0,
        candidate=best_candidate,
        parameters=gait.decode_candidate(best_candidate),
        evaluation=best_evaluation,
    )

    history: list[dict[str, float | int]] = [
        {
            "generation": 0,
            "best_score": best_evaluation.score,
            "best_forward": best_evaluation.forward_displacement,
            "best_sideways": best_evaluation.sideways_displacement,
            "best_forward_speed": average_forward_speed(best_evaluation),
        }
    ]
    write_history(output_directory, history)

    for generation in range(1, generations + 1):
        candidates = strategy.ask()
        losses: list[float] = []

        generation_best_candidate = None
        generation_best_evaluation = None

        for candidate_index, candidate in enumerate(candidates, start=1):
            evaluation = gait.evaluate_candidate(
                model,
                candidate,
                walk_duration,
            )
            losses.append(-evaluation.score)

            speed = average_forward_speed(evaluation)
            print(
                f"Generation {generation:03d} | "
                f"candidate {candidate_index:02d}/{len(candidates):02d} | "
                f"score {evaluation.score:+.6f} | "
                f"forward {evaluation.forward_displacement:+.3f} m | "
                f"speed {speed:+.3f} m/s | "
                f"sideways {evaluation.sideways_displacement:+.3f} m | "
                f"fell {evaluation.fell}"
            )

            if (
                generation_best_evaluation is None
                or evaluation.score > generation_best_evaluation.score
            ):
                generation_best_candidate = candidate
                generation_best_evaluation = evaluation

        strategy.tell(candidates, losses)

        if (
            generation_best_candidate is not None
            and generation_best_evaluation is not None
            and generation_best_evaluation.score > best_evaluation.score
        ):
            best_candidate = np.asarray(
                generation_best_candidate,
                dtype=float,
            ).copy()
            best_evaluation = generation_best_evaluation

            gait.save_best_result(
                output_directory=output_directory,
                generation=generation,
                candidate=best_candidate,
                parameters=gait.decode_candidate(best_candidate),
                evaluation=best_evaluation,
            )

        history.append(
            {
                "generation": generation,
                "best_score": best_evaluation.score,
                "best_forward": best_evaluation.forward_displacement,
                "best_sideways": best_evaluation.sideways_displacement,
                "best_forward_speed": average_forward_speed(
                    best_evaluation
                ),
            }
        )
        write_history(output_directory, history)

        print(
            f"Generation {generation:03d} complete | "
            f"overall best score {best_evaluation.score:+.6f} | "
            "best speed "
            f"{average_forward_speed(best_evaluation):.3f} m/s"
        )

    best_parameters = gait.decode_candidate(best_candidate)

    gait.print_evaluation(
        "Speed evolution finished: best gait",
        best_parameters,
        best_evaluation,
    )
    print(
        "Average forward speed: "
        f"{average_forward_speed(best_evaluation):.3f} m/s"
    )
    print(
        "Estimated time for 3 metres: "
        f"{3.0 / average_forward_speed(best_evaluation):.1f} seconds"
        if average_forward_speed(best_evaluation) > 0.0
        else "Estimated time for 3 metres: unavailable"
    )
    print(
        "\nSaved best speed parameters to: "
        f"{output_directory / 'best_tripod_gait.json'}"
    )


def parse_arguments() -> argparse.Namespace:
    """Parse command-line options."""

    parser = argparse.ArgumentParser(
        description=(
            "Refine the validated six-legged tripod gait for greater speed."
        )
    )
    parser.add_argument(
        "--initial-gait",
        type=Path,
        default=DEFAULT_INITIAL_GAIT,
        help=(
            "Validated best_tripod_gait.json used to initialize CMA-ES."
        ),
    )
    parser.add_argument(
        "--generations",
        type=int,
        default=40,
        help="Number of CMA-ES generations (default: 40).",
    )
    parser.add_argument(
        "--population",
        type=int,
        default=12,
        help="Candidates per generation (default: 12).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=84,
        help="CMA-ES random seed (default: 84).",
    )
    parser.add_argument(
        "--sigma",
        type=float,
        default=0.12,
        help="Initial normalized search radius (default: 0.12).",
    )
    parser.add_argument(
        "--walk-duration",
        type=float,
        default=30.0,
        help="Simulated walking seconds per candidate (default: 30).",
    )
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=DEFAULT_OUTPUT_DIRECTORY,
        help="Directory for speed-evolution checkpoints and history.",
    )

    arguments = parser.parse_args()

    if arguments.generations < 1:
        parser.error("--generations must be at least 1.")
    if arguments.population < 2:
        parser.error("--population must be at least 2.")
    if arguments.sigma <= 0.0:
        parser.error("--sigma must be positive.")
    if arguments.walk_duration <= 0.0:
        parser.error("--walk-duration must be positive.")

    return arguments


def main() -> None:
    """Evaluate the seed gait and refine it for speed."""

    arguments = parse_arguments()
    configure_speed_search_ranges()

    initial_path = arguments.initial_gait.resolve()
    initial_parameters = load_initial_parameters(initial_path)
    initial_candidate = encode_parameters(initial_parameters)

    mujoco.set_mjcb_control(None)
    model = gait.create_model()

    print(f"Loaded validated gait from: {initial_path}")
    print("Evaluating the validated gait with the speed-search ranges...")

    initial_evaluation = gait.evaluate_candidate(
        model,
        initial_candidate,
        arguments.walk_duration,
    )
    gait.print_evaluation(
        "Speed-search starting gait",
        initial_parameters,
        initial_evaluation,
    )
    print(
        "Average forward speed: "
        f"{average_forward_speed(initial_evaluation):.3f} m/s"
    )

    print(
        "\nStarting speed-focused CMA-ES with "
        f"{arguments.population} candidates for "
        f"{arguments.generations} generations."
    )
    print(f"Results will be saved in: {arguments.output_directory.resolve()}")

    run_speed_evolution(
        model=model,
        initial_candidate=initial_candidate,
        initial_evaluation=initial_evaluation,
        generations=arguments.generations,
        population_size=arguments.population,
        seed=arguments.seed,
        sigma=arguments.sigma,
        walk_duration=arguments.walk_duration,
        output_directory=arguments.output_directory.resolve(),
    )


if __name__ == "__main__":
    main()

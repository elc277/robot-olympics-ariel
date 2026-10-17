"""Directly evolve the protected spider controller for a three-metre race.

This is the long-run optimizer for the final Robot Olympics objective. It
starts from the collision-free timed-hybrid champion and jointly evolves:

* gait frequency;
* front, middle, and rear stride;
* front, middle, and rear lift;
* four gait-timing boundaries;
* front and rear resting angles;
* all twelve fixed NA-CPG residual gains.

Candidates race toward exactly three metres and stop as soon as they finish.
Finishers are ranked by completion time. Non-finishers receive a dense forward
progress signal so that the initial slow controller can improve. Falling,
self-collision, excessive turning, sideways drift, stalling, and infeasible
joint targets receive hard pressure and can never become champions.

The time curriculum is deliberately gradual:
75, 65, 55, 45, 38, 32, 27, 23, 20, 18, 16, and 15 seconds.
Each limit is attempted several times. The next limit is entered only after a
safe controller completes three metres inside the current one.

Place this file beside the existing Robot Olympics evolution scripts.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import shutil
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np

import evolve_hybrid_gait_timing as timed
import evolve_hybrid_tripod_cpg as hybrid
import evolve_speed_bridge_curriculum as bridge
import sweep_timed_hybrid_front_stride as checkpoint_common


SCRIPT_DIRECTORY = Path(__file__).resolve().parent
DEFAULT_INITIAL_CHECKPOINT = (
    SCRIPT_DIRECTORY
    / "collision_repair_results"
    / "best_timed_hybrid_cpg.json"
)
DEFAULT_OUTPUT_DIRECTORY = SCRIPT_DIRECTORY / "three_metre_race_results_v2"

TARGET_DISTANCE = 3.0
DEFAULT_TIME_LIMITS = (
    75.0,
    65.0,
    55.0,
    50.0,
    45.0,
    38.0,
    32.0,
    27.0,
    23.0,
    20.0,
    18.0,
    16.0,
    15.0,
)
DEFAULT_PROGRESS_WINDOW = 5.0

DEFAULT_GENERATIONS_PER_ATTEMPT = 20
DEFAULT_POPULATION = 24
DEFAULT_ATTEMPTS_PER_LIMIT = 3
DEFAULT_SIGMA = 0.08
DEFAULT_SEED = 7319

DEFAULT_MAXIMUM_HEADING_DEGREES = 15.0
DEFAULT_MAXIMUM_SIDEWAYS_DISPLACEMENT = 0.30
DEFAULT_MAXIMUM_STALLED_FRACTION = 0.25
COLLISION_EPSILON = 1e-12

MINIMUM_FREQUENCY = 0.20
MAXIMUM_FREQUENCY = 0.75
FRONT_BASE_RANGE = (0.15, 0.80)
REAR_BASE_RANGE = (0.05, 0.75)
MAXIMUM_ABSOLUTE_SWING_TARGET = math.pi / 2 - 1e-3

# 7 gait scales + 4 timings + 2 base angles + 12 residual gains.
SEARCH_PARAMETER_COUNT = 25


def parse_time_limits(text: str) -> tuple[float, ...]:
    """Parse a strictly decreasing comma-separated time curriculum."""

    try:
        values = tuple(float(item.strip()) for item in text.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "Time limits must be comma-separated numbers."
        ) from error

    if not values or any(
        not math.isfinite(value) or value <= 0.0 for value in values
    ):
        raise argparse.ArgumentTypeError(
            "Every time limit must be finite and positive."
        )
    if any(later >= earlier for earlier, later in zip(values, values[1:])):
        raise argparse.ArgumentTypeError(
            "Time limits must be strictly decreasing."
        )
    return values


def load_json(path: Path, description: str) -> dict[str, Any]:
    """Load one required JSON object."""

    return checkpoint_common.load_json(path, description)


def write_json(path: Path, payload: Any) -> None:
    """Write formatted JSON, creating the parent directory."""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def normalize(value: float, limits: tuple[float, float]) -> float:
    """Encode a physical scalar into normalized search space."""

    lower, upper = limits
    return float(np.clip((value - lower) / (upper - lower), 0.0, 1.0))


def scale(value: float, limits: tuple[float, float]) -> float:
    """Decode a normalized scalar into physical space."""

    lower, upper = limits
    clipped = float(np.clip(value, 0.0, 1.0))
    return lower + clipped * (upper - lower)


def initial_candidate(
    checkpoint: dict[str, Any],
    baseline: hybrid.gait.GaitParameters,
) -> np.ndarray:
    """Encode the complete protected champion as the race-search centre."""

    curriculum_candidate, residual_gains = bridge.load_initial_state(
        checkpoint
    )
    phase_values = checkpoint.get("scaled_phase_parameters")
    if not isinstance(phase_values, dict):
        raise SystemExit(
            "The initial checkpoint has no scaled_phase_parameters object."
        )

    try:
        front_base = float(phase_values["front_base_angle"])
        rear_base = float(phase_values["rear_base_angle"])
    except (KeyError, TypeError, ValueError) as error:
        raise SystemExit(f"Invalid saved base angles: {error}") from error

    encoded_residuals = np.asarray(
        [
            normalize(gain, bridge.RESIDUAL_GAIN_RANGE)
            for gain in residual_gains
        ],
        dtype=float,
    )
    result = np.concatenate(
        [
            curriculum_candidate,
            np.asarray(
                [
                    normalize(front_base, FRONT_BASE_RANGE),
                    normalize(rear_base, REAR_BASE_RANGE),
                ]
            ),
            encoded_residuals,
        ]
    )
    if result.shape != (SEARCH_PARAMETER_COUNT,):
        raise SystemExit(
            f"Expected {SEARCH_PARAMETER_COUNT} race-search parameters."
        )

    # Verify that decoding the frequency still reproduces the checkpoint.
    _, phase, _ = physical_values(result, baseline)
    saved_frequency = float(phase_values["frequency"])
    if not math.isclose(
        phase.frequency,
        saved_frequency,
        rel_tol=0.0,
        abs_tol=1e-10,
    ):
        raise SystemExit("The initial race candidate changed the frequency.")
    return result


def split_candidate(
    candidate: np.ndarray | list[float],
) -> tuple[np.ndarray, tuple[float, ...], float, float]:
    """Split one race vector into timed-hybrid parameter groups."""

    values = np.asarray(candidate, dtype=float)
    if values.shape != (SEARCH_PARAMETER_COUNT,):
        raise ValueError(
            f"Expected {SEARCH_PARAMETER_COUNT} parameters, received "
            f"{values.size}."
        )

    curriculum = values[:11].copy()
    front_base = scale(values[11], FRONT_BASE_RANGE)
    rear_base = scale(values[12], REAR_BASE_RANGE)
    residual_gains = tuple(
        scale(value, bridge.RESIDUAL_GAIN_RANGE)
        for value in values[13:25]
    )
    return curriculum, residual_gains, front_base, rear_base


def physical_values(
    candidate: np.ndarray | list[float],
    baseline: hybrid.gait.GaitParameters,
) -> tuple[
    hybrid.HybridParameters,
    hybrid.gait.GaitParameters,
    timed.TimingParameters,
]:
    """Decode one race-search vector into physical controller values."""

    curriculum, residuals, front_base, rear_base = split_candidate(candidate)
    hybrid_parameters, phase_parameters, timing_parameters = (
        bridge.physical_values(curriculum, residuals, baseline)
    )
    phase_parameters = replace(
        phase_parameters,
        front_base_angle=front_base,
        rear_base_angle=rear_base,
    )
    return hybrid_parameters, phase_parameters, timing_parameters


def joint_limit_excess(
    candidate: np.ndarray | list[float],
    baseline: hybrid.gait.GaitParameters,
) -> float:
    """Return total requested swing motion beyond physical hinge limits."""

    _, phase, _ = physical_values(candidate, baseline)
    return sum(
        (
            max(
                0.0,
                abs(phase.front_base_angle)
                + phase.front_stride
                - MAXIMUM_ABSOLUTE_SWING_TARGET,
            ),
            max(
                0.0,
                phase.middle_stride - MAXIMUM_ABSOLUTE_SWING_TARGET,
            ),
            max(
                0.0,
                abs(phase.rear_base_angle)
                + phase.rear_stride
                - MAXIMUM_ABSOLUTE_SWING_TARGET,
            ),
        )
    )


def search_bounds(
    baseline: hybrid.gait.GaitParameters,
) -> tuple[np.ndarray, np.ndarray]:
    """Build global normalized bounds with a practical frequency range."""

    lower = np.zeros(SEARCH_PARAMETER_COUNT, dtype=float)
    upper = np.ones(SEARCH_PARAMETER_COUNT, dtype=float)

    frequency_scale_limits = (
        MINIMUM_FREQUENCY / baseline.frequency,
        MAXIMUM_FREQUENCY / baseline.frequency,
    )
    lower[0] = normalize(
        frequency_scale_limits[0],
        bridge.FREQUENCY_SCALE_RANGE,
    )
    upper[0] = normalize(
        frequency_scale_limits[1],
        bridge.FREQUENCY_SCALE_RANGE,
    )

    # The candidate-specific joint-limit penalty handles the coupling between
    # stride and the two newly evolved base angles. These loose upper bounds
    # still prevent meaningless middle-leg commands.
    upper[1] = normalize(
        min(
            bridge.STRIDE_SCALE_RANGE[1],
            MAXIMUM_ABSOLUTE_SWING_TARGET / baseline.front_stride,
        ),
        bridge.STRIDE_SCALE_RANGE,
    )
    upper[2] = normalize(
        min(
            bridge.STRIDE_SCALE_RANGE[1],
            MAXIMUM_ABSOLUTE_SWING_TARGET / baseline.middle_stride,
        ),
        bridge.STRIDE_SCALE_RANGE,
    )
    upper[3] = normalize(
        min(
            bridge.STRIDE_SCALE_RANGE[1],
            MAXIMUM_ABSOLUTE_SWING_TARGET / baseline.rear_stride,
        ),
        bridge.STRIDE_SCALE_RANGE,
    )
    return lower, upper


def evaluate(
    model: hybrid.mujoco.MjModel,
    candidate: np.ndarray,
    baseline: hybrid.gait.GaitParameters,
    cpg_parameters: np.ndarray,
    cpg_seed: int,
    time_limit: float,
    progress_window: float,
) -> hybrid.HybridEvaluation:
    """Run one headless three-metre race."""

    curriculum, residuals, front_base, rear_base = split_candidate(candidate)

    def candidate_scaler(
        baseline_parameters: hybrid.gait.GaitParameters,
        hybrid_parameters: hybrid.HybridParameters,
    ) -> hybrid.gait.GaitParameters:
        phase = bridge.expanded_scaled_phase_parameters(
            baseline_parameters,
            hybrid_parameters,
        )
        return replace(
            phase,
            front_base_angle=front_base,
            rear_base_angle=rear_base,
        )

    original_scaler = hybrid.scaled_phase_parameters
    hybrid.scaled_phase_parameters = candidate_scaler
    try:
        return timed.evaluate_timing(
            model,
            bridge.timing_candidate(curriculum),
            bridge.controller_candidate(curriculum, residuals),
            baseline,
            cpg_parameters,
            cpg_seed,
            TARGET_DISTANCE,
            time_limit,
            progress_window,
        )
    finally:
        hybrid.scaled_phase_parameters = original_scaler


def is_safe(
    evaluation: hybrid.HybridEvaluation,
    limit_excess: float,
    maximum_heading_radians: float,
    maximum_sideways_displacement: float,
    maximum_stalled_fraction: float,
) -> bool:
    """Apply strict race-controller safety and feasibility requirements."""

    return (
        not evaluation.fell
        and evaluation.forward_displacement > 0.0
        and abs(evaluation.heading_change_radians)
        <= maximum_heading_radians
        and abs(evaluation.sideways_displacement)
        <= maximum_sideways_displacement
        and evaluation.self_collision_fraction <= COLLISION_EPSILON
        and evaluation.stalled_window_fraction
        <= maximum_stalled_fraction
        and limit_excess <= 1e-12
    )


def race_score(
    evaluation: hybrid.HybridEvaluation,
    limit_excess: float,
    time_limit: float,
    maximum_heading_radians: float,
    maximum_sideways_displacement: float,
    maximum_stalled_fraction: float,
) -> float:
    """Rank finishers by time and guide non-finishers using race progress."""

    progress_ratio = float(
        np.clip(evaluation.forward_displacement / TARGET_DISTANCE, -1.0, 1.0)
    )
    speed = hybrid.average_speed(evaluation)
    strictly_safe = is_safe(
        evaluation,
        limit_excess,
        maximum_heading_radians,
        maximum_sideways_displacement,
        maximum_stalled_fraction,
    )

    if (
        strictly_safe
        and evaluation.reached_target
        and evaluation.completion_time is not None
    ):
        # Every safe finisher outranks every non-finisher. Among finishers,
        # each second saved is directly rewarded.
        score = 1000.0 + 10.0 * (
            time_limit - evaluation.completion_time
        )
    else:
        score = 100.0 * progress_ratio + 10.0 * speed

    # Dense safety pressure helps CMA-ES move back toward a viable gait, while
    # strict champion selection below prevents any unsafe promotion.
    if evaluation.fell:
        score -= 1000.0
    if evaluation.self_collision_fraction > COLLISION_EPSILON:
        score -= 500.0 + 500.0 * evaluation.self_collision_fraction

    heading_excess = max(
        0.0,
        abs(evaluation.heading_change_radians) - maximum_heading_radians,
    )
    sideways_excess = max(
        0.0,
        abs(evaluation.sideways_displacement)
        - maximum_sideways_displacement,
    )
    stall_excess = max(
        0.0,
        evaluation.stalled_window_fraction - maximum_stalled_fraction,
    )
    score -= 100.0 * heading_excess
    score -= 250.0 * sideways_excess
    score -= 100.0 * stall_excess
    score -= 1000.0 * limit_excess
    return float(score)


def better_race_result(
    candidate: hybrid.HybridEvaluation,
    incumbent: hybrid.HybridEvaluation | None,
) -> bool:
    """Return whether a safe candidate is better for the race."""

    if incumbent is None:
        return True
    if candidate.reached_target != incumbent.reached_target:
        return candidate.reached_target
    if candidate.reached_target:
        assert candidate.completion_time is not None
        assert incumbent.completion_time is not None
        return candidate.completion_time < incumbent.completion_time
    if not math.isclose(
        candidate.forward_displacement,
        incumbent.forward_displacement,
        rel_tol=0.0,
        abs_tol=1e-9,
    ):
        return (
            candidate.forward_displacement
            > incumbent.forward_displacement
        )
    return hybrid.average_speed(candidate) > hybrid.average_speed(incumbent)


def checkpoint_payload(
    candidate: np.ndarray,
    evaluation: hybrid.HybridEvaluation,
    baseline: hybrid.gait.GaitParameters,
    cpg_parameters: np.ndarray,
    cpg_seed: int,
    parent_checkpoint: Path,
    stage_index: int,
    attempt: int,
    generation: int,
    time_limit: float,
    progress_window: float,
) -> dict[str, Any]:
    """Create a complete checkpoint compatible with the existing replay."""

    hybrid_parameters, phase_parameters, timing_parameters = physical_values(
        candidate,
        baseline,
    )
    curriculum, residuals, _, _ = split_candidate(candidate)
    cycle_seconds = 1.0 / phase_parameters.frequency
    phase_seconds = {
        name: duration * cycle_seconds
        for name, duration in timing_parameters.phase_durations.items()
    }
    fixed_values = asdict(hybrid_parameters)
    fixed_values["residual_gains"] = list(residuals)

    return {
        "controller_type": "ThreeMetreRaceTimedHybrid",
        "generation": generation,
        "race_stage_index": stage_index,
        "race_attempt": attempt,
        "parent_timed_checkpoint": str(parent_checkpoint),
        "target_distance": TARGET_DISTANCE,
        "max_evaluation_time": time_limit,
        "progress_window": progress_window,
        "normalized_race_candidate": [
            float(value) for value in candidate
        ],
        "normalized_curriculum_candidate": [
            float(value) for value in curriculum
        ],
        "normalized_timing_candidate": [
            float(value) for value in bridge.timing_candidate(curriculum)
        ],
        "timing_parameters": asdict(timing_parameters),
        "phase_durations_fraction": timing_parameters.phase_durations,
        "phase_durations_seconds": phase_seconds,
        "fixed_hybrid_parameters": fixed_values,
        "hybrid_parameters": fixed_values,
        "scaled_phase_parameters": asdict(phase_parameters),
        "baseline_phase_parameters": asdict(baseline),
        "cpg_seed": cpg_seed,
        "cpg_dt": hybrid.na_cpg.CPG_DT,
        "fixed_na_cpg_parameters": [
            float(value) for value in cpg_parameters
        ],
        "evaluation": asdict(evaluation),
        "average_forward_speed": hybrid.average_speed(evaluation),
        "heading_change_degrees": math.degrees(
            evaluation.heading_change_radians
        ),
        "maximum_tilt_degrees": math.degrees(
            evaluation.maximum_tilt_radians
        ),
        "completion_time": evaluation.completion_time,
        "optimization_stage": "direct_three_metre_race",
    }


def save_champion(
    output_directory: Path,
    candidate: np.ndarray,
    evaluation: hybrid.HybridEvaluation,
    baseline: hybrid.gait.GaitParameters,
    cpg_parameters: np.ndarray,
    cpg_seed: int,
    parent_checkpoint: Path,
    stage_index: int,
    attempt: int,
    generation: int,
    time_limit: float,
    progress_window: float,
) -> None:
    """Save the current race champion and a resumable state file."""

    payload = checkpoint_payload(
        candidate,
        evaluation,
        baseline,
        cpg_parameters,
        cpg_seed,
        parent_checkpoint,
        stage_index,
        attempt,
        generation,
        time_limit,
        progress_window,
    )
    write_json(output_directory / "best_race_controller.json", payload)
    write_json(
        output_directory / "race_state.json",
        {
            "stage_index": stage_index,
            "normalized_race_candidate": [
                float(value) for value in candidate
            ],
            "last_attempt": attempt,
            "last_generation": generation,
            "last_time_limit": time_limit,
            "completed": False,
        },
    )


def print_evaluation(
    label: str,
    candidate: np.ndarray,
    evaluation: hybrid.HybridEvaluation,
    baseline: hybrid.gait.GaitParameters,
) -> None:
    """Print one detailed race result."""

    _, phase, timing_parameters = physical_values(candidate, baseline)
    print(f"\n{label}")
    print(f"Frequency: {phase.frequency:.6f} Hz")
    print(f"Forward: {evaluation.forward_displacement:.3f} m")
    print(f"Speed: {hybrid.average_speed(evaluation):.4f} m/s")
    print(f"Sideways: {evaluation.sideways_displacement:.3f} m")
    print(
        "Heading change: "
        f"{math.degrees(evaluation.heading_change_radians):.2f} degrees"
    )
    print(
        "Self-collision fraction: "
        f"{evaluation.self_collision_fraction:.4f}"
    )
    print(
        "Stalled-window fraction: "
        f"{evaluation.stalled_window_fraction:.3f}"
    )
    print(f"Reached 3 metres: {evaluation.reached_target}")
    if evaluation.completion_time is not None:
        print(f"Completion time: {evaluation.completion_time:.3f} s")
    print(f"Fell: {evaluation.fell}")
    print(f"Timing boundaries: {asdict(timing_parameters)}")


def parse_arguments() -> argparse.Namespace:
    """Parse long-run race evolution options."""

    parser = argparse.ArgumentParser(
        description=(
            "Evolve the protected timed-hybrid spider controller directly "
            "for safe three-metre completion time."
        )
    )
    parser.add_argument(
        "--initial-checkpoint",
        type=Path,
        default=DEFAULT_INITIAL_CHECKPOINT,
    )
    parser.add_argument(
        "--time-limits",
        type=parse_time_limits,
        default=DEFAULT_TIME_LIMITS,
        help=(
            "Strictly decreasing comma-separated race limits. Default: "
            "75,65,55,45,38,32,27,23,20,18,16,15"
        ),
    )
    parser.add_argument(
        "--generations-per-attempt",
        type=int,
        default=DEFAULT_GENERATIONS_PER_ATTEMPT,
    )
    parser.add_argument(
        "--population",
        type=int,
        default=DEFAULT_POPULATION,
    )
    parser.add_argument(
        "--attempts-per-limit",
        type=int,
        default=DEFAULT_ATTEMPTS_PER_LIMIT,
    )
    parser.add_argument("--sigma", type=float, default=DEFAULT_SIGMA)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--progress-window",
        type=float,
        default=DEFAULT_PROGRESS_WINDOW,
    )
    parser.add_argument(
        "--maximum-heading-degrees",
        type=float,
        default=DEFAULT_MAXIMUM_HEADING_DEGREES,
    )
    parser.add_argument(
        "--maximum-sideways-displacement",
        type=float,
        default=DEFAULT_MAXIMUM_SIDEWAYS_DISPLACEMENT,
    )
    parser.add_argument(
        "--maximum-stalled-fraction",
        type=float,
        default=DEFAULT_MAXIMUM_STALLED_FRACTION,
    )
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=DEFAULT_OUTPUT_DIRECTORY,
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Resume from race_state.json. CMA covariance restarts around "
            "the saved champion, but completed progress is preserved."
        ),
    )
    parser.add_argument(
        "--baseline-only",
        action="store_true",
        help="Evaluate the protected controller at the first time limit only.",
    )
    arguments = parser.parse_args()

    if arguments.generations_per_attempt < 1:
        parser.error("--generations-per-attempt must be positive.")
    if arguments.population < 4:
        parser.error("--population must be at least 4.")
    if arguments.attempts_per_limit < 1:
        parser.error("--attempts-per-limit must be positive.")
    if arguments.sigma <= 0.0:
        parser.error("--sigma must be positive.")
    if arguments.progress_window <= 0.0:
        parser.error("--progress-window must be positive.")
    if arguments.progress_window > min(arguments.time_limits):
        parser.error(
            "--progress-window cannot exceed the shortest time limit."
        )
    if arguments.maximum_heading_degrees <= 0.0:
        parser.error("--maximum-heading-degrees must be positive.")
    if arguments.maximum_sideways_displacement <= 0.0:
        parser.error("--maximum-sideways-displacement must be positive.")
    if not 0.0 <= arguments.maximum_stalled_fraction <= 1.0:
        parser.error("--maximum-stalled-fraction must be between 0 and 1.")
    return arguments


def main() -> None:
    """Run the gradual three-metre race curriculum."""

    arguments = parse_arguments()
    checkpoint_path = arguments.initial_checkpoint.resolve()
    output_directory = arguments.output_directory.resolve()
    state_path = output_directory / "race_state.json"
    summary_path = output_directory / "race_summary.json"

    if arguments.resume:
        if not state_path.exists():
            raise SystemExit(
                f"Cannot resume because this file is missing:\n  {state_path}"
            )
    else:
        if state_path.exists() or summary_path.exists():
            raise SystemExit(
                "The output directory already contains a race run. Use "
                "--resume or select a new --output-directory."
            )
        output_directory.mkdir(parents=True, exist_ok=True)

    try:
        cma = importlib.import_module("cma")
    except ModuleNotFoundError as error:
        raise SystemExit("Install CMA-ES with: uv add cma") from error

    bridge.configure_evaluator()
    checkpoint = load_json(
        checkpoint_path,
        "protected timed-hybrid checkpoint",
    )

    baseline_values = checkpoint.get("baseline_phase_parameters")
    if not isinstance(baseline_values, dict):
        raise SystemExit(
            "The checkpoint has no baseline_phase_parameters object."
        )
    try:
        baseline = hybrid.gait.GaitParameters(**baseline_values)
    except (TypeError, ValueError) as error:
        raise SystemExit(f"Invalid baseline parameters: {error}") from error

    cpg_parameters = np.asarray(
        checkpoint.get("fixed_na_cpg_parameters", []),
        dtype=float,
    )
    if (
        cpg_parameters.shape != (60,)
        or not np.all(np.isfinite(cpg_parameters))
    ):
        raise SystemExit(
            "The checkpoint must contain 60 finite NA-CPG parameters."
        )
    cpg_seed = int(checkpoint.get("cpg_seed", 42))
    if checkpoint.get("cpg_dt") is not None:
        hybrid.na_cpg.CPG_DT = float(checkpoint["cpg_dt"])

    model = hybrid.gait.create_model()
    if model.nu != 12:
        raise SystemExit(f"Expected 12 actuators, found {model.nu}.")

    lower_bounds, upper_bounds = search_bounds(baseline)
    maximum_heading_radians = math.radians(
        arguments.maximum_heading_degrees
    )

    if arguments.resume:
        state = load_json(state_path, "race resume state")
        champion = np.asarray(
            state.get("normalized_race_candidate", []),
            dtype=float,
        )
        if champion.shape != (SEARCH_PARAMETER_COUNT,):
            raise SystemExit("The resume state has an invalid champion.")
        stage_index = int(state.get("stage_index", 0))
        if not 0 <= stage_index <= len(arguments.time_limits):
            raise SystemExit(
                "The resume state contains a stage index outside this "
                "time curriculum. Resume with the same --time-limits."
            )
        print(f"Resuming race evolution from stage index {stage_index}.")
    else:
        champion = initial_candidate(checkpoint, baseline)
        stage_index = 0
        shutil.copy2(
            checkpoint_path,
            output_directory / "protected_initial_controller.json",
        )

    champion = np.clip(champion, lower_bounds, upper_bounds)
    history_path = output_directory / "race_history.json"
    if arguments.resume and history_path.exists():
        history_payload = load_json(history_path, "race history")
        history = history_payload if isinstance(history_payload, list) else []
    else:
        history: list[dict[str, Any]] = []

    print(f"Loaded protected controller from: {checkpoint_path}")
    print(f"Search parameters: {SEARCH_PARAMETER_COUNT}")
    print(f"Target distance: {TARGET_DISTANCE:.1f} m")
    print(
        "Time curriculum: "
        + ", ".join(f"{value:g}" for value in arguments.time_limits)
        + " seconds"
    )
    print(
        f"CMA-ES: {arguments.population} candidates, "
        f"{arguments.generations_per_attempt} generations per attempt, "
        f"up to {arguments.attempts_per_limit} attempts per time limit."
    )
    print("Winner must be collision-free and directionally safe.")
    print("This experiment is headless; no replay window will be opened.")

    # A resumed run must validate its saved champion at the stage it will
    # actually continue, rather than unnecessarily retesting it at 75 seconds.
    startup_limit_index = min(
        stage_index,
        len(arguments.time_limits) - 1,
    )
    startup_limit = arguments.time_limits[startup_limit_index]
    baseline_evaluation = evaluate(
        model,
        champion,
        baseline,
        cpg_parameters,
        cpg_seed,
        startup_limit,
        arguments.progress_window,
    )
    baseline_excess = joint_limit_excess(champion, baseline)
    baseline_safe = is_safe(
        baseline_evaluation,
        baseline_excess,
        maximum_heading_radians,
        arguments.maximum_sideways_displacement,
        arguments.maximum_stalled_fraction,
    )
    print_evaluation(
        (
            "Resumed race champion"
            if arguments.resume
            else "Protected race baseline"
        ),
        champion,
        baseline_evaluation,
        baseline,
    )
    if baseline_safe:
        save_champion(
            output_directory,
            champion,
            baseline_evaluation,
            baseline,
            cpg_parameters,
            cpg_seed,
            checkpoint_path,
            stage_index,
            0,
            0,
            startup_limit,
            arguments.progress_window,
        )
    else:
        print(
            "The starting controller is not strictly race-safe over this "
            "long horizon. It will be used only as the CMA-ES search seed; "
            "it cannot be saved or promoted as a race champion."
        )
    if arguments.baseline_only:
        print("\nBaseline-only evaluation finished.")
        return

    stop_reason = "time_curriculum_completed"
    final_evaluation = baseline_evaluation

    while stage_index < len(arguments.time_limits):
        time_limit = arguments.time_limits[stage_index]
        print(
            f"\n===== Race stage {stage_index + 1:02d}/"
            f"{len(arguments.time_limits):02d}: "
            f"{time_limit:.1f}-second limit ====="
        )

        incumbent_evaluation = evaluate(
            model,
            champion,
            baseline,
            cpg_parameters,
            cpg_seed,
            time_limit,
            arguments.progress_window,
        )
        incumbent_excess = joint_limit_excess(champion, baseline)
        incumbent_safe = is_safe(
            incumbent_evaluation,
            incumbent_excess,
            maximum_heading_radians,
            arguments.maximum_sideways_displacement,
            arguments.maximum_stalled_fraction,
        )
        stage_best_candidate = champion.copy()
        stage_best_evaluation = incumbent_evaluation
        stage_best_is_safe = incumbent_safe
        stage_finished = False

        for attempt in range(1, arguments.attempts_per_limit + 1):
            attempt_seed = (
                arguments.seed
                + 10000 * stage_index
                + 100 * attempt
            )
            strategy = cma.CMAEvolutionStrategy(
                stage_best_candidate.tolist(),
                arguments.sigma,
                {
                    "bounds": [
                        lower_bounds.tolist(),
                        upper_bounds.tolist(),
                    ],
                    "popsize": arguments.population,
                    "seed": attempt_seed,
                    "verbose": -9,
                },
            )
            print(
                f"Stage {stage_index + 1:02d}, attempt {attempt}: "
                f"optimizing at {time_limit:.1f} seconds"
            )

            for generation in range(
                1,
                arguments.generations_per_attempt + 1,
            ):
                asked = strategy.ask()
                candidates = [
                    np.clip(
                        np.asarray(item, dtype=float),
                        lower_bounds,
                        upper_bounds,
                    )
                    for item in asked
                ]
                if generation == 1:
                    candidates[0] = stage_best_candidate.copy()

                losses: list[float] = []
                generation_safe = 0
                generation_finishers = 0

                for candidate_index, candidate in enumerate(
                    candidates,
                    start=1,
                ):
                    evaluation = evaluate(
                        model,
                        candidate,
                        baseline,
                        cpg_parameters,
                        cpg_seed,
                        time_limit,
                        arguments.progress_window,
                    )
                    limit_excess = joint_limit_excess(candidate, baseline)
                    safe = is_safe(
                        evaluation,
                        limit_excess,
                        maximum_heading_radians,
                        arguments.maximum_sideways_displacement,
                        arguments.maximum_stalled_fraction,
                    )
                    score = race_score(
                        evaluation,
                        limit_excess,
                        time_limit,
                        maximum_heading_radians,
                        arguments.maximum_sideways_displacement,
                        arguments.maximum_stalled_fraction,
                    )
                    losses.append(-score if math.isfinite(score) else 1e9)

                    if safe:
                        generation_safe += 1
                    if safe and evaluation.reached_target:
                        generation_finishers += 1

                    if safe and (
                        not stage_best_is_safe
                        or better_race_result(
                            evaluation,
                            stage_best_evaluation,
                        )
                    ):
                        stage_best_candidate = candidate.copy()
                        stage_best_evaluation = evaluation
                        stage_best_is_safe = True
                        save_champion(
                            output_directory,
                            stage_best_candidate,
                            stage_best_evaluation,
                            baseline,
                            cpg_parameters,
                            cpg_seed,
                            checkpoint_path,
                            stage_index,
                            attempt,
                            generation,
                            time_limit,
                            arguments.progress_window,
                        )

                    _, phase, _ = physical_values(candidate, baseline)
                    completion_text = (
                        f"{evaluation.completion_time:.2f}s"
                        if evaluation.completion_time is not None
                        else "--"
                    )
                    print(
                        f"Stage {stage_index + 1:02d} | "
                        f"attempt {attempt} | "
                        f"generation {generation:03d} | "
                        f"candidate {candidate_index:02d}/"
                        f"{arguments.population:02d} | "
                        f"f {phase.frequency:.3f} Hz | "
                        f"forward "
                        f"{evaluation.forward_displacement:+.3f} m | "
                        f"speed {hybrid.average_speed(evaluation):+.4f} m/s | "
                        f"finish {completion_text} | "
                        f"collision "
                        f"{evaluation.self_collision_fraction:.3f} | "
                        f"safe {safe} | fell {evaluation.fell}"
                    )

                strategy.tell(candidates, losses)

                history.append(
                    {
                        "stage_index": stage_index,
                        "time_limit": time_limit,
                        "attempt": attempt,
                        "generation": generation,
                        "safe_candidates": generation_safe,
                        "safe_finishers": generation_finishers,
                        "stage_best_forward": (
                            stage_best_evaluation.forward_displacement
                        ),
                        "stage_best_speed": hybrid.average_speed(
                            stage_best_evaluation
                        ),
                        "stage_best_reached_target": (
                            stage_best_evaluation.reached_target
                        ),
                        "stage_best_completion_time": (
                            stage_best_evaluation.completion_time
                        ),
                    }
                )
                write_json(history_path, history)
                if stage_best_is_safe:
                    save_champion(
                        output_directory,
                        stage_best_candidate,
                        stage_best_evaluation,
                        baseline,
                        cpg_parameters,
                        cpg_seed,
                        checkpoint_path,
                        stage_index,
                        attempt,
                        generation,
                        time_limit,
                        arguments.progress_window,
                    )

                best_completion = stage_best_evaluation.completion_time
                print(
                    f"Stage {stage_index + 1:02d} | attempt {attempt} | "
                    f"generation {generation:03d} complete | "
                    f"best forward "
                    f"{stage_best_evaluation.forward_displacement:.3f} m | "
                    f"best speed "
                    f"{hybrid.average_speed(stage_best_evaluation):.4f} m/s | "
                    f"best completion "
                    f"{best_completion if best_completion is not None else '--'}"
                )

            champion = stage_best_candidate.copy()
            incumbent_evaluation = stage_best_evaluation
            if stage_best_is_safe and stage_best_evaluation.reached_target:
                stage_finished = True
                break

        final_evaluation = stage_best_evaluation
        if not stage_finished:
            stop_reason = "no_safe_finisher_at_current_time_limit"
            champion = stage_best_candidate.copy()
            if stage_best_is_safe:
                save_champion(
                    output_directory,
                    champion,
                    final_evaluation,
                    baseline,
                    cpg_parameters,
                    cpg_seed,
                    checkpoint_path,
                    stage_index,
                    arguments.attempts_per_limit,
                    arguments.generations_per_attempt,
                    time_limit,
                    arguments.progress_window,
                )
            break

        champion = stage_best_candidate.copy()
        print_evaluation(
            f"Accepted champion for {time_limit:.1f} seconds",
            champion,
            stage_best_evaluation,
            baseline,
        )
        stage_index += 1
        write_json(
            state_path,
            {
                "stage_index": stage_index,
                "normalized_race_candidate": [
                    float(value) for value in champion
                ],
                "last_attempt": attempt,
                "last_generation": arguments.generations_per_attempt,
                "last_time_limit": time_limit,
                "completed": stage_index >= len(arguments.time_limits),
            },
        )

    completed_curriculum = stage_index >= len(arguments.time_limits)
    if completed_curriculum:
        stop_reason = "completed_15_second_race_curriculum"

    final_limit_index = min(stage_index, len(arguments.time_limits) - 1)
    final_limit = arguments.time_limits[final_limit_index]
    final_evaluation = evaluate(
        model,
        champion,
        baseline,
        cpg_parameters,
        cpg_seed,
        final_limit,
        arguments.progress_window,
    )
    final_safe = is_safe(
        final_evaluation,
        joint_limit_excess(champion, baseline),
        maximum_heading_radians,
        arguments.maximum_sideways_displacement,
        arguments.maximum_stalled_fraction,
    )
    if final_safe:
        save_champion(
            output_directory,
            champion,
            final_evaluation,
            baseline,
            cpg_parameters,
            cpg_seed,
            checkpoint_path,
            final_limit_index,
            0,
            0,
            final_limit,
            arguments.progress_window,
        )

    summary = {
        "status": stop_reason,
        "completed_curriculum": completed_curriculum,
        "target_distance": TARGET_DISTANCE,
        "time_limits": list(arguments.time_limits),
        "last_stage_index": stage_index,
        "final_evaluation_time_limit": final_limit,
        "final_evaluation": asdict(final_evaluation),
        "final_average_forward_speed": hybrid.average_speed(
            final_evaluation
        ),
        "final_completion_time": final_evaluation.completion_time,
        "final_controller_is_strictly_safe": final_safe,
        "best_controller": (
            str(output_directory / "best_race_controller.json")
            if final_safe
            else None
        ),
        "protected_initial_controller": str(
            output_directory / "protected_initial_controller.json"
        ),
    }
    write_json(summary_path, summary)
    write_json(
        state_path,
        {
            "stage_index": stage_index,
            "normalized_race_candidate": [
                float(value) for value in champion
            ],
            "last_time_limit": final_limit,
            "completed": completed_curriculum,
            "stop_reason": stop_reason,
        },
    )

    print("\nThree-metre race evolution finished.")
    print(f"Status: {stop_reason}")
    print_evaluation(
        "Final race champion",
        champion,
        final_evaluation,
        baseline,
    )
    print(
        "Saved best race controller to: "
        f"{output_directory / 'best_race_controller.json'}"
    )
    print(f"Saved race summary to: {summary_path}")


if __name__ == "__main__":
    main()

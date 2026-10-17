"""Cross speed valleys with a protected best-ever tripod controller.

The curriculum starts from a safe timed-hybrid checkpoint.  At every stage
it asks for a slightly higher gait frequency and jointly re-optimizes:

* gait frequency,
* front, middle, and rear stride,
* front, middle, and rear lift height,
* the four ordered phase-timing boundaries.

The twelve NA-CPG residual gains remain fixed.  A stage is accepted only when
its winner is collision-free and respects the direction/stall limits.  The
best-ever controller is protected, while at most two slightly slower bridge
stages may be used to cross a local performance valley.  Failed bridge paths
roll back automatically.  Failed stages retry with a smaller frequency
increment, and every checkpoint is preserved.

Place this file beside the other Robot Olympics scripts.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

import evolve_hybrid_gait_timing as timed
import evolve_hybrid_tripod_cpg as hybrid
import sweep_hybrid_frequency as common
import sweep_timed_hybrid_front_stride as checkpoint_common


SCRIPT_DIRECTORY = Path(__file__).resolve().parent

DEFAULT_INITIAL_CHECKPOINT = (
    SCRIPT_DIRECTORY
    / "timed_rear_stride_sweep_v1"
    / "best_timed_hybrid_cpg.json"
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
    SCRIPT_DIRECTORY / "automated_speed_curriculum_results"
)

TARGET_DISTANCE = 3.0
MAX_EVALUATION_TIME = 30.0
PROGRESS_WINDOW = 5.0
TARGET_RACE_TIME = 13.0

DEFAULT_STAGES = 12
DEFAULT_GENERATIONS_PER_ATTEMPT = 8
DEFAULT_POPULATION = 12
DEFAULT_SIGMA = 0.12
DEFAULT_SEED = 2031

DEFAULT_INITIAL_FREQUENCY_STEP = 0.05
DEFAULT_MINIMUM_FREQUENCY_STEP = 0.0125
DEFAULT_MAXIMUM_FREQUENCY = 0.90
DEFAULT_MINIMUM_SPEED_IMPROVEMENT = 0.0
DEFAULT_MAXIMUM_ATTEMPTS_PER_STAGE = 3
DEFAULT_MAXIMUM_BRIDGE_SPEED_DROP = 0.02
DEFAULT_MAXIMUM_CONSECUTIVE_BRIDGE_STAGES = 2

DEFAULT_STRIDE_WINDOW = 0.12
DEFAULT_LIFT_WINDOW = 0.10
DEFAULT_TIMING_WINDOW = 0.25

DEFAULT_MAXIMUM_HEADING_DEGREES = 10.0
DEFAULT_MAXIMUM_SIDEWAYS_DISPLACEMENT = 0.15
DEFAULT_MAXIMUM_STALLED_FRACTION = 0.25

# Wide global encodings.  Stage-specific bounds make the actual search local.
FREQUENCY_SCALE_RANGE = (0.50, 3.50)
STRIDE_SCALE_RANGE = (0.30, 3.50)
LIFT_SCALE_RANGE = (0.60, 1.40)
RESIDUAL_GAIN_RANGE = (-1.0, 1.0)

SEARCH_PARAMETER_COUNT = 11
MAXIMUM_ABSOLUTE_SWING_TARGET = math.pi / 2 - 1e-3
COLLISION_EPSILON = 1e-12

# The earlier shared scaler stopped at -0.15 rad.  Several evolved winners
# saturated there, so the curriculum may now lift a foot slightly beyond
# horizontal.  Collision and stability gates still decide whether it is safe.
MAXIMUM_RAISED_ANGLE = 0.10


def configure_evaluator() -> None:
    """Make the shared decoder match this script's encoding ranges."""

    hybrid.FREQUENCY_SCALE_RANGE = FREQUENCY_SCALE_RANGE
    hybrid.STRIDE_SCALE_RANGE = STRIDE_SCALE_RANGE
    hybrid.LIFT_SCALE_RANGE = LIFT_SCALE_RANGE
    hybrid.RESIDUAL_GAIN_RANGE = RESIDUAL_GAIN_RANGE
    hybrid.YAW_WEIGHT = 0.60
    hybrid.MAX_ACCEPTABLE_COLLISION_FRACTION = 0.0


def clamp(value: float, limits: tuple[float, float]) -> float:
    """Clamp one scalar to an inclusive range."""

    return float(np.clip(value, limits[0], limits[1]))


def expanded_scaled_phase_parameters(
    baseline: hybrid.gait.GaitParameters,
    parameters: hybrid.HybridParameters,
) -> hybrid.gait.GaitParameters:
    """Scale the phase gait while permitting additional foot clearance."""

    def scaled_lift(angle: float, amount: float) -> float:
        distance_from_ground = angle - hybrid.gait.GROUND_ANGLE
        return float(
            np.clip(
                hybrid.gait.GROUND_ANGLE
                + distance_from_ground * amount,
                hybrid.gait.GROUND_ANGLE,
                MAXIMUM_RAISED_ANGLE,
            )
        )

    return hybrid.gait.GaitParameters(
        frequency=baseline.frequency * parameters.frequency_scale,
        front_stride=(
            baseline.front_stride * parameters.front_stride_scale
        ),
        middle_stride=(
            baseline.middle_stride * parameters.middle_stride_scale
        ),
        rear_stride=baseline.rear_stride * parameters.rear_stride_scale,
        front_raised_angle=scaled_lift(
            baseline.front_raised_angle,
            parameters.front_lift_scale,
        ),
        middle_raised_angle=scaled_lift(
            baseline.middle_raised_angle,
            parameters.middle_lift_scale,
        ),
        rear_raised_angle=scaled_lift(
            baseline.rear_raised_angle,
            parameters.rear_lift_scale,
        ),
        front_base_angle=baseline.front_base_angle,
        rear_base_angle=baseline.rear_base_angle,
    )


def load_initial_state(
    payload: dict[str, Any],
) -> tuple[np.ndarray, tuple[float, ...]]:
    """Encode a timed checkpoint as the eleven-variable search vector."""

    fixed = checkpoint_common.fixed_hybrid_values(payload)
    timing_candidate = checkpoint_common.timing_candidate_from_checkpoint(
        payload
    )

    controller_values = np.array(
        [
            common.normalize_checked(
                fixed["frequency_scale"],
                FREQUENCY_SCALE_RANGE,
                "frequency_scale",
            ),
            common.normalize_checked(
                fixed["front_stride_scale"],
                STRIDE_SCALE_RANGE,
                "front_stride_scale",
            ),
            common.normalize_checked(
                fixed["middle_stride_scale"],
                STRIDE_SCALE_RANGE,
                "middle_stride_scale",
            ),
            common.normalize_checked(
                fixed["rear_stride_scale"],
                STRIDE_SCALE_RANGE,
                "rear_stride_scale",
            ),
            common.normalize_checked(
                fixed["front_lift_scale"],
                LIFT_SCALE_RANGE,
                "front_lift_scale",
            ),
            common.normalize_checked(
                fixed["middle_lift_scale"],
                LIFT_SCALE_RANGE,
                "middle_lift_scale",
            ),
            common.normalize_checked(
                fixed["rear_lift_scale"],
                LIFT_SCALE_RANGE,
                "rear_lift_scale",
            ),
        ],
        dtype=float,
    )
    search_candidate = np.concatenate(
        [controller_values, timing_candidate]
    )
    if search_candidate.shape != (SEARCH_PARAMETER_COUNT,):
        raise SystemExit(
            f"Expected {SEARCH_PARAMETER_COUNT} curriculum parameters."
        )

    residual_gains = tuple(float(x) for x in fixed["residual_gains"])
    return search_candidate, residual_gains


def controller_candidate(
    search_candidate: np.ndarray | list[float],
    residual_gains: tuple[float, ...],
) -> np.ndarray:
    """Build the full nineteen-variable hybrid-controller candidate."""

    values = np.asarray(search_candidate, dtype=float)
    if values.shape != (SEARCH_PARAMETER_COUNT,):
        raise ValueError(
            f"Expected {SEARCH_PARAMETER_COUNT} search parameters."
        )
    if len(residual_gains) != 12:
        raise ValueError("Expected twelve fixed residual gains.")

    encoded_residuals = np.array(
        [
            common.normalize_checked(
                gain,
                RESIDUAL_GAIN_RANGE,
                f"residual_gains[{index}]",
            )
            for index, gain in enumerate(residual_gains)
        ],
        dtype=float,
    )
    result = np.concatenate([values[:7], encoded_residuals])
    if result.shape != (hybrid.PARAMETER_COUNT,):
        raise ValueError(
            f"Expected {hybrid.PARAMETER_COUNT} hybrid parameters."
        )
    return result


def timing_candidate(
    search_candidate: np.ndarray | list[float],
) -> np.ndarray:
    """Extract the four normalized timing variables."""

    values = np.asarray(search_candidate, dtype=float)
    return values[7:11].copy()


def physical_values(
    search_candidate: np.ndarray,
    residual_gains: tuple[float, ...],
    baseline: hybrid.gait.GaitParameters,
) -> tuple[
    hybrid.HybridParameters,
    hybrid.gait.GaitParameters,
    timed.TimingParameters,
]:
    """Decode one curriculum candidate for reporting and checkpointing."""

    hybrid_parameters = hybrid.decode_candidate(
        controller_candidate(search_candidate, residual_gains)
    )
    phase_parameters = expanded_scaled_phase_parameters(
        baseline,
        hybrid_parameters,
    )
    timing_parameters = timed.decode_timing(
        timing_candidate(search_candidate)
    )
    return hybrid_parameters, phase_parameters, timing_parameters


def evaluate(
    model: hybrid.mujoco.MjModel,
    search_candidate: np.ndarray,
    residual_gains: tuple[float, ...],
    baseline: hybrid.gait.GaitParameters,
    cpg_parameters: np.ndarray,
    cpg_seed: int,
    target_distance: float,
    max_evaluation_time: float,
    progress_window: float,
) -> hybrid.HybridEvaluation:
    """Evaluate one curriculum candidate with the timed hybrid controller."""

    original_scaler = hybrid.scaled_phase_parameters
    hybrid.scaled_phase_parameters = expanded_scaled_phase_parameters
    try:
        return timed.evaluate_timing(
            model,
            timing_candidate(search_candidate),
            controller_candidate(search_candidate, residual_gains),
            baseline,
            cpg_parameters,
            cpg_seed,
            target_distance,
            max_evaluation_time,
            progress_window,
        )
    finally:
        hybrid.scaled_phase_parameters = original_scaler


def is_safe(
    evaluation: hybrid.HybridEvaluation,
    maximum_heading_radians: float,
    maximum_sideways_displacement: float,
    maximum_stalled_fraction: float,
) -> bool:
    """Return whether a candidate may become the next champion."""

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
    )


def search_score(
    evaluation: hybrid.HybridEvaluation,
    maximum_heading_radians: float,
    maximum_sideways_displacement: float,
    maximum_stalled_fraction: float,
) -> float:
    """Return a smooth score for CMA-ES with hard safety pressure."""

    score = float(evaluation.score)

    # Unsafe candidates remain informative to CMA-ES, but can never outrank
    # a safe candidate with ordinary forward progress.
    if evaluation.fell:
        score -= 20.0
    if evaluation.self_collision_fraction > COLLISION_EPSILON:
        score -= 5.0 + 10.0 * evaluation.self_collision_fraction

    heading_excess = max(
        0.0,
        abs(evaluation.heading_change_radians)
        - maximum_heading_radians,
    )
    sideways_excess = max(
        0.0,
        abs(evaluation.sideways_displacement)
        - maximum_sideways_displacement,
    )
    stall_excess = max(
        0.0,
        evaluation.stalled_window_fraction
        - maximum_stalled_fraction,
    )
    score -= 5.0 * heading_excess
    score -= 10.0 * sideways_excess
    score -= 5.0 * stall_excess
    return score


def hinge_stride_scale_limits(
    baseline: hybrid.gait.GaitParameters,
) -> tuple[float, float, float]:
    """Return geometry-safe maximum scale for each leg group."""

    front_room = (
        MAXIMUM_ABSOLUTE_SWING_TARGET
        - abs(baseline.front_base_angle)
    )
    middle_room = MAXIMUM_ABSOLUTE_SWING_TARGET
    rear_room = (
        MAXIMUM_ABSOLUTE_SWING_TARGET
        - abs(baseline.rear_base_angle)
    )
    if min(front_room, middle_room, rear_room) <= 0.0:
        raise SystemExit("The saved base angles leave no swing-joint room.")

    return (
        front_room / baseline.front_stride,
        middle_room / baseline.middle_stride,
        rear_room / baseline.rear_stride,
    )


def normalized_interval(
    physical_limits: tuple[float, float],
    encoding_limits: tuple[float, float],
) -> tuple[float, float]:
    """Convert a physical interval to normalized CMA-ES bounds."""

    lower = hybrid.normalize(physical_limits[0], encoding_limits)
    upper = hybrid.normalize(physical_limits[1], encoding_limits)
    return (
        float(np.clip(lower, 0.0, 1.0)),
        float(np.clip(upper, 0.0, 1.0)),
    )


def stage_bounds_and_centre(
    current: np.ndarray,
    residual_gains: tuple[float, ...],
    baseline: hybrid.gait.GaitParameters,
    frequency_step: float,
    maximum_frequency: float,
    stride_window: float,
    lift_window: float,
    timing_window: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[float, float]]:
    """Build bounded local search limits for one curriculum attempt."""

    current_hybrid, current_phase, _ = physical_values(
        current,
        residual_gains,
        baseline,
    )
    current_frequency = current_phase.frequency
    requested_frequency = min(
        current_frequency * (1.0 + frequency_step),
        maximum_frequency,
    )

    # The optimizer may adjust around the requested frequency, but it cannot
    # retreat all the way to the old controller.
    frequency_low = min(
        current_frequency * (1.0 + 0.50 * frequency_step),
        requested_frequency,
    )
    frequency_high = min(
        current_frequency * (1.0 + 1.50 * frequency_step),
        maximum_frequency,
    )
    if frequency_high <= current_frequency + 1e-12:
        raise StopIteration("The maximum frequency has been reached.")
    if frequency_high <= frequency_low:
        frequency_low = max(
            current_frequency * (1.0 + 0.10 * frequency_step),
            current_frequency + 1e-6,
        )

    frequency_scale_limits = (
        frequency_low / baseline.frequency,
        frequency_high / baseline.frequency,
    )
    frequency_normalized = normalized_interval(
        frequency_scale_limits,
        FREQUENCY_SCALE_RANGE,
    )

    current_stride_scales = (
        current_hybrid.front_stride_scale,
        current_hybrid.middle_stride_scale,
        current_hybrid.rear_stride_scale,
    )
    maximum_stride_scales = hinge_stride_scale_limits(baseline)
    stride_intervals: list[tuple[float, float]] = []
    for current_scale, geometric_maximum in zip(
        current_stride_scales,
        maximum_stride_scales,
        strict=True,
    ):
        lower = max(
            STRIDE_SCALE_RANGE[0],
            current_scale * (1.0 - stride_window),
        )
        upper = min(
            STRIDE_SCALE_RANGE[1],
            geometric_maximum,
            current_scale * (1.0 + stride_window),
        )
        if upper <= lower:
            lower = max(STRIDE_SCALE_RANGE[0], upper - 1e-4)
        stride_intervals.append(
            normalized_interval((lower, upper), STRIDE_SCALE_RANGE)
        )

    current_lift_scales = (
        current_hybrid.front_lift_scale,
        current_hybrid.middle_lift_scale,
        current_hybrid.rear_lift_scale,
    )
    lift_intervals: list[tuple[float, float]] = []
    for current_scale in current_lift_scales:
        lower = max(
            LIFT_SCALE_RANGE[0],
            current_scale * (1.0 - lift_window),
        )
        upper = min(
            LIFT_SCALE_RANGE[1],
            current_scale * (1.0 + lift_window),
        )
        lift_intervals.append(
            normalized_interval((lower, upper), LIFT_SCALE_RANGE)
        )

    timing_intervals = [
        (
            max(0.0, float(value) - timing_window),
            min(1.0, float(value) + timing_window),
        )
        for value in current[7:11]
    ]

    intervals = [
        frequency_normalized,
        *stride_intervals,
        *lift_intervals,
        *timing_intervals,
    ]
    lower_bounds = np.asarray([item[0] for item in intervals])
    upper_bounds = np.asarray([item[1] for item in intervals])

    centre = current.copy()
    requested_scale = requested_frequency / baseline.frequency
    centre[0] = clamp(
        hybrid.normalize(
            requested_scale,
            FREQUENCY_SCALE_RANGE,
        ),
        frequency_normalized,
    )
    centre = np.clip(centre, lower_bounds, upper_bounds)
    return (
        lower_bounds,
        upper_bounds,
        centre,
        (frequency_low, frequency_high),
    )


def make_checkpoint_payload(
    stage: int,
    attempt: int,
    generation: int,
    candidate: np.ndarray,
    evaluation: hybrid.HybridEvaluation,
    parent_checkpoint: Path,
    phase_path: Path,
    cpg_path: Path,
    phase_payload: dict[str, Any],
    cpg_payload: dict[str, Any],
    baseline: hybrid.gait.GaitParameters,
    residual_gains: tuple[float, ...],
    cpg_parameters: np.ndarray,
    cpg_seed: int,
    target_distance: float,
    max_evaluation_time: float,
    progress_window: float,
    accepted: bool,
) -> dict[str, Any]:
    """Create a fully reproducible timed-hybrid curriculum checkpoint."""

    hybrid_parameters, phase_parameters, timing_parameters = physical_values(
        candidate,
        residual_gains,
        baseline,
    )
    timing_values = timing_candidate(candidate)
    hybrid_values = asdict(hybrid_parameters)
    cycle_seconds = 1.0 / phase_parameters.frequency
    phase_seconds = {
        name: duration * cycle_seconds
        for name, duration in timing_parameters.phase_durations.items()
    }

    payload: dict[str, Any] = {
        "controller_type": "AutomatedSpeedCurriculumTimedHybrid",
        "generation": generation,
        "curriculum_stage": stage,
        "curriculum_attempt": attempt,
        "accepted_stage_champion": accepted,
        "parent_timed_checkpoint": str(parent_checkpoint),
        "source_phase_gait": str(phase_path),
        "source_na_cpg": str(cpg_path),
        "phase_gait_generation": phase_payload.get("generation"),
        "na_cpg_generation": cpg_payload.get("generation"),
        "target_distance": target_distance,
        "max_evaluation_time": max_evaluation_time,
        "progress_window": progress_window,
        "normalized_curriculum_candidate": [
            float(value) for value in candidate
        ],
        "normalized_timing_candidate": [
            float(value) for value in timing_values
        ],
        "timing_parameters": asdict(timing_parameters),
        "phase_durations_fraction": timing_parameters.phase_durations,
        "phase_durations_seconds": phase_seconds,
        "fixed_hybrid_parameters": hybrid_values,
        "hybrid_parameters": hybrid_values,
        "scaled_phase_parameters": asdict(phase_parameters),
        "baseline_phase_parameters": asdict(baseline),
        "cpg_seed": cpg_seed,
        "fixed_na_cpg_parameters": [
            float(value) for value in cpg_parameters
        ],
        "fitness_weights": {
            "sideways": hybrid.SIDEWAYS_WEIGHT,
            "yaw": hybrid.YAW_WEIGHT,
            "tilt": hybrid.TILT_WEIGHT,
            "self_collision": hybrid.SELF_COLLISION_WEIGHT,
            "stall_fraction": hybrid.STALL_FRACTION_WEIGHT,
            "backward_progress": hybrid.BACKWARD_PROGRESS_WEIGHT,
            "hard_collision_limit": 0.0,
        },
        "evaluation": asdict(evaluation),
        "average_forward_speed": hybrid.average_speed(evaluation),
        "heading_change_degrees": math.degrees(
            evaluation.heading_change_radians
        ),
        "maximum_tilt_degrees": math.degrees(
            evaluation.maximum_tilt_radians
        ),
        "optimization_stage": "automated_speed_curriculum",
    }
    if cpg_payload.get("cpg_dt") is not None:
        payload["cpg_dt"] = float(cpg_payload["cpg_dt"])
    return payload


def write_json(path: Path, payload: Any) -> None:
    """Write indented JSON, creating its parent directory if necessary."""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def save_candidate_checkpoint(
    path: Path,
    stage: int,
    attempt: int,
    generation: int,
    candidate: np.ndarray,
    evaluation: hybrid.HybridEvaluation,
    parent_checkpoint: Path,
    phase_path: Path,
    cpg_path: Path,
    phase_payload: dict[str, Any],
    cpg_payload: dict[str, Any],
    baseline: hybrid.gait.GaitParameters,
    residual_gains: tuple[float, ...],
    cpg_parameters: np.ndarray,
    cpg_seed: int,
    target_distance: float,
    max_evaluation_time: float,
    progress_window: float,
    accepted: bool = False,
) -> dict[str, Any]:
    """Build and save one candidate checkpoint."""

    payload = make_checkpoint_payload(
        stage,
        attempt,
        generation,
        candidate,
        evaluation,
        parent_checkpoint,
        phase_path,
        cpg_path,
        phase_payload,
        cpg_payload,
        baseline,
        residual_gains,
        cpg_parameters,
        cpg_seed,
        target_distance,
        max_evaluation_time,
        progress_window,
        accepted,
    )
    write_json(path, payload)
    return payload


def print_evaluation(
    label: str,
    candidate: np.ndarray,
    evaluation: hybrid.HybridEvaluation,
    residual_gains: tuple[float, ...],
    baseline: hybrid.gait.GaitParameters,
) -> None:
    """Print the important state of one curriculum candidate."""

    _, phase, timing_parameters = physical_values(
        candidate,
        residual_gains,
        baseline,
    )
    print(f"\n{label}")
    print(f"Frequency: {phase.frequency:.6f} Hz")
    print(f"Score: {evaluation.score:.6f}")
    print(f"Forward: {evaluation.forward_displacement:.3f} m")
    print(
        "Average forward speed: "
        f"{hybrid.average_speed(evaluation):.3f} m/s"
    )
    print(f"Sideways: {evaluation.sideways_displacement:.3f} m")
    print(
        "Heading change: "
        f"{math.degrees(evaluation.heading_change_radians):.2f} degrees"
    )
    print(
        "Self-collision fraction: "
        f"{evaluation.self_collision_fraction:.3f}"
    )
    print(
        "Stalled-window fraction: "
        f"{evaluation.stalled_window_fraction:.3f}"
    )
    print(f"Fell: {evaluation.fell}")
    print(f"Reached target: {evaluation.reached_target}")
    if evaluation.completion_time is not None:
        print(f"Completion time: {evaluation.completion_time:.3f} s")
    print(f"Timing boundaries: {asdict(timing_parameters)}")


def optimize_attempt(
    model: hybrid.mujoco.MjModel,
    stage: int,
    attempt: int,
    current: np.ndarray,
    current_evaluation: hybrid.HybridEvaluation,
    residual_gains: tuple[float, ...],
    baseline: hybrid.gait.GaitParameters,
    cpg_parameters: np.ndarray,
    cpg_seed: int,
    frequency_step: float,
    maximum_frequency: float,
    stride_window: float,
    lift_window: float,
    timing_window: float,
    generations: int,
    population: int,
    sigma: float,
    seed: int,
    target_distance: float,
    max_evaluation_time: float,
    progress_window: float,
    maximum_heading_radians: float,
    maximum_sideways_displacement: float,
    maximum_stalled_fraction: float,
    attempt_directory: Path,
    parent_checkpoint: Path,
    phase_path: Path,
    cpg_path: Path,
    phase_payload: dict[str, Any],
    cpg_payload: dict[str, Any],
) -> tuple[
    np.ndarray | None,
    hybrid.HybridEvaluation | None,
    list[dict[str, Any]],
]:
    """Run one bounded CMA-ES attempt at the next frequency level."""

    lower, upper, centre, frequency_interval = stage_bounds_and_centre(
        current,
        residual_gains,
        baseline,
        frequency_step,
        maximum_frequency,
        stride_window,
        lift_window,
        timing_window,
    )
    strategy = hybrid.gait.cma.CMAEvolutionStrategy(
        centre,
        sigma,
        {
            "bounds": [lower.tolist(), upper.tolist()],
            "popsize": population,
            "seed": seed,
            "verb_disp": 0,
        },
    )

    best_candidate: np.ndarray | None = None
    best_evaluation: hybrid.HybridEvaluation | None = None
    history: list[dict[str, Any]] = []

    print(
        f"\nStage {stage:02d}, attempt {attempt}: "
        f"frequency {frequency_interval[0]:.6f}-"
        f"{frequency_interval[1]:.6f} Hz "
        f"(step {100.0 * frequency_step:.2f}%)"
    )

    for generation in range(1, generations + 1):
        asked = strategy.ask()
        candidates = [np.asarray(item, dtype=float) for item in asked]
        # Always test the exact requested-frequency centre in generation one.
        if generation == 1:
            candidates[0] = centre.copy()

        losses: list[float] = []
        generation_best_speed = -math.inf
        generation_best_safe = False

        for candidate_index, candidate in enumerate(candidates, start=1):
            evaluation = evaluate(
                model,
                candidate,
                residual_gains,
                baseline,
                cpg_parameters,
                cpg_seed,
                target_distance,
                max_evaluation_time,
                progress_window,
            )
            objective = search_score(
                evaluation,
                maximum_heading_radians,
                maximum_sideways_displacement,
                maximum_stalled_fraction,
            )
            losses.append(-objective if math.isfinite(objective) else 1e6)

            safe = is_safe(
                evaluation,
                maximum_heading_radians,
                maximum_sideways_displacement,
                maximum_stalled_fraction,
            )
            speed = hybrid.average_speed(evaluation)
            _, phase, _ = physical_values(
                candidate,
                residual_gains,
                baseline,
            )
            print(
                f"Stage {stage:02d}.{attempt} | "
                f"generation {generation:03d} | "
                f"candidate {candidate_index:02d}/{population:02d} | "
                f"frequency {phase.frequency:.4f} Hz | "
                f"speed {speed:+.4f} m/s | "
                f"forward {evaluation.forward_displacement:+.3f} m | "
                f"sideways {evaluation.sideways_displacement:+.3f} m | "
                "heading "
                f"{math.degrees(evaluation.heading_change_radians):+.1f} deg | "
                f"collision {evaluation.self_collision_fraction:.3f} | "
                f"stall {evaluation.stalled_window_fraction:.2f} | "
                f"safe {safe}"
            )

            if safe and speed > generation_best_speed:
                generation_best_speed = speed
                generation_best_safe = True

            if safe and (
                best_evaluation is None
                or speed > hybrid.average_speed(best_evaluation)
            ):
                best_candidate = candidate.copy()
                best_evaluation = evaluation
                save_candidate_checkpoint(
                    attempt_directory
                    / f"generation_{generation:03d}_best.json",
                    stage,
                    attempt,
                    generation,
                    best_candidate,
                    best_evaluation,
                    parent_checkpoint,
                    phase_path,
                    cpg_path,
                    phase_payload,
                    cpg_payload,
                    baseline,
                    residual_gains,
                    cpg_parameters,
                    cpg_seed,
                    target_distance,
                    max_evaluation_time,
                    progress_window,
                )

        strategy.tell(candidates, losses)

        best_speed = (
            hybrid.average_speed(best_evaluation)
            if best_evaluation is not None
            else None
        )
        record = {
            "stage": stage,
            "attempt": attempt,
            "generation": generation,
            "frequency_step": frequency_step,
            "frequency_interval_hz": list(frequency_interval),
            "generation_had_safe_candidate": generation_best_safe,
            "generation_best_safe_speed": (
                generation_best_speed
                if generation_best_safe
                else None
            ),
            "attempt_best_safe_speed": best_speed,
            "current_champion_speed": hybrid.average_speed(
                current_evaluation
            ),
        }
        history.append(record)
        write_json(attempt_directory / "attempt_history.json", history)

        print(
            f"Stage {stage:02d}.{attempt} generation {generation:03d} "
            f"complete | attempt best safe speed "
            f"{best_speed if best_speed is not None else 0.0:.4f} m/s"
        )

    return best_candidate, best_evaluation, history


def ensure_new_output_directory(path: Path) -> None:
    """Refuse to overwrite an earlier curriculum run."""

    protected = (
        path / "best_timed_hybrid_cpg.json",
        path / "curriculum_history.json",
    )
    if any(item.exists() for item in protected):
        raise SystemExit(
            "The output directory already contains curriculum results:\n"
            f"  {path}\nChoose a new --output-directory."
        )
    path.mkdir(parents=True, exist_ok=True)


def parse_arguments() -> argparse.Namespace:
    """Parse automated-curriculum command-line options."""

    parser = argparse.ArgumentParser(
        description=(
            "Automatically increase gait frequency and jointly re-optimize "
            "stride, lift, and phase timing."
        )
    )
    parser.add_argument(
        "--initial-checkpoint",
        type=Path,
        default=DEFAULT_INITIAL_CHECKPOINT,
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
    parser.add_argument("--stages", type=int, default=DEFAULT_STAGES)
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
    parser.add_argument("--sigma", type=float, default=DEFAULT_SIGMA)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--initial-frequency-step",
        type=float,
        default=DEFAULT_INITIAL_FREQUENCY_STEP,
        help="Initial fractional increase per stage (default: 0.05).",
    )
    parser.add_argument(
        "--minimum-frequency-step",
        type=float,
        default=DEFAULT_MINIMUM_FREQUENCY_STEP,
    )
    parser.add_argument(
        "--maximum-frequency",
        type=float,
        default=DEFAULT_MAXIMUM_FREQUENCY,
    )
    parser.add_argument(
        "--minimum-speed-improvement",
        type=float,
        default=DEFAULT_MINIMUM_SPEED_IMPROVEMENT,
        help=(
            "Fractional gain above the best-ever speed required for a new "
            "record (default: 0, so every real improvement counts)."
        ),
    )
    parser.add_argument(
        "--maximum-attempts-per-stage",
        type=int,
        default=DEFAULT_MAXIMUM_ATTEMPTS_PER_STAGE,
    )
    parser.add_argument(
        "--maximum-bridge-speed-drop",
        type=float,
        default=DEFAULT_MAXIMUM_BRIDGE_SPEED_DROP,
        help=(
            "Largest safe temporary speed loss relative to the best-ever "
            "controller (default: 0.02)."
        ),
    )
    parser.add_argument(
        "--maximum-consecutive-bridge-stages",
        type=int,
        default=DEFAULT_MAXIMUM_CONSECUTIVE_BRIDGE_STAGES,
        help=(
            "Maximum accepted bridge stages before a new speed record is "
            "mandatory (default: 2)."
        ),
    )
    parser.add_argument(
        "--stride-window",
        type=float,
        default=DEFAULT_STRIDE_WINDOW,
    )
    parser.add_argument(
        "--lift-window",
        type=float,
        default=DEFAULT_LIFT_WINDOW,
    )
    parser.add_argument(
        "--timing-window",
        type=float,
        default=DEFAULT_TIMING_WINDOW,
    )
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
        "--target-race-time",
        type=float,
        default=TARGET_RACE_TIME,
    )
    parser.add_argument(
        "--progress-window",
        type=float,
        default=PROGRESS_WINDOW,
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

    arguments = parser.parse_args()
    if arguments.stages < 1:
        parser.error("--stages must be at least 1.")
    if arguments.generations_per_attempt < 1:
        parser.error("--generations-per-attempt must be at least 1.")
    if arguments.population < 4:
        parser.error("--population must be at least 4.")
    if arguments.sigma <= 0.0:
        parser.error("--sigma must be positive.")
    if not 0.0 < arguments.initial_frequency_step < 1.0:
        parser.error("--initial-frequency-step must be between 0 and 1.")
    if not 0.0 < arguments.minimum_frequency_step <= (
        arguments.initial_frequency_step
    ):
        parser.error(
            "--minimum-frequency-step must be positive and no greater "
            "than --initial-frequency-step."
        )
    if arguments.maximum_frequency <= 0.0:
        parser.error("--maximum-frequency must be positive.")
    if not 0.0 <= arguments.minimum_speed_improvement < 1.0:
        parser.error(
            "--minimum-speed-improvement must be between 0 and 1."
        )
    if arguments.maximum_attempts_per_stage < 1:
        parser.error("--maximum-attempts-per-stage must be at least 1.")
    if not 0.0 <= arguments.maximum_bridge_speed_drop < 1.0:
        parser.error(
            "--maximum-bridge-speed-drop must be between 0 and 1."
        )
    if arguments.maximum_consecutive_bridge_stages < 0:
        parser.error(
            "--maximum-consecutive-bridge-stages cannot be negative."
        )
    for name in ("stride_window", "lift_window", "timing_window"):
        value = getattr(arguments, name)
        if not 0.0 < value < 1.0:
            parser.error(f"--{name.replace('_', '-')} must be between 0 and 1.")
    if arguments.target_distance <= 0.0:
        parser.error("--target-distance must be positive.")
    if arguments.max_evaluation_time <= 0.0:
        parser.error("--max-evaluation-time must be positive.")
    if arguments.target_race_time <= 0.0:
        parser.error("--target-race-time must be positive.")
    if not 0.0 < arguments.progress_window <= arguments.max_evaluation_time:
        parser.error("--progress-window must be within the evaluation time.")
    if arguments.maximum_heading_degrees <= 0.0:
        parser.error("--maximum-heading-degrees must be positive.")
    if arguments.maximum_sideways_displacement <= 0.0:
        parser.error("--maximum-sideways-displacement must be positive.")
    if not 0.0 <= arguments.maximum_stalled_fraction <= 1.0:
        parser.error("--maximum-stalled-fraction must be between 0 and 1.")
    return arguments


def main() -> None:
    """Run the complete adaptive speed curriculum."""

    arguments = parse_arguments()
    configure_evaluator()

    initial_path = arguments.initial_checkpoint.resolve()
    phase_path = arguments.phase_gait.resolve()
    cpg_path = arguments.na_cpg.resolve()
    output_directory = arguments.output_directory.resolve()
    ensure_new_output_directory(output_directory)

    initial_payload = checkpoint_common.load_json(
        initial_path,
        "initial timed-hybrid checkpoint",
    )
    current_candidate, residual_gains = load_initial_state(initial_payload)
    baseline, phase_payload = hybrid.load_phase_gait(phase_path)
    cpg_parameters, cpg_seed, cpg_payload = hybrid.load_fixed_na_cpg(
        cpg_path
    )
    checkpoint_common.verify_checkpoint_sources(
        initial_payload,
        baseline,
        cpg_parameters,
        cpg_seed,
    )

    saved_dt = cpg_payload.get("cpg_dt")
    if saved_dt is not None:
        hybrid.na_cpg.CPG_DT = float(saved_dt)

    hybrid.mujoco.set_mjcb_control(None)
    model = hybrid.gait.create_model()
    maximum_heading_radians = math.radians(
        arguments.maximum_heading_degrees
    )

    print(f"Loaded initial checkpoint from: {initial_path}")
    print(f"Loaded phase gait from: {phase_path}")
    print(f"Loaded fixed NA-CPG from: {cpg_path}")
    print(f"Curriculum search parameters: {SEARCH_PARAMETER_COUNT}")
    print(
        "Joint search: frequency + 3 strides + 3 lifts + 4 timings"
    )
    print(
        f"Race objective: {arguments.target_distance:.1f} m within "
        f"{arguments.target_race_time:.1f} s"
    )
    print(
        f"Evaluation limit: {arguments.max_evaluation_time:.1f} s per "
        "candidate"
    )
    print(
        "Bridge rule: allow at most "
        f"{arguments.maximum_consecutive_bridge_stages} consecutive safe "
        "stages within "
        f"{100.0 * arguments.maximum_bridge_speed_drop:.1f}% of the "
        "best-ever speed."
    )
    print(
        "Expanded raised-leg command ceiling: "
        f"{MAXIMUM_RAISED_ANGLE:.2f} rad."
    )
    print("Winner must have zero measured self-collision.")
    print("This experiment is headless; no replay window will be opened.")

    current_evaluation = evaluate(
        model,
        current_candidate,
        residual_gains,
        baseline,
        cpg_parameters,
        cpg_seed,
        arguments.target_distance,
        arguments.max_evaluation_time,
        arguments.progress_window,
    )
    if not is_safe(
        current_evaluation,
        maximum_heading_radians,
        arguments.maximum_sideways_displacement,
        arguments.maximum_stalled_fraction,
    ):
        raise SystemExit(
            "The initial checkpoint failed the curriculum safety gate. "
            "It will not be used as a starting champion."
        )

    print_evaluation(
        "Generation-zero curriculum champion",
        current_candidate,
        current_evaluation,
        residual_gains,
        baseline,
    )

    initial_copy = output_directory / "initial_champion.json"
    shutil.copy2(initial_path, initial_copy)
    current_checkpoint = initial_copy
    best_path = output_directory / "best_timed_hybrid_cpg.json"
    shutil.copy2(initial_path, best_path)
    best_candidate = current_candidate.copy()
    best_evaluation = current_evaluation
    best_checkpoint = initial_copy

    curriculum_history: list[dict[str, Any]] = [
        {
            "event": "initial_champion",
            "stage": 0,
            "source": str(initial_path),
            "frequency_hz": physical_values(
                current_candidate,
                residual_gains,
                baseline,
            )[1].frequency,
            "speed": hybrid.average_speed(current_evaluation),
            "evaluation": asdict(current_evaluation),
        }
    ]
    write_json(
        output_directory / "curriculum_history.json",
        curriculum_history,
    )

    frequency_step = arguments.initial_frequency_step
    accepted_stages = 0
    accepted_record_stages = 0
    accepted_bridge_stages = 0
    consecutive_bridge_stages = 0
    stop_reason = "maximum stages completed"

    for stage in range(1, arguments.stages + 1):
        stage_accepted = False

        for attempt in range(1, arguments.maximum_attempts_per_stage + 1):
            if frequency_step < arguments.minimum_frequency_step - 1e-12:
                stop_reason = "frequency step fell below its minimum"
                break

            attempt_directory = (
                output_directory
                / f"stage_{stage:02d}"
                / f"attempt_{attempt:02d}"
            )
            attempt_directory.mkdir(parents=True, exist_ok=False)

            try:
                candidate, evaluation, attempt_history = optimize_attempt(
                    model,
                    stage,
                    attempt,
                    current_candidate,
                    current_evaluation,
                    residual_gains,
                    baseline,
                    cpg_parameters,
                    cpg_seed,
                    frequency_step,
                    arguments.maximum_frequency,
                    arguments.stride_window,
                    arguments.lift_window,
                    arguments.timing_window,
                    arguments.generations_per_attempt,
                    arguments.population,
                    arguments.sigma,
                    arguments.seed + 1000 * stage + attempt,
                    arguments.target_distance,
                    arguments.max_evaluation_time,
                    arguments.progress_window,
                    maximum_heading_radians,
                    arguments.maximum_sideways_displacement,
                    arguments.maximum_stalled_fraction,
                    attempt_directory,
                    current_checkpoint,
                    phase_path,
                    cpg_path,
                    phase_payload,
                    cpg_payload,
                )
            except StopIteration as error:
                stop_reason = str(error)
                candidate = None
                evaluation = None
                attempt_history = []

            old_speed = hybrid.average_speed(current_evaluation)
            best_speed = hybrid.average_speed(best_evaluation)
            new_speed = (
                hybrid.average_speed(evaluation)
                if evaluation is not None
                else 0.0
            )
            required_record_speed = best_speed * (
                1.0 + arguments.minimum_speed_improvement
            )
            bridge_speed_floor = best_speed * (
                1.0 - arguments.maximum_bridge_speed_drop
            )
            safe_candidate = (
                candidate is not None
                and evaluation is not None
                and is_safe(
                    evaluation,
                    maximum_heading_radians,
                    arguments.maximum_sideways_displacement,
                    arguments.maximum_stalled_fraction,
                )
            )
            new_record = (
                safe_candidate
                and new_speed > required_record_speed + 1e-12
            )
            bridge_allowed = (
                consecutive_bridge_stages
                < arguments.maximum_consecutive_bridge_stages
            )
            accepted_bridge = (
                safe_candidate
                and not new_record
                and bridge_allowed
                and new_speed >= bridge_speed_floor
            )
            accepted = new_record or accepted_bridge
            acceptance_type = (
                "record"
                if new_record
                else "bridge"
                if accepted_bridge
                else "rejected"
            )

            event: dict[str, Any] = {
                "event": "attempt",
                "stage": stage,
                "attempt": attempt,
                "frequency_step": frequency_step,
                "active_parent_speed": old_speed,
                "best_ever_speed": best_speed,
                "required_record_speed": required_record_speed,
                "bridge_speed_floor": bridge_speed_floor,
                "candidate_speed": new_speed,
                "accepted": accepted,
                "acceptance_type": acceptance_type,
                "consecutive_bridge_stages_before": (
                    consecutive_bridge_stages
                ),
                "attempt_directory": str(attempt_directory),
                "generation_records": attempt_history,
            }

            if accepted and candidate is not None and evaluation is not None:
                generation = 0
                generation_files = sorted(
                    attempt_directory.glob("generation_*_best.json")
                )
                if generation_files:
                    try:
                        generation = int(
                            generation_files[-1].stem.split("_")[1]
                        )
                    except (IndexError, ValueError):
                        generation = 0

                stage_checkpoint = (
                    output_directory
                    / f"stage_{stage:02d}"
                    / f"accepted_{acceptance_type}.json"
                )
                payload = save_candidate_checkpoint(
                    stage_checkpoint,
                    stage,
                    attempt,
                    generation,
                    candidate,
                    evaluation,
                    current_checkpoint,
                    phase_path,
                    cpg_path,
                    phase_payload,
                    cpg_payload,
                    baseline,
                    residual_gains,
                    cpg_parameters,
                    cpg_seed,
                    arguments.target_distance,
                    arguments.max_evaluation_time,
                    arguments.progress_window,
                    accepted=True,
                )
                payload["curriculum_acceptance"] = acceptance_type
                payload["best_ever_speed_before_stage"] = best_speed

                current_candidate = candidate.copy()
                current_evaluation = evaluation
                current_checkpoint = stage_checkpoint
                accepted_stages += 1
                stage_accepted = True
                event["accepted_checkpoint"] = str(stage_checkpoint)
                event["change_from_active_parent"] = new_speed / old_speed - 1.0

                if new_record:
                    best_candidate = candidate.copy()
                    best_evaluation = evaluation
                    best_checkpoint = stage_checkpoint
                    accepted_record_stages += 1
                    consecutive_bridge_stages = 0
                    payload["best_ever_after_stage"] = True
                    write_json(best_path, payload)
                else:
                    accepted_bridge_stages += 1
                    consecutive_bridge_stages += 1
                    payload["best_ever_after_stage"] = False

                payload["consecutive_bridge_stages_after"] = (
                    consecutive_bridge_stages
                )
                write_json(stage_checkpoint, payload)
                event["consecutive_bridge_stages_after"] = (
                    consecutive_bridge_stages
                )
                curriculum_history.append(event)
                write_json(
                    output_directory / "curriculum_history.json",
                    curriculum_history,
                )

                print_evaluation(
                    f"Stage {stage:02d} accepted {acceptance_type}",
                    current_candidate,
                    current_evaluation,
                    residual_gains,
                    baseline,
                )
                print(
                    "Change from active parent: "
                    f"{100.0 * (new_speed / old_speed - 1.0):+.2f}%"
                )
                print(
                    "Difference from best-ever: "
                    f"{100.0 * (new_speed / best_speed - 1.0):+.2f}%"
                )

                # Return gradually to the requested curriculum step after a
                # new record.  A bridge keeps the gentler current step.
                if new_record:
                    frequency_step = min(
                        arguments.initial_frequency_step,
                        frequency_step * 1.25,
                    )
                break

            curriculum_history.append(event)
            write_json(
                output_directory / "curriculum_history.json",
                curriculum_history,
            )
            print(
                f"Stage {stage:02d}, attempt {attempt} rejected: "
                f"record threshold {required_record_speed:.4f} m/s, "
                f"bridge floor {bridge_speed_floor:.4f} m/s, best safe "
                f"candidate reached {new_speed:.4f} m/s."
            )
            frequency_step *= 0.5
            print(
                "Retrying with frequency step "
                f"{100.0 * frequency_step:.2f}%."
            )

        if not stage_accepted:
            if consecutive_bridge_stages > 0:
                current_candidate = best_candidate.copy()
                current_evaluation = best_evaluation
                current_checkpoint = best_checkpoint
                stop_reason = (
                    "bridge path did not produce a new record; rolled back "
                    "to the best-ever controller"
                )
                curriculum_history.append(
                    {
                        "event": "rollback",
                        "stage": stage,
                        "best_checkpoint": str(best_checkpoint),
                        "best_speed": hybrid.average_speed(best_evaluation),
                    }
                )
                write_json(
                    output_directory / "curriculum_history.json",
                    curriculum_history,
                )
            elif stop_reason == "maximum stages completed":
                stop_reason = "no acceptable record or bridge found"
            break

        if (
            best_evaluation.reached_target
            and best_evaluation.completion_time is not None
            and best_evaluation.completion_time
            <= arguments.target_race_time
        ):
            stop_reason = "target race time reached"
            break

    final_speed = hybrid.average_speed(best_evaluation)
    final_phase = physical_values(
        best_candidate,
        residual_gains,
        baseline,
    )[1]
    active_speed = hybrid.average_speed(current_evaluation)
    active_phase = physical_values(
        current_candidate,
        residual_gains,
        baseline,
    )[1]
    summary = {
        "stop_reason": stop_reason,
        "accepted_stages": accepted_stages,
        "accepted_record_stages": accepted_record_stages,
        "accepted_bridge_stages": accepted_bridge_stages,
        "consecutive_bridge_stages_at_finish": (
            consecutive_bridge_stages
        ),
        "final_checkpoint": str(best_path),
        "final_frequency_hz": final_phase.frequency,
        "final_speed": final_speed,
        "estimated_three_metre_time": (
            arguments.target_distance / final_speed
            if final_speed > 0.0
            else None
        ),
        "reached_target": best_evaluation.reached_target,
        "completion_time": best_evaluation.completion_time,
        "final_evaluation": asdict(best_evaluation),
        "last_active_frequency_hz": active_phase.frequency,
        "last_active_speed": active_speed,
        "last_active_checkpoint": str(current_checkpoint),
    }
    write_json(output_directory / "curriculum_summary.json", summary)

    print_evaluation(
        "Automated speed curriculum finished: final champion",
        best_candidate,
        best_evaluation,
        residual_gains,
        baseline,
    )
    print(f"Stop reason: {stop_reason}")
    print(f"Accepted stages: {accepted_stages}")
    print(f"Accepted record stages: {accepted_record_stages}")
    print(f"Accepted bridge stages: {accepted_bridge_stages}")
    if final_speed > 0.0:
        print(
            "Estimated time for 3 metres: "
            f"{arguments.target_distance / final_speed:.1f} s"
        )
    print(f"Saved final champion to: {best_path}")
    print(
        "Saved curriculum summary to: "
        f"{output_directory / 'curriculum_summary.json'}"
    )


if __name__ == "__main__":
    main()

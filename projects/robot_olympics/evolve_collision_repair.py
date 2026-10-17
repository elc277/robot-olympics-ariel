"""Discover and repair fast, nearly collision-free tripod controllers.

Phase 1 repeats a narrow higher-frequency search but, unlike the curriculum,
saves candidates that are faster than the protected champion even when they
have a small amount of self-collision.  Phase 2 starts from the fastest such
candidate with the lowest collision fraction and locally adjusts frequency,
stride, lift, and timing to remove all measured self-collision.

The original collision-free checkpoint is always preserved.  A repaired
controller replaces it only when it is collision-free, directionally safe,
and genuinely faster.

Place this file beside evolve_speed_bridge_curriculum.py and the other Robot
Olympics controller scripts.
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

import evolve_hybrid_tripod_cpg as hybrid
import evolve_speed_bridge_curriculum as bridge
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
    SCRIPT_DIRECTORY / "collision_repair_results"
)

TARGET_DISTANCE = 3.0
MAX_EVALUATION_TIME = 30.0
PROGRESS_WINDOW = 5.0

# These defaults reproduce the useful small-step search in which a controller
# reached roughly 0.0476 m/s with only about 0.008 collision fraction.
DEFAULT_DISCOVERY_FREQUENCY_STEP = 0.0125
DEFAULT_DISCOVERY_GENERATIONS = 6
DEFAULT_DISCOVERY_POPULATION = 12
DEFAULT_DISCOVERY_SIGMA = 0.12
DEFAULT_DISCOVERY_SEED = 3034
DEFAULT_MAXIMUM_DISCOVERY_COLLISION = 0.05
DEFAULT_MINIMUM_DISCOVERY_SPEED_RATIO = 0.98

DEFAULT_REPAIR_GENERATIONS = 12
DEFAULT_REPAIR_POPULATION = 16
DEFAULT_REPAIR_SIGMA = 0.055
DEFAULT_REPAIR_SEED = 4041

# Narrow repair windows around the discovered controller.
DEFAULT_REPAIR_FREQUENCY_WINDOW = 0.012
DEFAULT_REPAIR_STRIDE_WINDOW = 0.06
DEFAULT_REPAIR_LIFT_WINDOW = 0.07
DEFAULT_REPAIR_TIMING_WINDOW = 0.12

DEFAULT_MAXIMUM_HEADING_DEGREES = 10.0
DEFAULT_MAXIMUM_SIDEWAYS_DISPLACEMENT = 0.15
DEFAULT_MAXIMUM_STALLED_FRACTION = 0.25

COLLISION_EPSILON = 1e-12


def load_json(path: Path, description: str) -> dict[str, Any]:
    """Load a required JSON object."""

    return checkpoint_common.load_json(path, description)


def write_json(path: Path, payload: Any) -> None:
    """Write indented JSON and create the parent directory."""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def ensure_new_output_directory(path: Path) -> None:
    """Refuse to overwrite an earlier repair experiment."""

    protected = (
        path / "best_timed_hybrid_cpg.json",
        path / "collision_repair_summary.json",
        path / "discovery_history.json",
        path / "repair_history.json",
    )
    if any(item.exists() for item in protected):
        raise SystemExit(
            "The output directory already contains collision-repair "
            f"results:\n  {path}\nChoose a new --output-directory."
        )
    path.mkdir(parents=True, exist_ok=True)


def directionally_valid(
    evaluation: hybrid.HybridEvaluation,
    maximum_heading_radians: float,
    maximum_sideways_displacement: float,
    maximum_stalled_fraction: float,
) -> bool:
    """Check stability and direction without requiring zero collision."""

    return (
        not evaluation.fell
        and evaluation.forward_displacement > 0.0
        and abs(evaluation.heading_change_radians)
        <= maximum_heading_radians
        and abs(evaluation.sideways_displacement)
        <= maximum_sideways_displacement
        and evaluation.stalled_window_fraction
        <= maximum_stalled_fraction
    )


def exactly_safe(
    evaluation: hybrid.HybridEvaluation,
    maximum_heading_radians: float,
    maximum_sideways_displacement: float,
    maximum_stalled_fraction: float,
) -> bool:
    """Apply the final collision-free acceptance gate."""

    return (
        directionally_valid(
            evaluation,
            maximum_heading_radians,
            maximum_sideways_displacement,
            maximum_stalled_fraction,
        )
        and evaluation.self_collision_fraction <= COLLISION_EPSILON
    )


def discovery_objective(
    evaluation: hybrid.HybridEvaluation,
    maximum_heading_radians: float,
    maximum_sideways_displacement: float,
    maximum_stalled_fraction: float,
) -> float:
    """Reuse the curriculum objective during candidate discovery."""

    return bridge.search_score(
        evaluation,
        maximum_heading_radians,
        maximum_sideways_displacement,
        maximum_stalled_fraction,
    )


def repair_objective(
    evaluation: hybrid.HybridEvaluation,
    maximum_heading_radians: float,
    maximum_sideways_displacement: float,
    maximum_stalled_fraction: float,
) -> float:
    """Prioritize eliminating collision while retaining forward speed."""

    speed = hybrid.average_speed(evaluation)
    score = 100.0 * speed

    # Even a small collision costs more than the speed differences currently
    # separating the candidate controllers.  Once collision reaches zero,
    # CMA-ES naturally ranks the collision-free candidates by speed.
    score -= 100.0 * evaluation.self_collision_fraction
    score -= 4.0 * abs(evaluation.sideways_displacement)
    score -= 1.5 * abs(evaluation.heading_change_radians)
    score -= 3.0 * evaluation.stalled_window_fraction

    if evaluation.fell:
        score -= 20.0
    if evaluation.forward_displacement <= 0.0:
        score -= 10.0 + abs(evaluation.forward_displacement)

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
    score -= 10.0 * heading_excess
    score -= 10.0 * sideways_excess
    score -= 5.0 * stall_excess
    return float(score)


def candidate_payload(
    candidate: np.ndarray,
    evaluation: hybrid.HybridEvaluation,
    generation: int,
    candidate_index: int,
    phase: str,
    initial_path: Path,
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
) -> dict[str, Any]:
    """Build a reproducible checkpoint for discovery or repair."""

    payload = bridge.make_checkpoint_payload(
        stage=0,
        attempt=0,
        generation=generation,
        candidate=candidate,
        evaluation=evaluation,
        parent_checkpoint=initial_path,
        phase_path=phase_path,
        cpg_path=cpg_path,
        phase_payload=phase_payload,
        cpg_payload=cpg_payload,
        baseline=baseline,
        residual_gains=residual_gains,
        cpg_parameters=cpg_parameters,
        cpg_seed=cpg_seed,
        target_distance=target_distance,
        max_evaluation_time=max_evaluation_time,
        progress_window=progress_window,
        accepted=False,
    )
    payload["controller_type"] = "CollisionRepairTimedHybrid"
    payload["collision_repair_phase"] = phase
    payload["candidate_index"] = candidate_index
    payload["optimization_stage"] = f"collision_repair_{phase}"
    return payload


def save_candidate(
    path: Path,
    candidate: np.ndarray,
    evaluation: hybrid.HybridEvaluation,
    generation: int,
    candidate_index: int,
    phase: str,
    initial_path: Path,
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
) -> dict[str, Any]:
    """Save one complete candidate checkpoint."""

    payload = candidate_payload(
        candidate,
        evaluation,
        generation,
        candidate_index,
        phase,
        initial_path,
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
    write_json(path, payload)
    return payload


def normalized_interval(
    physical_limits: tuple[float, float],
    encoding_limits: tuple[float, float],
) -> tuple[float, float]:
    """Convert physical values to the shared normalized encoding."""

    return bridge.normalized_interval(physical_limits, encoding_limits)


def repair_bounds(
    seed_candidate: np.ndarray,
    champion_candidate: np.ndarray,
    residual_gains: tuple[float, ...],
    baseline: hybrid.gait.GaitParameters,
    frequency_window: float,
    stride_window: float,
    lift_window: float,
    timing_window: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct a narrow search box around the near-safe controller."""

    seed_hybrid, seed_phase, _ = bridge.physical_values(
        seed_candidate,
        residual_gains,
        baseline,
    )
    _, champion_phase, _ = bridge.physical_values(
        champion_candidate,
        residual_gains,
        baseline,
    )

    frequency_low = max(
        champion_phase.frequency * 1.001,
        seed_phase.frequency * (1.0 - frequency_window),
    )
    frequency_high = seed_phase.frequency * (1.0 + frequency_window)
    frequency_interval = normalized_interval(
        (
            frequency_low / baseline.frequency,
            frequency_high / baseline.frequency,
        ),
        bridge.FREQUENCY_SCALE_RANGE,
    )

    current_strides = (
        seed_hybrid.front_stride_scale,
        seed_hybrid.middle_stride_scale,
        seed_hybrid.rear_stride_scale,
    )
    geometric_maxima = bridge.hinge_stride_scale_limits(baseline)
    stride_intervals: list[tuple[float, float]] = []
    for current, geometric_maximum in zip(
        current_strides,
        geometric_maxima,
        strict=True,
    ):
        low = max(
            bridge.STRIDE_SCALE_RANGE[0],
            current * (1.0 - stride_window),
        )
        high = min(
            bridge.STRIDE_SCALE_RANGE[1],
            geometric_maximum,
            current * (1.0 + stride_window),
        )
        stride_intervals.append(
            normalized_interval(
                (low, high),
                bridge.STRIDE_SCALE_RANGE,
            )
        )

    current_lifts = (
        seed_hybrid.front_lift_scale,
        seed_hybrid.middle_lift_scale,
        seed_hybrid.rear_lift_scale,
    )
    lift_intervals: list[tuple[float, float]] = []
    for current in current_lifts:
        low = max(
            bridge.LIFT_SCALE_RANGE[0],
            current * (1.0 - lift_window),
        )
        high = min(
            bridge.LIFT_SCALE_RANGE[1],
            current * (1.0 + lift_window),
        )
        lift_intervals.append(
            normalized_interval((low, high), bridge.LIFT_SCALE_RANGE)
        )

    timing_intervals = [
        (
            max(0.0, float(value) - timing_window),
            min(1.0, float(value) + timing_window),
        )
        for value in seed_candidate[7:11]
    ]
    intervals = [
        frequency_interval,
        *stride_intervals,
        *lift_intervals,
        *timing_intervals,
    ]
    lower = np.asarray([item[0] for item in intervals], dtype=float)
    upper = np.asarray([item[1] for item in intervals], dtype=float)
    centre = np.clip(seed_candidate.copy(), lower, upper)
    return lower, upper, centre


def run_discovery(
    model: hybrid.mujoco.MjModel,
    champion_candidate: np.ndarray,
    champion_evaluation: hybrid.HybridEvaluation,
    residual_gains: tuple[float, ...],
    baseline: hybrid.gait.GaitParameters,
    cpg_parameters: np.ndarray,
    cpg_seed: int,
    generations: int,
    population: int,
    sigma: float,
    seed: int,
    frequency_step: float,
    maximum_discovery_collision: float,
    minimum_discovery_speed_ratio: float,
    target_distance: float,
    max_evaluation_time: float,
    progress_window: float,
    maximum_heading_radians: float,
    maximum_sideways_displacement: float,
    maximum_stalled_fraction: float,
    output_directory: Path,
    initial_path: Path,
    phase_path: Path,
    cpg_path: Path,
    phase_payload: dict[str, Any],
    cpg_payload: dict[str, Any],
) -> tuple[np.ndarray | None, hybrid.HybridEvaluation | None]:
    """Find and save a fast candidate with only a little collision."""

    lower, upper, centre, frequency_interval = (
        bridge.stage_bounds_and_centre(
            champion_candidate,
            residual_gains,
            baseline,
            frequency_step,
            0.90,
            bridge.DEFAULT_STRIDE_WINDOW,
            bridge.DEFAULT_LIFT_WINDOW,
            bridge.DEFAULT_TIMING_WINDOW,
        )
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

    champion_speed = hybrid.average_speed(champion_evaluation)
    minimum_speed = champion_speed * minimum_discovery_speed_ratio
    promising: list[tuple[np.ndarray, hybrid.HybridEvaluation, int, int]] = []
    history: list[dict[str, Any]] = []

    print("\nPhase 1: discovering fast, low-collision candidates")
    print(
        "Discovery frequency interval: "
        f"{frequency_interval[0]:.6f}-{frequency_interval[1]:.6f} Hz"
    )

    for generation in range(1, generations + 1):
        asked = strategy.ask()
        candidates = [np.asarray(item, dtype=float) for item in asked]
        if generation == 1:
            candidates[0] = centre.copy()
        losses: list[float] = []

        for candidate_index, candidate in enumerate(candidates, start=1):
            evaluation = bridge.evaluate(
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
            objective = discovery_objective(
                evaluation,
                maximum_heading_radians,
                maximum_sideways_displacement,
                maximum_stalled_fraction,
            )
            losses.append(-objective if math.isfinite(objective) else 1e6)

            speed = hybrid.average_speed(evaluation)
            viable = directionally_valid(
                evaluation,
                maximum_heading_radians,
                maximum_sideways_displacement,
                maximum_stalled_fraction,
            )
            near_safe = (
                viable
                and evaluation.self_collision_fraction
                <= maximum_discovery_collision
                and speed >= minimum_speed
            )
            _, phase_parameters, _ = bridge.physical_values(
                candidate,
                residual_gains,
                baseline,
            )
            print(
                f"Discovery generation {generation:03d} | "
                f"candidate {candidate_index:02d}/{population:02d} | "
                f"frequency {phase_parameters.frequency:.4f} Hz | "
                f"speed {speed:+.4f} m/s | "
                f"collision {evaluation.self_collision_fraction:.3f} | "
                "heading "
                f"{math.degrees(evaluation.heading_change_radians):+.1f} deg | "
                f"near-safe {near_safe}"
            )

            if near_safe:
                promising.append(
                    (
                        candidate.copy(),
                        evaluation,
                        generation,
                        candidate_index,
                    )
                )
                save_candidate(
                    output_directory
                    / "discovery_candidates"
                    / (
                        f"generation_{generation:03d}_"
                        f"candidate_{candidate_index:02d}.json"
                    ),
                    candidate,
                    evaluation,
                    generation,
                    candidate_index,
                    "discovery",
                    initial_path,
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
        faster = [
            item
            for item in promising
            if hybrid.average_speed(item[1]) > champion_speed
        ]
        history.append(
            {
                "generation": generation,
                "promising_candidates_so_far": len(promising),
                "faster_than_champion_so_far": len(faster),
                "best_promising_speed": (
                    max(hybrid.average_speed(item[1]) for item in promising)
                    if promising
                    else None
                ),
                "lowest_faster_collision": (
                    min(
                        item[1].self_collision_fraction
                        for item in faster
                    )
                    if faster
                    else None
                ),
            }
        )
        write_json(output_directory / "discovery_history.json", history)

    faster = [
        item
        for item in promising
        if hybrid.average_speed(item[1]) > champion_speed
    ]
    if not faster:
        return None, None

    # First minimize collision among controllers that are already faster;
    # break near-ties using speed.
    faster.sort(
        key=lambda item: (
            item[1].self_collision_fraction,
            -hybrid.average_speed(item[1]),
        )
    )
    candidate, evaluation, generation, candidate_index = faster[0]
    save_candidate(
        output_directory / "selected_repair_seed.json",
        candidate,
        evaluation,
        generation,
        candidate_index,
        "selected_repair_seed",
        initial_path,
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
    return candidate, evaluation


def run_repair(
    model: hybrid.mujoco.MjModel,
    seed_candidate: np.ndarray,
    seed_evaluation: hybrid.HybridEvaluation,
    champion_candidate: np.ndarray,
    champion_evaluation: hybrid.HybridEvaluation,
    residual_gains: tuple[float, ...],
    baseline: hybrid.gait.GaitParameters,
    cpg_parameters: np.ndarray,
    cpg_seed: int,
    generations: int,
    population: int,
    sigma: float,
    seed: int,
    frequency_window: float,
    stride_window: float,
    lift_window: float,
    timing_window: float,
    target_distance: float,
    max_evaluation_time: float,
    progress_window: float,
    maximum_heading_radians: float,
    maximum_sideways_displacement: float,
    maximum_stalled_fraction: float,
    output_directory: Path,
    initial_path: Path,
    phase_path: Path,
    cpg_path: Path,
    phase_payload: dict[str, Any],
    cpg_payload: dict[str, Any],
) -> tuple[np.ndarray | None, hybrid.HybridEvaluation | None]:
    """Locally remove collision while maximizing retained speed."""

    lower, upper, centre = repair_bounds(
        seed_candidate,
        champion_candidate,
        residual_gains,
        baseline,
        frequency_window,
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

    champion_speed = hybrid.average_speed(champion_evaluation)
    best_safe_candidate: np.ndarray | None = None
    best_safe_evaluation: hybrid.HybridEvaluation | None = None
    best_near_candidate = seed_candidate.copy()
    best_near_evaluation = seed_evaluation
    history: list[dict[str, Any]] = []

    print("\nPhase 2: repairing collision around the selected seed")
    print(
        "Repair seed speed/collision: "
        f"{hybrid.average_speed(seed_evaluation):.4f} m/s / "
        f"{seed_evaluation.self_collision_fraction:.4f}"
    )

    for generation in range(1, generations + 1):
        asked = strategy.ask()
        candidates = [np.asarray(item, dtype=float) for item in asked]
        if generation == 1:
            candidates[0] = centre.copy()
        losses: list[float] = []
        generation_safe = 0

        for candidate_index, candidate in enumerate(candidates, start=1):
            evaluation = bridge.evaluate(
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
            objective = repair_objective(
                evaluation,
                maximum_heading_radians,
                maximum_sideways_displacement,
                maximum_stalled_fraction,
            )
            losses.append(-objective if math.isfinite(objective) else 1e6)

            speed = hybrid.average_speed(evaluation)
            safe = exactly_safe(
                evaluation,
                maximum_heading_radians,
                maximum_sideways_displacement,
                maximum_stalled_fraction,
            )
            if safe:
                generation_safe += 1

            _, phase_parameters, _ = bridge.physical_values(
                candidate,
                residual_gains,
                baseline,
            )
            print(
                f"Repair generation {generation:03d} | "
                f"candidate {candidate_index:02d}/{population:02d} | "
                f"frequency {phase_parameters.frequency:.4f} Hz | "
                f"speed {speed:+.4f} m/s | "
                f"collision {evaluation.self_collision_fraction:.4f} | "
                f"safe {safe}"
            )

            near_key = (
                evaluation.self_collision_fraction,
                -speed,
            )
            current_near_key = (
                best_near_evaluation.self_collision_fraction,
                -hybrid.average_speed(best_near_evaluation),
            )
            if (
                directionally_valid(
                    evaluation,
                    maximum_heading_radians,
                    maximum_sideways_displacement,
                    maximum_stalled_fraction,
                )
                and near_key < current_near_key
            ):
                best_near_candidate = candidate.copy()
                best_near_evaluation = evaluation
                save_candidate(
                    output_directory / "best_near_safe_repair.json",
                    candidate,
                    evaluation,
                    generation,
                    candidate_index,
                    "repair_near_safe",
                    initial_path,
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

            if safe and (
                best_safe_evaluation is None
                or speed > hybrid.average_speed(best_safe_evaluation)
            ):
                best_safe_candidate = candidate.copy()
                best_safe_evaluation = evaluation
                save_candidate(
                    output_directory / "best_collision_free_repair.json",
                    candidate,
                    evaluation,
                    generation,
                    candidate_index,
                    "repair_collision_free",
                    initial_path,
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
        history.append(
            {
                "generation": generation,
                "collision_free_candidates": generation_safe,
                "best_collision_free_speed": (
                    hybrid.average_speed(best_safe_evaluation)
                    if best_safe_evaluation is not None
                    else None
                ),
                "best_near_safe_speed": hybrid.average_speed(
                    best_near_evaluation
                ),
                "best_near_safe_collision": (
                    best_near_evaluation.self_collision_fraction
                ),
                "champion_speed": champion_speed,
            }
        )
        write_json(output_directory / "repair_history.json", history)

        best_speed = (
            hybrid.average_speed(best_safe_evaluation)
            if best_safe_evaluation is not None
            else 0.0
        )
        print(
            f"Repair generation {generation:03d} complete | "
            f"best collision-free speed {best_speed:.4f} m/s"
        )

    return best_safe_candidate, best_safe_evaluation


def parse_arguments() -> argparse.Namespace:
    """Parse collision-repair options."""

    parser = argparse.ArgumentParser(
        description=(
            "Discover fast low-collision tripod gaits, then repair them to "
            "zero measured self-collision."
        )
    )
    parser.add_argument(
        "--initial-checkpoint",
        type=Path,
        default=DEFAULT_INITIAL_CHECKPOINT,
    )
    parser.add_argument("--phase-gait", type=Path, default=DEFAULT_PHASE_GAIT)
    parser.add_argument("--na-cpg", type=Path, default=DEFAULT_NA_CPG)
    parser.add_argument(
        "--discovery-frequency-step",
        type=float,
        default=DEFAULT_DISCOVERY_FREQUENCY_STEP,
    )
    parser.add_argument(
        "--discovery-generations",
        type=int,
        default=DEFAULT_DISCOVERY_GENERATIONS,
    )
    parser.add_argument(
        "--discovery-population",
        type=int,
        default=DEFAULT_DISCOVERY_POPULATION,
    )
    parser.add_argument(
        "--discovery-sigma",
        type=float,
        default=DEFAULT_DISCOVERY_SIGMA,
    )
    parser.add_argument(
        "--discovery-seed",
        type=int,
        default=DEFAULT_DISCOVERY_SEED,
    )
    parser.add_argument(
        "--maximum-discovery-collision",
        type=float,
        default=DEFAULT_MAXIMUM_DISCOVERY_COLLISION,
    )
    parser.add_argument(
        "--minimum-discovery-speed-ratio",
        type=float,
        default=DEFAULT_MINIMUM_DISCOVERY_SPEED_RATIO,
    )
    parser.add_argument(
        "--repair-generations",
        type=int,
        default=DEFAULT_REPAIR_GENERATIONS,
    )
    parser.add_argument(
        "--repair-population",
        type=int,
        default=DEFAULT_REPAIR_POPULATION,
    )
    parser.add_argument(
        "--repair-sigma",
        type=float,
        default=DEFAULT_REPAIR_SIGMA,
    )
    parser.add_argument(
        "--repair-seed",
        type=int,
        default=DEFAULT_REPAIR_SEED,
    )
    parser.add_argument(
        "--repair-frequency-window",
        type=float,
        default=DEFAULT_REPAIR_FREQUENCY_WINDOW,
    )
    parser.add_argument(
        "--repair-stride-window",
        type=float,
        default=DEFAULT_REPAIR_STRIDE_WINDOW,
    )
    parser.add_argument(
        "--repair-lift-window",
        type=float,
        default=DEFAULT_REPAIR_LIFT_WINDOW,
    )
    parser.add_argument(
        "--repair-timing-window",
        type=float,
        default=DEFAULT_REPAIR_TIMING_WINDOW,
    )
    parser.add_argument("--target-distance", type=float, default=TARGET_DISTANCE)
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
    integer_positive = (
        "discovery_generations",
        "discovery_population",
        "repair_generations",
        "repair_population",
    )
    for name in integer_positive:
        if getattr(arguments, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive.")
    if arguments.discovery_population < 4 or arguments.repair_population < 4:
        parser.error("Both populations must be at least 4.")
    if arguments.discovery_sigma <= 0.0 or arguments.repair_sigma <= 0.0:
        parser.error("Both sigma values must be positive.")
    if not 0.0 < arguments.discovery_frequency_step < 1.0:
        parser.error("--discovery-frequency-step must be between 0 and 1.")
    if not 0.0 <= arguments.maximum_discovery_collision <= 1.0:
        parser.error("--maximum-discovery-collision must be between 0 and 1.")
    if not 0.0 < arguments.minimum_discovery_speed_ratio <= 1.0:
        parser.error("--minimum-discovery-speed-ratio must be in (0, 1].")
    for name in (
        "repair_frequency_window",
        "repair_stride_window",
        "repair_lift_window",
        "repair_timing_window",
    ):
        if not 0.0 < getattr(arguments, name) < 1.0:
            parser.error(f"--{name.replace('_', '-')} must be between 0 and 1.")
    if arguments.target_distance <= 0.0:
        parser.error("--target-distance must be positive.")
    if arguments.max_evaluation_time <= 0.0:
        parser.error("--max-evaluation-time must be positive.")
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
    """Run discovery, collision repair, and strict final selection."""

    arguments = parse_arguments()
    bridge.configure_evaluator()

    initial_path = arguments.initial_checkpoint.resolve()
    phase_path = arguments.phase_gait.resolve()
    cpg_path = arguments.na_cpg.resolve()
    output_directory = arguments.output_directory.resolve()
    ensure_new_output_directory(output_directory)

    initial_payload = load_json(
        initial_path,
        "initial timed-hybrid checkpoint",
    )
    champion_candidate, residual_gains = bridge.load_initial_state(
        initial_payload
    )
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
    if cpg_payload.get("cpg_dt") is not None:
        hybrid.na_cpg.CPG_DT = float(cpg_payload["cpg_dt"])

    hybrid.mujoco.set_mjcb_control(None)
    model = hybrid.gait.create_model()
    maximum_heading_radians = math.radians(
        arguments.maximum_heading_degrees
    )

    champion_evaluation = bridge.evaluate(
        model,
        champion_candidate,
        residual_gains,
        baseline,
        cpg_parameters,
        cpg_seed,
        arguments.target_distance,
        arguments.max_evaluation_time,
        arguments.progress_window,
    )
    if not exactly_safe(
        champion_evaluation,
        maximum_heading_radians,
        arguments.maximum_sideways_displacement,
        arguments.maximum_stalled_fraction,
    ):
        raise SystemExit("The protected initial champion failed its safety gate.")

    champion_speed = hybrid.average_speed(champion_evaluation)
    shutil.copy2(
        initial_path,
        output_directory / "initial_champion.json",
    )
    shutil.copy2(
        initial_path,
        output_directory / "best_timed_hybrid_cpg.json",
    )

    print(f"Loaded protected champion from: {initial_path}")
    print(f"Champion speed: {champion_speed:.6f} m/s")
    print("Final winner must have zero measured self-collision.")
    print("This experiment is headless; no replay window will be opened.")

    repair_seed, repair_seed_evaluation = run_discovery(
        model,
        champion_candidate,
        champion_evaluation,
        residual_gains,
        baseline,
        cpg_parameters,
        cpg_seed,
        arguments.discovery_generations,
        arguments.discovery_population,
        arguments.discovery_sigma,
        arguments.discovery_seed,
        arguments.discovery_frequency_step,
        arguments.maximum_discovery_collision,
        arguments.minimum_discovery_speed_ratio,
        arguments.target_distance,
        arguments.max_evaluation_time,
        arguments.progress_window,
        maximum_heading_radians,
        arguments.maximum_sideways_displacement,
        arguments.maximum_stalled_fraction,
        output_directory,
        initial_path,
        phase_path,
        cpg_path,
        phase_payload,
        cpg_payload,
    )

    if repair_seed is None or repair_seed_evaluation is None:
        summary = {
            "status": "no_faster_low_collision_seed_found",
            "champion_speed": champion_speed,
            "final_speed": champion_speed,
            "improved": False,
            "final_checkpoint": str(
                output_directory / "best_timed_hybrid_cpg.json"
            ),
        }
        write_json(
            output_directory / "collision_repair_summary.json",
            summary,
        )
        print("\nNo faster low-collision repair seed was found.")
        print("The protected champion remains unchanged.")
        return

    repaired_candidate, repaired_evaluation = run_repair(
        model,
        repair_seed,
        repair_seed_evaluation,
        champion_candidate,
        champion_evaluation,
        residual_gains,
        baseline,
        cpg_parameters,
        cpg_seed,
        arguments.repair_generations,
        arguments.repair_population,
        arguments.repair_sigma,
        arguments.repair_seed,
        arguments.repair_frequency_window,
        arguments.repair_stride_window,
        arguments.repair_lift_window,
        arguments.repair_timing_window,
        arguments.target_distance,
        arguments.max_evaluation_time,
        arguments.progress_window,
        maximum_heading_radians,
        arguments.maximum_sideways_displacement,
        arguments.maximum_stalled_fraction,
        output_directory,
        initial_path,
        phase_path,
        cpg_path,
        phase_payload,
        cpg_payload,
    )

    repaired_speed = (
        hybrid.average_speed(repaired_evaluation)
        if repaired_evaluation is not None
        else 0.0
    )
    improved = (
        repaired_candidate is not None
        and repaired_evaluation is not None
        and repaired_speed > champion_speed
        and exactly_safe(
            repaired_evaluation,
            maximum_heading_radians,
            arguments.maximum_sideways_displacement,
            arguments.maximum_stalled_fraction,
        )
    )

    if improved and repaired_candidate is not None and repaired_evaluation is not None:
        winner = save_candidate(
            output_directory / "best_timed_hybrid_cpg.json",
            repaired_candidate,
            repaired_evaluation,
            arguments.repair_generations,
            0,
            "accepted_repaired_winner",
            initial_path,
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
        )
        winner["accepted_repaired_winner"] = True
        write_json(
            output_directory / "best_timed_hybrid_cpg.json",
            winner,
        )
        status = "faster_collision_free_controller_found"
        final_speed = repaired_speed
        final_evaluation = repaired_evaluation
    else:
        status = "repair_did_not_beat_protected_champion"
        final_speed = champion_speed
        final_evaluation = champion_evaluation

    summary = {
        "status": status,
        "champion_speed": champion_speed,
        "selected_seed_speed": hybrid.average_speed(
            repair_seed_evaluation
        ),
        "selected_seed_collision_fraction": (
            repair_seed_evaluation.self_collision_fraction
        ),
        "best_repaired_collision_free_speed": (
            repaired_speed if repaired_evaluation is not None else None
        ),
        "improved": improved,
        "final_speed": final_speed,
        "estimated_three_metre_time": (
            arguments.target_distance / final_speed
            if final_speed > 0.0
            else None
        ),
        "final_evaluation": asdict(final_evaluation),
        "final_checkpoint": str(
            output_directory / "best_timed_hybrid_cpg.json"
        ),
    }
    write_json(
        output_directory / "collision_repair_summary.json",
        summary,
    )

    print("\nCollision-repair experiment finished.")
    print(f"Status: {status}")
    print(f"Protected champion speed: {champion_speed:.6f} m/s")
    print(
        "Selected seed speed/collision: "
        f"{hybrid.average_speed(repair_seed_evaluation):.6f} m/s / "
        f"{repair_seed_evaluation.self_collision_fraction:.6f}"
    )
    if repaired_evaluation is not None:
        print(
            "Best repaired collision-free speed: "
            f"{repaired_speed:.6f} m/s"
        )
    print(f"Final accepted speed: {final_speed:.6f} m/s")
    print(
        "Saved final checkpoint to: "
        f"{output_directory / 'best_timed_hybrid_cpg.json'}"
    )


if __name__ == "__main__":
    main()

"""Evolve a phase-tripod gait with bounded NA-CPG residual corrections.

Generation zero is exactly the validated phase gait because every residual
gain is zero and every phase-gait scale is one. The saved NA-CPG supplies
bounded correction signals, but it cannot replace the reliable tripod gait.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import torch

import evolve_na_cpg as na_cpg
import evolve_tripod_gait as gait


SCRIPT_DIRECTORY = Path(__file__).resolve().parent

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
DEFAULT_OUTPUT_DIRECTORY = SCRIPT_DIRECTORY / "hybrid_cpg_results"

TARGET_DISTANCE = 3.0
MAX_EVALUATION_TIME = 30.0
PROGRESS_WINDOW = 5.0
MINIMUM_BASELINE_SPEED = 0.025

CPG_BLEND_DURATION = 1.0
MAX_SWING_RESIDUAL = 0.10
MAX_LIFT_RESIDUAL = 0.15

FREQUENCY_SCALE_RANGE = (0.85, 1.60)
STRIDE_SCALE_RANGE = (0.85, 1.15)
LIFT_SCALE_RANGE = (0.85, 1.15)
RESIDUAL_GAIN_RANGE = (-1.0, 1.0)

SIDEWAYS_WEIGHT = 1.50
YAW_WEIGHT = 0.35
TILT_WEIGHT = 0.20
SELF_COLLISION_WEIGHT = 0.50
STALL_FRACTION_WEIGHT = 0.50
BACKWARD_PROGRESS_WEIGHT = 1.00

MAX_ACCEPTABLE_COLLISION_FRACTION = 0.10
EXCESSIVE_COLLISION_PENALTY = 2.00
MIN_PROGRESS_PER_WINDOW = 0.01

TARGET_COMPLETION_BONUS = 3.00
TARGET_TIME_BONUS_WEIGHT = 1.00

PARAMETER_COUNT = 19


@dataclass(frozen=True)
class HybridParameters:
    """Small, bounded search space around the validated tripod gait."""

    frequency_scale: float
    front_stride_scale: float
    middle_stride_scale: float
    rear_stride_scale: float
    front_lift_scale: float
    middle_lift_scale: float
    rear_lift_scale: float
    residual_gains: tuple[float, ...]


@dataclass(frozen=True)
class HybridEvaluation:
    """Measurements and goal-based fitness for one candidate."""

    score: float
    forward_displacement: float
    sideways_displacement: float
    horizontal_distance: float
    heading_change_radians: float
    maximum_tilt_radians: float
    minimum_body_height: float
    self_collision_fraction: float
    walking_time: float
    fell: bool
    reached_target: bool
    completion_time: float | None
    progress_windows: tuple[float, ...]
    stalled_window_fraction: float
    backward_progress: float


def scale(value: float, limits: tuple[float, float]) -> float:
    """Convert a normalized value into a bounded physical value."""

    lower, upper = limits
    clipped = float(np.clip(value, 0.0, 1.0))
    return lower + clipped * (upper - lower)


def normalize(value: float, limits: tuple[float, float]) -> float:
    """Convert a bounded physical value into the normalized CMA space."""

    lower, upper = limits
    return (value - lower) / (upper - lower)


def initial_candidate() -> np.ndarray:
    """Return the exact validated gait: unit scales and zero residuals."""

    return np.array(
        [
            normalize(1.0, FREQUENCY_SCALE_RANGE),
            normalize(1.0, STRIDE_SCALE_RANGE),
            normalize(1.0, STRIDE_SCALE_RANGE),
            normalize(1.0, STRIDE_SCALE_RANGE),
            normalize(1.0, LIFT_SCALE_RANGE),
            normalize(1.0, LIFT_SCALE_RANGE),
            normalize(1.0, LIFT_SCALE_RANGE),
            *(
                normalize(0.0, RESIDUAL_GAIN_RANGE)
                for _ in range(12)
            ),
        ],
        dtype=float,
    )


def decode_candidate(candidate: np.ndarray | list[float]) -> HybridParameters:
    """Decode the 19 normalized hybrid-controller parameters."""

    if len(candidate) != PARAMETER_COUNT:
        raise ValueError(
            f"Expected {PARAMETER_COUNT} parameters, received {len(candidate)}."
        )

    return HybridParameters(
        frequency_scale=scale(candidate[0], FREQUENCY_SCALE_RANGE),
        front_stride_scale=scale(candidate[1], STRIDE_SCALE_RANGE),
        middle_stride_scale=scale(candidate[2], STRIDE_SCALE_RANGE),
        rear_stride_scale=scale(candidate[3], STRIDE_SCALE_RANGE),
        front_lift_scale=scale(candidate[4], LIFT_SCALE_RANGE),
        middle_lift_scale=scale(candidate[5], LIFT_SCALE_RANGE),
        rear_lift_scale=scale(candidate[6], LIFT_SCALE_RANGE),
        residual_gains=tuple(
            scale(value, RESIDUAL_GAIN_RANGE)
            for value in candidate[7:19]
        ),
    )


def load_phase_gait(path: Path) -> tuple[gait.GaitParameters, dict[str, Any]]:
    """Load the verified speed-optimized phase gait."""

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise SystemExit(f"Could not find the phase-gait checkpoint:\n  {path}") from error
    except json.JSONDecodeError as error:
        raise SystemExit(f"The phase-gait file is invalid JSON: {error}") from error

    values = payload.get("parameters")
    if not isinstance(values, dict):
        raise SystemExit("The phase-gait checkpoint has no parameters object.")

    try:
        parameters = gait.GaitParameters(**values)
    except (TypeError, ValueError) as error:
        raise SystemExit(f"Invalid phase-gait parameters: {error}") from error

    return parameters, payload


def load_fixed_na_cpg(
    path: Path,
) -> tuple[np.ndarray, int, dict[str, Any]]:
    """Load the previously evolved NA-CPG as a fixed signal generator."""

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise SystemExit(f"Could not find the NA-CPG checkpoint:\n  {path}") from error
    except json.JSONDecodeError as error:
        raise SystemExit(f"The NA-CPG file is invalid JSON: {error}") from error

    values = np.asarray(payload.get("flat_parameters", []), dtype=float)
    if values.shape != (60,) or not np.all(np.isfinite(values)):
        raise SystemExit("The NA-CPG checkpoint must contain 60 finite parameters.")

    return values, int(payload.get("cpg_seed", 42)), payload


def scaled_phase_parameters(
    baseline: gait.GaitParameters,
    hybrid: HybridParameters,
) -> gait.GaitParameters:
    """Apply conservative frequency, stride, and lift scaling."""

    def scaled_lift(angle: float, amount: float) -> float:
        distance_from_ground = angle - gait.GROUND_ANGLE
        return float(
            np.clip(
                gait.GROUND_ANGLE + distance_from_ground * amount,
                gait.GROUND_ANGLE,
                -0.15,
            )
        )

    return gait.GaitParameters(
        frequency=baseline.frequency * hybrid.frequency_scale,
        front_stride=baseline.front_stride * hybrid.front_stride_scale,
        middle_stride=baseline.middle_stride * hybrid.middle_stride_scale,
        rear_stride=baseline.rear_stride * hybrid.rear_stride_scale,
        front_raised_angle=scaled_lift(
            baseline.front_raised_angle,
            hybrid.front_lift_scale,
        ),
        middle_raised_angle=scaled_lift(
            baseline.middle_raised_angle,
            hybrid.middle_lift_scale,
        ),
        rear_raised_angle=scaled_lift(
            baseline.rear_raised_angle,
            hybrid.rear_lift_scale,
        ),
        front_base_angle=baseline.front_base_angle,
        rear_base_angle=baseline.rear_base_angle,
    )


def create_fixed_cpg(
    actuator_count: int,
    seed: int,
    flat_parameters: np.ndarray,
) -> na_cpg.NaCPG:
    """Create and restore one deterministic ARIEL NA-CPG."""

    cpg = na_cpg.create_cpg(actuator_count, seed)
    na_cpg.set_cpg_candidate(cpg, flat_parameters)
    return cpg


def make_hybrid_controller(
    cpg: na_cpg.NaCPG,
    phase_parameters: gait.GaitParameters,
    hybrid: HybridParameters,
) -> tuple[
    Callable[[mujoco.MjModel, mujoco.MjData], None],
    dict[str, bool | float | np.ndarray],
]:
    """Combine the trusted phase gait with bounded NA-CPG residuals."""

    phase_controller = gait.make_controller(phase_parameters)
    state: dict[str, bool | float | np.ndarray] = {
        "started": False,
        "invalid": False,
        "next_update": gait.WALK_START_TIME,
        "outputs": np.zeros(12, dtype=float),
    }

    def controller(model: mujoco.MjModel, data: mujoco.MjData) -> None:
        phase_controller(model, data)

        if data.time < gait.WALK_START_TIME:
            return

        if not bool(state["started"]):
            with torch.no_grad():
                cpg.reset()
            state["started"] = True
            state["next_update"] = float(data.time)

        next_update = float(state["next_update"])
        if data.time + 1e-12 >= next_update:
            try:
                with torch.no_grad():
                    raw_outputs = (
                        cpg.forward(time=data.time)
                        .detach()
                        .cpu()
                        .numpy()
                        .astype(float)
                        .reshape(-1)
                    )
                if raw_outputs.shape != (12,) or not np.all(
                    np.isfinite(raw_outputs)
                ):
                    raise ValueError("Invalid NA-CPG output.")

                state["outputs"] = np.clip(
                    raw_outputs / (math.pi / 2),
                    -1.0,
                    1.0,
                )
            except (RuntimeError, ValueError, FloatingPointError):
                state["invalid"] = True
                state["outputs"] = np.zeros(12, dtype=float)

            while next_update <= data.time:
                next_update += na_cpg.CPG_DT
            state["next_update"] = next_update

        walking_time = data.time - gait.WALK_START_TIME
        blend = min(max(walking_time / CPG_BLEND_DURATION, 0.0), 1.0)
        outputs = np.asarray(state["outputs"], dtype=float)
        controls = np.asarray(data.ctrl, dtype=float).copy()

        for actuator_index in range(12):
            limit = (
                MAX_SWING_RESIDUAL
                if actuator_index % 2 == 0
                else MAX_LIFT_RESIDUAL
            )
            residual = (
                blend
                * hybrid.residual_gains[actuator_index]
                * limit
                * outputs[actuator_index]
            )
            controls[actuator_index] = float(
                np.clip(
                    controls[actuator_index] + residual,
                    -math.pi / 2,
                    math.pi / 2,
                )
            )

        data.ctrl[:] = controls

    return controller, state


def failed_evaluation(height: float) -> HybridEvaluation:
    """Return a consistent failed-candidate result."""

    return HybridEvaluation(
        score=-gait.FALL_PENALTY,
        forward_displacement=0.0,
        sideways_displacement=0.0,
        horizontal_distance=0.0,
        heading_change_radians=0.0,
        maximum_tilt_radians=0.0,
        minimum_body_height=height,
        self_collision_fraction=1.0,
        walking_time=0.0,
        fell=True,
        reached_target=False,
        completion_time=None,
        progress_windows=(),
        stalled_window_fraction=1.0,
        backward_progress=0.0,
    )


def evaluate_candidate(
    model: mujoco.MjModel,
    candidate: np.ndarray | list[float],
    baseline: gait.GaitParameters,
    cpg_parameters: np.ndarray,
    cpg_seed: int,
    target_distance: float,
    max_evaluation_time: float,
    progress_window: float,
) -> HybridEvaluation:
    """Evaluate one hybrid candidate headlessly."""

    hybrid = decode_candidate(candidate)
    phase_parameters = scaled_phase_parameters(baseline, hybrid)

    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    gait.set_initial_standing_pose(model, data, phase_parameters)

    try:
        cpg = create_fixed_cpg(model.nu, cpg_seed, cpg_parameters)
    except (RuntimeError, ValueError):
        return failed_evaluation(float(data.qpos[2]))

    controller, controller_state = make_hybrid_controller(
        cpg,
        phase_parameters,
        hybrid,
    )
    mujoco.set_mjcb_control(controller)

    walking_start_position: np.ndarray | None = None
    walking_start_yaw: float | None = None
    minimum_body_height = float(data.qpos[2])
    maximum_tilt = 0.0
    walking_steps = 0
    collision_steps = 0
    fell = False
    reached_target = False
    completion_time: float | None = None
    progress_windows: list[float] = []
    previous_window_forward = 0.0
    next_progress_time = progress_window
    end_time = gait.WALK_START_TIME + max_evaluation_time

    try:
        while data.time < end_time:
            mujoco.mj_step(model, data)

            if (
                walking_start_position is None
                and data.time >= gait.WALK_START_TIME
            ):
                walking_start_position = data.qpos[:3].copy()
                walking_start_yaw = gait.yaw_from_qpos(data)
                minimum_body_height = float(data.qpos[2])

            if data.time < gait.WALK_START_TIME:
                continue
            if walking_start_position is None:
                continue

            walking_steps += 1
            walking_time = data.time - gait.WALK_START_TIME
            current_forward = float(
                data.qpos[1] - walking_start_position[1]
            )

            while walking_time + 1e-12 >= next_progress_time:
                progress_windows.append(
                    current_forward - previous_window_forward
                )
                previous_window_forward = current_forward
                next_progress_time += progress_window

            minimum_body_height = min(
                minimum_body_height,
                float(data.qpos[2]),
            )
            roll, pitch = gait.roll_pitch_from_qpos(data)
            maximum_tilt = max(maximum_tilt, math.hypot(roll, pitch))

            if gait.has_robot_self_collision(model, data):
                collision_steps += 1

            if (
                data.qpos[2] < gait.FALL_HEIGHT
                or bool(controller_state["invalid"])
                or not np.all(np.isfinite(data.qpos))
            ):
                fell = True
                break

            if current_forward >= target_distance:
                reached_target = True
                completion_time = float(walking_time)
                break
    finally:
        mujoco.set_mjcb_control(None)

    if walking_start_position is None or walking_start_yaw is None:
        return failed_evaluation(minimum_body_height)

    displacement = data.qpos[:3] - walking_start_position
    sideways = float(displacement[0])
    forward = float(displacement[1])
    horizontal = math.hypot(sideways, forward)
    heading = gait.angle_difference(
        gait.yaw_from_qpos(data),
        walking_start_yaw,
    )
    collision_fraction = (
        collision_steps / walking_steps if walking_steps > 0 else 1.0
    )
    walking_time = max(data.time - gait.WALK_START_TIME, 0.0)

    if reached_target and forward != previous_window_forward:
        progress_windows.append(forward - previous_window_forward)

    stalled_windows = sum(
        value < MIN_PROGRESS_PER_WINDOW for value in progress_windows
    )
    stalled_fraction = (
        stalled_windows / len(progress_windows)
        if progress_windows
        else 1.0
    )
    backward_progress = sum(
        max(0.0, -value) for value in progress_windows
    )
    tilt_excess = max(0.0, maximum_tilt - gait.TILT_ALLOWANCE)

    score = (
        forward
        - SIDEWAYS_WEIGHT * abs(sideways)
        - YAW_WEIGHT * abs(heading)
        - TILT_WEIGHT * tilt_excess
        - SELF_COLLISION_WEIGHT * collision_fraction
        - STALL_FRACTION_WEIGHT * stalled_fraction
        - BACKWARD_PROGRESS_WEIGHT * backward_progress
    )

    if collision_fraction > MAX_ACCEPTABLE_COLLISION_FRACTION:
        score -= EXCESSIVE_COLLISION_PENALTY + collision_fraction

    if reached_target and completion_time is not None:
        remaining_fraction = max(
            0.0,
            1.0 - completion_time / max_evaluation_time,
        )
        score += (
            TARGET_COMPLETION_BONUS
            + TARGET_TIME_BONUS_WEIGHT * remaining_fraction
        )

    if fell:
        unfinished_fraction = max(
            0.0,
            1.0 - walking_time / max_evaluation_time,
        )
        score -= gait.FALL_PENALTY * (1.0 + unfinished_fraction)

    return HybridEvaluation(
        score=float(score),
        forward_displacement=forward,
        sideways_displacement=sideways,
        horizontal_distance=horizontal,
        heading_change_radians=float(heading),
        maximum_tilt_radians=float(maximum_tilt),
        minimum_body_height=float(minimum_body_height),
        self_collision_fraction=float(collision_fraction),
        walking_time=float(walking_time),
        fell=fell,
        reached_target=reached_target,
        completion_time=completion_time,
        progress_windows=tuple(float(value) for value in progress_windows),
        stalled_window_fraction=float(stalled_fraction),
        backward_progress=float(backward_progress),
    )


def average_speed(evaluation: HybridEvaluation) -> float:
    """Return average forward speed in metres per second."""

    if evaluation.walking_time <= 0.0:
        return 0.0
    return evaluation.forward_displacement / evaluation.walking_time


def save_best(
    output_directory: Path,
    generation: int,
    candidate: np.ndarray,
    evaluation: HybridEvaluation,
    baseline: gait.GaitParameters,
    phase_path: Path,
    cpg_path: Path,
    cpg_seed: int,
    cpg_parameters: np.ndarray,
    target_distance: float,
    max_evaluation_time: float,
    progress_window: float,
) -> None:
    """Save a fully reproducible hybrid-controller checkpoint."""

    output_directory.mkdir(parents=True, exist_ok=True)
    hybrid = decode_candidate(candidate)
    phase_parameters = scaled_phase_parameters(baseline, hybrid)
    payload = {
        "controller_type": "HybridTripodNaCPG",
        "generation": generation,
        "source_phase_gait": str(phase_path),
        "source_na_cpg": str(cpg_path),
        "target_distance": target_distance,
        "max_evaluation_time": max_evaluation_time,
        "progress_window": progress_window,
        "normalized_candidate": [float(value) for value in candidate],
        "hybrid_parameters": asdict(hybrid),
        "baseline_phase_parameters": asdict(baseline),
        "scaled_phase_parameters": asdict(phase_parameters),
        "cpg_seed": cpg_seed,
        "fixed_na_cpg_parameters": [
            float(value) for value in cpg_parameters
        ],
        "residual_limits": {
            "swing": MAX_SWING_RESIDUAL,
            "lift": MAX_LIFT_RESIDUAL,
        },
        "fitness_weights": {
            "sideways": SIDEWAYS_WEIGHT,
            "yaw": YAW_WEIGHT,
            "tilt": TILT_WEIGHT,
            "self_collision": SELF_COLLISION_WEIGHT,
            "stall_fraction": STALL_FRACTION_WEIGHT,
            "backward_progress": BACKWARD_PROGRESS_WEIGHT,
            "hard_collision_limit": MAX_ACCEPTABLE_COLLISION_FRACTION,
        },
        "evaluation": asdict(evaluation),
        "average_forward_speed": average_speed(evaluation),
        "heading_change_degrees": math.degrees(
            evaluation.heading_change_radians
        ),
        "maximum_tilt_degrees": math.degrees(
            evaluation.maximum_tilt_radians
        ),
    }
    (output_directory / "best_hybrid_cpg.json").write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )


def write_history(
    output_directory: Path,
    history: list[dict[str, Any]],
) -> None:
    """Write an evolution checkpoint after every generation."""

    (output_directory / "evolution_history.json").write_text(
        json.dumps(history, indent=2),
        encoding="utf-8",
    )


def print_evaluation(label: str, evaluation: HybridEvaluation) -> None:
    """Print one compact hybrid-controller evaluation."""

    print(f"\n{label}")
    print(f"Score: {evaluation.score:.6f}")
    print(f"Forward: {evaluation.forward_displacement:.3f} m")
    print(f"Sideways: {evaluation.sideways_displacement:.3f} m")
    print(
        "Heading change: "
        f"{math.degrees(evaluation.heading_change_radians):.2f} degrees"
    )
    print(
        "Maximum tilt: "
        f"{math.degrees(evaluation.maximum_tilt_radians):.2f} degrees"
    )
    print(f"Minimum height: {evaluation.minimum_body_height:.3f} m")
    print(
        "Self-collision fraction: "
        f"{evaluation.self_collision_fraction:.3f}"
    )
    print(f"Fell: {evaluation.fell}")
    print(f"Reached target: {evaluation.reached_target}")
    if evaluation.completion_time is not None:
        print(f"Completion time: {evaluation.completion_time:.3f} s")
    print(
        "Forward progress by window: "
        f"{[round(value, 3) for value in evaluation.progress_windows]}"
    )
    print(
        "Stalled-window fraction: "
        f"{evaluation.stalled_window_fraction:.3f}"
    )
    print(f"Average forward speed: {average_speed(evaluation):.3f} m/s")


def ensure_new_output_directory(path: Path) -> None:
    """Refuse to overwrite an earlier experiment."""

    protected = (
        path / "best_hybrid_cpg.json",
        path / "evolution_history.json",
    )
    if any(item.exists() for item in protected):
        raise SystemExit(
            "The output directory already contains hybrid results:\n"
            f"  {path}\nChoose a new --output-directory."
        )


def run_evolution(
    model: mujoco.MjModel,
    baseline: gait.GaitParameters,
    phase_path: Path,
    cpg_path: Path,
    cpg_parameters: np.ndarray,
    cpg_seed: int,
    initial: np.ndarray,
    initial_evaluation: HybridEvaluation,
    generations: int,
    population_size: int,
    seed: int,
    sigma: float,
    target_distance: float,
    max_evaluation_time: float,
    progress_window: float,
    output_directory: Path,
) -> None:
    """Optimize the bounded hybrid parameters with CMA-ES."""

    strategy = gait.cma.CMAEvolutionStrategy(
        initial,
        sigma,
        {
            "bounds": [0.0, 1.0],
            "popsize": population_size,
            "seed": seed,
            "verb_disp": 0,
        },
    )

    best_candidate = initial.copy()
    best_evaluation = initial_evaluation
    save_best(
        output_directory,
        0,
        best_candidate,
        best_evaluation,
        baseline,
        phase_path,
        cpg_path,
        cpg_seed,
        cpg_parameters,
        target_distance,
        max_evaluation_time,
        progress_window,
    )

    history: list[dict[str, Any]] = [
        {
            "generation": 0,
            "best_score": best_evaluation.score,
            "best_forward": best_evaluation.forward_displacement,
            "best_forward_speed": average_speed(best_evaluation),
            "best_sideways": best_evaluation.sideways_displacement,
            "best_heading_degrees": math.degrees(
                best_evaluation.heading_change_radians
            ),
            "best_self_collision_fraction": (
                best_evaluation.self_collision_fraction
            ),
            "best_stalled_window_fraction": (
                best_evaluation.stalled_window_fraction
            ),
            "best_reached_target": best_evaluation.reached_target,
            "best_completion_time": best_evaluation.completion_time,
        }
    ]
    write_history(output_directory, history)

    for generation in range(1, generations + 1):
        candidates = strategy.ask()
        losses: list[float] = []
        generation_best_candidate: np.ndarray | None = None
        generation_best_evaluation: HybridEvaluation | None = None

        for candidate_index, candidate in enumerate(candidates, start=1):
            candidate_array = np.asarray(candidate, dtype=float)
            evaluation = evaluate_candidate(
                model,
                candidate_array,
                baseline,
                cpg_parameters,
                cpg_seed,
                target_distance,
                max_evaluation_time,
                progress_window,
            )
            loss = -evaluation.score
            losses.append(
                loss if math.isfinite(loss) else gait.FALL_PENALTY * 10.0
            )

            print(
                f"Generation {generation:03d} | "
                f"candidate {candidate_index:02d}/{len(candidates):02d} | "
                f"score {evaluation.score:+.6f} | "
                f"forward {evaluation.forward_displacement:+.3f} m | "
                f"speed {average_speed(evaluation):+.3f} m/s | "
                f"sideways {evaluation.sideways_displacement:+.3f} m | "
                "heading "
                f"{math.degrees(evaluation.heading_change_radians):+.1f} deg | "
                f"collision {evaluation.self_collision_fraction:.3f} | "
                f"stall {evaluation.stalled_window_fraction:.2f} | "
                f"target {evaluation.reached_target} | "
                f"fell {evaluation.fell}"
            )

            if (
                generation_best_evaluation is None
                or evaluation.score > generation_best_evaluation.score
            ):
                generation_best_candidate = candidate_array.copy()
                generation_best_evaluation = evaluation

        strategy.tell(candidates, losses)

        if (
            generation_best_candidate is not None
            and generation_best_evaluation is not None
            and generation_best_evaluation.score > best_evaluation.score
        ):
            best_candidate = generation_best_candidate
            best_evaluation = generation_best_evaluation
            save_best(
                output_directory,
                generation,
                best_candidate,
                best_evaluation,
                baseline,
                phase_path,
                cpg_path,
                cpg_seed,
                cpg_parameters,
                target_distance,
                max_evaluation_time,
                progress_window,
            )

        history.append(
            {
                "generation": generation,
                "best_score": best_evaluation.score,
                "best_forward": best_evaluation.forward_displacement,
                "best_forward_speed": average_speed(best_evaluation),
                "best_sideways": best_evaluation.sideways_displacement,
                "best_heading_degrees": math.degrees(
                    best_evaluation.heading_change_radians
                ),
                "best_self_collision_fraction": (
                    best_evaluation.self_collision_fraction
                ),
                "best_stalled_window_fraction": (
                    best_evaluation.stalled_window_fraction
                ),
                "best_reached_target": best_evaluation.reached_target,
                "best_completion_time": best_evaluation.completion_time,
            }
        )
        write_history(output_directory, history)

        print(
            f"Generation {generation:03d} complete | "
            f"overall best score {best_evaluation.score:+.6f} | "
            f"best speed {average_speed(best_evaluation):.3f} m/s | "
            f"collision {best_evaluation.self_collision_fraction:.3f}"
        )

    print_evaluation("Hybrid evolution finished: best controller", best_evaluation)
    print(
        "\nSaved best hybrid controller to: "
        f"{output_directory / 'best_hybrid_cpg.json'}"
    )


def parse_arguments() -> argparse.Namespace:
    """Parse command-line options."""

    parser = argparse.ArgumentParser(
        description=(
            "Evolve a validated tripod gait with bounded NA-CPG residuals."
        )
    )
    parser.add_argument(
        "--phase-gait",
        type=Path,
        default=DEFAULT_PHASE_GAIT,
        help="Verified speed-optimized best_tripod_gait.json.",
    )
    parser.add_argument(
        "--na-cpg",
        type=Path,
        default=DEFAULT_NA_CPG,
        help="Saved best_na_cpg.json used as the residual signal generator.",
    )
    parser.add_argument("--generations", type=int, default=3)
    parser.add_argument("--population", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--sigma", type=float, default=0.08)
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
        "--minimum-baseline-speed",
        type=float,
        default=MINIMUM_BASELINE_SPEED,
        help=(
            "Abort before evolution if generation zero is slower than this "
            "value (default: 0.025 m/s)."
        ),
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
    if (
        arguments.progress_window <= 0.0
        or arguments.progress_window > arguments.max_evaluation_time
    ):
        parser.error("--progress-window must be within the evaluation time.")
    if arguments.minimum_baseline_speed <= 0.0:
        parser.error("--minimum-baseline-speed must be positive.")
    return arguments


def main() -> None:
    """Validate generation zero, then run a small hybrid smoke test."""

    arguments = parse_arguments()
    phase_path = arguments.phase_gait.resolve()
    cpg_path = arguments.na_cpg.resolve()
    output_directory = arguments.output_directory.resolve()
    ensure_new_output_directory(output_directory)

    baseline, phase_payload = load_phase_gait(phase_path)
    cpg_parameters, cpg_seed, cpg_payload = load_fixed_na_cpg(cpg_path)

    saved_dt = cpg_payload.get("cpg_dt")
    if saved_dt is not None:
        na_cpg.CPG_DT = float(saved_dt)

    model = gait.create_model()
    initial = initial_candidate()

    print(f"Loaded phase gait from: {phase_path}")
    print(f"Phase gait generation: {phase_payload.get('generation', 'unknown')}")
    print(f"Loaded fixed NA-CPG from: {cpg_path}")
    print(f"NA-CPG generation: {cpg_payload.get('generation', 'unknown')}")
    print(f"Hybrid search parameters: {PARAMETER_COUNT}")
    print(
        f"Race objective: {arguments.target_distance:.1f} m within "
        f"{arguments.max_evaluation_time:.1f} s"
    )

    print("\nEvaluating generation-zero phase-gait baseline...")
    baseline_evaluation = evaluate_candidate(
        model,
        initial,
        baseline,
        cpg_parameters,
        cpg_seed,
        arguments.target_distance,
        arguments.max_evaluation_time,
        arguments.progress_window,
    )
    print_evaluation("Generation-zero hybrid baseline", baseline_evaluation)

    baseline_speed = average_speed(baseline_evaluation)
    if baseline_speed < arguments.minimum_baseline_speed:
        raise SystemExit(
            "\nABORTED: generation zero did not reproduce the validated "
            "phase gait.\n"
            f"Expected at least {arguments.minimum_baseline_speed:.3f} m/s, "
            f"received {baseline_speed:.3f} m/s.\n"
            "Do not run a longer evolution until the baseline path is fixed."
        )

    print(
        "\nBaseline gate passed. Starting bounded hybrid CMA-ES with "
        f"{arguments.population} candidates for "
        f"{arguments.generations} generations."
    )
    print(f"Results will be saved in: {output_directory}")

    run_evolution(
        model=model,
        baseline=baseline,
        phase_path=phase_path,
        cpg_path=cpg_path,
        cpg_parameters=cpg_parameters,
        cpg_seed=cpg_seed,
        initial=initial,
        initial_evaluation=baseline_evaluation,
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

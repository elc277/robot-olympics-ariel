"""Stage 2: collision-safe NA-CPG evolution toward a three-metre target.

The morphology and safe standing pose remain fixed. CMA-ES warm-starts from a
saved controller, rewards sustained progress, and stops an evaluation when the
robot reaches three metres or the configured time limit expires.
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

import evolve_tripod_gait as gait

from ariel.simulation.controllers.na_cpg import (
    NaCPG,
    create_fully_connected_adjacency,
)


SCRIPT_DIRECTORY = Path(__file__).resolve().parent

DEFAULT_INITIAL_POSE = (
    SCRIPT_DIRECTORY
    / "tripod_speed_evolution_results"
    / "best_tripod_gait.json"
)
DEFAULT_OUTPUT_DIRECTORY = (
    SCRIPT_DIRECTORY / "na_cpg_stage2_30s_results"
)

DEFAULT_TARGET_DISTANCE = 3.0
DEFAULT_MAX_EVALUATION_TIME = 30.0
DEFAULT_PROGRESS_WINDOW = 5.0

# Retain the same preparation period used by the existing gait.
WALK_START_TIME = gait.WALK_START_TIME

# The CPG advances at 100 Hz. Outputs are held between controller updates.
CPG_DT = 0.01

# Blend into CPG control gradually instead of jumping from the standing pose.
CPG_BLEND_DURATION = 1.0

# Map bounded CPG outputs onto conservative targets for the first learning
# stage. Wider ranges can be introduced later, after collision-free walking
# has emerged.
SWING_RANGE = 0.50
LIFT_RANGE = 0.90

# The generic tripod score was tuned for an already coordinated gait. A new
# CPG needs stronger incentives to avoid crossing its legs and turning.
CPG_SIDEWAYS_WEIGHT = gait.SIDEWAYS_WEIGHT
CPG_YAW_WEIGHT = 0.35
CPG_TILT_WEIGHT = gait.TILT_WEIGHT
CPG_SELF_COLLISION_WEIGHT = 0.50

# Self-collision is treated as a safety constraint, not merely a soft cost.
# Small amounts are tolerated during this intermediate learning stage, but a
# controller that collides for more than 10% of its evaluation is rejected by
# a large additional penalty.
MAX_ACCEPTABLE_COLLISION_FRACTION = 0.10
EXCESSIVE_COLLISION_PENALTY = 2.00

# Sustained-motion fitness. A controller is considered stalled when it makes
# less than one centimetre of forward progress during a full progress window.
MIN_PROGRESS_PER_WINDOW = 0.01
STALL_FRACTION_WEIGHT = 0.50
BACKWARD_PROGRESS_WEIGHT = 1.00
TARGET_COMPLETION_BONUS = 3.00
TARGET_TIME_BONUS_WEIGHT = 1.00

# NA-CPG parameter groups have very different numerical scales. CMA_stds
# applies these multipliers before the common --sigma value, giving each
# group a comparable relative mutation size.
CPG_PARAMETER_GROUPS = ("phase", "amplitudes", "w", "ha", "b")
CPG_PARAMETER_SEARCH_MULTIPLIERS = {
    "phase": 1.0,
    "amplitudes": 1.0,
    "w": 1.0,
    "ha": 0.25,
    "b": 20.0,
}


@dataclass(frozen=True)
class CpgEvaluationResult:
    """Measurements and goal-based fitness for one NA-CPG candidate."""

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


def load_pose_and_reference(
    path: Path,
) -> tuple[gait.GaitParameters, dict[str, Any]]:
    """Load the stable standing pose and its reference evaluation."""

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise SystemExit(
            "Could not find the speed-optimized gait file:\n"
            f"  {path}\n\n"
            "Pass its location with --initial-pose."
        ) from error
    except json.JSONDecodeError as error:
        raise SystemExit(
            f"The initial-pose file is not valid JSON: {path}\n{error}"
        ) from error

    parameter_values = payload.get("parameters")
    if not isinstance(parameter_values, dict):
        raise SystemExit(
            f"The initial-pose file has no 'parameters' object: {path}"
        )

    try:
        parameters = gait.GaitParameters(**parameter_values)
    except (TypeError, ValueError) as error:
        raise SystemExit(
            f"The saved standing-pose parameters are invalid: {error}"
        ) from error

    reference = payload.get("evaluation", {})
    if not isinstance(reference, dict):
        reference = {}

    return parameters, reference


def create_cpg(
    actuator_count: int,
    seed: int,
) -> NaCPG:
    """Create ARIEL's official fully connected NA-CPG."""

    adjacency = create_fully_connected_adjacency(actuator_count)
    return NaCPG(
        adjacency_dict=adjacency,
        dt=CPG_DT,
        hard_bounds=(-math.pi / 2, math.pi / 2),
        seed=seed,
    )


def initial_cpg_candidate(
    actuator_count: int,
    seed: int,
) -> np.ndarray:
    """Return a reproducible initial flat NA-CPG parameter vector."""

    cpg = create_cpg(actuator_count, seed)

    with torch.no_grad():
        candidate = (
            cpg.get_flat_params()
            .detach()
            .cpu()
            .numpy()
            .astype(float)
            .copy()
        )

    if candidate.ndim != 1 or candidate.size == 0:
        raise RuntimeError("ARIEL returned an invalid NA-CPG parameter vector.")

    if not np.all(np.isfinite(candidate)):
        raise RuntimeError("The initial NA-CPG parameters are not finite.")

    return candidate


def load_initial_controller(
    path: Path,
    expected_parameter_count: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Load and validate a saved NA-CPG checkpoint for warm starting."""

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise SystemExit(
            "Could not find the initial NA-CPG checkpoint:\n"
            f"  {path}"
        ) from error
    except json.JSONDecodeError as error:
        raise SystemExit(
            f"The initial-controller file is not valid JSON: {path}\n{error}"
        ) from error

    if payload.get("controller_type") != "NaCPG":
        raise SystemExit(
            f"The initial-controller file is not an NA-CPG checkpoint: {path}"
        )

    candidate = np.asarray(payload.get("flat_parameters", []), dtype=float)
    if candidate.shape != (expected_parameter_count,):
        raise SystemExit(
            "The initial-controller parameter count is incorrect: "
            f"expected {expected_parameter_count}, received {candidate.size}."
        )

    if not np.all(np.isfinite(candidate)):
        raise SystemExit(
            "The initial-controller parameters contain non-finite values."
        )

    return candidate.copy(), payload


def ensure_safe_output_directory(
    output_directory: Path,
    overwrite: bool,
) -> None:
    """Prevent an existing evolution checkpoint from being overwritten."""

    protected_files = (
        output_directory / "best_na_cpg.json",
        output_directory / "evolution_history.json",
    )

    if not overwrite and any(path.exists() for path in protected_files):
        raise SystemExit(
            "The output directory already contains NA-CPG results:\n"
            f"  {output_directory}\n\n"
            "Choose a new --output-directory, or explicitly pass "
            "--overwrite-output if replacement is intentional."
        )


def cpg_parameter_group_sizes(cpg: NaCPG) -> dict[str, int]:
    """Return the number of learnable values in every documented group."""

    sizes: dict[str, int] = {}

    for group_name in CPG_PARAMETER_GROUPS:
        value = getattr(cpg, group_name, None)
        if isinstance(value, torch.Tensor):
            sizes[group_name] = int(value.numel())

    return sizes


def cpg_parameter_search_scales(cpg: NaCPG) -> np.ndarray:
    """Return one CMA-ES scale multiplier per flat CPG parameter."""

    scale_blocks: list[np.ndarray] = []

    for group_name in CPG_PARAMETER_GROUPS:
        value = getattr(cpg, group_name, None)
        if not isinstance(value, torch.Tensor):
            raise RuntimeError(
                f"NA-CPG parameter group '{group_name}' is unavailable."
            )

        multiplier = CPG_PARAMETER_SEARCH_MULTIPLIERS[group_name]
        scale_blocks.append(
            np.full(int(value.numel()), multiplier, dtype=float)
        )

    scales = np.concatenate(scale_blocks)

    if scales.size != cpg.num_of_parameters:
        raise RuntimeError(
            "The grouped CMA-ES scales do not match the flattened "
            f"NA-CPG size: {scales.size} != {cpg.num_of_parameters}."
        )

    return scales


def set_cpg_candidate(cpg: NaCPG, candidate: np.ndarray) -> None:
    """Assign a CMA-ES candidate to the NA-CPG."""

    reference = cpg.get_flat_params()
    tensor = torch.as_tensor(
        candidate,
        dtype=reference.dtype,
        device=reference.device,
    )

    if tensor.numel() != cpg.num_of_parameters:
        raise ValueError(
            "Expected "
            f"{cpg.num_of_parameters} NA-CPG parameters, "
            f"received {tensor.numel()}."
        )

    with torch.no_grad():
        cpg.set_flat_params(tensor)
        cpg.reset()


def map_cpg_outputs(
    outputs: np.ndarray,
    pose_parameters: gait.GaitParameters,
) -> np.ndarray:
    """Map twelve NA-CPG outputs onto safe swing and lift targets."""

    if outputs.shape != (12,):
        raise ValueError(
            f"Expected 12 NA-CPG outputs, received shape {outputs.shape}."
        )

    if not np.all(np.isfinite(outputs)):
        raise ValueError("The NA-CPG produced a non-finite output.")

    bounded = np.clip(outputs, -math.pi / 2, math.pi / 2)
    controls = np.zeros(12, dtype=float)

    for leg_index in range(6):
        swing_actuator = 2 * leg_index
        lift_actuator = swing_actuator + 1

        normalized_swing = bounded[swing_actuator] / (math.pi / 2)
        positive_lift = max(0.0, float(bounded[lift_actuator]))
        normalized_lift = positive_lift / (math.pi / 2)

        swing_target = (
            pose_parameters.base_swing_angles[leg_index]
            + SWING_RANGE * normalized_swing
        )
        lift_target = gait.GROUND_ANGLE + LIFT_RANGE * normalized_lift

        controls[swing_actuator] = float(
            np.clip(swing_target, -math.pi / 2, math.pi / 2)
        )
        controls[lift_actuator] = float(
            np.clip(lift_target, -math.pi / 2, math.pi / 2)
        )

    return controls


def standing_controls(
    pose_parameters: gait.GaitParameters,
) -> np.ndarray:
    """Return the twelve actuator targets for the safe standing pose."""

    controls = np.zeros(12, dtype=float)

    for leg_index in range(6):
        controls[2 * leg_index] = pose_parameters.base_swing_angles[leg_index]
        controls[2 * leg_index + 1] = gait.GROUND_ANGLE

    return controls


def make_cpg_controller(
    cpg: NaCPG,
    pose_parameters: gait.GaitParameters,
) -> tuple[
    Callable[[mujoco.MjModel, mujoco.MjData], None],
    dict[str, Any],
]:
    """Create a MuJoCo callback that safely applies NA-CPG outputs."""

    standing = standing_controls(pose_parameters)
    state: dict[str, Any] = {
        "started": False,
        "next_update": WALK_START_TIME,
        "cached_controls": standing.copy(),
        "invalid": False,
    }

    def controller(model: mujoco.MjModel, data: mujoco.MjData) -> None:
        if data.time < WALK_START_TIME:
            data.ctrl[:] = standing
            return

        if not state["started"]:
            with torch.no_grad():
                cpg.reset()
            state["started"] = True
            state["next_update"] = data.time

        if data.time + 1e-12 >= state["next_update"]:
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

                state["cached_controls"] = map_cpg_outputs(
                    raw_outputs,
                    pose_parameters,
                )
            except (RuntimeError, ValueError, FloatingPointError):
                state["invalid"] = True
                state["cached_controls"] = standing.copy()

            while state["next_update"] <= data.time:
                state["next_update"] += CPG_DT

        walking_time = data.time - WALK_START_TIME
        blend = min(max(walking_time / CPG_BLEND_DURATION, 0.0), 1.0)
        targets = (
            standing
            + blend * (state["cached_controls"] - standing)
        )
        data.ctrl[:] = targets

    return controller, state


def evaluate_cpg_candidate(
    model: mujoco.MjModel,
    candidate: np.ndarray,
    pose_parameters: gait.GaitParameters,
    max_evaluation_time: float,
    target_distance: float,
    progress_window: float,
    cpg_seed: int,
) -> CpgEvaluationResult:
    """Evaluate one candidate until it reaches the target or times out."""

    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    gait.set_initial_standing_pose(model, data, pose_parameters)

    cpg = create_cpg(model.nu, cpg_seed)

    try:
        set_cpg_candidate(cpg, candidate)
    except (RuntimeError, ValueError):
        return CpgEvaluationResult(
            score=-gait.FALL_PENALTY,
            forward_displacement=0.0,
            sideways_displacement=0.0,
            horizontal_distance=0.0,
            heading_change_radians=0.0,
            maximum_tilt_radians=0.0,
            minimum_body_height=float(data.qpos[2]),
            self_collision_fraction=1.0,
            walking_time=0.0,
            fell=True,
            reached_target=False,
            completion_time=None,
            progress_windows=(),
            stalled_window_fraction=1.0,
            backward_progress=0.0,
        )

    controller, controller_state = make_cpg_controller(
        cpg,
        pose_parameters,
    )
    mujoco.set_mjcb_control(controller)

    walking_start_position: np.ndarray | None = None
    walking_start_yaw: float | None = None

    minimum_body_height = float(data.qpos[2])
    maximum_tilt = 0.0
    walking_steps = 0
    self_collision_steps = 0
    fell = False
    reached_target = False
    completion_time: float | None = None
    progress_windows: list[float] = []
    next_progress_time = progress_window
    previous_window_forward = 0.0

    end_time = WALK_START_TIME + max_evaluation_time

    try:
        while data.time < end_time:
            mujoco.mj_step(model, data)

            if walking_start_position is None and data.time >= WALK_START_TIME:
                walking_start_position = data.qpos[:3].copy()
                walking_start_yaw = gait.yaw_from_qpos(data)
                minimum_body_height = float(data.qpos[2])

            if data.time < WALK_START_TIME:
                continue

            # This guard is redundant at runtime because the block above sets
            # the start position, but it makes the Optional narrowing explicit
            # for Pylance and protects against unexpected timing states.
            if walking_start_position is None:
                continue

            walking_steps += 1
            walking_time = data.time - WALK_START_TIME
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
            maximum_tilt = max(
                maximum_tilt,
                math.hypot(roll, pitch),
            )

            if gait.has_robot_self_collision(model, data):
                self_collision_steps += 1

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
        return CpgEvaluationResult(
            score=-gait.FALL_PENALTY,
            forward_displacement=0.0,
            sideways_displacement=0.0,
            horizontal_distance=0.0,
            heading_change_radians=0.0,
            maximum_tilt_radians=maximum_tilt,
            minimum_body_height=minimum_body_height,
            self_collision_fraction=1.0,
            walking_time=0.0,
            fell=True,
            reached_target=False,
            completion_time=None,
            progress_windows=(),
            stalled_window_fraction=1.0,
            backward_progress=0.0,
        )

    displacement = data.qpos[:3] - walking_start_position
    sideways_displacement = float(displacement[0])
    forward_displacement = float(displacement[1])
    horizontal_distance = math.hypot(
        sideways_displacement,
        forward_displacement,
    )

    heading_change = gait.angle_difference(
        gait.yaw_from_qpos(data),
        walking_start_yaw,
    )

    collision_fraction = (
        self_collision_steps / walking_steps
        if walking_steps > 0
        else 1.0
    )

    tilt_excess = max(0.0, maximum_tilt - gait.TILT_ALLOWANCE)
    actual_walking_time = max(data.time - WALK_START_TIME, 0.0)

    # When the target is reached between window boundaries, include that final
    # partial window. Timeout evaluations use only complete windows, avoiding a
    # tiny numerical remainder being counted as a false stall.
    if reached_target and forward_displacement != previous_window_forward:
        progress_windows.append(
            forward_displacement - previous_window_forward
        )

    stalled_windows = sum(
        progress < MIN_PROGRESS_PER_WINDOW
        for progress in progress_windows
    )
    stalled_window_fraction = (
        stalled_windows / len(progress_windows)
        if progress_windows
        else 1.0
    )
    backward_progress = sum(
        max(0.0, -progress)
        for progress in progress_windows
    )

    score = (
        forward_displacement
        - CPG_SIDEWAYS_WEIGHT * abs(sideways_displacement)
        - CPG_YAW_WEIGHT * abs(heading_change)
        - CPG_TILT_WEIGHT * tilt_excess
        - CPG_SELF_COLLISION_WEIGHT * collision_fraction
        - STALL_FRACTION_WEIGHT * stalled_window_fraction
        - BACKWARD_PROGRESS_WEIGHT * backward_progress
    )

    if collision_fraction > MAX_ACCEPTABLE_COLLISION_FRACTION:
        score -= (
            EXCESSIVE_COLLISION_PENALTY
            + collision_fraction
        )

    if reached_target and completion_time is not None:
        remaining_time_fraction = max(
            0.0,
            1.0 - completion_time / max_evaluation_time,
        )
        score += (
            TARGET_COMPLETION_BONUS
            + TARGET_TIME_BONUS_WEIGHT * remaining_time_fraction
        )

    if fell:
        unfinished_fraction = max(
            0.0,
            1.0 - actual_walking_time / max_evaluation_time,
        )
        score -= gait.FALL_PENALTY * (1.0 + unfinished_fraction)

    return CpgEvaluationResult(
        score=float(score),
        forward_displacement=forward_displacement,
        sideways_displacement=sideways_displacement,
        horizontal_distance=horizontal_distance,
        heading_change_radians=float(heading_change),
        maximum_tilt_radians=float(maximum_tilt),
        minimum_body_height=float(minimum_body_height),
        self_collision_fraction=float(collision_fraction),
        walking_time=float(actual_walking_time),
        fell=fell,
        reached_target=reached_target,
        completion_time=completion_time,
        progress_windows=tuple(float(value) for value in progress_windows),
        stalled_window_fraction=float(stalled_window_fraction),
        backward_progress=float(backward_progress),
    )


def average_forward_speed(evaluation: CpgEvaluationResult) -> float:
    """Return average forward speed in metres per second."""

    if evaluation.walking_time <= 0.0:
        return 0.0

    return evaluation.forward_displacement / evaluation.walking_time


def save_best_result(
    output_directory: Path,
    generation: int,
    candidate: np.ndarray,
    evaluation: CpgEvaluationResult,
    pose_parameters: gait.GaitParameters,
    cpg_seed: int,
    adjacency: dict[int, list[int]],
    target_distance: float,
    max_evaluation_time: float,
    progress_window: float,
    source_controller: Path | None,
) -> None:
    """Save the best NA-CPG controller in a replayable JSON file."""

    output_directory.mkdir(parents=True, exist_ok=True)

    payload = {
        "controller_type": "NaCPG",
        "generation": generation,
        "cpg_seed": cpg_seed,
        "cpg_dt": CPG_DT,
        "cpg_blend_duration": CPG_BLEND_DURATION,
        "swing_range": SWING_RANGE,
        "lift_range": LIFT_RANGE,
        "target_distance": target_distance,
        "max_evaluation_time": max_evaluation_time,
        "progress_window": progress_window,
        "source_controller": (
            str(source_controller) if source_controller is not None else None
        ),
        "fitness_weights": {
            "sideways": CPG_SIDEWAYS_WEIGHT,
            "yaw": CPG_YAW_WEIGHT,
            "tilt": CPG_TILT_WEIGHT,
            "self_collision": CPG_SELF_COLLISION_WEIGHT,
            "max_acceptable_collision_fraction": (
                MAX_ACCEPTABLE_COLLISION_FRACTION
            ),
            "excessive_collision_penalty": EXCESSIVE_COLLISION_PENALTY,
            "stall_fraction": STALL_FRACTION_WEIGHT,
            "backward_progress": BACKWARD_PROGRESS_WEIGHT,
            "target_completion_bonus": TARGET_COMPLETION_BONUS,
            "target_time_bonus": TARGET_TIME_BONUS_WEIGHT,
        },
        "parameter_search_multipliers": (
            CPG_PARAMETER_SEARCH_MULTIPLIERS
        ),
        "adjacency": adjacency,
        "flat_parameters": [float(value) for value in candidate],
        "parameter_count": int(candidate.size),
        "standing_pose_parameters": asdict(pose_parameters),
        "evaluation": asdict(evaluation),
        "average_forward_speed": average_forward_speed(evaluation),
        "heading_change_degrees": math.degrees(
            evaluation.heading_change_radians
        ),
        "maximum_tilt_degrees": math.degrees(
            evaluation.maximum_tilt_radians
        ),
    }

    destination = output_directory / "best_na_cpg.json"
    destination.write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )


def write_history(
    output_directory: Path,
    history: list[dict[str, Any]],
) -> None:
    """Save the evolution progress after each generation."""

    destination = output_directory / "evolution_history.json"
    destination.write_text(
        json.dumps(history, indent=2),
        encoding="utf-8",
    )


def print_evaluation(
    label: str,
    evaluation: CpgEvaluationResult,
) -> None:
    """Print one NA-CPG evaluation summary."""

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
    print(
        "Average forward speed: "
        f"{average_forward_speed(evaluation):.3f} m/s"
    )


def run_evolution(
    model: mujoco.MjModel,
    initial_candidate: np.ndarray,
    initial_evaluation: CpgEvaluationResult,
    pose_parameters: gait.GaitParameters,
    generations: int,
    population_size: int,
    seed: int,
    cpg_seed: int,
    sigma: float,
    max_evaluation_time: float,
    target_distance: float,
    progress_window: float,
    output_directory: Path,
    source_controller: Path | None,
) -> None:
    """Evolve the official NA-CPG parameter vector using CMA-ES."""

    output_directory.mkdir(parents=True, exist_ok=True)
    adjacency = create_fully_connected_adjacency(model.nu)
    search_cpg = create_cpg(model.nu, cpg_seed)
    search_scales = cpg_parameter_search_scales(search_cpg)

    strategy = gait.cma.CMAEvolutionStrategy(
        initial_candidate,
        sigma,
        {
            "popsize": population_size,
            "seed": seed,
            "verb_disp": 0,
            "CMA_stds": search_scales.tolist(),
        },
    )

    best_candidate = initial_candidate.copy()
    best_evaluation = initial_evaluation

    save_best_result(
        output_directory,
        generation=0,
        candidate=best_candidate,
        evaluation=best_evaluation,
        pose_parameters=pose_parameters,
        cpg_seed=cpg_seed,
        adjacency=adjacency,
        target_distance=target_distance,
        max_evaluation_time=max_evaluation_time,
        progress_window=progress_window,
        source_controller=source_controller,
    )

    history: list[dict[str, Any]] = [
        {
            "generation": 0,
            "best_score": best_evaluation.score,
            "best_forward": best_evaluation.forward_displacement,
            "best_sideways": best_evaluation.sideways_displacement,
            "best_forward_speed": average_forward_speed(best_evaluation),
            "best_heading_degrees": math.degrees(
                best_evaluation.heading_change_radians
            ),
            "best_self_collision_fraction": (
                best_evaluation.self_collision_fraction
            ),
            "best_reached_target": best_evaluation.reached_target,
            "best_completion_time": best_evaluation.completion_time,
            "best_stalled_window_fraction": (
                best_evaluation.stalled_window_fraction
            ),
        }
    ]
    write_history(output_directory, history)

    for generation in range(1, generations + 1):
        candidates = strategy.ask()
        losses: list[float] = []

        generation_best_candidate = None
        generation_best_evaluation = None

        for candidate_index, candidate in enumerate(candidates, start=1):
            candidate_array = np.asarray(candidate, dtype=float)
            evaluation = evaluate_cpg_candidate(
                model=model,
                candidate=candidate_array,
                pose_parameters=pose_parameters,
                max_evaluation_time=max_evaluation_time,
                target_distance=target_distance,
                progress_window=progress_window,
                cpg_seed=cpg_seed,
            )

            loss = -evaluation.score
            if not math.isfinite(loss):
                loss = gait.FALL_PENALTY * 10.0
            losses.append(loss)

            print(
                f"Generation {generation:03d} | "
                f"candidate {candidate_index:02d}/{len(candidates):02d} | "
                f"score {evaluation.score:+.6f} | "
                f"forward {evaluation.forward_displacement:+.3f} m | "
                f"speed {average_forward_speed(evaluation):+.3f} m/s | "
                f"sideways {evaluation.sideways_displacement:+.3f} m | "
                "heading "
                f"{math.degrees(evaluation.heading_change_radians):+.1f} deg | "
                "collision "
                f"{evaluation.self_collision_fraction:.3f} | "
                "stall "
                f"{evaluation.stalled_window_fraction:.2f} | "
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

            save_best_result(
                output_directory,
                generation=generation,
                candidate=best_candidate,
                evaluation=best_evaluation,
                pose_parameters=pose_parameters,
                cpg_seed=cpg_seed,
                adjacency=adjacency,
                target_distance=target_distance,
                max_evaluation_time=max_evaluation_time,
                progress_window=progress_window,
                source_controller=source_controller,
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
                "best_heading_degrees": math.degrees(
                    best_evaluation.heading_change_radians
                ),
                "best_self_collision_fraction": (
                    best_evaluation.self_collision_fraction
                ),
                "best_reached_target": best_evaluation.reached_target,
                "best_completion_time": best_evaluation.completion_time,
                "best_stalled_window_fraction": (
                    best_evaluation.stalled_window_fraction
                ),
            }
        )
        write_history(output_directory, history)

        print(
            f"Generation {generation:03d} complete | "
            f"overall best score {best_evaluation.score:+.6f} | "
            "best speed "
            f"{average_forward_speed(best_evaluation):.3f} m/s | "
            "collision "
            f"{best_evaluation.self_collision_fraction:.3f} | "
            f"target {best_evaluation.reached_target}"
        )

    print_evaluation("NA-CPG evolution finished: best controller", best_evaluation)
    print(
        "\nSaved best NA-CPG controller to: "
        f"{output_directory / 'best_na_cpg.json'}"
    )


def parse_arguments() -> argparse.Namespace:
    """Parse command-line options."""

    parser = argparse.ArgumentParser(
        description=(
            "Evolve ARIEL's official NA-CPG controller for the six-legged "
            "spider."
        )
    )
    parser.add_argument(
        "--initial-pose",
        type=Path,
        default=DEFAULT_INITIAL_POSE,
        help="Speed-gait JSON used only for the safe standing pose.",
    )
    parser.add_argument(
        "--initial-controller",
        type=Path,
        default=None,
        help=(
            "Existing best_na_cpg.json used to warm-start CMA-ES. "
            "If omitted, evolution starts from ARIEL's deterministic CPG."
        ),
    )
    parser.add_argument(
        "--generations",
        type=int,
        default=60,
        help="Number of CMA-ES generations (default: 60).",
    )
    parser.add_argument(
        "--population",
        type=int,
        default=20,
        help="Candidates per generation (default: 20).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=126,
        help="CMA-ES random seed (default: 126).",
    )
    parser.add_argument(
        "--cpg-seed",
        type=int,
        default=42,
        help="Deterministic initial NA-CPG seed (default: 42).",
    )
    parser.add_argument(
        "--sigma",
        type=float,
        default=None,
        help=(
            "Initial normalized CMA-ES search radius. Defaults to 0.10 "
            "for a warm start and 0.20 when starting from scratch."
        ),
    )
    parser.add_argument(
        "--max-evaluation-time",
        "--walk-duration",
        dest="max_evaluation_time",
        type=float,
        default=DEFAULT_MAX_EVALUATION_TIME,
        help=(
            "Maximum walking seconds per candidate (default: 30). "
            "--walk-duration remains available as an alias."
        ),
    )
    parser.add_argument(
        "--target-distance",
        type=float,
        default=DEFAULT_TARGET_DISTANCE,
        help="Forward race distance in metres (default: 3.0).",
    )
    parser.add_argument(
        "--progress-window",
        type=float,
        default=DEFAULT_PROGRESS_WINDOW,
        help="Seconds per sustained-progress window (default: 5.0).",
    )
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=DEFAULT_OUTPUT_DIRECTORY,
        help="Directory for NA-CPG checkpoints and history.",
    )
    parser.add_argument(
        "--overwrite-output",
        action="store_true",
        help="Allow replacement of existing results in the output directory.",
    )

    arguments = parser.parse_args()

    if arguments.generations < 1:
        parser.error("--generations must be at least 1.")
    if arguments.population < 2:
        parser.error("--population must be at least 2.")
    if arguments.sigma is not None and arguments.sigma <= 0.0:
        parser.error("--sigma must be positive.")
    if arguments.max_evaluation_time <= 0.0:
        parser.error("--max-evaluation-time must be positive.")
    if arguments.target_distance <= 0.0:
        parser.error("--target-distance must be positive.")
    if arguments.progress_window <= 0.0:
        parser.error("--progress-window must be positive.")
    if arguments.progress_window > arguments.max_evaluation_time:
        parser.error(
            "--progress-window cannot exceed --max-evaluation-time."
        )

    return arguments


def main() -> None:
    """Create the robot, inspect NA-CPG dimensions, and run evolution."""

    arguments = parse_arguments()
    initial_pose_path = arguments.initial_pose.resolve()
    pose_parameters, reference = load_pose_and_reference(initial_pose_path)
    output_directory = arguments.output_directory.resolve()
    ensure_safe_output_directory(
        output_directory,
        arguments.overwrite_output,
    )

    mujoco.set_mjcb_control(None)
    model = gait.create_model()

    if model.nu != 12:
        raise RuntimeError(
            f"Expected 12 actuators, but ARIEL created {model.nu}."
        )

    inspection_cpg = create_cpg(model.nu, arguments.cpg_seed)
    initial_controller_path: Path | None = None
    initial_controller_payload: dict[str, Any] | None = None

    if arguments.initial_controller is not None:
        initial_controller_path = arguments.initial_controller.resolve()
        (
            initial_candidate,
            initial_controller_payload,
        ) = load_initial_controller(
            initial_controller_path,
            inspection_cpg.num_of_parameters,
        )
    else:
        initial_candidate = initial_cpg_candidate(
            model.nu,
            arguments.cpg_seed,
        )

    sigma = arguments.sigma
    if sigma is None:
        sigma = 0.10 if initial_controller_path is not None else 0.20

    print(f"Loaded standing pose from: {initial_pose_path}")
    if initial_controller_path is not None:
        saved_generation = (
            initial_controller_payload.get("generation", "unknown")
            if initial_controller_payload is not None
            else "unknown"
        )
        print(
            "Warm-start controller: "
            f"{initial_controller_path} (generation {saved_generation})"
        )
    else:
        print("Warm-start controller: none")
    print("Controller: ARIEL NaCPG")
    print(f"CPG nodes: {inspection_cpg.n}")
    print(f"CPG parameters: {initial_candidate.size}")
    print(
        "Parameter groups: "
        f"{json.dumps(cpg_parameter_group_sizes(inspection_cpg))}"
    )
    print(
        "Parameter search multipliers: "
        f"{json.dumps(CPG_PARAMETER_SEARCH_MULTIPLIERS)}"
    )
    print(
        "Safety weights: "
        f"yaw={CPG_YAW_WEIGHT}, "
        f"self_collision={CPG_SELF_COLLISION_WEIGHT}, "
        "hard_collision_limit="
        f"{MAX_ACCEPTABLE_COLLISION_FRACTION}"
    )
    print(
        "Race objective: "
        f"{arguments.target_distance:.1f} m within "
        f"{arguments.max_evaluation_time:.1f} s"
    )
    print(
        f"Progress windows: {arguments.progress_window:.1f} s | "
        f"CMA-ES sigma: {sigma:.3f}"
    )

    reference_speed = reference.get("forward_displacement")
    reference_time = reference.get("walking_time")
    if reference_speed is not None and reference_time:
        print(
            "Existing phase-gait reference speed: "
            f"{float(reference_speed) / float(reference_time):.3f} m/s"
        )

    print("\nEvaluating the starting NA-CPG...")
    initial_evaluation = evaluate_cpg_candidate(
        model=model,
        candidate=initial_candidate,
        pose_parameters=pose_parameters,
        max_evaluation_time=arguments.max_evaluation_time,
        target_distance=arguments.target_distance,
        progress_window=arguments.progress_window,
        cpg_seed=arguments.cpg_seed,
    )
    print_evaluation("Starting NA-CPG", initial_evaluation)

    print(
        "\nStarting NA-CPG CMA-ES with "
        f"{arguments.population} candidates for "
        f"{arguments.generations} generations."
    )
    print(f"Results will be saved in: {output_directory}")

    run_evolution(
        model=model,
        initial_candidate=initial_candidate,
        initial_evaluation=initial_evaluation,
        pose_parameters=pose_parameters,
        generations=arguments.generations,
        population_size=arguments.population,
        seed=arguments.seed,
        cpg_seed=arguments.cpg_seed,
        sigma=sigma,
        max_evaluation_time=arguments.max_evaluation_time,
        target_distance=arguments.target_distance,
        progress_window=arguments.progress_window,
        output_directory=output_directory,
        source_controller=initial_controller_path,
    )


if __name__ == "__main__":
    main()

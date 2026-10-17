"""Evolve a propulsive smooth tripod gait for the six-legged spider.

Unlike the earlier controller, an airborne leg lifts and swings at the same
time.  Smoothstep swing trajectories and a sinusoidal clearance bump use the
entire airborne phase, greatly reducing the peak joint speed requested from
ARIEL's relatively slow position servos.

The fixed, previously evolved NA-CPG remains as a small residual correction.
The existing collision-free timed-hybrid controller is evaluated and
protected.  A smooth controller is promoted only if it is collision-free,
directionally safe, non-stalling, and faster in the same evaluation.

Place this file beside diagnose_joint_tracking.py and the other Robot
Olympics controller scripts. This is a separate successor to the failed
``evolve_smooth_tripod_gait.py`` experiment and does not import that script.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import shutil
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

import diagnose_joint_tracking as checkpoint_tools
import evolve_hybrid_tripod_cpg as hybrid


SCRIPT_DIRECTORY = Path(__file__).resolve().parent

DEFAULT_INITIAL_CHECKPOINT = (
    SCRIPT_DIRECTORY
    / "collision_repair_results"
    / "best_timed_hybrid_cpg.json"
)
DEFAULT_OUTPUT_DIRECTORY = (
    SCRIPT_DIRECTORY / "propulsive_smooth_tripod_results"
)

DEFAULT_GENERATIONS = 60
DEFAULT_POPULATION = 20
DEFAULT_SIGMA = 0.08
DEFAULT_SEED = 5051

TARGET_DISTANCE = 3.0
MAX_EVALUATION_TIME = 30.0
PROGRESS_WINDOW = 5.0

FREQUENCY_RANGE = (0.20, 0.75)
FRONT_STRIDE_RANGE = (0.15, 0.45)
MIDDLE_STRIDE_RANGE = (0.70, 1.45)
REAR_STRIDE_RANGE = (0.65, 1.02)
FRONT_CLEARANCE_RANGE = (0.45, 0.90)
MIDDLE_CLEARANCE_RANGE = (1.00, 1.55)
REAR_CLEARANCE_RANGE = (1.00, 1.55)
DUTY_FACTOR_RANGE = (0.50, 0.68)

PARAMETER_COUNT = 8

# These values are retained for diagnostics only.  MuJoCo's position actuators
# generate force from target error, so penalizing target error or requested
# speed removes the very actuation that propels this robot.
PREFERRED_MAXIMUM_COMMAND_SPEED = 2.0
COMMAND_SPEED_PENALTY_WEIGHT = 0.0
TRACKING_ERROR_WEIGHT = 0.0

DEFAULT_MINIMUM_GENERATION_ZERO_SPEED = 0.005

SIDEWAYS_WEIGHT = 1.50
YAW_WEIGHT = 0.60
TILT_WEIGHT = 0.20
STALL_WEIGHT = 0.75
BACKWARD_PROGRESS_WEIGHT = 1.00

COLLISION_PENALTY = 5.0
COLLISION_FRACTION_WEIGHT = 10.0
FALL_PENALTY = 10.0
TARGET_COMPLETION_BONUS = 3.0
TARGET_TIME_BONUS = 3.0

DEFAULT_MAXIMUM_HEADING_DEGREES = 10.0
DEFAULT_MAXIMUM_SIDEWAYS_DISPLACEMENT = 0.15
DEFAULT_MAXIMUM_STALLED_FRACTION = 0.25
MINIMUM_PROGRESS_PER_WINDOW = 0.01
COLLISION_EPSILON = 1e-12


@dataclass(frozen=True)
class SmoothGaitParameters:
    """Physical parameters optimized by CMA-ES."""

    frequency: float
    front_stride: float
    middle_stride: float
    rear_stride: float
    front_clearance: float
    middle_clearance: float
    rear_clearance: float
    duty_factor: float

    @property
    def stride_angles(self) -> tuple[float, ...]:
        """Return stride amplitudes in actuator order."""

        return (
            self.front_stride,
            self.front_stride,
            self.middle_stride,
            self.middle_stride,
            self.rear_stride,
            self.rear_stride,
        )

    @property
    def clearances(self) -> tuple[float, ...]:
        """Return lift clearances in actuator order."""

        return (
            self.front_clearance,
            self.front_clearance,
            self.middle_clearance,
            self.middle_clearance,
            self.rear_clearance,
            self.rear_clearance,
        )


@dataclass(frozen=True)
class SmoothEvaluation:
    """Measurements for one smooth-controller candidate."""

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
    joint_tracking_rmse_radians: float
    maximum_requested_joint_speed: float
    command_speed_excess: float


def scale(value: float, limits: tuple[float, float]) -> float:
    """Decode one normalized CMA-ES coordinate."""

    lower, upper = limits
    clipped = float(np.clip(value, 0.0, 1.0))
    return lower + clipped * (upper - lower)


def normalize(value: float, limits: tuple[float, float]) -> float:
    """Encode one physical value into normalized CMA-ES space."""

    lower, upper = limits
    return (value - lower) / (upper - lower)


def initial_candidate(
    saved_phase_parameters: hybrid.gait.GaitParameters,
) -> np.ndarray:
    """Start from the amplitudes of the proven moving controller."""

    candidate = np.array(
        [
            normalize(saved_phase_parameters.frequency, FREQUENCY_RANGE),
            normalize(saved_phase_parameters.front_stride, FRONT_STRIDE_RANGE),
            normalize(saved_phase_parameters.middle_stride, MIDDLE_STRIDE_RANGE),
            normalize(saved_phase_parameters.rear_stride, REAR_STRIDE_RANGE),
            normalize(
                saved_phase_parameters.front_raised_angle
                - hybrid.gait.GROUND_ANGLE,
                FRONT_CLEARANCE_RANGE,
            ),
            normalize(
                saved_phase_parameters.middle_raised_angle
                - hybrid.gait.GROUND_ANGLE,
                MIDDLE_CLEARANCE_RANGE,
            ),
            normalize(
                saved_phase_parameters.rear_raised_angle
                - hybrid.gait.GROUND_ANGLE,
                REAR_CLEARANCE_RANGE,
            ),
            normalize(0.55, DUTY_FACTOR_RANGE),
        ],
        dtype=float,
    )
    return np.clip(candidate, 0.0, 1.0)


def decode_candidate(
    candidate: np.ndarray | list[float],
) -> SmoothGaitParameters:
    """Decode eight normalized smooth-gait parameters."""

    values = np.asarray(candidate, dtype=float)
    if values.shape != (PARAMETER_COUNT,):
        raise ValueError(
            f"Expected {PARAMETER_COUNT} parameters, received "
            f"{values.size}."
        )

    return SmoothGaitParameters(
        frequency=scale(values[0], FREQUENCY_RANGE),
        front_stride=scale(values[1], FRONT_STRIDE_RANGE),
        middle_stride=scale(values[2], MIDDLE_STRIDE_RANGE),
        rear_stride=scale(values[3], REAR_STRIDE_RANGE),
        front_clearance=scale(values[4], FRONT_CLEARANCE_RANGE),
        middle_clearance=scale(values[5], MIDDLE_CLEARANCE_RANGE),
        rear_clearance=scale(values[6], REAR_CLEARANCE_RANGE),
        duty_factor=scale(values[7], DUTY_FACTOR_RANGE),
    )


def smoothstep(value: float) -> float:
    """Cubic interpolation with zero velocity at both endpoints."""

    clipped = min(max(value, 0.0), 1.0)
    return clipped * clipped * (3.0 - 2.0 * clipped)


def leg_targets(
    leg_index: int,
    cycle: float,
    parameters: SmoothGaitParameters,
    base_angles: tuple[float, ...],
) -> tuple[float, float]:
    """Return continuous swing and lift targets for one leg."""

    stride = parameters.stride_angles[leg_index]
    base = base_angles[leg_index]
    direction = hybrid.gait.SWING_DIRECTIONS[leg_index]
    forward = base + direction * stride
    backward = base - direction * stride

    airborne_fraction = 1.0 - parameters.duty_factor

    if cycle < airborne_fraction:
        # Begin every cycle with airborne recovery, matching the phase
        # convention of the successful timed controller.
        raw_progress = cycle / airborne_fraction
        progress = smoothstep(raw_progress)
        swing_target = hybrid.gait.interpolate(
            backward,
            forward,
            progress,
        )
        # A single sine is deliberately broad.  The previous sin^2 bump kept
        # these slow servos close to the ground for too much of the recovery.
        clearance_bump = math.sin(math.pi * raw_progress)
        lift_target = (
            hybrid.gait.GROUND_ANGLE
            + parameters.clearances[leg_index] * clearance_bump
        )
    else:
        # Stance: move backwards while the planted foot pushes the body.
        stance_progress = (
            (cycle - airborne_fraction) / parameters.duty_factor
        )
        progress = smoothstep(stance_progress)
        swing_target = hybrid.gait.interpolate(
            forward,
            backward,
            progress,
        )
        lift_target = hybrid.gait.GROUND_ANGLE

    return swing_target, lift_target


def preparation_swing_target(
    leg_index: int,
    parameters: SmoothGaitParameters,
    base_angles: tuple[float, ...],
) -> float:
    """Return the exact walking-start swing target with every foot down."""

    cycle = hybrid.gait.TRIPOD_OFFSETS[leg_index] % 1.0
    swing_target, _ = leg_targets(
        leg_index,
        cycle,
        parameters,
        base_angles,
    )
    return swing_target


def make_smooth_phase_controller(
    parameters: SmoothGaitParameters,
    base_angles: tuple[float, ...],
) -> Callable[[mujoco.MjModel, mujoco.MjData], None]:
    """Create the continuous servo-aware tripod controller."""

    def controller(model: mujoco.MjModel, data: mujoco.MjData) -> None:
        controls = np.zeros(model.nu, dtype=float)

        if data.time < hybrid.gait.SETTLE_DURATION:
            for leg_index in range(6):
                controls[2 * leg_index] = base_angles[leg_index]
                controls[2 * leg_index + 1] = hybrid.gait.GROUND_ANGLE
            data.ctrl[:] = controls
            return

        if data.time < hybrid.gait.WALK_START_TIME:
            progress = smoothstep(
                (data.time - hybrid.gait.SETTLE_DURATION)
                / hybrid.gait.GAIT_PREPARATION_DURATION
            )
            for leg_index in range(6):
                controls[2 * leg_index] = hybrid.gait.interpolate(
                    base_angles[leg_index],
                    preparation_swing_target(
                        leg_index,
                        parameters,
                        base_angles,
                    ),
                    progress,
                )
                controls[2 * leg_index + 1] = hybrid.gait.GROUND_ANGLE
            data.ctrl[:] = controls
            return

        walking_time = data.time - hybrid.gait.WALK_START_TIME
        for leg_index in range(6):
            cycle = (
                parameters.frequency * walking_time
                + hybrid.gait.TRIPOD_OFFSETS[leg_index]
            ) % 1.0
            swing_target, lift_target = leg_targets(
                leg_index,
                cycle,
                parameters,
                base_angles,
            )
            controls[2 * leg_index] = swing_target
            controls[2 * leg_index + 1] = lift_target

        data.ctrl[:] = np.clip(
            controls,
            -math.pi / 2,
            math.pi / 2,
        )

    return controller


def make_smooth_hybrid_controller(
    model: mujoco.MjModel,
    parameters: SmoothGaitParameters,
    base_angles: tuple[float, ...],
    fixed_hybrid_parameters: hybrid.HybridParameters,
    cpg_parameters: np.ndarray,
    cpg_seed: int,
    initial_pose_parameters: hybrid.gait.GaitParameters,
) -> tuple[
    Callable[[mujoco.MjModel, mujoco.MjData], None],
    dict[str, bool | float | np.ndarray],
]:
    """Add the protected checkpoint's small NA-CPG residual corrections."""

    cpg = hybrid.create_fixed_cpg(
        model.nu,
        cpg_seed,
        cpg_parameters,
    )
    smooth_phase_controller = make_smooth_phase_controller(
        parameters,
        base_angles,
    )
    original_phase_factory = hybrid.gait.make_controller

    def smooth_phase_factory(
        _: hybrid.gait.GaitParameters,
    ) -> Callable[[mujoco.MjModel, mujoco.MjData], None]:
        return smooth_phase_controller

    hybrid.gait.make_controller = smooth_phase_factory
    try:
        return hybrid.make_hybrid_controller(
            cpg,
            initial_pose_parameters,
            fixed_hybrid_parameters,
        )
    finally:
        hybrid.gait.make_controller = original_phase_factory


def requested_joint_speeds(
    parameters: SmoothGaitParameters,
) -> dict[str, float]:
    """Calculate analytical peak speeds of the smooth base trajectories."""

    frequency = parameters.frequency
    duty = parameters.duty_factor
    airborne = 1.0 - duty

    # smoothstep derivative peaks at 1.5. A full swing travels 2*stride.
    result: dict[str, float] = {}
    for name, stride, clearance in (
        (
            "front",
            parameters.front_stride,
            parameters.front_clearance,
        ),
        (
            "middle",
            parameters.middle_stride,
            parameters.middle_clearance,
        ),
        (
            "rear",
            parameters.rear_stride,
            parameters.rear_clearance,
        ),
    ):
        result[f"{name}_stance_swing"] = (
            3.0 * stride * frequency / duty
        )
        result[f"{name}_airborne_swing"] = (
            3.0 * stride * frequency / airborne
        )
        # d(sin(pi*p))/dp has maximum magnitude pi.
        result[f"{name}_lift"] = (
            math.pi * clearance * frequency / airborne
        )
    return result


def command_speed_metrics(
    parameters: SmoothGaitParameters,
) -> tuple[float, float, dict[str, float]]:
    """Return maximum speed and squared excess over the preferred limit."""

    speeds = requested_joint_speeds(parameters)
    maximum = max(speeds.values())
    excess = sum(
        max(0.0, speed - PREFERRED_MAXIMUM_COMMAND_SPEED) ** 2
        for speed in speeds.values()
    )
    return maximum, excess, speeds


def phase_parameters_for_pose(
    smooth_parameters: SmoothGaitParameters,
    saved_phase_parameters: hybrid.gait.GaitParameters,
) -> hybrid.gait.GaitParameters:
    """Build GaitParameters used only to initialize the standing pose."""

    return hybrid.gait.GaitParameters(
        frequency=smooth_parameters.frequency,
        front_stride=smooth_parameters.front_stride,
        middle_stride=smooth_parameters.middle_stride,
        rear_stride=smooth_parameters.rear_stride,
        front_raised_angle=(
            hybrid.gait.GROUND_ANGLE
            + smooth_parameters.front_clearance
        ),
        middle_raised_angle=(
            hybrid.gait.GROUND_ANGLE
            + smooth_parameters.middle_clearance
        ),
        rear_raised_angle=(
            hybrid.gait.GROUND_ANGLE
            + smooth_parameters.rear_clearance
        ),
        front_base_angle=saved_phase_parameters.front_base_angle,
        rear_base_angle=saved_phase_parameters.rear_base_angle,
    )


def simulate(
    model: mujoco.MjModel,
    controller: Callable[[mujoco.MjModel, mujoco.MjData], None],
    controller_state: dict[str, bool | float | np.ndarray],
    pose_parameters: hybrid.gait.GaitParameters,
    target_distance: float,
    max_evaluation_time: float,
    progress_window: float,
    maximum_requested_speed: float,
    command_speed_excess: float,
) -> SmoothEvaluation:
    """Evaluate one controller headlessly."""

    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    hybrid.gait.set_initial_standing_pose(model, data, pose_parameters)

    qpos_addresses: list[int] = []
    for actuator_index in range(model.nu):
        joint_index = int(model.actuator_trnid[actuator_index, 0])
        qpos_addresses.append(int(model.jnt_qposadr[joint_index]))

    walking_start_position: np.ndarray | None = None
    walking_start_yaw: float | None = None
    minimum_body_height = float(data.qpos[2])
    maximum_tilt = 0.0
    walking_steps = 0
    collision_steps = 0
    tracking_squared_error = 0.0
    tracking_observations = 0
    fell = False
    reached_target = False
    completion_time: float | None = None
    progress_windows: list[float] = []
    previous_window_forward = 0.0
    next_progress_time = progress_window
    end_time = hybrid.gait.WALK_START_TIME + max_evaluation_time

    mujoco.set_mjcb_control(controller)
    try:
        while data.time < end_time:
            mujoco.mj_step(model, data)

            if (
                walking_start_position is None
                and data.time >= hybrid.gait.WALK_START_TIME
            ):
                walking_start_position = data.qpos[:3].copy()
                walking_start_yaw = hybrid.gait.yaw_from_qpos(data)
                minimum_body_height = float(data.qpos[2])

            if data.time < hybrid.gait.WALK_START_TIME:
                continue
            if walking_start_position is None:
                continue

            walking_steps += 1
            walking_time = data.time - hybrid.gait.WALK_START_TIME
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
            roll, pitch = hybrid.gait.roll_pitch_from_qpos(data)
            maximum_tilt = max(
                maximum_tilt,
                math.hypot(roll, pitch),
            )

            if hybrid.gait.has_robot_self_collision(model, data):
                collision_steps += 1

            for actuator_index, qpos_address in enumerate(qpos_addresses):
                error = (
                    float(data.ctrl[actuator_index])
                    - float(data.qpos[qpos_address])
                )
                tracking_squared_error += error * error
                tracking_observations += 1

            if (
                float(data.qpos[2]) < hybrid.gait.FALL_HEIGHT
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
        return SmoothEvaluation(
            score=-FALL_PENALTY,
            forward_displacement=0.0,
            sideways_displacement=0.0,
            horizontal_distance=0.0,
            heading_change_radians=0.0,
            maximum_tilt_radians=0.0,
            minimum_body_height=minimum_body_height,
            self_collision_fraction=1.0,
            walking_time=0.0,
            fell=True,
            reached_target=False,
            completion_time=None,
            progress_windows=(),
            stalled_window_fraction=1.0,
            backward_progress=0.0,
            joint_tracking_rmse_radians=math.inf,
            maximum_requested_joint_speed=maximum_requested_speed,
            command_speed_excess=command_speed_excess,
        )

    displacement = data.qpos[:3] - walking_start_position
    sideways = float(displacement[0])
    forward = float(displacement[1])
    horizontal = math.hypot(sideways, forward)
    heading = hybrid.gait.angle_difference(
        hybrid.gait.yaw_from_qpos(data),
        walking_start_yaw,
    )
    collision_fraction = (
        collision_steps / walking_steps if walking_steps > 0 else 1.0
    )
    walking_time = max(
        float(data.time - hybrid.gait.WALK_START_TIME),
        0.0,
    )
    tracking_rmse = (
        math.sqrt(tracking_squared_error / tracking_observations)
        if tracking_observations > 0
        else math.inf
    )

    if reached_target and forward != previous_window_forward:
        progress_windows.append(forward - previous_window_forward)

    stalled_windows = sum(
        value < MINIMUM_PROGRESS_PER_WINDOW
        for value in progress_windows
    )
    stalled_fraction = (
        stalled_windows / len(progress_windows)
        if progress_windows
        else 1.0
    )
    backward_progress = sum(
        max(0.0, -value) for value in progress_windows
    )
    tilt_excess = max(
        0.0,
        maximum_tilt - hybrid.gait.TILT_ALLOWANCE,
    )

    score = (
        forward
        - SIDEWAYS_WEIGHT * abs(sideways)
        - YAW_WEIGHT * abs(heading)
        - TILT_WEIGHT * tilt_excess
        - STALL_WEIGHT * stalled_fraction
        - BACKWARD_PROGRESS_WEIGHT * backward_progress
        - TRACKING_ERROR_WEIGHT * tracking_rmse
        - COMMAND_SPEED_PENALTY_WEIGHT * command_speed_excess
    )

    if collision_fraction > COLLISION_EPSILON:
        score -= (
            COLLISION_PENALTY
            + COLLISION_FRACTION_WEIGHT * collision_fraction
        )
    if fell:
        unfinished_fraction = max(
            0.0,
            1.0 - walking_time / max_evaluation_time,
        )
        score -= FALL_PENALTY * (1.0 + unfinished_fraction)
    if reached_target and completion_time is not None:
        remaining_fraction = max(
            0.0,
            1.0 - completion_time / max_evaluation_time,
        )
        score += (
            TARGET_COMPLETION_BONUS
            + TARGET_TIME_BONUS * remaining_fraction
        )

    return SmoothEvaluation(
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
        joint_tracking_rmse_radians=float(tracking_rmse),
        maximum_requested_joint_speed=float(maximum_requested_speed),
        command_speed_excess=float(command_speed_excess),
    )


def evaluate_smooth_candidate(
    model: mujoco.MjModel,
    candidate: np.ndarray,
    saved_phase_parameters: hybrid.gait.GaitParameters,
    fixed_hybrid_parameters: hybrid.HybridParameters,
    cpg_parameters: np.ndarray,
    cpg_seed: int,
    target_distance: float,
    max_evaluation_time: float,
    progress_window: float,
) -> tuple[SmoothEvaluation, SmoothGaitParameters, dict[str, float]]:
    """Decode, construct, and evaluate one smooth gait."""

    parameters = decode_candidate(candidate)
    pose_parameters = phase_parameters_for_pose(
        parameters,
        saved_phase_parameters,
    )
    controller, controller_state = make_smooth_hybrid_controller(
        model,
        parameters,
        pose_parameters.base_swing_angles,
        fixed_hybrid_parameters,
        cpg_parameters,
        cpg_seed,
        pose_parameters,
    )
    maximum_speed, speed_excess, speed_details = command_speed_metrics(
        parameters
    )
    evaluation = simulate(
        model,
        controller,
        controller_state,
        pose_parameters,
        target_distance,
        max_evaluation_time,
        progress_window,
        maximum_speed,
        speed_excess,
    )
    return evaluation, parameters, speed_details


def evaluate_protected_controller(
    model: mujoco.MjModel,
    saved_phase_parameters: hybrid.gait.GaitParameters,
    fixed_hybrid_parameters: hybrid.HybridParameters,
    timing_parameters: checkpoint_tools.timed.TimingParameters,
    cpg_parameters: np.ndarray,
    cpg_seed: int,
    target_distance: float,
    max_evaluation_time: float,
    progress_window: float,
) -> SmoothEvaluation:
    """Re-evaluate the protected controller for a fair comparison."""

    controller, controller_state = checkpoint_tools.make_controller(
        model,
        saved_phase_parameters,
        fixed_hybrid_parameters,
        timing_parameters,
        cpg_parameters,
        cpg_seed,
    )
    return simulate(
        model,
        controller,
        controller_state,
        saved_phase_parameters,
        target_distance,
        max_evaluation_time,
        progress_window,
        0.0,
        0.0,
    )


def average_speed(evaluation: SmoothEvaluation) -> float:
    """Return average forward speed."""

    if evaluation.walking_time <= 0.0:
        return 0.0
    return evaluation.forward_displacement / evaluation.walking_time


def is_safe(
    evaluation: SmoothEvaluation,
    maximum_heading_radians: float,
    maximum_sideways_displacement: float,
    maximum_stalled_fraction: float,
) -> bool:
    """Apply the strict final-controller gate."""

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


def write_json(path: Path, payload: Any) -> None:
    """Write an indented JSON file."""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def checkpoint_payload(
    generation: int,
    candidate_index: int,
    candidate: np.ndarray,
    parameters: SmoothGaitParameters,
    evaluation: SmoothEvaluation,
    speed_details: dict[str, float],
    initial_checkpoint: Path,
    fixed_hybrid_parameters: hybrid.HybridParameters,
    saved_phase_parameters: hybrid.gait.GaitParameters,
    cpg_parameters: np.ndarray,
    cpg_seed: int,
    target_distance: float,
    max_evaluation_time: float,
    progress_window: float,
) -> dict[str, Any]:
    """Build a complete reproducible smooth-controller checkpoint."""

    return {
        "controller_type": "SmoothTripodNaCPG",
        "generation": generation,
        "candidate_index": candidate_index,
        "source_protected_checkpoint": str(initial_checkpoint),
        "target_distance": target_distance,
        "max_evaluation_time": max_evaluation_time,
        "progress_window": progress_window,
        "normalized_candidate": [float(value) for value in candidate],
        "smooth_parameters": asdict(parameters),
        "base_swing_angles": list(
            saved_phase_parameters.base_swing_angles
        ),
        "fixed_hybrid_parameters": asdict(fixed_hybrid_parameters),
        "cpg_seed": cpg_seed,
        "cpg_dt": hybrid.na_cpg.CPG_DT,
        "fixed_na_cpg_parameters": [
            float(value) for value in cpg_parameters
        ],
        "requested_joint_speeds": speed_details,
        "preferred_maximum_command_speed": (
            PREFERRED_MAXIMUM_COMMAND_SPEED
        ),
        "evaluation": asdict(evaluation),
        "average_forward_speed": average_speed(evaluation),
        "heading_change_degrees": math.degrees(
            evaluation.heading_change_radians
        ),
        "maximum_tilt_degrees": math.degrees(
            evaluation.maximum_tilt_radians
        ),
    }


def print_evaluation(
    title: str,
    evaluation: SmoothEvaluation,
) -> None:
    """Print a compact evaluation summary."""

    print(f"\n{title}")
    print(f"Score: {evaluation.score:.6f}")
    print(f"Forward: {evaluation.forward_displacement:.3f} m")
    print(f"Speed: {average_speed(evaluation):.3f} m/s")
    print(f"Sideways: {evaluation.sideways_displacement:.3f} m")
    print(
        "Heading change: "
        f"{math.degrees(evaluation.heading_change_radians):.2f} degrees"
    )
    print(
        "Maximum tilt: "
        f"{math.degrees(evaluation.maximum_tilt_radians):.2f} degrees"
    )
    print(
        "Self-collision fraction: "
        f"{evaluation.self_collision_fraction:.3f}"
    )
    print(
        "Joint tracking RMSE: "
        f"{math.degrees(evaluation.joint_tracking_rmse_radians):.2f} degrees"
    )
    print(
        "Maximum requested joint speed: "
        f"{evaluation.maximum_requested_joint_speed:.2f} rad/s"
    )
    print(f"Stalled fraction: {evaluation.stalled_window_fraction:.3f}")
    print(f"Reached target: {evaluation.reached_target}")
    print(f"Fell: {evaluation.fell}")


def parse_arguments() -> argparse.Namespace:
    """Parse evolution options."""

    parser = argparse.ArgumentParser(
        description=(
            "Evolve a continuous servo-aware tripod gait while protecting "
            "the current collision-free champion."
        )
    )
    parser.add_argument(
        "--initial-checkpoint",
        type=Path,
        default=DEFAULT_INITIAL_CHECKPOINT,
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
        "--minimum-generation-zero-speed",
        type=float,
        default=DEFAULT_MINIMUM_GENERATION_ZERO_SPEED,
        help=(
            "Abort before CMA-ES if the corrected generation-zero gait "
            "does not reach this forward speed (default: 0.005 m/s)."
        ),
    )
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=DEFAULT_OUTPUT_DIRECTORY,
    )
    arguments = parser.parse_args()

    if arguments.generations < 1:
        parser.error("--generations must be positive.")
    if arguments.population < 4:
        parser.error("--population must be at least 4.")
    if arguments.sigma <= 0.0:
        parser.error("--sigma must be positive.")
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
    if arguments.minimum_generation_zero_speed < 0.0:
        parser.error("--minimum-generation-zero-speed cannot be negative.")
    return arguments


def main() -> None:
    """Run protected smooth-gait CMA-ES."""

    arguments = parse_arguments()
    initial_checkpoint_path = arguments.initial_checkpoint.resolve()
    output_directory = arguments.output_directory.resolve()
    summary_path = output_directory / "smooth_gait_summary.json"
    if summary_path.exists():
        raise SystemExit(
            "The output directory already contains results. Choose a new "
            f"--output-directory:\n  {output_directory}"
        )
    output_directory.mkdir(parents=True, exist_ok=True)

    try:
        cma = importlib.import_module("cma")
    except ModuleNotFoundError as error:
        raise SystemExit(
            "The cma package is required. Run: uv add cma"
        ) from error

    checkpoint = checkpoint_tools.load_json(
        initial_checkpoint_path,
        "protected timed-hybrid checkpoint",
    )
    (
        saved_phase_parameters,
        fixed_hybrid_parameters,
        timing_parameters,
        cpg_parameters,
        cpg_seed,
    ) = checkpoint_tools.checkpoint_controller(checkpoint)

    hybrid.mujoco.set_mjcb_control(None)
    model = hybrid.gait.create_model()
    if model.nu != 12:
        raise SystemExit(f"Expected 12 actuators, found {model.nu}.")

    maximum_heading_radians = math.radians(
        arguments.maximum_heading_degrees
    )
    protected_evaluation = evaluate_protected_controller(
        model,
        saved_phase_parameters,
        fixed_hybrid_parameters,
        timing_parameters,
        cpg_parameters,
        cpg_seed,
        arguments.target_distance,
        arguments.max_evaluation_time,
        arguments.progress_window,
    )
    if not is_safe(
        protected_evaluation,
        maximum_heading_radians,
        arguments.maximum_sideways_displacement,
        arguments.maximum_stalled_fraction,
    ):
        raise SystemExit(
            "The protected checkpoint failed the strict safety gate."
        )
    protected_speed = average_speed(protected_evaluation)

    shutil.copy2(
        initial_checkpoint_path,
        output_directory / "protected_champion.json",
    )
    shutil.copy2(
        initial_checkpoint_path,
        output_directory / "best_controller.json",
    )

    print(f"Loaded protected controller from: {initial_checkpoint_path}")
    print("Controller: smooth tripod + fixed NA-CPG residuals")
    print(f"Search parameters: {PARAMETER_COUNT}")
    print(
        f"Race objective: {arguments.target_distance:.1f} m within "
        f"{arguments.max_evaluation_time:.1f} s"
    )
    print("Final winner must have zero measured self-collision.")
    print("This experiment is headless; no replay window will be opened.")
    print_evaluation("Protected timed-hybrid champion", protected_evaluation)

    starting_candidate = initial_candidate(saved_phase_parameters)
    (
        starting_evaluation,
        starting_parameters,
        starting_speed_details,
    ) = evaluate_smooth_candidate(
        model,
        starting_candidate,
        saved_phase_parameters,
        fixed_hybrid_parameters,
        cpg_parameters,
        cpg_seed,
        arguments.target_distance,
        arguments.max_evaluation_time,
        arguments.progress_window,
    )
    print_evaluation("Generation-zero smooth gait", starting_evaluation)
    print(
        "Generation-zero parameters:\n"
        + json.dumps(asdict(starting_parameters), indent=2)
    )

    starting_speed = average_speed(starting_evaluation)
    if (
        starting_evaluation.fell
        or starting_speed < arguments.minimum_generation_zero_speed
    ):
        status = "generation_zero_failed_propulsion_gate"
        summary = {
            "status": status,
            "improved": False,
            "protected_speed": protected_speed,
            "generation_zero_speed": starting_speed,
            "minimum_generation_zero_speed": (
                arguments.minimum_generation_zero_speed
            ),
            "final_accepted_speed": protected_speed,
            "estimated_three_metre_time": (
                arguments.target_distance / protected_speed
                if protected_speed > 0.0
                else None
            ),
            "protected_checkpoint": str(initial_checkpoint_path),
            "best_smooth_checkpoint": None,
            "final_controller": str(
                output_directory / "best_controller.json"
            ),
        }
        write_json(summary_path, summary)
        print("\nSmooth-tripod validation stopped before CMA-ES.")
        print(
            "Generation zero did not pass the propulsion gate: "
            f"{starting_speed:.6f} m/s < "
            f"{arguments.minimum_generation_zero_speed:.6f} m/s."
        )
        print("The protected champion remains untouched.")
        return

    best_safe_candidate: np.ndarray | None = None
    best_safe_parameters: SmoothGaitParameters | None = None
    best_safe_evaluation: SmoothEvaluation | None = None
    best_safe_speed_details: dict[str, float] | None = None

    if is_safe(
        starting_evaluation,
        maximum_heading_radians,
        arguments.maximum_sideways_displacement,
        arguments.maximum_stalled_fraction,
    ):
        best_safe_candidate = starting_candidate.copy()
        best_safe_parameters = starting_parameters
        best_safe_evaluation = starting_evaluation
        best_safe_speed_details = starting_speed_details
        write_json(
            output_directory / "best_smooth_tripod_gait.json",
            checkpoint_payload(
                0,
                0,
                starting_candidate,
                starting_parameters,
                starting_evaluation,
                starting_speed_details,
                initial_checkpoint_path,
                fixed_hybrid_parameters,
                saved_phase_parameters,
                cpg_parameters,
                cpg_seed,
                arguments.target_distance,
                arguments.max_evaluation_time,
                arguments.progress_window,
            ),
        )

    options = {
        "bounds": [0.0, 1.0],
        "popsize": arguments.population,
        "seed": arguments.seed,
        "verbose": -9,
    }
    strategy = cma.CMAEvolutionStrategy(
        starting_candidate.tolist(),
        arguments.sigma,
        options,
    )

    history: list[dict[str, Any]] = []
    print(
        f"\nStarting smooth-gait CMA-ES with {arguments.population} "
        f"candidates for {arguments.generations} generations."
    )
    print(f"Results will be saved in: {output_directory}")

    for generation in range(1, arguments.generations + 1):
        candidates = strategy.ask()
        generation_evaluations: list[SmoothEvaluation] = []
        generation_parameters: list[SmoothGaitParameters] = []
        generation_speed_details: list[dict[str, float]] = []

        for candidate_index, raw_candidate in enumerate(
            candidates,
            start=1,
        ):
            candidate = np.clip(
                np.asarray(raw_candidate, dtype=float),
                0.0,
                1.0,
            )
            evaluation, parameters, speed_details = (
                evaluate_smooth_candidate(
                    model,
                    candidate,
                    saved_phase_parameters,
                    fixed_hybrid_parameters,
                    cpg_parameters,
                    cpg_seed,
                    arguments.target_distance,
                    arguments.max_evaluation_time,
                    arguments.progress_window,
                )
            )
            generation_evaluations.append(evaluation)
            generation_parameters.append(parameters)
            generation_speed_details.append(speed_details)

            safe = is_safe(
                evaluation,
                maximum_heading_radians,
                arguments.maximum_sideways_displacement,
                arguments.maximum_stalled_fraction,
            )
            speed = average_speed(evaluation)
            if safe and (
                best_safe_evaluation is None
                or speed > average_speed(best_safe_evaluation)
            ):
                best_safe_candidate = candidate.copy()
                best_safe_parameters = parameters
                best_safe_evaluation = evaluation
                best_safe_speed_details = speed_details
                payload = checkpoint_payload(
                    generation,
                    candidate_index,
                    candidate,
                    parameters,
                    evaluation,
                    speed_details,
                    initial_checkpoint_path,
                    fixed_hybrid_parameters,
                    saved_phase_parameters,
                    cpg_parameters,
                    cpg_seed,
                    arguments.target_distance,
                    arguments.max_evaluation_time,
                    arguments.progress_window,
                )
                write_json(
                    output_directory / "best_smooth_tripod_gait.json",
                    payload,
                )

            print(
                f"Generation {generation:03d} | candidate "
                f"{candidate_index:02d}/{arguments.population:02d} "
                f"| frequency {parameters.frequency:.3f} Hz "
                f"| speed {speed:+.4f} m/s "
                f"| forward {evaluation.forward_displacement:+.3f} m "
                f"| tracking "
                f"{math.degrees(evaluation.joint_tracking_rmse_radians):.1f} deg "
                f"| requested {evaluation.maximum_requested_joint_speed:.2f} rad/s "
                f"| collision {evaluation.self_collision_fraction:.3f} "
                f"| safe {safe} | fell {evaluation.fell}"
            )

        strategy.tell(
            candidates,
            [-evaluation.score for evaluation in generation_evaluations],
        )

        generation_best_index = int(
            np.argmax(
                [evaluation.score for evaluation in generation_evaluations]
            )
        )
        generation_best = generation_evaluations[generation_best_index]
        best_safe_speed = (
            average_speed(best_safe_evaluation)
            if best_safe_evaluation is not None
            else None
        )
        history.append(
            {
                "generation": generation,
                "generation_best_score": generation_best.score,
                "generation_best_speed": average_speed(generation_best),
                "generation_best_parameters": asdict(
                    generation_parameters[generation_best_index]
                ),
                "generation_best_requested_speeds": (
                    generation_speed_details[generation_best_index]
                ),
                "best_safe_speed_so_far": best_safe_speed,
                "protected_speed": protected_speed,
            }
        )
        write_json(
            output_directory / "smooth_gait_history.json",
            history,
        )
        print(
            f"Generation {generation:03d} complete | "
            f"best safe smooth speed "
            f"{best_safe_speed if best_safe_speed is not None else 0.0:.4f} m/s "
            f"| protected speed {protected_speed:.4f} m/s"
        )

    improved = (
        best_safe_candidate is not None
        and best_safe_parameters is not None
        and best_safe_evaluation is not None
        and best_safe_speed_details is not None
        and average_speed(best_safe_evaluation) > protected_speed
    )

    if improved:
        winning_payload = checkpoint_payload(
            arguments.generations,
            0,
            best_safe_candidate,
            best_safe_parameters,
            best_safe_evaluation,
            best_safe_speed_details,
            initial_checkpoint_path,
            fixed_hybrid_parameters,
            saved_phase_parameters,
            cpg_parameters,
            cpg_seed,
            arguments.target_distance,
            arguments.max_evaluation_time,
            arguments.progress_window,
        )
        winning_payload["accepted_over_protected_champion"] = True
        write_json(
            output_directory / "best_controller.json",
            winning_payload,
        )
        status = "faster_safe_smooth_controller_found"
        final_speed = average_speed(best_safe_evaluation)
    else:
        status = "protected_controller_remains_faster"
        final_speed = protected_speed

    summary = {
        "status": status,
        "improved": improved,
        "protected_speed": protected_speed,
        "best_safe_smooth_speed": (
            average_speed(best_safe_evaluation)
            if best_safe_evaluation is not None
            else None
        ),
        "final_accepted_speed": final_speed,
        "estimated_three_metre_time": (
            arguments.target_distance / final_speed
            if final_speed > 0.0
            else None
        ),
        "protected_checkpoint": str(initial_checkpoint_path),
        "best_smooth_checkpoint": (
            str(output_directory / "best_smooth_tripod_gait.json")
            if best_safe_evaluation is not None
            else None
        ),
        "final_controller": str(
            output_directory / "best_controller.json"
        ),
    }
    write_json(summary_path, summary)

    print("\nSmooth-tripod evolution finished.")
    print(f"Status: {status}")
    print(f"Protected speed: {protected_speed:.6f} m/s")
    if best_safe_evaluation is not None:
        print_evaluation(
            "Best safe smooth controller",
            best_safe_evaluation,
        )
    else:
        print("No safe smooth controller was found.")
    print(f"Final accepted speed: {final_speed:.6f} m/s")
    print(
        "Saved final controller to: "
        f"{output_directory / 'best_controller.json'}"
    )


if __name__ == "__main__":
    main()

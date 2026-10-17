"""Measure whether the spider's simulated servos can follow faster gaits.

This is a headless diagnostic, not an evolutionary experiment.  It loads a
saved timed-hybrid checkpoint, keeps every parameter fixed except gait
frequency, and compares each actuator's commanded angle with its actual joint
angle.  It also records actuator-force saturation, motion-range loss,
self-collision, stability, and forward speed.

Place this file beside the other Robot Olympics controller scripts.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Callable

import mujoco
import numpy as np

import evolve_hybrid_gait_timing as timed
import evolve_hybrid_tripod_cpg as hybrid


SCRIPT_DIRECTORY = Path(__file__).resolve().parent

DEFAULT_CHECKPOINT = (
    SCRIPT_DIRECTORY
    / "collision_repair_results"
    / "best_timed_hybrid_cpg.json"
)
DEFAULT_OUTPUT_DIRECTORY = (
    SCRIPT_DIRECTORY / "joint_tracking_diagnostic_results"
)

DEFAULT_FREQUENCY_MULTIPLIERS = "1.0,1.25,1.5,2.0,2.5,3.0"
DEFAULT_WALK_DURATION = 15.0
DEFAULT_SAMPLE_RATE = 100.0

# A large tracking error or a strongly reduced motion range indicates that the
# physical joint motion no longer resembles the requested trajectory.
ABSOLUTE_RMSE_WARNING_RADIANS = 0.20
RELATIVE_RMSE_WARNING_FACTOR = 1.50
MINIMUM_MOTION_RANGE_RATIO = 0.75
FORCE_SATURATION_WARNING_FRACTION = 0.25
FORCE_SATURATION_THRESHOLD = 0.98

ACTUATOR_COUNT = 12


def load_json(path: Path, description: str) -> dict[str, Any]:
    """Load a required JSON object."""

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


def write_json(path: Path, payload: Any) -> None:
    """Write an indented JSON file."""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def parse_multipliers(text: str) -> list[float]:
    """Parse a comma-separated list of positive frequency multipliers."""

    try:
        values = [float(value.strip()) for value in text.split(",")]
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "Frequency multipliers must be comma-separated numbers."
        ) from error

    if not values or any(not math.isfinite(value) or value <= 0.0 for value in values):
        raise argparse.ArgumentTypeError(
            "Every frequency multiplier must be finite and positive."
        )

    # Preserve the user's order while removing duplicates.
    return list(dict.fromkeys(values))


def actuator_name(model: mujoco.MjModel, actuator_index: int) -> str:
    """Return a readable actuator name."""

    name = mujoco.mj_id2name(
        model,
        mujoco.mjtObj.mjOBJ_ACTUATOR,
        actuator_index,
    )
    return name if name is not None else f"actuator_{actuator_index}"


def checkpoint_controller(
    payload: dict[str, Any],
) -> tuple[
    hybrid.gait.GaitParameters,
    hybrid.HybridParameters,
    timed.TimingParameters,
    np.ndarray,
    int,
]:
    """Reconstruct the complete controller directly from its checkpoint."""

    phase_values = payload.get("scaled_phase_parameters")
    fixed_values = payload.get("fixed_hybrid_parameters")
    if not isinstance(fixed_values, dict):
        fixed_values = payload.get("hybrid_parameters")
    timing_values = payload.get("timing_parameters")

    if not isinstance(phase_values, dict):
        raise SystemExit(
            "The checkpoint has no scaled_phase_parameters object."
        )
    if not isinstance(fixed_values, dict):
        raise SystemExit(
            "The checkpoint has no fixed_hybrid_parameters object."
        )
    if not isinstance(timing_values, dict):
        raise SystemExit("The checkpoint has no timing_parameters object.")

    try:
        phase_parameters = hybrid.gait.GaitParameters(**phase_values)
        hybrid_parameters = hybrid.HybridParameters(
            frequency_scale=float(fixed_values["frequency_scale"]),
            front_stride_scale=float(fixed_values["front_stride_scale"]),
            middle_stride_scale=float(fixed_values["middle_stride_scale"]),
            rear_stride_scale=float(fixed_values["rear_stride_scale"]),
            front_lift_scale=float(fixed_values["front_lift_scale"]),
            middle_lift_scale=float(fixed_values["middle_lift_scale"]),
            rear_lift_scale=float(fixed_values["rear_lift_scale"]),
            residual_gains=tuple(
                float(value) for value in fixed_values["residual_gains"]
            ),
        )
        timing_parameters = timed.TimingParameters(**timing_values)
    except (KeyError, TypeError, ValueError) as error:
        raise SystemExit(f"Invalid controller checkpoint: {error}") from error

    if len(hybrid_parameters.residual_gains) != ACTUATOR_COUNT:
        raise SystemExit("The checkpoint must contain 12 residual gains.")

    cpg_parameters = np.asarray(
        payload.get("fixed_na_cpg_parameters", []),
        dtype=float,
    )
    if (
        cpg_parameters.shape != (60,)
        or not np.all(np.isfinite(cpg_parameters))
    ):
        raise SystemExit(
            "The checkpoint must contain 60 finite fixed NA-CPG parameters."
        )

    cpg_seed = int(payload.get("cpg_seed", 42))
    if payload.get("cpg_dt") is not None:
        hybrid.na_cpg.CPG_DT = float(payload["cpg_dt"])

    return (
        phase_parameters,
        hybrid_parameters,
        timing_parameters,
        cpg_parameters,
        cpg_seed,
    )


def make_controller(
    model: mujoco.MjModel,
    phase_parameters: hybrid.gait.GaitParameters,
    hybrid_parameters: hybrid.HybridParameters,
    timing_parameters: timed.TimingParameters,
    cpg_parameters: np.ndarray,
    cpg_seed: int,
) -> tuple[
    Callable[[mujoco.MjModel, mujoco.MjData], None],
    dict[str, bool | float | np.ndarray],
]:
    """Build the saved timed hybrid controller without changing the files."""

    cpg = hybrid.create_fixed_cpg(
        model.nu,
        cpg_seed,
        cpg_parameters,
    )

    original_phase_factory = hybrid.gait.make_controller

    def timed_phase_factory(
        _: hybrid.gait.GaitParameters,
    ) -> Callable[[mujoco.MjModel, mujoco.MjData], None]:
        return timed.make_timed_phase_controller(
            phase_parameters,
            timing_parameters,
        )

    hybrid.gait.make_controller = timed_phase_factory
    try:
        return hybrid.make_hybrid_controller(
            cpg,
            phase_parameters,
            hybrid_parameters,
        )
    finally:
        hybrid.gait.make_controller = original_phase_factory


def force_is_saturated(
    model: mujoco.MjModel,
    actuator_index: int,
    force: float,
) -> bool:
    """Check whether one actuator is at its configured force limit."""

    if not bool(model.actuator_forcelimited[actuator_index]):
        return False

    lower = float(model.actuator_forcerange[actuator_index, 0])
    upper = float(model.actuator_forcerange[actuator_index, 1])
    tolerance = (upper - lower) * (1.0 - FORCE_SATURATION_THRESHOLD)
    return force <= lower + tolerance or force >= upper - tolerance


def estimated_lag_seconds(
    commands: np.ndarray,
    actual: np.ndarray,
    sample_interval: float,
    maximum_lag_seconds: float,
) -> float:
    """Estimate positive actual-joint delay by shifted RMSE minimization."""

    if commands.size < 4 or actual.size != commands.size:
        return 0.0

    maximum_steps = min(
        int(round(maximum_lag_seconds / sample_interval)),
        commands.size // 3,
    )
    best_steps = 0
    best_error = math.inf

    for lag_steps in range(maximum_steps + 1):
        if lag_steps == 0:
            shifted_command = commands
            shifted_actual = actual
        else:
            # Positive lag means actual(t) best matches command(t - lag).
            shifted_command = commands[:-lag_steps]
            shifted_actual = actual[lag_steps:]

        error = float(
            np.mean(np.square(shifted_command - shifted_actual))
        )
        if error < best_error:
            best_error = error
            best_steps = lag_steps

    return best_steps * sample_interval


def summarize_actuator(
    index: int,
    name: str,
    commands: list[float],
    actual: list[float],
    velocities: list[float],
    saturation_steps: int,
    measured_steps: int,
    sample_interval: float,
    frequency: float,
) -> dict[str, Any]:
    """Calculate tracking metrics for one actuator."""

    command_array = np.asarray(commands, dtype=float)
    actual_array = np.asarray(actual, dtype=float)
    velocity_array = np.asarray(velocities, dtype=float)
    error = command_array - actual_array
    absolute_error = np.abs(error)

    command_range = float(np.ptp(command_array))
    actual_range = float(np.ptp(actual_array))
    range_ratio = (
        actual_range / command_range if command_range > 1e-9 else 1.0
    )
    maximum_lag = min(1.0, 0.40 / max(frequency, 1e-9))

    return {
        "index": index,
        "name": name,
        "joint_type": "swing" if index % 2 == 0 else "lift",
        "rmse_radians": float(np.sqrt(np.mean(np.square(error)))),
        "rmse_degrees": math.degrees(
            float(np.sqrt(np.mean(np.square(error))))
        ),
        "mean_absolute_error_radians": float(np.mean(absolute_error)),
        "mean_absolute_error_degrees": math.degrees(
            float(np.mean(absolute_error))
        ),
        "p95_absolute_error_radians": float(
            np.percentile(absolute_error, 95)
        ),
        "p95_absolute_error_degrees": math.degrees(
            float(np.percentile(absolute_error, 95))
        ),
        "maximum_absolute_error_radians": float(np.max(absolute_error)),
        "maximum_absolute_error_degrees": math.degrees(
            float(np.max(absolute_error))
        ),
        "command_range_radians": command_range,
        "actual_range_radians": actual_range,
        "motion_range_ratio": range_ratio,
        "estimated_lag_seconds": estimated_lag_seconds(
            command_array,
            actual_array,
            sample_interval,
            maximum_lag,
        ),
        "peak_actual_speed_radians_per_second": float(
            np.max(np.abs(velocity_array))
        ),
        "force_saturation_fraction": (
            saturation_steps / measured_steps
            if measured_steps > 0
            else 0.0
        ),
    }


def group_metrics(
    actuator_results: list[dict[str, Any]],
    joint_type: str,
) -> dict[str, float]:
    """Aggregate tracking results for swing, lift, or all joints."""

    selected = [
        result
        for result in actuator_results
        if joint_type == "all" or result["joint_type"] == joint_type
    ]
    return {
        "mean_rmse_radians": float(
            np.mean([item["rmse_radians"] for item in selected])
        ),
        "mean_rmse_degrees": float(
            np.mean([item["rmse_degrees"] for item in selected])
        ),
        "mean_p95_absolute_error_degrees": float(
            np.mean(
                [item["p95_absolute_error_degrees"] for item in selected]
            )
        ),
        "median_motion_range_ratio": float(
            np.median([item["motion_range_ratio"] for item in selected])
        ),
        "mean_estimated_lag_seconds": float(
            np.mean([item["estimated_lag_seconds"] for item in selected])
        ),
        "maximum_force_saturation_fraction": float(
            np.max(
                [item["force_saturation_fraction"] for item in selected]
            )
        ),
    }


def run_frequency_test(
    model: mujoco.MjModel,
    multiplier: float,
    saved_phase_parameters: hybrid.gait.GaitParameters,
    saved_hybrid_parameters: hybrid.HybridParameters,
    timing_parameters: timed.TimingParameters,
    cpg_parameters: np.ndarray,
    cpg_seed: int,
    walk_duration: float,
    sample_rate: float,
) -> dict[str, Any]:
    """Run one multiplier and return controller and tracking measurements."""

    frequency = saved_phase_parameters.frequency * multiplier
    phase_parameters = replace(
        saved_phase_parameters,
        frequency=frequency,
    )
    # This scale is metadata inside the controller; the physical frequency is
    # supplied directly through phase_parameters above.
    hybrid_parameters = replace(
        saved_hybrid_parameters,
        frequency_scale=(
            saved_hybrid_parameters.frequency_scale * multiplier
        ),
    )

    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    hybrid.gait.set_initial_standing_pose(model, data, phase_parameters)
    controller, controller_state = make_controller(
        model,
        phase_parameters,
        hybrid_parameters,
        timing_parameters,
        cpg_parameters,
        cpg_seed,
    )

    qpos_addresses: list[int] = []
    dof_addresses: list[int] = []
    names: list[str] = []
    for actuator_index in range(model.nu):
        joint_index = int(model.actuator_trnid[actuator_index, 0])
        qpos_addresses.append(int(model.jnt_qposadr[joint_index]))
        dof_addresses.append(int(model.jnt_dofadr[joint_index]))
        names.append(actuator_name(model, actuator_index))

    sampled_commands = [[] for _ in range(model.nu)]
    sampled_actual = [[] for _ in range(model.nu)]
    sampled_velocities = [[] for _ in range(model.nu)]
    saturation_steps = np.zeros(model.nu, dtype=int)

    measured_steps = 0
    collision_steps = 0
    maximum_tilt = 0.0
    minimum_height = math.inf
    walking_start_position: np.ndarray | None = None
    walking_start_yaw: float | None = None
    next_sample_time = 0.0
    sample_interval = 1.0 / sample_rate
    fell = False
    end_time = hybrid.gait.WALK_START_TIME + walk_duration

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
                minimum_height = float(data.qpos[2])

            if data.time < hybrid.gait.WALK_START_TIME:
                continue
            if walking_start_position is None:
                continue

            walking_time = data.time - hybrid.gait.WALK_START_TIME
            measured_steps += 1
            minimum_height = min(minimum_height, float(data.qpos[2]))
            roll, pitch = hybrid.gait.roll_pitch_from_qpos(data)
            maximum_tilt = max(maximum_tilt, math.hypot(roll, pitch))

            if hybrid.gait.has_robot_self_collision(model, data):
                collision_steps += 1

            for actuator_index in range(model.nu):
                if force_is_saturated(
                    model,
                    actuator_index,
                    float(data.actuator_force[actuator_index]),
                ):
                    saturation_steps[actuator_index] += 1

            if walking_time + 1e-12 >= next_sample_time:
                for actuator_index in range(model.nu):
                    sampled_commands[actuator_index].append(
                        float(data.ctrl[actuator_index])
                    )
                    sampled_actual[actuator_index].append(
                        float(data.qpos[qpos_addresses[actuator_index]])
                    )
                    sampled_velocities[actuator_index].append(
                        float(data.qvel[dof_addresses[actuator_index]])
                    )
                while next_sample_time <= walking_time:
                    next_sample_time += sample_interval

            if (
                float(data.qpos[2]) < hybrid.gait.FALL_HEIGHT
                or bool(controller_state["invalid"])
                or not np.all(np.isfinite(data.qpos))
            ):
                fell = True
                break
    finally:
        mujoco.set_mjcb_control(None)

    if walking_start_position is None or walking_start_yaw is None:
        raise RuntimeError("The walking phase did not begin.")

    actuator_results = [
        summarize_actuator(
            actuator_index,
            names[actuator_index],
            sampled_commands[actuator_index],
            sampled_actual[actuator_index],
            sampled_velocities[actuator_index],
            int(saturation_steps[actuator_index]),
            measured_steps,
            sample_interval,
            frequency,
        )
        for actuator_index in range(model.nu)
    ]

    displacement = data.qpos[:3] - walking_start_position
    actual_walking_time = max(
        float(data.time - hybrid.gait.WALK_START_TIME),
        1e-12,
    )
    heading = hybrid.gait.angle_difference(
        hybrid.gait.yaw_from_qpos(data),
        walking_start_yaw,
    )

    return {
        "frequency_multiplier": multiplier,
        "frequency_hz": frequency,
        "completed_walking_time": actual_walking_time,
        "forward_displacement": float(displacement[1]),
        "sideways_displacement": float(displacement[0]),
        "average_forward_speed": float(
            displacement[1] / actual_walking_time
        ),
        "heading_change_degrees": math.degrees(float(heading)),
        "maximum_tilt_degrees": math.degrees(maximum_tilt),
        "minimum_body_height": minimum_height,
        "self_collision_fraction": (
            collision_steps / measured_steps
            if measured_steps > 0
            else 1.0
        ),
        "fell": fell,
        "tracking": {
            "all": group_metrics(actuator_results, "all"),
            "swing": group_metrics(actuator_results, "swing"),
            "lift": group_metrics(actuator_results, "lift"),
        },
        "actuators": actuator_results,
    }


def add_tracking_classification(records: list[dict[str, Any]]) -> None:
    """Classify degradation relative to the exact checkpoint frequency."""

    baseline_record = min(
        records,
        key=lambda record: abs(record["frequency_multiplier"] - 1.0),
    )
    baseline_rmse = float(
        baseline_record["tracking"]["all"]["mean_rmse_radians"]
    )
    warning_rmse = max(
        ABSOLUTE_RMSE_WARNING_RADIANS,
        baseline_rmse * RELATIVE_RMSE_WARNING_FACTOR,
    )

    for record in records:
        tracking = record["tracking"]["all"]
        reasons: list[str] = []
        if tracking["mean_rmse_radians"] > warning_rmse:
            reasons.append("large_joint_angle_error")
        if (
            tracking["median_motion_range_ratio"]
            < MINIMUM_MOTION_RANGE_RATIO
        ):
            reasons.append("joint_motion_range_loss")
        if (
            tracking["maximum_force_saturation_fraction"]
            > FORCE_SATURATION_WARNING_FRACTION
        ):
            reasons.append("frequent_actuator_force_saturation")
        if record["fell"]:
            reasons.append("fell")

        record["tracking_degraded"] = bool(reasons)
        record["tracking_degradation_reasons"] = reasons
        record["tracking_rmse_warning_threshold_radians"] = warning_rmse


def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(
        description=(
            "Measure commanded-versus-actual joint tracking across gait "
            "frequencies."
        )
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
        help="Collision-free timed-hybrid checkpoint to diagnose.",
    )
    parser.add_argument(
        "--frequency-multipliers",
        type=parse_multipliers,
        default=parse_multipliers(DEFAULT_FREQUENCY_MULTIPLIERS),
        help=(
            "Comma-separated multipliers applied to the checkpoint "
            f"frequency (default: {DEFAULT_FREQUENCY_MULTIPLIERS})."
        ),
    )
    parser.add_argument(
        "--walk-duration",
        type=float,
        default=DEFAULT_WALK_DURATION,
        help="Walking seconds tested at each frequency (default: 15).",
    )
    parser.add_argument(
        "--sample-rate",
        type=float,
        default=DEFAULT_SAMPLE_RATE,
        help="Tracking samples recorded per second (default: 100).",
    )
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=DEFAULT_OUTPUT_DIRECTORY,
    )
    arguments = parser.parse_args()

    if arguments.walk_duration <= 0.0:
        parser.error("--walk-duration must be positive.")
    if arguments.sample_rate <= 0.0:
        parser.error("--sample-rate must be positive.")
    return arguments


def main() -> None:
    """Run the complete joint-tracking diagnostic."""

    arguments = parse_arguments()
    checkpoint_path = arguments.checkpoint.resolve()
    output_directory = arguments.output_directory.resolve()
    output_path = output_directory / "joint_tracking_results.json"
    if output_path.exists():
        raise SystemExit(
            "The output file already exists. Choose a new "
            f"--output-directory:\n  {output_directory}"
        )
    output_directory.mkdir(parents=True, exist_ok=True)

    payload = load_json(checkpoint_path, "timed-hybrid checkpoint")
    (
        phase_parameters,
        hybrid_parameters,
        timing_parameters,
        cpg_parameters,
        cpg_seed,
    ) = checkpoint_controller(payload)

    mujoco.set_mjcb_control(None)
    model = hybrid.gait.create_model()
    if model.nu != ACTUATOR_COUNT:
        raise SystemExit(
            f"Expected {ACTUATOR_COUNT} actuators, found {model.nu}."
        )

    print(f"Loaded controller from: {checkpoint_path}")
    print(f"Checkpoint frequency: {phase_parameters.frequency:.6f} Hz")
    print(
        f"Testing {len(arguments.frequency_multipliers)} frequencies for "
        f"{arguments.walk_duration:.1f} walking seconds each."
    )
    print("This diagnostic is headless; no replay window will be opened.\n")

    records: list[dict[str, Any]] = []
    for test_index, multiplier in enumerate(
        arguments.frequency_multipliers,
        start=1,
    ):
        record = run_frequency_test(
            model,
            multiplier,
            phase_parameters,
            hybrid_parameters,
            timing_parameters,
            cpg_parameters,
            cpg_seed,
            arguments.walk_duration,
            arguments.sample_rate,
        )
        records.append(record)

        tracking = record["tracking"]["all"]
        print(
            f"Test {test_index:02d}/{len(arguments.frequency_multipliers):02d} "
            f"| {record['frequency_hz']:.3f} Hz "
            f"({multiplier:.2f}x) "
            f"| speed {record['average_forward_speed']:+.4f} m/s "
            f"| RMSE {tracking['mean_rmse_degrees']:.2f} deg "
            f"| range {tracking['median_motion_range_ratio']:.2f} "
            f"| saturation "
            f"{tracking['maximum_force_saturation_fraction']:.2f} "
            f"| collision {record['self_collision_fraction']:.3f} "
            f"| fell {record['fell']}"
        )

    add_tracking_classification(records)

    non_degraded = [
        record for record in records if not record["tracking_degraded"]
    ]
    highest_trackable = (
        max(non_degraded, key=lambda record: record["frequency_hz"])
        if non_degraded
        else None
    )
    fastest = max(
        records,
        key=lambda record: record["average_forward_speed"],
    )

    result = {
        "experiment": "joint_tracking_frequency_diagnostic",
        "source_checkpoint": str(checkpoint_path),
        "saved_controller": {
            "phase_parameters": asdict(phase_parameters),
            "hybrid_parameters": asdict(hybrid_parameters),
            "timing_parameters": asdict(timing_parameters),
            "cpg_seed": cpg_seed,
            "cpg_dt": hybrid.na_cpg.CPG_DT,
        },
        "walk_duration_per_test": arguments.walk_duration,
        "sample_rate_hz": arguments.sample_rate,
        "classification_thresholds": {
            "absolute_rmse_warning_radians": (
                ABSOLUTE_RMSE_WARNING_RADIANS
            ),
            "relative_rmse_warning_factor": (
                RELATIVE_RMSE_WARNING_FACTOR
            ),
            "minimum_motion_range_ratio": MINIMUM_MOTION_RANGE_RATIO,
            "force_saturation_warning_fraction": (
                FORCE_SATURATION_WARNING_FRACTION
            ),
        },
        "highest_non_degraded_frequency_hz": (
            highest_trackable["frequency_hz"]
            if highest_trackable is not None
            else None
        ),
        "highest_non_degraded_multiplier": (
            highest_trackable["frequency_multiplier"]
            if highest_trackable is not None
            else None
        ),
        "fastest_measured_frequency_hz": fastest["frequency_hz"],
        "fastest_measured_speed": fastest["average_forward_speed"],
        "records": records,
    }
    write_json(output_path, result)

    print("\nJoint-tracking diagnostic finished.")
    if highest_trackable is None:
        print("Every tested frequency showed degraded tracking.")
    else:
        print(
            "Highest frequency without a tracking warning: "
            f"{highest_trackable['frequency_hz']:.3f} Hz "
            f"({highest_trackable['frequency_multiplier']:.2f}x)"
        )
    print(
        "Fastest measured speed: "
        f"{fastest['average_forward_speed']:.4f} m/s at "
        f"{fastest['frequency_hz']:.3f} Hz"
    )
    print(f"Saved detailed results to: {output_path}")


if __name__ == "__main__":
    main()

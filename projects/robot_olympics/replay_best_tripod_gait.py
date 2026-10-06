"""Replay the best evolved tripod gait in the MuJoCo viewer."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import mujoco
from mujoco import viewer

from evolve_tripod_gait import (
    FALL_HEIGHT,
    GaitParameters,
    WALK_START_TIME,
    angle_difference,
    create_model,
    has_robot_self_collision,
    make_controller,
    roll_pitch_from_qpos,
    set_initial_standing_pose,
    yaw_from_qpos,
)


DEFAULT_RESULT_PATH = (
    Path(__file__).resolve().parent
    / "tripod_evolution_results"
    / "best_tripod_gait.json"
)
DEFAULT_WALK_DURATION = 30.0


def parse_arguments() -> argparse.Namespace:
    """Read command-line options."""

    parser = argparse.ArgumentParser(
        description="Replay the best evolved tripod gait in real time."
    )
    parser.add_argument(
        "--parameters",
        type=Path,
        default=DEFAULT_RESULT_PATH,
        help=(
            "Path to best_tripod_gait.json. By default, the script uses "
            "tripod_evolution_results/best_tripod_gait.json beside itself."
        ),
    )
    parser.add_argument(
        "--walk-duration",
        type=float,
        default=None,
        help=(
            "Walking time in seconds. By default, use the duration saved "
            "in the result file (normally 30 seconds)."
        ),
    )
    parser.add_argument(
        "--playback-speed",
        type=float,
        default=1.0,
        help="Viewer playback speed; 1.0 is real time, 2.0 is twice as fast.",
    )
    return parser.parse_args()


def load_result(
    result_path: Path,
) -> tuple[GaitParameters, dict[str, Any], dict[str, Any]]:
    """Load evolved parameters and the saved evaluation from JSON."""

    try:
        payload = json.loads(result_path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise SystemExit(
            "Could not find the evolved gait file:\n"
            f"  {result_path}\n\n"
            "Run evolve_tripod_gait.py first, or pass its location with "
            "--parameters."
        ) from error
    except json.JSONDecodeError as error:
        raise SystemExit(
            f"The result file is not valid JSON: {result_path}\n{error}"
        ) from error

    parameter_values = payload.get("parameters")
    if not isinstance(parameter_values, dict):
        raise SystemExit(
            f"The result file has no 'parameters' object: {result_path}"
        )

    try:
        parameters = GaitParameters(**parameter_values)
    except (TypeError, ValueError) as error:
        raise SystemExit(
            f"The saved gait parameters are invalid: {error}"
        ) from error

    saved_evaluation = payload.get("evaluation", {})
    if not isinstance(saved_evaluation, dict):
        saved_evaluation = {}

    return parameters, saved_evaluation, payload


def print_parameters(parameters: GaitParameters) -> None:
    """Print the parameters being replayed."""

    print("Parameters:")
    print(
        json.dumps(
            {
                "frequency": parameters.frequency,
                "front_stride": parameters.front_stride,
                "middle_stride": parameters.middle_stride,
                "rear_stride": parameters.rear_stride,
                "front_raised_angle": parameters.front_raised_angle,
                "middle_raised_angle": parameters.middle_raised_angle,
                "rear_raised_angle": parameters.rear_raised_angle,
                "front_base_angle": parameters.front_base_angle,
                "rear_base_angle": parameters.rear_base_angle,
            },
            indent=2,
        )
    )


def main() -> None:
    """Load the evolved gait, display it, and report replay metrics."""

    arguments = parse_arguments()
    result_path = arguments.parameters.resolve()

    if arguments.playback_speed <= 0.0:
        raise SystemExit("--playback-speed must be greater than zero.")

    parameters, saved_evaluation, payload = load_result(result_path)

    if arguments.walk_duration is None:
        walk_duration = float(
            saved_evaluation.get("walking_time", DEFAULT_WALK_DURATION)
        )
    else:
        walk_duration = arguments.walk_duration

    if walk_duration <= 0.0:
        raise SystemExit("--walk-duration must be greater than zero.")

    mujoco.set_mjcb_control(None)

    model = create_model()
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    set_initial_standing_pose(model, data, parameters)

    controller = make_controller(parameters)
    mujoco.set_mjcb_control(controller)

    initial_position = data.qpos[:3].copy()
    walking_start_position = None
    walking_start_yaw = None

    minimum_body_height = float(data.qpos[2])
    maximum_tilt = 0.0
    walking_steps = 0
    self_collision_steps = 0
    fell = False

    end_time = WALK_START_TIME + walk_duration

    print(f"Loaded evolved gait from: {result_path}")
    if "generation" in payload:
        print(f"Saved at generation: {payload['generation']}")
    print_parameters(parameters)
    print("\nTripod replay is running.")
    print(
        f"Preparing for {WALK_START_TIME:.1f} seconds, then walking "
        f"for {walk_duration:.1f} seconds."
    )

    try:
        with viewer.launch_passive(model, data) as simulation_viewer:
            while (
                simulation_viewer.is_running()
                and data.time < end_time
            ):
                step_start = time.perf_counter()

                mujoco.mj_step(model, data)

                if (
                    walking_start_position is None
                    and data.time >= WALK_START_TIME
                ):
                    walking_start_position = data.qpos[:3].copy()
                    walking_start_yaw = yaw_from_qpos(data)
                    minimum_body_height = float(data.qpos[2])

                if data.time >= WALK_START_TIME:
                    walking_steps += 1
                    minimum_body_height = min(
                        minimum_body_height,
                        float(data.qpos[2]),
                    )

                    roll, pitch = roll_pitch_from_qpos(data)
                    maximum_tilt = max(
                        maximum_tilt,
                        math.hypot(roll, pitch),
                    )

                    if has_robot_self_collision(model, data):
                        self_collision_steps += 1

                    if data.qpos[2] < FALL_HEIGHT:
                        fell = True

                simulation_viewer.sync()

                target_step_time = (
                    model.opt.timestep / arguments.playback_speed
                )
                remaining_time = target_step_time - (
                    time.perf_counter() - step_start
                )

                if remaining_time > 0.0:
                    time.sleep(remaining_time)
    finally:
        mujoco.set_mjcb_control(None)

    if walking_start_position is None or walking_start_yaw is None:
        print("\nThe viewer closed before walking began.")
        return

    end_position = data.qpos[:3].copy()
    displacement = end_position - walking_start_position
    sideways_displacement = float(displacement[0])
    forward_displacement = float(displacement[1])
    horizontal_distance = math.hypot(
        sideways_displacement,
        forward_displacement,
    )
    heading_change = angle_difference(
        yaw_from_qpos(data),
        walking_start_yaw,
    )
    collision_fraction = (
        self_collision_steps / walking_steps
        if walking_steps > 0
        else 0.0
    )
    actual_walking_time = max(data.time - WALK_START_TIME, 0.0)

    print("\nReplay results")
    print(f"Initial standing position: {initial_position}")
    print(f"Walking start position: {walking_start_position}")
    print(f"End position: {end_position}")
    print(f"Walking displacement: {displacement}")
    print(f"Sideways displacement (X): {sideways_displacement:.3f} m")
    print(f"Forward displacement (Y): {forward_displacement:.3f} m")
    print(f"Heading change: {math.degrees(heading_change):.2f} degrees")
    print(f"Horizontal distance: {horizontal_distance:.3f} m")
    print(f"Maximum tilt: {math.degrees(maximum_tilt):.2f} degrees")
    print(f"Minimum height: {minimum_body_height:.3f} m")
    print(f"Self-collision fraction: {collision_fraction:.3f}")
    print(f"Fell: {fell}")

    if actual_walking_time > 0.0:
        print(
            "Average forward speed: "
            f"{forward_displacement / actual_walking_time:.3f} m/s"
        )

    if saved_evaluation:
        saved_forward = saved_evaluation.get("forward_displacement")
        saved_sideways = saved_evaluation.get("sideways_displacement")

        if saved_forward is not None and saved_sideways is not None:
            print("\nSaved headless-evaluation result")
            print(f"Forward displacement: {float(saved_forward):.3f} m")
            print(f"Sideways displacement: {float(saved_sideways):.3f} m")


if __name__ == "__main__":
    main()

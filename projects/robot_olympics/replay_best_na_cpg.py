"""Replay and evaluate the best evolved NA-CPG controller."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from mujoco import viewer

import evolve_na_cpg as na_cpg
import evolve_tripod_gait as gait


SCRIPT_DIRECTORY = Path(__file__).resolve().parent
DEFAULT_CONTROLLER = (
    SCRIPT_DIRECTORY
    / "na_cpg_stage1_results"
    / "best_na_cpg.json"
)
DEFAULT_WALK_DURATION = 30.0


def load_controller(
    path: Path,
) -> tuple[dict[str, Any], np.ndarray, gait.GaitParameters]:
    """Load and validate a saved NA-CPG checkpoint."""

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise SystemExit(
            "Could not find the evolved NA-CPG file:\n"
            f"  {path}\n\n"
            "Pass its location with --controller."
        ) from error
    except json.JSONDecodeError as error:
        raise SystemExit(
            f"The controller file is not valid JSON: {path}\n{error}"
        ) from error

    if payload.get("controller_type") != "NaCPG":
        raise SystemExit(
            f"The file is not an NA-CPG checkpoint: {path}"
        )

    flat_parameters = np.asarray(
        payload.get("flat_parameters", []),
        dtype=float,
    )

    if flat_parameters.shape != (60,):
        raise SystemExit(
            "Expected 60 saved NA-CPG parameters, received "
            f"shape {flat_parameters.shape}."
        )

    if not np.all(np.isfinite(flat_parameters)):
        raise SystemExit("The saved NA-CPG parameters are not finite.")

    pose_values = payload.get("standing_pose_parameters")
    if not isinstance(pose_values, dict):
        raise SystemExit(
            "The checkpoint has no standing_pose_parameters object."
        )

    try:
        pose_parameters = gait.GaitParameters(**pose_values)
    except (TypeError, ValueError) as error:
        raise SystemExit(
            f"The saved standing pose is invalid: {error}"
        ) from error

    return payload, flat_parameters, pose_parameters


def apply_saved_controller_settings(payload: dict[str, Any]) -> None:
    """Use the exact output mapping saved during evolution."""

    na_cpg.CPG_DT = float(payload.get("cpg_dt", na_cpg.CPG_DT))
    na_cpg.CPG_BLEND_DURATION = float(
        payload.get(
            "cpg_blend_duration",
            na_cpg.CPG_BLEND_DURATION,
        )
    )
    na_cpg.SWING_RANGE = float(
        payload.get("swing_range", na_cpg.SWING_RANGE)
    )
    na_cpg.LIFT_RANGE = float(
        payload.get("lift_range", na_cpg.LIFT_RANGE)
    )

    weights = payload.get("fitness_weights", {})
    if isinstance(weights, dict):
        na_cpg.CPG_SIDEWAYS_WEIGHT = float(
            weights.get("sideways", na_cpg.CPG_SIDEWAYS_WEIGHT)
        )
        na_cpg.CPG_YAW_WEIGHT = float(
            weights.get("yaw", na_cpg.CPG_YAW_WEIGHT)
        )
        na_cpg.CPG_TILT_WEIGHT = float(
            weights.get("tilt", na_cpg.CPG_TILT_WEIGHT)
        )
        na_cpg.CPG_SELF_COLLISION_WEIGHT = float(
            weights.get(
                "self_collision",
                na_cpg.CPG_SELF_COLLISION_WEIGHT,
            )
        )


def run_visual_replay(
    model: mujoco.MjModel,
    candidate: np.ndarray,
    pose_parameters: gait.GaitParameters,
    cpg_seed: int,
    walk_duration: float,
) -> gait.EvaluationResult:
    """Replay one NA-CPG controller in the interactive viewer."""

    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    gait.set_initial_standing_pose(model, data, pose_parameters)

    cpg = na_cpg.create_cpg(model.nu, cpg_seed)
    na_cpg.set_cpg_candidate(cpg, candidate)
    controller, controller_state = na_cpg.make_cpg_controller(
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

    end_time = na_cpg.WALK_START_TIME + walk_duration

    try:
        with viewer.launch_passive(model, data) as simulation_viewer:
            while simulation_viewer.is_running() and data.time < end_time:
                step_start = time.time()
                mujoco.mj_step(model, data)
                simulation_viewer.sync()

                if (
                    walking_start_position is None
                    and data.time >= na_cpg.WALK_START_TIME
                ):
                    walking_start_position = data.qpos[:3].copy()
                    walking_start_yaw = gait.yaw_from_qpos(data)
                    minimum_body_height = float(data.qpos[2])

                if data.time >= na_cpg.WALK_START_TIME:
                    walking_steps += 1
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

                remaining_time = (
                    model.opt.timestep
                    - (time.time() - step_start)
                )
                if remaining_time > 0.0:
                    time.sleep(remaining_time)
    finally:
        mujoco.set_mjcb_control(None)

    if walking_start_position is None or walking_start_yaw is None:
        return gait.EvaluationResult(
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
    actual_walking_time = max(
        data.time - na_cpg.WALK_START_TIME,
        0.0,
    )
    tilt_excess = max(
        0.0,
        maximum_tilt - gait.TILT_ALLOWANCE,
    )

    score = (
        forward_displacement
        - na_cpg.CPG_SIDEWAYS_WEIGHT * abs(sideways_displacement)
        - na_cpg.CPG_YAW_WEIGHT * abs(heading_change)
        - na_cpg.CPG_TILT_WEIGHT * tilt_excess
        - na_cpg.CPG_SELF_COLLISION_WEIGHT * collision_fraction
    )

    if fell:
        unfinished_fraction = max(
            0.0,
            1.0 - actual_walking_time / walk_duration,
        )
        score -= gait.FALL_PENALTY * (1.0 + unfinished_fraction)

    return gait.EvaluationResult(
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
    )


def print_result(result: gait.EvaluationResult) -> None:
    """Print the replay metrics."""

    speed = na_cpg.average_forward_speed(result)

    print("\nNA-CPG replay result")
    print(f"Score: {result.score:.6f}")
    print(f"Forward: {result.forward_displacement:.3f} m")
    print(f"Sideways: {result.sideways_displacement:.3f} m")
    print(
        "Heading change: "
        f"{math.degrees(result.heading_change_radians):.2f} degrees"
    )
    print(
        "Maximum tilt: "
        f"{math.degrees(result.maximum_tilt_radians):.2f} degrees"
    )
    print(f"Minimum height: {result.minimum_body_height:.3f} m")
    print(
        "Self-collision fraction: "
        f"{result.self_collision_fraction:.3f}"
    )
    print(f"Fell: {result.fell}")
    print(f"Average forward speed: {speed:.3f} m/s")

    if speed > 0.0:
        print(f"Estimated time for 3 metres: {3.0 / speed:.1f} seconds")


def parse_arguments() -> argparse.Namespace:
    """Parse command-line options."""

    parser = argparse.ArgumentParser(
        description="Replay the best evolved NA-CPG in MuJoCo."
    )
    parser.add_argument(
        "--controller",
        type=Path,
        default=DEFAULT_CONTROLLER,
        help="Path to best_na_cpg.json.",
    )
    parser.add_argument(
        "--walk-duration",
        type=float,
        default=DEFAULT_WALK_DURATION,
        help="Visual walking duration in seconds (default: 30).",
    )

    arguments = parser.parse_args()
    if arguments.walk_duration <= 0.0:
        parser.error("--walk-duration must be positive.")

    return arguments


def main() -> None:
    """Load and visually replay the best NA-CPG checkpoint."""

    arguments = parse_arguments()
    controller_path = arguments.controller.resolve()
    payload, candidate, pose_parameters = load_controller(controller_path)
    apply_saved_controller_settings(payload)

    cpg_seed = int(payload.get("cpg_seed", 42))
    saved_evaluation = payload.get("evaluation", {})

    mujoco.set_mjcb_control(None)
    model = gait.create_model()

    if model.nu != 12:
        raise RuntimeError(
            f"Expected 12 actuators, but ARIEL created {model.nu}."
        )

    print(f"Loaded evolved NA-CPG from: {controller_path}")
    print(f"Saved at generation: {payload.get('generation', 'unknown')}")
    print(f"Parameters: {candidate.size}")
    print(
        "Saved 10-second speed: "
        f"{float(payload.get('average_forward_speed', 0.0)):.3f} m/s"
    )
    if isinstance(saved_evaluation, dict):
        print(
            "Saved self-collision fraction: "
            f"{float(saved_evaluation.get('self_collision_fraction', 0.0)):.3f}"
        )

    print(
        f"\nPreparing for {na_cpg.WALK_START_TIME:.1f} seconds, "
        f"then replaying for {arguments.walk_duration:.1f} seconds."
    )

    result = run_visual_replay(
        model=model,
        candidate=candidate,
        pose_parameters=pose_parameters,
        cpg_seed=cpg_seed,
        walk_duration=arguments.walk_duration,
    )
    print_result(result)


if __name__ == "__main__":
    main()

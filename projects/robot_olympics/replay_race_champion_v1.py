"""Visually replay a saved three-metre race-controller checkpoint."""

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

import evolve_hybrid_gait_timing as timed
import evolve_hybrid_tripod_cpg as hybrid
import evolve_speed_bridge_curriculum as bridge
import evolve_three_metre_race as race


SCRIPT_DIRECTORY = Path(__file__).resolve().parent
DEFAULT_CONTROLLER = (
    SCRIPT_DIRECTORY
    / "three_metre_race_results_v2"
    / "champion_video_snapshot.json"
)


def parse_arguments() -> argparse.Namespace:
    """Read replay options."""

    parser = argparse.ArgumentParser(
        description="Replay a saved three-metre race champion in MuJoCo."
    )
    parser.add_argument(
        "--controller",
        type=Path,
        default=DEFAULT_CONTROLLER,
        help="Race-controller JSON to replay.",
    )
    parser.add_argument(
        "--walk-duration",
        type=float,
        default=None,
        help=(
            "Walking seconds. By default, use the evaluation time saved "
            "in the checkpoint."
        ),
    )
    parser.add_argument(
        "--target-distance",
        type=float,
        default=None,
        help=(
            "Stop after this forward distance. By default, use the saved "
            "target distance."
        ),
    )
    parser.add_argument(
        "--hold-at-end",
        type=float,
        default=5.0,
        help="Keep the final pose visible for this many seconds.",
    )
    parser.add_argument(
        "--stand-only",
        action="store_true",
        help="Show the initialized standing morphology without walking.",
    )
    arguments = parser.parse_args()

    if arguments.walk_duration is not None and arguments.walk_duration <= 0:
        parser.error("--walk-duration must be positive.")
    if arguments.target_distance is not None and arguments.target_distance <= 0:
        parser.error("--target-distance must be positive.")
    if arguments.hold_at_end < 0:
        parser.error("--hold-at-end cannot be negative.")
    return arguments


def load_checkpoint(path: Path) -> tuple[
    dict[str, Any],
    np.ndarray,
    hybrid.gait.GaitParameters,
    np.ndarray,
    int,
]:
    """Load and validate one race-controller checkpoint."""

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise SystemExit(
            "Could not find the race-controller checkpoint:\n"
            f"  {path}"
        ) from error
    except json.JSONDecodeError as error:
        raise SystemExit(
            f"The controller file is not valid JSON:\n  {path}\n{error}"
        ) from error

    if payload.get("controller_type") != "ThreeMetreRaceTimedHybrid":
        raise SystemExit(
            "This is not a ThreeMetreRaceTimedHybrid checkpoint:\n"
            f"  {path}"
        )

    candidate = np.asarray(
        payload.get("normalized_race_candidate", []),
        dtype=float,
    )
    if candidate.shape != (race.SEARCH_PARAMETER_COUNT,):
        raise SystemExit(
            "Expected 25 normalized race parameters, received "
            f"shape {candidate.shape}."
        )
    if not np.all(np.isfinite(candidate)):
        raise SystemExit("The saved race parameters are not finite.")

    baseline_values = payload.get("baseline_phase_parameters")
    if not isinstance(baseline_values, dict):
        raise SystemExit(
            "The checkpoint has no baseline_phase_parameters object."
        )
    try:
        baseline = hybrid.gait.GaitParameters(**baseline_values)
    except (TypeError, ValueError) as error:
        raise SystemExit(f"Invalid baseline parameters: {error}") from error

    cpg_parameters = np.asarray(
        payload.get("fixed_na_cpg_parameters", []),
        dtype=float,
    )
    if cpg_parameters.shape != (60,) or not np.all(
        np.isfinite(cpg_parameters)
    ):
        raise SystemExit(
            "The checkpoint must contain 60 finite NA-CPG parameters."
        )

    cpg_seed = int(payload.get("cpg_seed", 42))
    return payload, candidate, baseline, cpg_parameters, cpg_seed


def make_controller(
    model: mujoco.MjModel,
    candidate: np.ndarray,
    baseline: hybrid.gait.GaitParameters,
    cpg_parameters: np.ndarray,
    cpg_seed: int,
) -> tuple[
    hybrid.gait.GaitParameters,
    timed.TimingParameters,
    Any,
    dict[str, Any],
]:
    """Reconstruct the exact timed hybrid controller."""

    hybrid_parameters, phase_parameters, timing_parameters = (
        race.physical_values(candidate, baseline)
    )
    cpg = hybrid.create_fixed_cpg(
        model.nu,
        cpg_seed,
        cpg_parameters,
    )

    original_phase_factory = hybrid.gait.make_controller

    def timed_phase_factory(
        _: hybrid.gait.GaitParameters,
    ):
        return timed.make_timed_phase_controller(
            phase_parameters,
            timing_parameters,
        )

    hybrid.gait.make_controller = timed_phase_factory
    try:
        controller, controller_state = hybrid.make_hybrid_controller(
            cpg,
            phase_parameters,
            hybrid_parameters,
        )
    finally:
        hybrid.gait.make_controller = original_phase_factory

    return (
        phase_parameters,
        timing_parameters,
        controller,
        controller_state,
    )


def hold_viewer(simulation_viewer: Any, seconds: float) -> None:
    """Keep a frozen pose visible for a short wall-clock interval."""

    end = time.time() + seconds
    while simulation_viewer.is_running() and time.time() < end:
        simulation_viewer.sync()
        time.sleep(0.02)


def initialize_camera(simulation_viewer: Any, data: mujoco.MjData) -> None:
    """Use a useful diagonal view centred on the robot."""

    simulation_viewer.cam.lookat[:] = data.qpos[:3]
    simulation_viewer.cam.distance = 1.35
    simulation_viewer.cam.azimuth = 145.0
    simulation_viewer.cam.elevation = -22.0


def run_replay(
    model: mujoco.MjModel,
    candidate: np.ndarray,
    baseline: hybrid.gait.GaitParameters,
    cpg_parameters: np.ndarray,
    cpg_seed: int,
    walk_duration: float,
    target_distance: float,
    hold_at_end: float,
    stand_only: bool,
) -> None:
    """Open the MuJoCo viewer and replay the saved controller."""

    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)

    (
        phase_parameters,
        timing_parameters,
        controller,
        controller_state,
    ) = make_controller(
        model,
        candidate,
        baseline,
        cpg_parameters,
        cpg_seed,
    )

    hybrid.gait.set_initial_standing_pose(
        model,
        data,
        phase_parameters,
    )

    print(f"Frequency: {phase_parameters.frequency:.6f} Hz")
    print(f"Timing boundaries: {timing_parameters}")

    if stand_only:
        print("Standing morphology is displayed. Close the viewer when done.")
        with viewer.launch_passive(model, data) as simulation_viewer:
            initialize_camera(simulation_viewer, data)
            while simulation_viewer.is_running():
                simulation_viewer.sync()
                time.sleep(0.02)
        return

    walking_start_position: np.ndarray | None = None
    walking_start_yaw: float | None = None
    maximum_tilt = 0.0
    minimum_height = float(data.qpos[2])
    walking_steps = 0
    collision_steps = 0
    reached_target = False
    completion_time: float | None = None
    fell = False

    end_time = hybrid.gait.WALK_START_TIME + walk_duration
    mujoco.set_mjcb_control(controller)

    print(
        f"Preparing for {hybrid.gait.WALK_START_TIME:.1f} seconds, then "
        f"walking for at most {walk_duration:.1f} seconds."
    )
    print(f"The replay stops if it reaches {target_distance:.1f} metres.")

    try:
        with viewer.launch_passive(model, data) as simulation_viewer:
            initialize_camera(simulation_viewer, data)
            while simulation_viewer.is_running() and data.time < end_time:
                step_start = time.time()
                mujoco.mj_step(model, data)
                simulation_viewer.cam.lookat[:] = data.qpos[:3]
                simulation_viewer.sync()

                if (
                    walking_start_position is None
                    and data.time >= hybrid.gait.WALK_START_TIME
                ):
                    walking_start_position = data.qpos[:3].copy()
                    walking_start_yaw = hybrid.gait.yaw_from_qpos(data)
                    minimum_height = float(data.qpos[2])

                if (
                    data.time >= hybrid.gait.WALK_START_TIME
                    and walking_start_position is not None
                ):
                    walking_steps += 1
                    walking_time = (
                        data.time - hybrid.gait.WALK_START_TIME
                    )
                    forward = float(
                        data.qpos[1] - walking_start_position[1]
                    )

                    minimum_height = min(
                        minimum_height,
                        float(data.qpos[2]),
                    )
                    roll, pitch = hybrid.gait.roll_pitch_from_qpos(data)
                    maximum_tilt = max(
                        maximum_tilt,
                        math.hypot(roll, pitch),
                    )

                    if hybrid.gait.has_robot_self_collision(model, data):
                        collision_steps += 1

                    if (
                        data.qpos[2] < hybrid.gait.FALL_HEIGHT
                        or bool(controller_state["invalid"])
                        or not np.all(np.isfinite(data.qpos))
                    ):
                        fell = True
                        break

                    if forward >= target_distance:
                        reached_target = True
                        completion_time = float(walking_time)
                        break

                remaining = model.opt.timestep - (
                    time.time() - step_start
                )
                if remaining > 0.0:
                    time.sleep(remaining)

            if hold_at_end > 0.0 and simulation_viewer.is_running():
                print(
                    f"Holding the final pose for {hold_at_end:.1f} seconds."
                )
                hold_viewer(simulation_viewer, hold_at_end)
    finally:
        mujoco.set_mjcb_control(None)

    if walking_start_position is None or walking_start_yaw is None:
        print("The viewer closed before walking began.")
        return

    displacement = data.qpos[:3] - walking_start_position
    sideways = float(displacement[0])
    forward = float(displacement[1])
    walking_time = max(
        data.time - hybrid.gait.WALK_START_TIME,
        0.0,
    )
    heading = hybrid.gait.angle_difference(
        hybrid.gait.yaw_from_qpos(data),
        walking_start_yaw,
    )
    collision_fraction = (
        collision_steps / walking_steps if walking_steps > 0 else 1.0
    )
    speed = forward / walking_time if walking_time > 0 else 0.0

    print("\nRace replay result")
    print(f"Forward: {forward:.3f} m")
    print(f"Sideways: {sideways:.3f} m")
    print(f"Heading change: {math.degrees(heading):.2f} degrees")
    print(f"Maximum tilt: {math.degrees(maximum_tilt):.2f} degrees")
    print(f"Minimum height: {minimum_height:.3f} m")
    print(f"Self-collision fraction: {collision_fraction:.4f}")
    print(f"Average forward speed: {speed:.4f} m/s")
    print(f"Reached target: {reached_target}")
    if completion_time is not None:
        print(f"Completion time: {completion_time:.3f} s")
    print(f"Fell: {fell}")


def main() -> None:
    """Load the saved checkpoint and open its visual replay."""

    arguments = parse_arguments()
    controller_path = arguments.controller.resolve()

    bridge.configure_evaluator()
    (
        payload,
        candidate,
        baseline,
        cpg_parameters,
        cpg_seed,
    ) = load_checkpoint(controller_path)

    if payload.get("cpg_dt") is not None:
        hybrid.na_cpg.CPG_DT = float(payload["cpg_dt"])

    walk_duration = (
        float(arguments.walk_duration)
        if arguments.walk_duration is not None
        else float(payload.get("max_evaluation_time", 60.0))
    )
    target_distance = (
        float(arguments.target_distance)
        if arguments.target_distance is not None
        else float(payload.get("target_distance", 3.0))
    )

    model = hybrid.gait.create_model()
    if model.nu != 12:
        raise SystemExit(f"Expected 12 actuators, found {model.nu}.")

    print(f"Loaded race controller from: {controller_path}")
    print(
        "Saved race location: "
        f"stage {int(payload.get('race_stage_index', -1)) + 1}, "
        f"attempt {payload.get('race_attempt', '?')}, "
        f"generation {payload.get('generation', '?')}"
    )

    run_replay(
        model,
        candidate,
        baseline,
        cpg_parameters,
        cpg_seed,
        walk_duration,
        target_distance,
        arguments.hold_at_end,
        arguments.stand_only,
    )


if __name__ == "__main__":
    main()

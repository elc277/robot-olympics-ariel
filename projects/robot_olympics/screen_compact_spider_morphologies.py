"""Screen exact shorter spider morphologies with a protected controller.

ARIEL's BrickModule has a fixed physical size, so leg length is discrete. This
experiment tests all eight combinations in which the front, middle, and rear
leg pairs have either zero or one upper-leg brick between their swing and lift
hinges. The lower segment always keeps the exact two-brick ``lower`` + ``foot``
construction from six_legged_body.py, and every morphology keeps the same
twelve actuated hinges.

The saved collision-free controller is transferred unchanged to every body.
This is intentionally a morphology screen, not controller evolution. A body is
promising only if it is collision-free, stable, directionally valid, and
faster than the reconstructed reference body.

Place this file beside six_legged_body.py, diagnose_joint_tracking.py, and the
other Robot Olympics scripts.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass
from itertools import count, product
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from ariel.body_phenotypes.robogen_lite.config import ModuleFaces
from ariel.body_phenotypes.robogen_lite.modules.brick import BrickModule
from ariel.body_phenotypes.robogen_lite.modules.core import CoreModule
from ariel.body_phenotypes.robogen_lite.modules.hinge import HingeModule
from ariel.simulation.environments import SimpleFlatWorld

import diagnose_joint_tracking as checkpoint_tools
import evolve_hybrid_tripod_cpg as hybrid


SCRIPT_DIRECTORY = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT = (
    SCRIPT_DIRECTORY
    / "collision_repair_results"
    / "best_timed_hybrid_cpg.json"
)
DEFAULT_OUTPUT_DIRECTORY = (
    SCRIPT_DIRECTORY / "exact_morphology_screen_v1"
)

SPAWN_POSITION = [0.0, 0.0, 0.30]
TARGET_DISTANCE = 3.0
DEFAULT_WALK_DURATION = 15.0
DEFAULT_PROGRESS_WINDOW = 5.0
DEFAULT_MINIMUM_REFERENCE_SPEED = 0.040

MAXIMUM_HEADING_DEGREES = 10.0
MAXIMUM_SIDEWAYS_DISPLACEMENT = 0.15
MAXIMUM_STALLED_FRACTION = 0.25
MINIMUM_PROGRESS_PER_WINDOW = 0.01
COLLISION_EPSILON = 1e-12

Submodule = HingeModule | BrickModule
Module = CoreModule | Submodule

FRONT = ModuleFaces.FRONT
LEFT = ModuleFaces.LEFT
BACK = ModuleFaces.BACK
RIGHT = ModuleFaces.RIGHT


@dataclass(frozen=True)
class Morphology:
    """Numbers of upper-leg bricks for the three symmetric leg pairs."""

    front_upper_bricks: int
    middle_upper_bricks: int
    rear_upper_bricks: int

    @property
    def name(self) -> str:
        """Return a short directory-safe identifier."""

        return (
            f"front{self.front_upper_bricks}_"
            f"middle{self.middle_upper_bricks}_"
            f"rear{self.rear_upper_bricks}"
        )

    @property
    def total_leg_bricks(self) -> int:
        """Count upper and lower bricks across all six legs."""

        upper = 2 * (
            self.front_upper_bricks
            + self.middle_upper_bricks
            + self.rear_upper_bricks
        )
        # Every leg keeps both the original `lower` and `foot` bricks.
        lower = 12
        return upper + lower


@dataclass(frozen=True)
class Evaluation:
    """Measurements for one morphology using the fixed controller."""

    forward_displacement: float
    sideways_displacement: float
    heading_change_radians: float
    maximum_tilt_radians: float
    minimum_body_height: float
    self_collision_fraction: float
    walking_time: float
    progress_windows: tuple[float, ...]
    stalled_window_fraction: float
    fell: bool
    reached_target: bool
    completion_time: float | None

    @property
    def average_forward_speed(self) -> float:
        """Return average forward speed in metres per second."""

        if self.walking_time <= 0.0:
            return 0.0
        return self.forward_displacement / self.walking_time


def attach(
    parent: Module,
    face: ModuleFaces,
    module: Submodule,
    name: str,
    rotation: float = 0.0,
) -> Submodule:
    """Attach one ARIEL module and give it a deterministic readable name."""

    full_name = f"{parent.name}-{name}"
    parent.sites[face].attach_body(
        body=module.body,
        prefix=full_name + "-",
    )
    module.name = full_name
    if rotation != 0.0:
        module.rotate(rotation)
    return module


def build_leg(
    body_segment: Module,
    side: ModuleFaces,
    label: str,
    upper_brick_count: int,
    indices: Iterator[int],
) -> None:
    """Build one two-hinge leg with a discrete upper-segment length."""

    swing_hinge = attach(
        body_segment,
        side,
        HingeModule(index=next(indices)),
        f"{label}-swing",
    )

    upper_parent: Module = swing_hinge
    for brick_index in range(upper_brick_count):
        upper_parent = attach(
            upper_parent,
            FRONT,
            BrickModule(index=next(indices)),
            f"upper-{brick_index + 1}",
        )

    lift_hinge = attach(
        upper_parent,
        FRONT,
        HingeModule(index=next(indices)),
        "lift",
        rotation=90.0,
    )

    # Preserve the exact two-brick vertical section from six_legged_body.py.
    lower_leg = attach(
        lift_hinge,
        FRONT,
        BrickModule(index=next(indices)),
        "lower",
    )
    attach(
        lower_leg,
        FRONT,
        BrickModule(index=next(indices)),
        "foot",
    )


def build_spider(morphology: Morphology) -> CoreModule:
    """Construct one six-legged ARIEL body for the morphology screen."""

    indices = count(start=1)
    core = CoreModule(index=0)
    core.name = "core"

    front_body = attach(
        core,
        FRONT,
        BrickModule(index=next(indices)),
        "front-body",
    )
    rear_body = attach(
        core,
        BACK,
        BrickModule(index=next(indices)),
        "rear-body",
    )

    sections = (
        (
            "front",
            front_body,
            morphology.front_upper_bricks,
        ),
        (
            "middle",
            core,
            morphology.middle_upper_bricks,
        ),
        (
            "rear",
            rear_body,
            morphology.rear_upper_bricks,
        ),
    )

    for section_name, body_segment, upper_bricks in sections:
        build_leg(
            body_segment,
            LEFT,
            f"{section_name}-left",
            upper_bricks,
            indices,
        )
        build_leg(
            body_segment,
            RIGHT,
            f"{section_name}-right",
            upper_bricks,
            indices,
        )

    return core


def create_model(morphology: Morphology) -> mujoco.MjModel:
    """Compile one morphology in the same flat ARIEL world."""

    world = SimpleFlatWorld()
    robot = build_spider(morphology)
    world.spawn(
        robot.spec,
        position=SPAWN_POSITION,
        correct_collision_with_floor=True,
    )
    model = world.spec.compile()
    if model.nu != 12:
        raise RuntimeError(
            f"{morphology.name}: expected 12 actuators, found {model.nu}."
        )
    return model


def validate_actuator_order(model: mujoco.MjModel) -> None:
    """Ensure the controller's six swing/lift pairs still match the body."""

    expected = (
        "front-left",
        "front-right",
        "middle-left",
        "middle-right",
        "rear-left",
        "rear-right",
    )
    for leg_index, marker in enumerate(expected):
        for actuator_index in (2 * leg_index, 2 * leg_index + 1):
            name = mujoco.mj_id2name(
                model,
                mujoco.mjtObj.mjOBJ_ACTUATOR,
                actuator_index,
            )
            if name is None or marker not in name:
                raise RuntimeError(
                    "Unexpected actuator order for morphology transfer: "
                    f"actuator {actuator_index} is {name!r}; expected "
                    f"a name containing {marker!r}."
                )


def evaluate(
    model: mujoco.MjModel,
    controller: Callable[[mujoco.MjModel, mujoco.MjData], None],
    controller_state: dict[str, bool | float | np.ndarray],
    phase_parameters: hybrid.gait.GaitParameters,
    target_distance: float,
    walk_duration: float,
    progress_window: float,
) -> Evaluation:
    """Evaluate one morphology headlessly with the fixed controller."""

    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    hybrid.gait.set_initial_standing_pose(model, data, phase_parameters)

    walking_start_position: np.ndarray | None = None
    walking_start_yaw: float | None = None
    minimum_height = float(data.qpos[2])
    maximum_tilt = 0.0
    walking_steps = 0
    collision_steps = 0
    progress_windows: list[float] = []
    previous_window_forward = 0.0
    next_progress_time = progress_window
    fell = False
    reached_target = False
    completion_time: float | None = None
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

            if (
                data.time < hybrid.gait.WALK_START_TIME
                or walking_start_position is None
            ):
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

            minimum_height = min(minimum_height, float(data.qpos[2]))
            roll, pitch = hybrid.gait.roll_pitch_from_qpos(data)
            maximum_tilt = max(
                maximum_tilt,
                math.hypot(roll, pitch),
            )

            if hybrid.gait.has_robot_self_collision(model, data):
                collision_steps += 1

            invalid = bool(controller_state.get("invalid", False))
            if (
                float(data.qpos[2]) < hybrid.gait.FALL_HEIGHT
                or invalid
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
        return Evaluation(
            forward_displacement=0.0,
            sideways_displacement=0.0,
            heading_change_radians=0.0,
            maximum_tilt_radians=0.0,
            minimum_body_height=minimum_height,
            self_collision_fraction=1.0,
            walking_time=0.0,
            progress_windows=(),
            stalled_window_fraction=1.0,
            fell=True,
            reached_target=False,
            completion_time=None,
        )

    displacement = data.qpos[:3] - walking_start_position
    sideways = float(displacement[0])
    forward = float(displacement[1])
    heading = hybrid.gait.angle_difference(
        hybrid.gait.yaw_from_qpos(data),
        walking_start_yaw,
    )
    walking_time = max(
        float(data.time - hybrid.gait.WALK_START_TIME),
        0.0,
    )
    collision_fraction = (
        collision_steps / walking_steps if walking_steps > 0 else 1.0
    )

    if reached_target and forward != previous_window_forward:
        progress_windows.append(forward - previous_window_forward)

    stalled_count = sum(
        progress < MINIMUM_PROGRESS_PER_WINDOW
        for progress in progress_windows
    )
    stalled_fraction = (
        stalled_count / len(progress_windows)
        if progress_windows
        else 1.0
    )

    return Evaluation(
        forward_displacement=forward,
        sideways_displacement=sideways,
        heading_change_radians=float(heading),
        maximum_tilt_radians=float(maximum_tilt),
        minimum_body_height=float(minimum_height),
        self_collision_fraction=float(collision_fraction),
        walking_time=walking_time,
        progress_windows=tuple(float(value) for value in progress_windows),
        stalled_window_fraction=float(stalled_fraction),
        fell=fell,
        reached_target=reached_target,
        completion_time=completion_time,
    )


def is_safe(evaluation: Evaluation) -> bool:
    """Apply the same strict acceptance criteria used for the champion."""

    return (
        not evaluation.fell
        and evaluation.forward_displacement > 0.0
        and abs(math.degrees(evaluation.heading_change_radians))
        <= MAXIMUM_HEADING_DEGREES
        and abs(evaluation.sideways_displacement)
        <= MAXIMUM_SIDEWAYS_DISPLACEMENT
        and evaluation.self_collision_fraction <= COLLISION_EPSILON
        and evaluation.stalled_window_fraction
        <= MAXIMUM_STALLED_FRACTION
    )


def write_json(path: Path, payload: Any) -> None:
    """Save formatted JSON without overwriting another experiment."""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def parse_arguments() -> argparse.Namespace:
    """Parse command-line settings."""

    parser = argparse.ArgumentParser(
        description=(
            "Screen exact discrete spider morphologies using the fixed "
            "collision-free timed-hybrid controller."
        )
    )
    parser.add_argument(
        "--controller-checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
    )
    parser.add_argument(
        "--walk-duration",
        type=float,
        default=DEFAULT_WALK_DURATION,
    )
    parser.add_argument(
        "--progress-window",
        type=float,
        default=DEFAULT_PROGRESS_WINDOW,
    )
    parser.add_argument(
        "--target-distance",
        type=float,
        default=TARGET_DISTANCE,
    )
    parser.add_argument(
        "--minimum-reference-speed",
        type=float,
        default=DEFAULT_MINIMUM_REFERENCE_SPEED,
        help=(
            "Abort after the reference body if its safe speed is below "
            "this value (default: 0.040 m/s)."
        ),
    )
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=DEFAULT_OUTPUT_DIRECTORY,
    )
    arguments = parser.parse_args()

    if arguments.walk_duration <= 0.0:
        parser.error("--walk-duration must be positive.")
    if not 0.0 < arguments.progress_window <= arguments.walk_duration:
        parser.error("--progress-window must be within --walk-duration.")
    if arguments.target_distance <= 0.0:
        parser.error("--target-distance must be positive.")
    if arguments.minimum_reference_speed < 0.0:
        parser.error("--minimum-reference-speed cannot be negative.")
    return arguments


def main() -> None:
    """Evaluate all eight short/standard upper-leg combinations."""

    arguments = parse_arguments()
    checkpoint_path = arguments.controller_checkpoint.resolve()
    output_directory = arguments.output_directory.resolve()
    results_path = output_directory / "morphology_screen_results.json"
    if results_path.exists():
        raise SystemExit(
            "This output directory already contains results. Choose a new "
            f"--output-directory:\n  {output_directory}"
        )
    output_directory.mkdir(parents=True, exist_ok=True)

    checkpoint = checkpoint_tools.load_json(
        checkpoint_path,
        "protected timed-hybrid controller",
    )
    (
        phase_parameters,
        hybrid_parameters,
        timing_parameters,
        cpg_parameters,
        cpg_seed,
    ) = checkpoint_tools.checkpoint_controller(checkpoint)

    # Test the unchanged reference first, then the seven compact variants.
    reference = Morphology(1, 1, 1)
    variants = [reference]
    variants.extend(
        Morphology(front, middle, rear)
        for front, middle, rear in product((0, 1), repeat=3)
        if (front, middle, rear) != (1, 1, 1)
    )

    print(f"Loaded protected controller from: {checkpoint_path}")
    print("Morphology parameter: upper-leg brick count per leg pair")
    print(f"Testing {len(variants)} real ARIEL morphologies.")
    print(
        f"Each morphology walks for at most "
        f"{arguments.walk_duration:.1f} seconds."
    )
    print("The controller is fixed; no controller evolution occurs here.")
    print("This experiment is headless; no replay window will be opened.\n")

    records: list[dict[str, Any]] = []
    best_safe_morphology: Morphology | None = None
    best_safe_evaluation: Evaluation | None = None
    reference_evaluation: Evaluation | None = None

    for index, morphology in enumerate(variants, start=1):
        model = create_model(morphology)
        validate_actuator_order(model)
        controller, controller_state = checkpoint_tools.make_controller(
            model,
            phase_parameters,
            hybrid_parameters,
            timing_parameters,
            cpg_parameters,
            cpg_seed,
        )
        evaluation = evaluate(
            model,
            controller,
            controller_state,
            phase_parameters,
            arguments.target_distance,
            arguments.walk_duration,
            arguments.progress_window,
        )
        safe = is_safe(evaluation)

        if morphology == reference:
            reference_evaluation = evaluation

        if safe and (
            best_safe_evaluation is None
            or evaluation.average_forward_speed
            > best_safe_evaluation.average_forward_speed
        ):
            best_safe_morphology = morphology
            best_safe_evaluation = evaluation

        record = {
            "morphology": asdict(morphology),
            "name": morphology.name,
            "total_leg_bricks": morphology.total_leg_bricks,
            "safe": safe,
            "evaluation": asdict(evaluation),
            "average_forward_speed": evaluation.average_forward_speed,
            "heading_change_degrees": math.degrees(
                evaluation.heading_change_radians
            ),
            "maximum_tilt_degrees": math.degrees(
                evaluation.maximum_tilt_radians
            ),
        }
        records.append(record)
        write_json(results_path, records)

        print(
            f"Morphology {index:02d}/{len(variants):02d} | "
            f"{morphology.name:<22} | "
            f"bricks {morphology.total_leg_bricks:02d} | "
            f"speed {evaluation.average_forward_speed:+.4f} m/s | "
            f"forward {evaluation.forward_displacement:+.3f} m | "
            f"sideways {evaluation.sideways_displacement:+.3f} m | "
            f"heading "
            f"{math.degrees(evaluation.heading_change_radians):+.1f} deg | "
            f"collision {evaluation.self_collision_fraction:.3f} | "
            f"stall {evaluation.stalled_window_fraction:.2f} | "
            f"safe {safe} | fell {evaluation.fell}"
        )

        if morphology == reference and (
            not safe
            or evaluation.average_forward_speed
            < arguments.minimum_reference_speed
        ):
            failure_payload = {
                "status": "reference_validation_failed",
                "source_controller_checkpoint": str(checkpoint_path),
                "minimum_reference_speed": (
                    arguments.minimum_reference_speed
                ),
                "morphology": asdict(reference),
                "evaluation": asdict(evaluation),
                "average_forward_speed": (
                    evaluation.average_forward_speed
                ),
            }
            write_json(
                output_directory / "best_morphology.json",
                failure_payload,
            )
            raise SystemExit(
                "Reference validation failed, so the seven variants were "
                "not tested. Send the reference output before continuing."
            )

    if reference_evaluation is None:
        raise RuntimeError("The reference morphology was not evaluated.")

    reference_speed = reference_evaluation.average_forward_speed
    best_speed = (
        best_safe_evaluation.average_forward_speed
        if best_safe_evaluation is not None
        else reference_speed
    )
    improved = (
        best_safe_morphology is not None
        and best_safe_morphology != reference
        and best_speed > reference_speed
    )

    winner = best_safe_morphology or reference
    winner_evaluation = best_safe_evaluation or reference_evaluation
    best_payload = {
        "status": (
            "faster_safe_morphology_found"
            if improved
            else "reference_morphology_remains_best"
        ),
        "improved": improved,
        "source_controller_checkpoint": str(checkpoint_path),
        "morphology": asdict(winner),
        "name": winner.name,
        "total_leg_bricks": winner.total_leg_bricks,
        "evaluation": asdict(winner_evaluation),
        "average_forward_speed": winner_evaluation.average_forward_speed,
        "reference_speed": reference_speed,
        "speed_change": (
            winner_evaluation.average_forward_speed - reference_speed
        ),
        "controller_requires_retraining": winner != reference,
    }
    write_json(
        output_directory / "best_morphology.json",
        best_payload,
    )

    print("\nExact morphology screen finished.")
    print(f"Reference speed: {reference_speed:.4f} m/s")
    print(f"Fastest safe morphology: {winner.name}")
    print(
        "Fastest safe transferred-controller speed: "
        f"{winner_evaluation.average_forward_speed:.4f} m/s"
    )
    print(f"Improved over reference: {improved}")
    if improved:
        print(
            "This body is only a screening winner. Its controller should "
            "be locally retrained before making a final comparison."
        )
    print(f"Saved all results to: {results_path}")
    print(
        "Saved the selected morphology to: "
        f"{output_directory / 'best_morphology.json'}"
    )


if __name__ == "__main__":
    main()

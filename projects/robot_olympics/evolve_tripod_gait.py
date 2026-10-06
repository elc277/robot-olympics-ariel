"""Evolve the six-legged spider's tripod-gait parameters with CMA-ES.

The robot morphology, actuator directions, and tripod membership stay fixed.
Only symmetric gait parameters are evolved. Simulations run headlessly, so
they are much faster than the real-time viewer test.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import mujoco
import numpy as np

try:
    import cma
except ImportError as error:
    raise SystemExit(
        "The 'cma' package is required. Install it with: pip install cma"
    ) from error

from ariel.simulation.environments import SimpleFlatWorld

from six_legged_body import six_legged_spider


SPAWN_POSITION = [0, 0, 0.30]
INITIAL_BODY_HEIGHT = 0.25

SETTLE_DURATION = 1.0
GAIT_PREPARATION_DURATION = 2.0
WALK_START_TIME = SETTLE_DURATION + GAIT_PREPARATION_DURATION

# Fixed, verified actuator geometry.
TRIPOD_OFFSETS = [0.0, 0.5, 0.5, 0.0, 0.5, 0.0]
SWING_DIRECTIONS = [1, -1, 1, -1, -1, 1]

GROUND_ANGLE = -math.pi / 2
FALL_HEIGHT = 0.18

LEG_NAME_MARKERS = (
    "front-left",
    "front-right",
    "middle-left",
    "middle-right",
    "rear-left",
    "rear-right",
)

# Search ranges. Values are converted from a normalized CMA-ES vector in
# [0, 1], which prevents differently scaled parameters from dominating.
FREQUENCY_RANGE = (0.08, 0.35)
STRIDE_RANGE = (0.15, 0.60)
RAISED_ANGLE_RANGE = (-0.90, -0.45)
FRONT_BASE_RANGE = (0.20, 0.70)
REAR_BASE_RANGE = (0.10, 0.60)

# Fitness weights. Forward progress is positive; undesirable behavior is
# subtracted. The displacement terms are measured in metres and yaw in radians.
SIDEWAYS_WEIGHT = 1.50
YAW_WEIGHT = 0.10
TILT_WEIGHT = 0.20
SELF_COLLISION_WEIGHT = 0.10
FALL_PENALTY = 2.0
TILT_ALLOWANCE = math.radians(15.0)


@dataclass(frozen=True)
class GaitParameters:
    """Symmetric parameters decoded from one CMA-ES candidate."""

    frequency: float
    front_stride: float
    middle_stride: float
    rear_stride: float
    front_raised_angle: float
    middle_raised_angle: float
    rear_raised_angle: float
    front_base_angle: float
    rear_base_angle: float

    @property
    def base_swing_angles(self) -> list[float]:
        """Return the six mirrored default swing angles."""

        return [
            -self.front_base_angle,
            self.front_base_angle,
            0.0,
            0.0,
            -self.rear_base_angle,
            self.rear_base_angle,
        ]

    @property
    def stride_angles(self) -> list[float]:
        """Return one stride amplitude per leg."""

        return [
            self.front_stride,
            self.front_stride,
            self.middle_stride,
            self.middle_stride,
            self.rear_stride,
            self.rear_stride,
        ]

    @property
    def raised_angles(self) -> list[float]:
        """Return one raised angle per leg."""

        return [
            self.front_raised_angle,
            self.front_raised_angle,
            self.middle_raised_angle,
            self.middle_raised_angle,
            self.rear_raised_angle,
            self.rear_raised_angle,
        ]


@dataclass(frozen=True)
class EvaluationResult:
    """Measurements and fitness from one simulated candidate."""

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


def scale(value: float, limits: tuple[float, float]) -> float:
    """Convert a normalized value to a bounded physical parameter."""

    lower, upper = limits
    clipped = min(max(float(value), 0.0), 1.0)
    return lower + clipped * (upper - lower)


def normalize(value: float, limits: tuple[float, float]) -> float:
    """Convert a physical parameter to the normalized range [0, 1]."""

    lower, upper = limits
    return (value - lower) / (upper - lower)


def decode_candidate(candidate: np.ndarray | list[float]) -> GaitParameters:
    """Decode a nine-dimensional normalized CMA-ES candidate."""

    if len(candidate) != 9:
        raise ValueError(f"Expected 9 parameters, received {len(candidate)}.")

    return GaitParameters(
        frequency=scale(candidate[0], FREQUENCY_RANGE),
        front_stride=scale(candidate[1], STRIDE_RANGE),
        middle_stride=scale(candidate[2], STRIDE_RANGE),
        rear_stride=scale(candidate[3], STRIDE_RANGE),
        front_raised_angle=scale(candidate[4], RAISED_ANGLE_RANGE),
        middle_raised_angle=scale(candidate[5], RAISED_ANGLE_RANGE),
        rear_raised_angle=scale(candidate[6], RAISED_ANGLE_RANGE),
        front_base_angle=scale(candidate[7], FRONT_BASE_RANGE),
        rear_base_angle=scale(candidate[8], REAR_BASE_RANGE),
    )


def baseline_candidate() -> np.ndarray:
    """Return the normalized vector for the verified hand-designed gait."""

    return np.array(
        [
            normalize(0.12, FREQUENCY_RANGE),
            normalize(0.32, STRIDE_RANGE),
            normalize(0.32, STRIDE_RANGE),
            normalize(0.32, STRIDE_RANGE),
            normalize(-0.75, RAISED_ANGLE_RANGE),
            normalize(-0.75, RAISED_ANGLE_RANGE),
            normalize(-0.65, RAISED_ANGLE_RANGE),
            normalize(0.45, FRONT_BASE_RANGE),
            normalize(0.35, REAR_BASE_RANGE),
        ],
        dtype=float,
    )


def interpolate(start: float, end: float, amount: float) -> float:
    """Linearly interpolate between two joint targets."""

    return start + (end - start) * amount


def yaw_from_qpos(data: mujoco.MjData) -> float:
    """Return the free body's yaw angle in radians."""

    w, x, y, z = data.qpos[3:7]
    sin_yaw = 2.0 * (w * z + x * y)
    cos_yaw = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(sin_yaw, cos_yaw)


def roll_pitch_from_qpos(data: mujoco.MjData) -> tuple[float, float]:
    """Return the free body's roll and pitch angles in radians."""

    w, x, y, z = data.qpos[3:7]

    sin_roll = 2.0 * (w * x + y * z)
    cos_roll = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sin_roll, cos_roll)

    sin_pitch = 2.0 * (w * y - z * x)
    sin_pitch = min(max(sin_pitch, -1.0), 1.0)
    pitch = math.asin(sin_pitch)

    return roll, pitch


def angle_difference(final_angle: float, initial_angle: float) -> float:
    """Return the shortest signed difference between two angles."""

    return (
        final_angle - initial_angle + math.pi
    ) % (2.0 * math.pi) - math.pi


def create_model():
    """Build and compile one reusable MuJoCo model."""

    world = SimpleFlatWorld()
    robot = six_legged_spider()

    world.spawn(
        robot.spec,
        position=SPAWN_POSITION,
        correct_collision_with_floor=True,
    )

    model = world.spec.compile()

    if model.nu != 12:
        raise RuntimeError(
            f"Expected 12 actuators, but ARIEL created {model.nu}."
        )

    return model


def initial_swing_target(
    leg_index: int,
    parameters: GaitParameters,
) -> float:
    """Return the starting swing target for one leg."""

    base_angle = parameters.base_swing_angles[leg_index]
    swing_direction = SWING_DIRECTIONS[leg_index]
    stride_angle = parameters.stride_angles[leg_index]

    backward = base_angle - swing_direction * stride_angle
    forward = base_angle + swing_direction * stride_angle

    if TRIPOD_OFFSETS[leg_index] == 0.0:
        return backward

    return forward


def set_initial_standing_pose(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    parameters: GaitParameters,
) -> None:
    """Place the robot directly in the candidate's standing pose."""

    data.qpos[2] = INITIAL_BODY_HEIGHT

    for leg_index in range(6):
        swing_actuator = 2 * leg_index
        lift_actuator = swing_actuator + 1

        swing_target = parameters.base_swing_angles[leg_index]

        swing_joint = int(model.actuator_trnid[swing_actuator, 0])
        lift_joint = int(model.actuator_trnid[lift_actuator, 0])

        swing_address = int(model.jnt_qposadr[swing_joint])
        lift_address = int(model.jnt_qposadr[lift_joint])

        data.qpos[swing_address] = swing_target
        data.qpos[lift_address] = GROUND_ANGLE

        data.ctrl[swing_actuator] = swing_target
        data.ctrl[lift_actuator] = GROUND_ANGLE

    mujoco.mj_forward(model, data)


def make_controller(
    parameters: GaitParameters,
) -> Callable[[mujoco.MjModel, mujoco.MjData], None]:
    """Create a MuJoCo control callback for one candidate."""

    base_angles = parameters.base_swing_angles
    stride_angles = parameters.stride_angles
    raised_angles = parameters.raised_angles

    def controller(model: mujoco.MjModel, data: mujoco.MjData) -> None:
        controls = [0.0] * model.nu

        if data.time < SETTLE_DURATION:
            for leg_index in range(6):
                swing_actuator = 2 * leg_index
                lift_actuator = swing_actuator + 1

                controls[swing_actuator] = base_angles[leg_index]
                controls[lift_actuator] = GROUND_ANGLE

            data.ctrl[:] = controls
            return

        if data.time < WALK_START_TIME:
            progress = (
                (data.time - SETTLE_DURATION)
                / GAIT_PREPARATION_DURATION
            )

            for leg_index in range(6):
                swing_actuator = 2 * leg_index
                lift_actuator = swing_actuator + 1

                controls[swing_actuator] = interpolate(
                    base_angles[leg_index],
                    initial_swing_target(leg_index, parameters),
                    progress,
                )
                controls[lift_actuator] = GROUND_ANGLE

            data.ctrl[:] = controls
            return

        walking_time = data.time - WALK_START_TIME

        for leg_index in range(6):
            cycle = (
                parameters.frequency * walking_time
                + TRIPOD_OFFSETS[leg_index]
            ) % 1.0

            base_angle = base_angles[leg_index]
            swing_direction = SWING_DIRECTIONS[leg_index]
            stride_angle = stride_angles[leg_index]
            raised_angle = raised_angles[leg_index]

            backward = base_angle - swing_direction * stride_angle
            forward = base_angle + swing_direction * stride_angle

            if cycle < 0.05:
                swing_target = backward
                lift_target = GROUND_ANGLE

            elif cycle < 0.20:
                progress = (cycle - 0.05) / 0.15
                swing_target = backward
                lift_target = interpolate(
                    GROUND_ANGLE,
                    raised_angle,
                    progress,
                )

            elif cycle < 0.35:
                progress = (cycle - 0.20) / 0.15
                swing_target = interpolate(
                    backward,
                    forward,
                    progress,
                )
                lift_target = raised_angle

            elif cycle < 0.45:
                progress = (cycle - 0.35) / 0.10
                swing_target = forward
                lift_target = interpolate(
                    raised_angle,
                    GROUND_ANGLE,
                    progress,
                )

            elif cycle < 0.50:
                swing_target = forward
                lift_target = GROUND_ANGLE

            else:
                progress = (cycle - 0.50) / 0.50
                swing_target = interpolate(
                    forward,
                    backward,
                    progress,
                )
                lift_target = GROUND_ANGLE

            swing_actuator = 2 * leg_index
            lift_actuator = swing_actuator + 1

            controls[swing_actuator] = swing_target
            controls[lift_actuator] = lift_target

        data.ctrl[:] = controls

    return controller


def has_robot_self_collision(
    model: mujoco.MjModel,
    data: mujoco.MjData,
) -> bool:
    """Return whether geometry from two different legs is touching."""

    for contact_index in range(data.ncon):
        contact = data.contact[contact_index]

        first_name = mujoco.mj_id2name(
            model,
            mujoco.mjtObj.mjOBJ_GEOM,
            int(contact.geom1),
        ) or ""

        second_name = mujoco.mj_id2name(
            model,
            mujoco.mjtObj.mjOBJ_GEOM,
            int(contact.geom2),
        ) or ""

        first_leg = next(
            (
                marker
                for marker in LEG_NAME_MARKERS
                if marker in first_name
            ),
            None,
        )

        second_leg = next(
            (
                marker
                for marker in LEG_NAME_MARKERS
                if marker in second_name
            ),
            None,
        )

        if (
            first_leg is not None
            and second_leg is not None
            and first_leg != second_leg
        ):
            return True

    return False


def evaluate_candidate(
    model: mujoco.MjModel,
    candidate: np.ndarray | list[float],
    walk_duration: float,
) -> EvaluationResult:
    """Run one headless simulation and return its fitness measurements."""

    parameters = decode_candidate(candidate)
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    set_initial_standing_pose(model, data, parameters)

    controller = make_controller(parameters)
    mujoco.set_mjcb_control(controller)

    walking_start_position: np.ndarray | None = None
    walking_start_yaw: float | None = None

    minimum_body_height = float(data.qpos[2])
    maximum_tilt = 0.0
    walking_steps = 0
    self_collision_steps = 0
    fell = False

    end_time = WALK_START_TIME + walk_duration

    try:
        while data.time < end_time:
            mujoco.mj_step(model, data)

            if walking_start_position is None and data.time >= WALK_START_TIME:
                walking_start_position = data.qpos[:3].copy()
                walking_start_yaw = yaw_from_qpos(data)
                minimum_body_height = float(data.qpos[2])

            if data.time < WALK_START_TIME:
                continue

            walking_steps += 1
            minimum_body_height = min(
                minimum_body_height,
                float(data.qpos[2]),
            )

            roll, pitch = roll_pitch_from_qpos(data)
            tilt = math.hypot(roll, pitch)
            maximum_tilt = max(maximum_tilt, tilt)

            if has_robot_self_collision(model, data):
                self_collision_steps += 1

            if data.qpos[2] < FALL_HEIGHT:
                fell = True
                break
    finally:
        mujoco.set_mjcb_control(None)

    if walking_start_position is None or walking_start_yaw is None:
        return EvaluationResult(
            score=-FALL_PENALTY,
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

    heading_change = angle_difference(
        yaw_from_qpos(data),
        walking_start_yaw,
    )

    collision_fraction = (
        self_collision_steps / walking_steps
        if walking_steps > 0
        else 1.0
    )

    tilt_excess = max(0.0, maximum_tilt - TILT_ALLOWANCE)
    actual_walking_time = max(data.time - WALK_START_TIME, 0.0)

    score = (
        forward_displacement
        - SIDEWAYS_WEIGHT * abs(sideways_displacement)
        - YAW_WEIGHT * abs(heading_change)
        - TILT_WEIGHT * tilt_excess
        - SELF_COLLISION_WEIGHT * collision_fraction
    )

    if fell:
        unfinished_fraction = max(
            0.0,
            1.0 - actual_walking_time / walk_duration,
        )
        score -= FALL_PENALTY * (1.0 + unfinished_fraction)

    return EvaluationResult(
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


def save_best_result(
    output_directory: Path,
    generation: int,
    candidate: np.ndarray | list[float],
    parameters: GaitParameters,
    evaluation: EvaluationResult,
) -> None:
    """Save the current best candidate in a readable JSON file."""

    output_directory.mkdir(parents=True, exist_ok=True)

    payload = {
        "generation": generation,
        "normalized_candidate": [float(value) for value in candidate],
        "parameters": asdict(parameters),
        "evaluation": asdict(evaluation),
        "heading_change_degrees": math.degrees(
            evaluation.heading_change_radians
        ),
        "maximum_tilt_degrees": math.degrees(
            evaluation.maximum_tilt_radians
        ),
    }

    destination = output_directory / "best_tripod_gait.json"
    destination.write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )


def print_evaluation(
    label: str,
    parameters: GaitParameters,
    evaluation: EvaluationResult,
) -> None:
    """Print one compact evaluation summary."""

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
    print("Parameters:")
    print(json.dumps(asdict(parameters), indent=2))


def run_evolution(
    model: mujoco.MjModel,
    generations: int,
    population_size: int,
    seed: int,
    walk_duration: float,
    output_directory: Path,
) -> None:
    """Optimize the gait and save the best candidate after each generation."""

    initial_candidate = baseline_candidate()

    strategy = cma.CMAEvolutionStrategy(
        initial_candidate,
        0.15,
        {
            "bounds": [0.0, 1.0],
            "popsize": population_size,
            "seed": seed,
            "verb_disp": 0,
        },
    )

    best_candidate: np.ndarray | list[float] | None = None
    best_evaluation: EvaluationResult | None = None

    history: list[dict[str, float | int]] = []
    output_directory.mkdir(parents=True, exist_ok=True)

    for generation in range(1, generations + 1):
        candidates = strategy.ask()
        losses: list[float] = []

        generation_best_candidate = None
        generation_best_evaluation = None

        for candidate_index, candidate in enumerate(candidates, start=1):
            evaluation = evaluate_candidate(
                model,
                candidate,
                walk_duration,
            )
            losses.append(-evaluation.score)

            print(
                f"Generation {generation:03d} | "
                f"candidate {candidate_index:02d}/{len(candidates):02d} | "
                f"score {evaluation.score:+.6f} | "
                f"forward {evaluation.forward_displacement:+.3f} | "
                f"sideways {evaluation.sideways_displacement:+.3f} | "
                f"fell {evaluation.fell}"
            )

            if (
                generation_best_evaluation is None
                or evaluation.score > generation_best_evaluation.score
            ):
                generation_best_candidate = candidate
                generation_best_evaluation = evaluation

        strategy.tell(candidates, losses)

        if (
            generation_best_candidate is not None
            and generation_best_evaluation is not None
            and (
                best_evaluation is None
                or generation_best_evaluation.score > best_evaluation.score
            )
        ):
            best_candidate = np.asarray(
                generation_best_candidate,
                dtype=float,
            ).copy()
            best_evaluation = generation_best_evaluation

            save_best_result(
                output_directory=output_directory,
                generation=generation,
                candidate=best_candidate,
                parameters=decode_candidate(best_candidate),
                evaluation=best_evaluation,
            )

        if best_evaluation is None:
            raise RuntimeError("CMA-ES did not produce a valid evaluation.")

        history.append(
            {
                "generation": generation,
                "best_score": best_evaluation.score,
                "best_forward": best_evaluation.forward_displacement,
                "best_sideways": best_evaluation.sideways_displacement,
            }
        )

        (output_directory / "evolution_history.json").write_text(
            json.dumps(history, indent=2),
            encoding="utf-8",
        )

        print(
            f"Generation {generation:03d} complete | "
            f"overall best score {best_evaluation.score:+.6f}"
        )

    if best_candidate is None or best_evaluation is None:
        raise RuntimeError("Evolution finished without a best candidate.")

    print_evaluation(
        "Evolution finished: best gait",
        decode_candidate(best_candidate),
        best_evaluation,
    )
    print(
        "\nSaved best parameters to: "
        f"{output_directory / 'best_tripod_gait.json'}"
    )


def parse_arguments() -> argparse.Namespace:
    """Parse command-line options."""

    parser = argparse.ArgumentParser(
        description="Evolve the six-legged spider tripod gait with CMA-ES."
    )
    parser.add_argument(
        "--generations",
        type=int,
        default=40,
        help="Number of CMA-ES generations (default: 40).",
    )
    parser.add_argument(
        "--population",
        type=int,
        default=12,
        help="Candidates per generation (default: 12).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="CMA-ES random seed (default: 42).",
    )
    parser.add_argument(
        "--walk-duration",
        type=float,
        default=25.0,
        help="Simulated walking seconds per candidate (default: 25).",
    )
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=Path("tripod_evolution_results"),
        help="Directory for checkpoints and history.",
    )
    parser.add_argument(
        "--baseline-only",
        action="store_true",
        help="Evaluate the current hand-designed gait without evolving.",
    )

    arguments = parser.parse_args()

    if arguments.generations < 1:
        parser.error("--generations must be at least 1.")
    if arguments.population < 2:
        parser.error("--population must be at least 2.")
    if arguments.walk_duration <= 0:
        parser.error("--walk-duration must be positive.")

    return arguments


def main() -> None:
    """Evaluate the baseline or run CMA-ES evolution."""

    arguments = parse_arguments()
    mujoco.set_mjcb_control(None)
    model = create_model()

    initial_candidate = baseline_candidate()
    initial_parameters = decode_candidate(initial_candidate)

    print("Evaluating the hand-designed baseline...")
    baseline_evaluation = evaluate_candidate(
        model,
        initial_candidate,
        arguments.walk_duration,
    )
    print_evaluation(
        "Hand-designed baseline",
        initial_parameters,
        baseline_evaluation,
    )

    if arguments.baseline_only:
        return

    print(
        "\nStarting CMA-ES with "
        f"{arguments.population} candidates for "
        f"{arguments.generations} generations."
    )

    run_evolution(
        model=model,
        generations=arguments.generations,
        population_size=arguments.population,
        seed=arguments.seed,
        walk_duration=arguments.walk_duration,
        output_directory=arguments.output_directory,
    )


if __name__ == "__main__":
    main()

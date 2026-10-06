"""Baseline tripod gait for the six-legged spider robot."""

import math
import time

import mujoco
from mujoco import viewer

from ariel.simulation.environments import SimpleFlatWorld

from six_legged_body import six_legged_spider


SPAWN_POSITION = [0, 0, 0.30]
INITIAL_BODY_HEIGHT = 0.25

# Spider-like default stance.
BASE_SWING_ANGLES = [
    -0.45,  # Front-left: angled forwards
    0.45,   # Front-right: angled forwards
    0.0,    # Middle-left: straight sideways
    0.0,    # Middle-right: straight sideways
    -0.35,  # Physically rear-right: moderately backwards
    0.35,   # Physically rear-left: moderately backwards
]

# Tripod A: front-left, middle-right, rear-left
# Tripod B: front-right, middle-left, rear-right
TRIPOD_OFFSETS = [
    0.0,  # Front-left
    0.5,  # Front-right
    0.5,  # Middle-left
    0.0,  # Middle-right
    0.5,  # Physically rear-right
    0.0,  # Physically rear-left
]

SWING_DIRECTIONS = [
    1,   # Front-left
    -1,  # Front-right
    1,   # Middle-left
    -1,  # Middle-right
    -1,  # Physically rear-right
    1,   # Physically rear-left
]

STRIDE_ANGLES = [
    0.32,
    0.32,
    0.32,
    0.32,
    0.32,
    0.32,
]

# The rear legs receive slightly more lift to prevent dragging.
RAISED_ANGLES = [
    -0.75,  # Front-left
    -0.75,  # Front-right
    -0.75,  # Middle-left
    -0.75,  # Middle-right
    -0.65,  # Physically rear-right
    -0.65,  # Physically rear-left
]

SETTLE_DURATION = 1.0
GAIT_PREPARATION_DURATION = 2.0

GAIT_FREQUENCY = 0.12

# Three complete gait cycles.
WALK_DURATION = 25.0

WALK_START_TIME = (
    SETTLE_DURATION
    + GAIT_PREPARATION_DURATION
)

TEST_DURATION = WALK_START_TIME + WALK_DURATION

GROUND_ANGLE = -math.pi / 2


def interpolate(start: float, end: float, amount: float) -> float:
    """Linearly interpolate between two joint targets."""
    return start + (end - start) * amount


def yaw_from_qpos(data: mujoco.MjData) -> float:
    """Return the body's yaw angle in radians."""

    w = data.qpos[3]
    x = data.qpos[4]
    y = data.qpos[5]
    z = data.qpos[6]

    sin_yaw = 2.0 * (w * z + x * y)
    cos_yaw = 1.0 - 2.0 * (y * y + z * z)

    return math.atan2(sin_yaw, cos_yaw)


def angle_difference(
    final_angle: float,
    initial_angle: float,
) -> float:
    """Return the shortest signed angle difference."""

    return (
        final_angle
        - initial_angle
        + math.pi
    ) % (2.0 * math.pi) - math.pi


def initial_swing_target(leg_index: int) -> float:
    """Return the starting swing target for one leg."""

    base_angle = BASE_SWING_ANGLES[leg_index]
    swing_direction = SWING_DIRECTIONS[leg_index]
    stride_angle = STRIDE_ANGLES[leg_index]

    backward = (
        base_angle
        - swing_direction * stride_angle
    )

    forward = (
        base_angle
        + swing_direction * stride_angle
    )

    if TRIPOD_OFFSETS[leg_index] == 0.0:
        return backward

    return forward


def set_initial_standing_pose(
    model: mujoco.MjModel,
    data: mujoco.MjData,
) -> None:
    """Place the robot directly in its spider-like standing pose."""

    data.qpos[2] = INITIAL_BODY_HEIGHT

    for leg_index in range(6):
        swing_actuator = 2 * leg_index
        lift_actuator = swing_actuator + 1

        swing_target = BASE_SWING_ANGLES[leg_index]
        lift_target = GROUND_ANGLE

        swing_joint = int(
            model.actuator_trnid[swing_actuator, 0]
        )

        lift_joint = int(
            model.actuator_trnid[lift_actuator, 0]
        )

        swing_qpos_address = int(
            model.jnt_qposadr[swing_joint]
        )

        lift_qpos_address = int(
            model.jnt_qposadr[lift_joint]
        )

        data.qpos[swing_qpos_address] = swing_target
        data.qpos[lift_qpos_address] = lift_target

        data.ctrl[swing_actuator] = swing_target
        data.ctrl[lift_actuator] = lift_target

    mujoco.mj_forward(model, data)


def tripod_controller(
    model: mujoco.MjModel,
    data: mujoco.MjData,
) -> None:
    """Stand, prepare the tripods, and walk."""

    controls = [0.0] * model.nu

    # Phase 1: hold the spider-like standing pose.
    if data.time < SETTLE_DURATION:
        for leg_index in range(6):
            swing_actuator = 2 * leg_index
            lift_actuator = swing_actuator + 1

            controls[swing_actuator] = (
                BASE_SWING_ANGLES[leg_index]
            )

            controls[lift_actuator] = GROUND_ANGLE

        data.ctrl[:] = controls
        return

    # Phase 2: move gradually into the starting gait positions.
    if data.time < WALK_START_TIME:
        preparation_time = (
            data.time - SETTLE_DURATION
        )

        progress = (
            preparation_time
            / GAIT_PREPARATION_DURATION
        )

        for leg_index in range(6):
            swing_actuator = 2 * leg_index
            lift_actuator = swing_actuator + 1

            controls[swing_actuator] = interpolate(
                BASE_SWING_ANGLES[leg_index],
                initial_swing_target(leg_index),
                progress,
            )

            controls[lift_actuator] = GROUND_ANGLE

        data.ctrl[:] = controls
        return

    # Phase 3: perform the tripod gait.
    walking_time = data.time - WALK_START_TIME

    for leg_index in range(6):
        cycle = (
            GAIT_FREQUENCY * walking_time
            + TRIPOD_OFFSETS[leg_index]
        ) % 1.0

        base_angle = BASE_SWING_ANGLES[leg_index]
        swing_direction = SWING_DIRECTIONS[leg_index]
        stride_angle = STRIDE_ANGLES[leg_index]
        raised_angle = RAISED_ANGLES[leg_index]

        backward = (
            base_angle
            - swing_direction * stride_angle
        )

        forward = (
            base_angle
            + swing_direction * stride_angle
        )

        if cycle < 0.05:
            # Brief double-support period.
            swing_target = backward
            lift_target = GROUND_ANGLE

        elif cycle < 0.20:
            # Lift fully before swinging.
            progress = (cycle - 0.05) / 0.15

            swing_target = backward

            lift_target = interpolate(
                GROUND_ANGLE,
                raised_angle,
                progress,
            )

        elif cycle < 0.35:
            # Move the raised foot forwards.
            progress = (cycle - 0.20) / 0.15

            swing_target = interpolate(
                backward,
                forward,
                progress,
            )

            lift_target = raised_angle

        elif cycle < 0.45:
            # Lower the foot after the swing.
            progress = (cycle - 0.35) / 0.10

            swing_target = forward

            lift_target = interpolate(
                raised_angle,
                GROUND_ANGLE,
                progress,
            )

        elif cycle < 0.50:
            # Hold the foot down after landing.
            swing_target = forward
            lift_target = GROUND_ANGLE

        else:
            # Push the body with the planted foot.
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


def main() -> None:
    """Create the robot and test its tripod gait."""

    mujoco.set_mjcb_control(None)

    world = SimpleFlatWorld()
    robot = six_legged_spider()

    world.spawn(
        robot.spec,
        position=SPAWN_POSITION,
        correct_collision_with_floor=True,
    )

    model = world.spec.compile()
    data = mujoco.MjData(model)

    mujoco.mj_resetData(model, data)

    if model.nu != 12:
        raise RuntimeError(
            f"Expected 12 actuators, but ARIEL created {model.nu}.",
        )

    set_initial_standing_pose(model, data)

    mujoco.set_mjcb_control(tripod_controller)

    initial_position = data.qpos[:3].copy()
    initial_yaw = yaw_from_qpos(data)

    walking_start_position = None
    walking_start_yaw = None

    planned_cycles = GAIT_FREQUENCY * WALK_DURATION

    print("Tripod controller is running.")
    print(
        f"Settling for {SETTLE_DURATION} second, "
        f"preparing for {GAIT_PREPARATION_DURATION} seconds, "
        f"then walking for {WALK_DURATION} seconds."
    )
    print(f"Planned complete gait cycles: {planned_cycles:.1f}")

    with viewer.launch_passive(model, data) as simulation_viewer:
        while (
            simulation_viewer.is_running()
            and data.time < TEST_DURATION
        ):
            step_start = time.time()

            mujoco.mj_step(model, data)
            simulation_viewer.sync()

            if (
                walking_start_position is None
                and data.time >= WALK_START_TIME
            ):
                walking_start_position = data.qpos[:3].copy()
                walking_start_yaw = yaw_from_qpos(data)

            remaining_time = (
                model.opt.timestep
                - (time.time() - step_start)
            )

            if remaining_time > 0:
                time.sleep(remaining_time)

    end_position = data.qpos[:3].copy()
    end_yaw = yaw_from_qpos(data)

    if walking_start_position is None:
        walking_start_position = initial_position.copy()
        walking_start_yaw = initial_yaw

    displacement = end_position - walking_start_position

    sideways_displacement = displacement[0]
    forward_displacement = displacement[1]

    horizontal_distance = math.hypot(
        sideways_displacement,
        forward_displacement,
    )

    heading_change = angle_difference(
        end_yaw,
        walking_start_yaw,
    )

    actual_walking_time = max(
        data.time - WALK_START_TIME,
        0.0,
    )

    print(f"Initial standing position: {initial_position}")
    print(f"Walking start position: {walking_start_position}")
    print(f"End position: {end_position}")
    print(f"Walking displacement: {displacement}")
    print(f"Sideways displacement (X): {sideways_displacement:.3f} m")
    print(f"Forward displacement (Y): {forward_displacement:.3f} m")
    print(f"Heading change: {math.degrees(heading_change):.2f} degrees")
    print(f"Horizontal distance: {horizontal_distance:.3f} m")

    if actual_walking_time > 0:
        print(
            "Average walking speed: "
            f"{horizontal_distance / actual_walking_time:.3f} m/s"
        )


if __name__ == "__main__":
    main()
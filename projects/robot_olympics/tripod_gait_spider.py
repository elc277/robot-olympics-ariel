import math
import time

import mujoco
from mujoco import viewer

from ariel.simulation.environments import SimpleFlatWorld

from six_legged_body import six_legged_spider


SPAWN_POSITION = [0, 0, 0.15]

# Mirrored resting angles for a symmetrical leg posture.
BASE_SWING_ANGLES = [
    0.45,   # Front-left
    -0.45,  # Front-right
    0.0,    # Middle-left
    0.0,    # Middle-right
    0.45,   # Physically rear-right
    -0.45,  # Physically rear-left
]

# Physical tripod groups:
# A = front-left, middle-right, rear-left
# B = front-right, middle-left, rear-right
TRIPOD_OFFSETS = [
    0.0,  # Front-left
    0.5,  # Front-right
    0.5,  # Middle-left
    0.0,  # Middle-right
    0.5,  # Actuator labelled rear-left, physically rear-right
    0.0,  # Actuator labelled rear-right, physically rear-left
]

TEST_DURATION = 10.0

GAIT_FREQUENCY = 0.55
STRIDE_ANGLE = 0.85

# Right-side hinges are mirrored, so their swing commands are reversed.
SWING_DIRECTIONS = [1, -1, 1, -1, -1, 1]

# Increase clearance while a leg is moving through the air.
GROUND_ANGLE = -math.pi / 2
RAISED_ANGLE = 0.35


def interpolate(start: float, end: float, amount: float) -> float:
    """Linearly interpolate between two joint targets."""
    return start + (end - start) * amount


def tripod_controller(
    model: mujoco.MjModel,
    data: mujoco.MjData,
) -> None:
    """Perform a slow four-stage tripod gait."""

    controls = [0.0] * model.nu

    for leg_index in range(6):
        cycle = (
            GAIT_FREQUENCY * data.time
            + TRIPOD_OFFSETS[leg_index]
        ) % 1.0
        
        # Convert the same forward/backward motion to each hinge's local direction.
        base_angle = BASE_SWING_ANGLES[leg_index]
        swing_direction = SWING_DIRECTIONS[leg_index]
        backward = base_angle - swing_direction * STRIDE_ANGLE
        forward = base_angle + swing_direction * STRIDE_ANGLE

        if cycle < 0.10:
            # Lift the tripod while it is in the backward position.
            progress = cycle / 0.10
            swing_target = backward
            lift_target = interpolate(
                GROUND_ANGLE,
                RAISED_ANGLE,
                progress,
            )

        elif cycle < 0.40:
            # Move the raised tripod forwards.
            progress = (cycle - 0.10) / 0.30
            swing_target = interpolate(
                backward,
                forward,
                progress,
            )
            lift_target = RAISED_ANGLE

        elif cycle < 0.50:
            # Put the tripod back on the ground.
            progress = (cycle - 0.40) / 0.10
            swing_target = forward
            lift_target = interpolate(
                RAISED_ANGLE,
                GROUND_ANGLE,
                progress,
            )

        else:
            # Keep the foot planted while pushing the body forwards.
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

    mujoco.set_mjcb_control(tripod_controller)

    start_position = data.qpos[:3].copy()
    print("Tripod controller is running.")
    print(f"Running a {TEST_DURATION}-second tripod gait test.")

    # Run every controller test for the same simulation duration.
    with viewer.launch_passive(model, data) as simulation_viewer:
        while simulation_viewer.is_running() and data.time < TEST_DURATION:
            step_start = time.time()

            mujoco.mj_step(model, data)
            simulation_viewer.sync()

            # Keep the visualization approximately synchronized with real time.
            remaining_time = model.opt.timestep - (time.time() - step_start)
            if remaining_time > 0:
                time.sleep(remaining_time)
    
    end_position = data.qpos[:3].copy()
    print(f"Start position: {start_position}")
    print(f"End position: {end_position}")
    print(f"Displacement: {end_position - start_position}")
    
    horizontal_displacement = end_position[:2] - start_position[:2]
    horizontal_distance = math.hypot(
    horizontal_displacement[0],
    horizontal_displacement[1],
    )

    print(f"Horizontal distance: {horizontal_distance:.3f} m")
    print(f"Average speed: {horizontal_distance / data.time:.3f} m/s")


if __name__ == "__main__":
    main()
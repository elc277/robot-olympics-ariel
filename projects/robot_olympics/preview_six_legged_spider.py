import mujoco
from mujoco import viewer

from ariel.simulation.environments import SimpleFlatWorld

from six_legged_body import six_legged_spider


SPAWN_POSITION = [0, 0, 0.15]

def standing_controller(
    model: mujoco.MjModel,
    data: mujoco.MjData,
) -> None:
    """Hold the legs in a basic standing position."""

    data.ctrl[:] = [
    0.45, -0.8,    # Front-left: forward angle, leg down
    0.45, -0.8,    # Front-right
    0.0,  -0.8,    # Middle-left: straight outward
    0.0,  -0.8,    # Middle-right
    -0.45, -0.8,   # Rear-left: backward angle
    -0.45, -0.8,   # Rear-right
    ]


def main() -> None:
    """Spawn the robot on flat terrain and open the MuJoCo viewer."""

    # Remove any controller left active by a previous simulation.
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
    mujoco.set_mjcb_control(standing_controller)

    print(f"Number of actuators: {model.nu}")
    print(f"Number of generalized coordinates: {model.nq}")
    print("Actuators:")

    for actuator_id in range(model.nu):
        actuator_name = mujoco.mj_id2name(
            model,
            mujoco.mjtObj.mjOBJ_ACTUATOR,
            actuator_id,
        )
        print(f"  {actuator_id}: {actuator_name}")

    # The intended design has two actuators for each of the six legs.
    if model.nu != 12:
        raise RuntimeError(
            f"Expected 12 actuators, but ARIEL created {model.nu}.",
        )

    viewer.launch(
        model=model,
        data=data,
    )


if __name__ == "__main__":
    main()
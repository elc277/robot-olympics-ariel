"""Six-legged "spider" body built from ARIEL robogen-lite modules.

Layout (top view, forward = +y of the core frame)::

              front
        L1 ──[brick]── R1
        L2 ──[core ]── R2
        L3 ──[brick]── R3
              back

The ARIEL core only exposes FRONT/BACK/LEFT/RIGHT attachment faces, so three
legs per side need a spine: one brick on the core's FRONT face and one on its
BACK face, each carrying a leg pair on its LEFT/RIGHT faces.

Every leg is ``hip hinge -> [upper bricks] -> knee hinge -> [lower bricks]``:

* hip  (rotation 0 deg)  : vertical axis   -> swings the leg fore/aft (yaw)
* knee (rotation 90 deg) : horizontal axis -> lifts/lowers the foot (pitch)

That is 2 hinges per leg, 12 hinges in total.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from ariel.body_phenotypes.robogen_lite.config import ModuleFaces
from ariel.body_phenotypes.robogen_lite.modules.brick import BrickModule
from ariel.body_phenotypes.robogen_lite.modules.core import CoreModule
from ariel.body_phenotypes.robogen_lite.modules.hinge import HingeModule

# Leg order used everywhere (genome, control vector, logs). 1 = front.
LEG_NAMES: tuple[str, ...] = ("L1", "L2", "L3", "R1", "R2", "R3")
JOINTS_PER_LEG: tuple[str, ...] = ("hip", "knee")
NUM_LEGS = len(LEG_NAMES)
NUM_JOINTS = NUM_LEGS * len(JOINTS_PER_LEG)

# Tripod gait groups: front-left, middle-right and rear-left move together.
TRIPOD_A: tuple[str, ...] = ("L1", "R2", "L3")
TRIPOD_B: tuple[str, ...] = ("R1", "L2", "R3")


@dataclass(frozen=True)
class HexapodConfig:
    """Morphology parameters of the hexapod.

    Attributes
    ----------
    upper_leg_bricks
        Bricks between hip and knee hinge (each adds 0.10 m of reach).
    lower_leg_bricks
        Bricks after the knee hinge (each adds 0.10 m of shank/foot).
        With 0 the foot is the bare knee rotor, which cannot reach below the
        belly of the core, so the robot cannot lift itself.
    hip_rotation_deg
        Roll of the hip hinge about its own long axis. 0 = vertical joint axis.
    knee_rotation_deg
        Roll of the knee hinge relative to the hip. 90 = horizontal joint axis.
        Both rolls are applied mirrored on the right-hand legs. Angles that
        leave the hip unable to swing the foot fore/aft, or the knee unable to
        lift it, are rejected when the simulator is built.
    spine_spacer_bricks
        Extra bricks between the core and each leg-carrying end brick
        (each adds 0.10 m between the middle and the front/rear leg pairs).
    """

    upper_leg_bricks: int = 0
    lower_leg_bricks: int = 1
    hip_rotation_deg: int = 0
    knee_rotation_deg: int = 90
    spine_spacer_bricks: int = 0

    def __post_init__(self) -> None:
        for field in ("upper_leg_bricks", "lower_leg_bricks", "spine_spacer_bricks"):
            value = getattr(self, field)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                msg = f"{field} must be a whole number >= 0, got {value!r}"
                raise ValueError(msg)
        for field in ("hip_rotation_deg", "knee_rotation_deg"):
            value = getattr(self, field)
            if (
                not isinstance(value, int | float)
                or isinstance(value, bool)
                or not -360 <= value <= 360  # also rejects NaN and huge ints
            ):
                msg = f"{field} must be a number of degrees in [-360, 360], got {value!r}"
                raise ValueError(msg)

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


# Named presets for the morphology comparison experiments.
MORPHOLOGIES: dict[str, HexapodConfig] = {
    "short": HexapodConfig(),
    "long_shank": HexapodConfig(lower_leg_bricks=2),
    "long_thigh": HexapodConfig(upper_leg_bricks=1),
    "long": HexapodConfig(upper_leg_bricks=1, lower_leg_bricks=2),
    "short_wide_spine": HexapodConfig(spine_spacer_bricks=1),
    "knee45": HexapodConfig(knee_rotation_deg=45),
    "bare": HexapodConfig(lower_leg_bricks=0),
}


def joint_names() -> list[str]:
    """Body-level joint names in canonical order: L1_hip, L1_knee, L2_hip, ..."""
    return [f"{leg}_{joint}" for leg in LEG_NAMES for joint in JOINTS_PER_LEG]


def foot_geom_name(leg: str, config: HexapodConfig) -> str:
    """Body-level name of the most distal geom of a leg (the ground contact)."""
    if config.lower_leg_bricks > 0:
        return f"{leg}_low{config.lower_leg_bricks - 1}_brick"
    return f"{leg}_knee_rotor"


class _Indexer:
    """Hands out unique ARIEL module indices (the core is always 0)."""

    def __init__(self) -> None:
        self._next = 0

    def __call__(self) -> int:
        self._next += 1
        return self._next


def _attach_leg(
    leg: str,
    parent: CoreModule | BrickModule,
    face: ModuleFaces,
    config: HexapodConfig,
    index: _Indexer,
) -> None:
    # A right leg is the left leg turned 180 degrees about the vertical, not
    # its mirror image, so its hinges must roll the other way to mirror it.
    side = -1 if leg.startswith("R") else 1

    hip = HingeModule(index=index())
    hip.rotate(side * config.hip_rotation_deg)
    parent.sites[face].attach_body(body=hip.body, prefix=f"{leg}_hip_")

    tip: HingeModule | BrickModule = hip
    for k in range(config.upper_leg_bricks):
        brick = BrickModule(index=index())
        tip.sites[ModuleFaces.FRONT].attach_body(body=brick.body, prefix=f"{leg}_up{k}_")
        tip = brick

    knee = HingeModule(index=index())
    knee.rotate(side * config.knee_rotation_deg)
    tip.sites[ModuleFaces.FRONT].attach_body(body=knee.body, prefix=f"{leg}_knee_")

    tip = knee
    for k in range(config.lower_leg_bricks):
        brick = BrickModule(index=index())
        tip.sites[ModuleFaces.FRONT].attach_body(body=brick.body, prefix=f"{leg}_low{k}_")
        tip = brick


def _attach_spine(
    core: CoreModule,
    face: ModuleFaces,
    name: str,
    config: HexapodConfig,
    index: _Indexer,
) -> BrickModule:
    """Chain ``spine_spacer_bricks + 1`` bricks off the core; return the last."""
    parent: CoreModule | BrickModule = core
    attach_face = face
    brick = None
    for k in range(config.spine_spacer_bricks + 1):
        brick = BrickModule(index=index())
        parent.sites[attach_face].attach_body(body=brick.body, prefix=f"spine_{name}{k}_")
        parent, attach_face = brick, ModuleFaces.FRONT
    return brick


def build_hexapod(config: HexapodConfig | None = None) -> CoreModule:
    """Build a fresh hexapod body; spawn it with ``world.spawn(core.spec)``.

    An ``MjSpec`` is consumed when it is spawned, so build a new body for
    every world.
    """
    config = config or HexapodConfig()
    index = _Indexer()

    core = CoreModule(index=0)
    front = _attach_spine(core, ModuleFaces.FRONT, "front", config, index)
    back = _attach_spine(core, ModuleFaces.BACK, "back", config, index)

    # The back brick points backwards, so its LEFT face is the robot's right.
    mounts: dict[str, tuple[CoreModule | BrickModule, ModuleFaces]] = {
        "L1": (front, ModuleFaces.LEFT),
        "L2": (core, ModuleFaces.LEFT),
        "L3": (back, ModuleFaces.RIGHT),
        "R1": (front, ModuleFaces.RIGHT),
        "R2": (core, ModuleFaces.RIGHT),
        "R3": (back, ModuleFaces.LEFT),
    }
    for leg in LEG_NAMES:
        parent, face = mounts[leg]
        _attach_leg(leg, parent, face, config, index)

    return core

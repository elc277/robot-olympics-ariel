"""Hand-designed six-legged robot body."""

from collections.abc import Iterator
from itertools import count

from ariel.body_phenotypes.robogen_lite.config import ModuleFaces
from ariel.body_phenotypes.robogen_lite.modules.brick import BrickModule
from ariel.body_phenotypes.robogen_lite.modules.core import CoreModule
from ariel.body_phenotypes.robogen_lite.modules.hinge import HingeModule


Submodule = HingeModule | BrickModule
Module = CoreModule | Submodule

FRONT = ModuleFaces.FRONT
LEFT = ModuleFaces.LEFT
BACK = ModuleFaces.BACK
RIGHT = ModuleFaces.RIGHT


def attach(
    parent: Module,
    face: ModuleFaces,
    module: Submodule,
    name: str,
    rotation: float = 0,
) -> Submodule:
    """Attach a module and assign it a readable, unique name."""
    full_name = f"{parent.name}-{name}"

    parent.sites[face].attach_body(
        body=module.body,
        prefix=full_name + "-",
    )

    module.name = full_name

    if rotation != 0:
        module.rotate(rotation)

    return module


def build_leg(
    body_segment: Module,
    side: ModuleFaces,
    label: str,
    indices: Iterator[int],
    ) -> None:
    """Build one L-shaped leg with swing and lift joints."""

    # Horizontal forward/backward movement.
    swing_hinge = attach(
        body_segment,
        side,
        HingeModule(index=next(indices)),
        f"{label}-swing",
    )

    # Original short horizontal section.
    upper_leg = attach(
        swing_hinge,
        FRONT,
        BrickModule(index=next(indices)),
        "upper",
    )

    # This hinge bends the remaining leg downward.
    lift_hinge = attach(
        upper_leg,
        FRONT,
        HingeModule(index=next(indices)),
        "lift",
        rotation=90,
    )

    # Vertical lower section.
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

def six_legged_spider() -> CoreModule:
    """Construct a symmetrical spider with six legs and twelve hinges."""

    indices = count(start=1)

    core = CoreModule(index=0)
    core.name = "core"

    # Extend the core to create front, middle and rear leg positions.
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

    body_sections = (
        ("front", front_body),
        ("middle", core),
        ("rear", rear_body),
    )

    # Attach one left and one right leg to every body section.
    for section_name, body_segment in body_sections:
        build_leg(
            body_segment,
            LEFT,
            f"{section_name}-left",
            indices,
        )
        build_leg(
            body_segment,
            RIGHT,
            f"{section_name}-right",
            indices,
        )

    return core
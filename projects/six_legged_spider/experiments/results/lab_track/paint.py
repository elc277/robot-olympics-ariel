"""Render-only colours for the lab course: the build's slab colours follow the
NOMINAL section order, so a reordered scenario would show the wrong surface.
This changes geom_rgba of one throwaway sim; rgba has no effect on the physics."""
import mujoco
import numpy as np

COLOUR = {"cardboard": (0.72, 0.57, 0.38, 1), "turf": (0.22, 0.52, 0.20, 1),
          "bumpmat": (0.13, 0.13, 0.13, 1)}


def paint(sim, order, sections=("cardboard", "turf", "bumpmat")):
    """order = indices into sections, slot by slot, as in Scenario.course_order."""
    names = [sections[i] for i in order]
    model = sim.model
    for g in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if name == "floor":
            model.geom_rgba[g] = COLOUR[names[0]]  # the back pad carries slot 0's surface
        elif name.startswith("floor_"):
            model.geom_rgba[g] = COLOUR[names[int(name.split("_")[1]) % len(names)]]
        elif np.allclose(model.geom_rgba[g], (0.80, 0.55, 0.20, 1.0)):
            model.geom_rgba[g] = COLOUR["turf"]  # the ramp: the grass covers it

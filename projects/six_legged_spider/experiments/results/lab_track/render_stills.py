"""Stills of the real course model, TERRAINS["lab"], in the race's start order
(mat first). Run from the project root:
    .venv/bin/python experiments/results/lab_track/render_stills.py
"""
import sys
from pathlib import Path

from PIL import Image
import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paint import paint  # noqa: E402
from hexapod.morphology import HexapodConfig  # noqa: E402
from hexapod.simulation import HexapodSim, Scenario  # noqa: E402
from hexapod.terrain import TERRAINS  # noqa: E402

OUT = Path(__file__).parent
BODY = HexapodConfig(upper_leg_bricks=2, lower_leg_bricks=1, knee_rotation_deg=45,
                     spine_spacer_bricks=2)
MAT_FIRST = Scenario(course_order=(2, 0, 1))  # bumpmat, cardboard, turf with the ramp

VIEWS = {  # name: lookat, distance, azimuth (90 = looking along the course), elevation
    "1_whole_course": ((0.0, 1.6, 0.0), 4.6, 90, -32),
    "2_from_the_side": ((0.0, 1.5, 0.05), 4.4, 0, -10),
    "3_mat_closeup": ((0.3, 0.86, 0.0), 0.3, 75, -32),
    "4_robot_at_the_start": ((0.0, 0.15, 0.1), 2.1, 60, -26),
    "5_ramp": ((0.0, 2.5, 0.05), 2.6, 65, -9),
    "6_ramp_profile": ((0.0, 2.5, 0.04), 1.8, 180, -3),
}

sim = HexapodSim(BODY, TERRAINS["lab"])
sim._apply_course(MAT_FIRST)
paint(sim, MAT_FIRST.course_order)
default_znear = sim.model.vis.map.znear
mujoco.mj_resetData(sim.model, sim.data)
mujoco.mj_forward(sim.model, sim.data)
with mujoco.Renderer(sim.model, height=800, width=1280) as renderer:
    for name, (lookat, distance, azimuth, elevation) in VIEWS.items():
        # znear is relative to the 50 m model extent: small for the close-ups; the profile keeps
        # the default on purpose, its near plane slices the ramp into a clean cross-section.
        sim.model.vis.map.znear = default_znear if name == "6_ramp_profile" else 0.0002
        camera = mujoco.MjvCamera()
        camera.lookat[:] = np.array(lookat)
        camera.distance, camera.azimuth, camera.elevation = distance, azimuth, elevation
        renderer.update_scene(sim.data, camera)
        Image.fromarray(renderer.render()).save(OUT / f"{name}.png")
        print(name)

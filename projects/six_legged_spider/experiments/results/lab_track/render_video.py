"""A champion on the real course model (mat first, as the race starts), filmed
from a camera that follows it at a distance. Zero-shot: nothing trained on lab yet.
    .venv/bin/python experiments/results/lab_track/render_video.py course-legs
"""
import sys
from pathlib import Path

import cv2
import mujoco

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paint import paint  # noqa: E402
from hexapod.controller import encoding_for, make_controller  # noqa: E402
from hexapod.replay import load_champion  # noqa: E402
from hexapod.simulation import HexapodSim, Scenario  # noqa: E402
from hexapod.terrain import TERRAINS  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).parent
run = sys.argv[1]
terrain = sys.argv[2] if len(sys.argv) > 2 else "lab"  # "race": the whole robot starts on the mat
spec, genome = load_champion(ROOT / "runs" / run)
sim = HexapodSim(spec.morphology, TERRAINS[terrain], spec.sim)
params = encoding_for(spec.controller, spec.symmetry).decode(genome)
controller = make_controller(spec.controller, params, sim.control_dt)
paint(sim, (2, 0, 1))
FPS, W, H = 30, 1280, 720
writer = cv2.VideoWriter(str(OUT / f"{run}_on_{terrain}.mp4"), cv2.VideoWriter_fourcc(*"avc1"), FPS, (W, H))
camera = mujoco.MjvCamera()
camera.type = mujoco.mjtCamera.mjCAMERA_TRACKING
camera.trackbodyid = sim.core_body
camera.distance, camera.azimuth, camera.elevation = 3.0, 55, -22
frames = 0
with mujoco.Renderer(sim.model, height=H, width=W) as renderer:
    def on_step(s):
        global frames
        while frames < s.data.time * FPS:
            renderer.update_scene(s.data, camera=camera)
            writer.write(cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR))
            frames += 1
    result = sim.rollout(controller, 15.0, on_step=on_step, scenario=Scenario(course_order=(2, 0, 1)) if terrain == "lab" else Scenario(),
                         measure_legs=True, measure_lane=True)
writer.release()
print(run, "forward", round(result.forward, 2), "m in 15 s; failed", result.failed, "lane", result.lane, "frames", frames)

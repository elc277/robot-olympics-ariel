"""Old best (with our command speed limit) beside the new no-limit gait, same floor,
same clock, 15 s. From the project root:
    .venv/bin/python experiments/results/lab_track/render_compare.py linoleum
"""
import sys
from pathlib import Path

import cv2
import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from hexapod.controller import encoding_for, make_controller  # noqa: E402
from hexapod.replay import load_champion  # noqa: E402
from hexapod.simulation import HexapodSim  # noqa: E402
from hexapod.terrain import TERRAINS  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).parent
floor = sys.argv[1] if len(sys.argv) > 1 else "linoleum"
RUNS = (("race24-legs-forever", "old best, speed limit on"), ("noslew/hard-noslew", "hard-noslew, limit off"))
FPS, W, H, SECONDS = 30, 640, 480, 15.0


def film(run):
    spec, genome = load_champion(ROOT / "runs" / run)
    sim = HexapodSim(spec.morphology, TERRAINS[floor], spec.sim)
    params = encoding_for(spec.controller, spec.symmetry).decode(genome)
    controller = make_controller(spec.controller, params, sim.control_dt)
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    camera.trackbodyid = sim.core_body
    camera.distance, camera.azimuth, camera.elevation = 3.0, 55, -22
    frames = []
    with mujoco.Renderer(sim.model, height=H, width=W) as renderer:
        def on_step(s):
            while len(frames) < s.data.time * FPS:
                renderer.update_scene(s.data, camera=camera)
                frames.append(renderer.render().copy())
        result = sim.rollout(controller, SECONDS, on_step=on_step, measure_legs=True, measure_lane=True)
    print(run, "3 m in", result.time_to_3m, "forward", round(result.forward, 2), "lane", round(result.lane, 2),
          "body", round(100 * result.min_clearance, 1), "legs", round(100 * result.min_leg_gap, 1))
    return frames, result


clips = [film(run) for run, _ in RUNS]
path = OUT / f"old_vs_hard_on_{floor}.mp4"
writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"avc1"), FPS, (2 * W, H))
for i in range(min(len(c[0]) for c in clips)):
    panels = []
    t = i / FPS
    for (frames, result), (_, label) in zip(clips, RUNS):
        panel = cv2.cvtColor(frames[i], cv2.COLOR_RGB2BGR)
        done = result.time_to_3m is not None and t >= result.time_to_3m
        cv2.putText(panel, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        text = f"{t:4.1f} s" + (f"   3 m in {result.time_to_3m:.1f} s" if done else "")
        cv2.putText(panel, text, (12, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (80, 255, 80) if done else (255, 255, 255), 2, cv2.LINE_AA)
        panels.append(panel)
    writer.write(np.hstack(panels))
writer.release()
print(path)

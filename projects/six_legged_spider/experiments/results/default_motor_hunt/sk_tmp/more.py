import sys, json
sys.path.insert(0, ".")
from check import *
from dataclasses import replace
import mujoco, numpy as np
# 1. Independent integrator at small dt, closed loop
for tag in ("H1-legs-noslew-2", "base-race24"):
    for name, ig, dt, sub in (("Euler 0.25 ms", mujoco.mjtIntegrator.mjINT_EULER, 0.00025, 80), ("RK4 0.25 ms", mujoco.mjtIntegrator.mjINT_RK4, 0.00025, 80)):
        _, sim, ctl = mk(tag)
        sim.model.opt.integrator = ig; sim.model.opt.timestep = dt; sim.substeps = sub
        r = sim.rollout(ctl, 15.0, None, NOMINAL, measure_legs=True, measure_lane=True)
        print(tag, name, row(name, r), flush=True)
# 2. start: first seconds
for tag in ("H1-legs-noslew-2", "H3-L-ns2", "base-race24"):
    _, sim, ctl = mk(tag)
    ys = []; cl = []
    def on(s):
        ys.append(s.data.xpos[s.core_body].copy()); cl.append(s.body_clearance())
    r = sim.rollout(ctl, 15.0, on, measure_legs=True)
    ys = np.array(ys); h = ys[:, 1]
    print(tag, "core y at 0.5/1/2/3 s", [round(float(h[int(t / .02) - 1]), 3) for t in (0.5, 1, 2, 3)], "z0", round(float(ys[0, 2]), 3), "min clearance in first 1 s cm", round(100 * min(cl[:50]), 2), flush=True)
# 3. render a contact sheet of the fastest gait
try:
    spec, sim, ctl = mk("H1-legs-noslew-2")
    frames = []
    rd = mujoco.Renderer(sim.model, 360, 480)
    cam = mujoco.MjvCamera(); cam.distance = 1.6; cam.elevation = -10; cam.azimuth = 180
    times = [round(x, 2) for x in (2.0, 2.14, 2.28, 2.42, 2.56, 2.70, 5.0, 5.7)]
    def on(s):
        t = s.data.time
        if any(abs(t - x) < 0.0105 for x in times) and len(frames) < len(times):
            cam.lookat[:] = s.data.xpos[s.core_body]; cam.lookat[2] = 0.08
            rd.update_scene(s.data, cam); frames.append(rd.render().copy())
    r = sim.rollout(ctl, 15.0, on)
    from PIL import Image
    h, w = frames[0].shape[:2]
    sheet = Image.new("RGB", (w * 4, h * 2))
    for i, f in enumerate(frames):
        sheet.paste(Image.fromarray(f), ((i % 4) * w, (i // 4) * h))
    sheet.save("sheet_h1.png"); print("sheet ok", len(frames))
except Exception as e:
    print("render failed", repr(e))

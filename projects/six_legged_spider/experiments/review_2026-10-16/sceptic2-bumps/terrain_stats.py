"""Read-only: how bumpy is each Perlin layout along the robot's path (x axis, |y| <= 0.7 m)?"""
import sys
from dataclasses import replace
from pathlib import Path
import numpy as np
ROOT = Path("/Users/user/Desktop/Research Robotics"); sys.path.insert(0, str(ROOT))
from hexapod import terrain as T
base = T.TERRAINS["rugged_carpet"]
cell = T.RUGGED_SIZE_M / T.HEIGHTMAP_CELLS
print("size", T.RUGGED_SIZE_M, "cells", T.HEIGHTMAP_CELLS, "cell m", cell, "relief", base.relief)
n = T.HEIGHTMAP_CELLS
c = n // 2
half = int(0.7 / cell)  # lane half width used by the robot
for k in range(0, 16):
    t = replace(base, seed=base.seed + k)
    h = T._heightmap(t) * 2 * t.relief  # metres, 0..relief*2 (peak-to-peak = relief?)
    # path strip: x from 0 to 6 m ahead (+x), y within +-0.7 m
    xs = slice(c, c + int(6.0 / cell))
    ys = slice(c - half, c + half + 1)
    strip = h[ys, xs]
    strip3 = h[ys, c:c + int(3.5 / cell)]
    gx = np.diff(strip, axis=1) / cell
    start = h[c - int(1/cell):c + int(1/cell), c - int(1/cell):c + int(1/cell)]
    print(f"seed {k:2d}: strip(6m) mean h {strip.mean()*100:5.2f} cm std {strip.std()*100:4.2f} cm  rms slope {np.sqrt((gx**2).mean()):.3f}  "
          f"first3.5m std {strip3.std()*100:4.2f} cm mean {strip3.mean()*100:5.2f} | spawn max within 1m {start.max()*100:4.2f} cm  mean-at-start {h[c-2:c+3, c-2:c+3].mean()*100:4.2f} cm")

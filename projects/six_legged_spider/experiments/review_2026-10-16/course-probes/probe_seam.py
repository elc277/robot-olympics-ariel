import math, numpy as np, mujoco
XML = """
<mujoco><option timestep="0.002"/>
<worldbody>
  <body name="b0"><geom name="s0" type="box" size="20 0.5 0.05" pos="0 0.5 -0.05" priority="1" friction="0.4 0.005 0.0001" condim="3"/></body>
  <body name="b1"><geom name="s1" type="box" size="20 0.5 0.05" pos="0 1.5 -0.05" priority="1" friction="0.9 0.02 0.0001" condim="4"/></body>
  <body name="bo"><geom name="over" type="box" size="20 0.3 0.05" pos="0 1.0 -0.05" priority="1"/></body>
  <body name="brick" pos="0 1.0 0.2"><freejoint/><geom name="brick" type="box" size="0.1 0.1 0.1" mass="0.1"/></body>
</worldbody></mujoco>"""
m = mujoco.MjModel.from_xml_string(XML); d = mujoco.MjData(m)
mujoco.mj_resetData(m, d); mujoco.mj_forward(m, d)
print("overlapping static-static boxes: contacts among static geoms only:",
      [(m.geom(int(d.contact.geom1[i])).name, m.geom(int(d.contact.geom2[i])).name) for i in range(d.ncon) if "brick" not in (m.geom(int(d.contact.geom1[i])).name, m.geom(int(d.contact.geom2[i])).name)] or "none")
for _ in range(1000): mujoco.mj_step(m, d)
pairs = {}
for i in range(d.ncon):
    c = d.contact[i]; names = (m.geom(int(c.geom1)).name, m.geom(int(c.geom2)).name)
    pairs.setdefault(names, []).append((round(float(c.friction[0]), 3), int(c.dim), np.round(c.frame[:3], 4).tolist()))
print("brick astride the s0|s1 seam (box 'over' also under it), rest z:", round(float(d.qpos[2]), 4))
for k, v in pairs.items(): print("  ", k, v[:2], "n", len(v))

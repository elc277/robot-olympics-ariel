"""Which MuJoCo arrays must be rewritten to move / rotate / resize a box geom
that is the only geom of a static child body, so that contacts follow."""
import math, numpy as np, mujoco
print("mujoco", mujoco.__version__)
XML = """
<mujoco><option timestep="0.002"/>
<worldbody>
  <body name="b0"><geom name="s0" type="box" size="20 0.5 0.05" pos="0 0.5 -0.05" priority="1"/></body>
  <body name="b1"><geom name="s1" type="box" size="20 0.5 0.05" pos="0 1.5 -0.05" priority="1"/></body>
  <body name="bramp"><geom name="ramp" type="box" size="20 0.25 0.05" pos="0 0 -5" priority="1"/></body>
  <body name="ball" pos="0 0.5 0.3"><freejoint/><geom name="ball" type="sphere" size="0.02" mass="0.1"/></body>
</worldbody></mujoco>"""
def fresh():
    m = mujoco.MjModel.from_xml_string(XML); d = mujoco.MjData(m); return m, d
def drop(m, d, y, z=0.3, secs=1.5, x=0.0):
    mujoco.mj_resetData(m, d)
    d.qpos[0:3] = (x, y, z); d.qvel[:] = 0
    for _ in range(int(secs/m.opt.timestep)): mujoco.mj_step(m, d)
    return d.qpos[0:3].copy()
def gid(m, n): return mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n)
def quat_x(deg):
    a = math.radians(deg)/2; return np.array([math.cos(a), math.sin(a), 0, 0])
def refresh_aabb_rbound(m, g):
    m.geom_rbound[g] = np.linalg.norm(m.geom_size[g]); m.geom_aabb[g] = [0,0,0,*m.geom_size[g]]
def refresh_bvh(m, g):
    b = m.geom_bodyid[g]; adr = m.body_bvhadr[b]
    # bvh_aabb row layout: centre(3), half-size(3) in BODY frame (print to check)
    R = np.zeros(9); mujoco.mju_quat2Mat(R, m.geom_quat[g]); R = R.reshape(3,3)
    half = np.abs(R) @ m.geom_size[g]
    m.bvh_aabb[adr] = [*m.geom_pos[g], *half]

m, d = fresh()
print("nbvh", m.nbvh, "body_bvhadr", m.body_bvhadr, "body_bvhnum", m.body_bvhnum)
print("bvh_aabb rows", m.bvh_aabb, "bvh_geomid", m.bvh_nodeid, "bvh_child", m.bvh_child)
print("geom_sameframe", m.geom_sameframe, "geom_aabb", m.geom_aabb[:3], "rbound", m.geom_rbound[:3])
print("baseline rest z on s0:", drop(m, d, 0.5)[2], " (expect 0.02)")

# A1: 4 mm shift of s0, no bookkeeping
m, d = fresh(); s0 = gid(m, "s0"); m.geom_pos[s0, 2] += 0.004
print("A1 shift 4mm, no bookkeeping:", drop(m, d, 0.5)[2], "(expect 0.024)")
# A1b: shift 30 cm
m, d = fresh(); m.geom_pos[s0, 2] += 0.3
print("A1b shift 30cm, no bookkeeping:", drop(m, d, 0.5, z=0.6)[2], "(expect 0.32)")

# A2: park -> surface move of the ramp box to y=2.5 (nothing else there)
m, d = fresh(); r = gid(m, "ramp")
print("A2 parked: ball at y=2.5 falls to", drop(m, d, 2.5)[2])
m.geom_pos[r] = [0, 2.5, -0.05]
print("A2 moved up, no bookkeeping:", drop(m, d, 2.5)[2], "(expect 0.02)")
m, d = fresh(); m.geom_pos[r] = [0, 2.5, -0.05]; refresh_bvh(m, r)
print("A2 moved up + bvh:", drop(m, d, 2.5)[2])

# A3: rotation about x by 15 deg at y=2.5, with and without sameframe=0
for sf in (None, 0):
    m, d = fresh(); a = 15.0
    run = 0.5; c = np.array([0, 2.5 + run/2, (run/2)*math.tan(math.radians(a))]); n = np.array([0, -math.sin(math.radians(a)), math.cos(math.radians(a))])
    m.geom_size[r] = [20, run/(2*math.cos(math.radians(a))), 0.05]
    m.geom_pos[r] = c - n*0.05; m.geom_quat[r] = quat_x(a)
    if sf is not None: m.geom_sameframe[r] = sf
    refresh_aabb_rbound(m, r)
    mujoco.mj_resetData(m, d); mujoco.mj_forward(m, d)
    # ray straight down at mid-slope
    geomid = np.zeros(1, dtype=np.int32)
    dist = mujoco.mj_ray(m, d, np.array([0, 2.75, 1.0]), np.array([0, 0, -1.0]), None, 1, -1, geomid)
    zsurf = 1.0 - dist if dist >= 0 else None
    expect = 0.25*math.tan(math.radians(a))
    p = drop(m, d, 2.75, z=expect+0.1, secs=1.0)
    print(f"A3 sameframe={sf}: ray surface z at mid slope {zsurf} (expect {expect:.4f}); ball after 1 s y={p[1]:.3f} z={p[2]:.3f} (rolled down => y<2.75)")
    print("   xmat of ramp:", np.round(d.geom_xmat[r].reshape(3,3), 3).tolist(), "sameframe now", m.geom_sameframe[r])

# A4: resize ramp box (parked -> y=2.5 surface, half-length 0.25 -> 0.6), ball at y = 2.5+0.5 (inside only the enlarged box)
for label, do_ab, do_bvh in (("nothing", False, False), ("aabb+rbound", True, False), ("bvh only", False, True), ("aabb+rbound+bvh", True, True)):
    m, d = fresh(); m.geom_pos[r] = [0, 2.5, -0.05]; m.geom_size[r, 1] = 0.6
    if do_ab: refresh_aabb_rbound(m, r)
    if do_bvh: refresh_bvh(m, r)
    print(f"A4 resize + {label}: ball at y=3.0 rests at z={drop(m, d, 3.0)[2]:.4f} (expect 0.02); at y=2.6: {drop(m, d, 2.6)[2]:.4f}")

# A5: does mj_setConst help or hurt? (shift + setConst)
m, d = fresh(); m.geom_pos[s0, 2] += 0.004; mujoco.mj_setConst(m, d)
print("A5 shift 4mm + mj_setConst:", drop(m, d, 0.5)[2])

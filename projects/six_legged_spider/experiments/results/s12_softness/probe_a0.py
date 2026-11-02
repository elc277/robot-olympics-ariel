"""S12 record (review finding 2, 30 Oct): the probe's unit is NOT the lab's.
MuJoCo's soft-contact penetration scales with a0 = F / m (the contact's
unconstrained acceleration), not with the force. The S12 probe loads a free
0.055 kg brick to 12 N (a0 = 218 m/s^2); LAB_CHECKLIST.md 7.3 row 8 squeezes
a large bump with the brick + bottle under gravity (~1.2 kg, a0 = g).

(1) the same table settings on bricks of 0.055 / 0.15 / 0.5 / 1.2232 kg, all
    loaded to 12 N (the 0.15 kg row is the race body's median foot a0 of
    ~80 m/s^2, probe_foot_mass.log);
(2) the lab's probe (1.2232 kg under gravity only = 12.0 N) at MuJoCo's
    defaults and along a timeconst sweep;
(3) the row-by-row conversion: for every row of BUMP_SOFTNESS_TABLE, the
    softness this scale calls it, and what the lab's probe would read.
Convert a measured lab squeeze through table (3), never by taking it as a
softness; a measured squeeze beyond the last row needs the table extended.

Usage: .venv/bin/python experiments/results/s12_softness/probe_a0.py
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # the project root

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from hexapod.terrain import (  # noqa: E402
    BUMP_BODY, BUMP_HULL_GEOM, BUMP_MESH_ASSET, BUMP_RIGID_PENETRATION_MM, BUMP_RIGID_SOLIMP,
    BUMP_SOFTNESS_TABLE, TERRAINS, build_world, bump_contact_params, bump_geom_ids,
)

G = 9.81


def probe(solref_solimp, mass, load, seconds=1.5):
    """Apex penetration (mm), total normal force, contacts and a0 of a 10 cm
    brick of ``mass`` kg, corner down on the top terrace of a large bump of
    the lab mat, loaded to ``load`` N in all (gravity + xfrc_applied)."""
    world = build_world(TERRAINS["lab"])
    spec = world.spec
    mat_body = next(b for b in spec.bodies if b.name == BUMP_BODY)
    origin = np.array(mat_body.pos, dtype=float)
    large = [g for g in mat_body.geoms
             if g.name.startswith(BUMP_HULL_GEOM) and g.meshname == f"{BUMP_MESH_ASSET}0"]
    target = min(large, key=lambda g: math.hypot(g.pos[0], g.pos[1] - 0.5))
    x, y = (origin + np.array(target.pos, dtype=float))[:2].tolist()
    half = 0.05
    diagonal = half * math.sqrt(3.0)
    axis = np.array([1.0, -1.0, 0.0]) / math.sqrt(2.0)
    angle = math.acos(1.0 / math.sqrt(3.0))
    brick = spec.worldbody.add_body(name="probe_brick")
    brick.pos = [x, y, 0.5]
    brick.add_joint(name="probe_z", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 0, 1])
    brick.add_geom(name="probe_brick", type=mujoco.mjtGeom.mjGEOM_BOX, size=[half] * 3, mass=mass,
                   quat=[math.cos(angle / 2), *(math.sin(angle / 2) * axis).tolist()])
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    body = model.body("probe_brick").id
    geom = model.geom("probe_brick").id
    hit = np.zeros(1, dtype=np.int32)
    top = 1.0 - mujoco.mj_ray(model, data, np.array([x, y, 1.0]), np.array([0.0, 0.0, -1.0]),
                              None, 1, body, hit)
    model.body_pos[body] = (x, y, top + diagonal)
    mat = bump_geom_ids(model)
    bumps = mat[model.geom_type[mat] == mujoco.mjtGeom.mjGEOM_MESH]
    model.geom_solref[bumps], model.geom_solimp[bumps] = solref_solimp
    mujoco.mj_resetData(model, data)
    g = abs(model.opt.gravity[2])
    data.xfrc_applied[body] = (0.0, 0.0, -(load - mass * g), 0.0, 0.0, 0.0)
    for _ in range(round(seconds / model.opt.timestep)):
        mujoco.mj_step(model, data)
    force = np.zeros(6)
    total, ncon = 0.0, 0
    for i in range(data.ncon):
        if geom in (data.contact[i].geom1, data.contact[i].geom2):
            mujoco.mj_contactForce(model, data, i, force)
            total += float(force[0])
            ncon += 1
    corner = float(data.xpos[body][2]) - diagonal
    return (top - corner) * 1e3, total, ncon, load / mass


def main() -> None:
    lab_mass = 12.0 / G  # the brick + bottle: 12.0 N under gravity alone
    print("(1) mass dependence at a fixed 12 N: the same table settings, different a0 = 12 N / m "
          "(softness on the relative scale: mm beyond the rigid build's own "
          f"{BUMP_RIGID_PENETRATION_MM} mm under the 0.055 kg probe)")
    for mass in (0.055, 0.15, 0.5, lab_mass):
        for s in (None, 0.5, 1.0, 1.5):
            params = bump_contact_params(s)
            pen, fn, ncon, a0 = probe(params, mass, 12.0)
            print(f"  m {mass:.4f} kg (a0 {a0:6.1f} m/s^2) softness {s!s:>4}: tc {params[0][0]:.5f} -> "
                  f"{pen:.3f} mm, Fn {fn:.2f}, ncon {ncon}")
    print(f"(2) the lab's brick + bottle: {lab_mass:.4f} kg under gravity only (12.0 N), the defaults "
          "and a timeconst sweep")
    for tc in (0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.1, 0.15, 0.2):
        pen, fn, ncon, a0 = probe(((tc, 1.0), BUMP_RIGID_SOLIMP), lab_mass, 12.0)
        print(f"  tc {tc:.3f}: {pen:.3f} mm, Fn {fn:.2f}, ncon {ncon}")
    print("(3) row by row: BUMP_SOFTNESS_TABLE's probe penetration, the softness this scale calls it, "
          "and the lab probe's reading at the same setting (ratio = softness / (lab - lab at the defaults))")
    lab_rigid = probe(((0.02, 1.0), BUMP_RIGID_SOLIMP), lab_mass, 12.0)[0]
    print(f"  {'tc s':>7} {'probe mm':>9} {'softness mm':>12} {'lab mm':>8} {'ratio':>6}")
    for pen_abs, tc in BUMP_SOFTNESS_TABLE:
        softness = pen_abs - BUMP_RIGID_PENETRATION_MM
        lab, fn, ncon, _ = probe(((tc, 1.0), BUMP_RIGID_SOLIMP), lab_mass, 12.0)
        ratio = softness / (lab - lab_rigid) if lab > lab_rigid else float("nan")
        print(f"  {tc:7.4f} {pen_abs:9.3f} {softness:12.3f} {lab:8.3f} {ratio:6.1f}   Fn {fn:.2f}, ncon {ncon}")


if __name__ == "__main__":
    main()

"""S12 probe (surface_design.md 4.4): mm of apex penetration of a 10 cm brick
corner (0.055 kg, loaded to 12 N) on a LARGE bump of the real lab mat, per
(solref, solimp) of the bump hulls, in the real world of ``TERRAINS["lab"]``
(ARIEL's options, the real mesh hulls, priority 1 / condim 4 / friction 0.70).

Scene A (penetration): the brick on a vertical slide joint (no tipping), its
body diagonal vertical so one corner rests on the top terrace of a large
bump; released with the corner exactly at the apex plane, loaded by
xfrc_applied to 12 N total; settled 1.5 s. Reports the final penetration
(apex z - corner z), the contact's own dist, the normal force, and the time
to reach 95 % of the final penetration.

Scene B (creep): the same corner on a STRIP box carrying the same
(solref, solimp) (written to that one strip for the test), slide joints y
and z, 12 N tilted 15 deg from the vertical (3.1 N tangential, inside the
0.70 cone): the steady drift speed along y is MuJoCo's soft-constraint
creep, the side effect of every softening.

Usage: .venv/bin/python experiments/results/s12_softness/probe_softness.py [--quick]
(from the project root; writes probe_softness.log / .json beside itself).
Durable record of task S12 (hexapod/terrain.py BUMP_SOFTNESS_TABLE), 30 Oct 2026.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # the project root

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from hexapod.terrain import (  # noqa: E402
    BUMP_BODY, BUMP_HULL_GEOM, BUMP_MESH_ASSET, BUMP_STRIP_GEOM, BUMP_RIGID_SOLIMP,
    BUMP_RIGID_SOLREF, TERRAINS, build_world, bump_geom_ids,
)

BRICK_HALF = 0.05
BRICK_MASS = 0.055
LOAD_N = 12.0
HALF_DIAGONAL = BRICK_HALF * math.sqrt(3.0)
TILT_DEG = 15.0


def corner_down_quat() -> list[float]:
    """Rotation taking the cube's body diagonal (1, 1, 1) to +z: the opposite
    corner (-1, -1, -1) points straight down."""
    a = np.array([1.0, 1.0, 1.0]) / math.sqrt(3.0)
    b = np.array([0.0, 0.0, 1.0])
    axis = np.cross(a, b)
    axis /= np.linalg.norm(axis)
    angle = math.acos(float(np.dot(a, b)))
    return [math.cos(angle / 2), *(math.sin(angle / 2) * axis)]


def large_bump_target(spec: mujoco.MjSpec) -> tuple[int, np.ndarray]:
    """(spec index, base-centre world xy) of a large bump near the middle of the
    first patch: the hull geom whose mesh is asset 0, closest to the patch's
    centre (x 0, y window start + 0.5)."""
    body = next(b for b in spec.bodies if b.name == BUMP_BODY)
    bpos = np.array(body.pos, dtype=float)
    best, best_d = None, np.inf
    for geom in body.geoms:
        if not geom.name.startswith(BUMP_HULL_GEOM) or geom.meshname != f"{BUMP_MESH_ASSET}0":
            continue
        pos = bpos + np.array(geom.pos, dtype=float)
        d = float(np.hypot(pos[0], pos[1] - (bpos[1] + 0.5)))
        if d < best_d:
            best, best_d = geom.name, d
            best_pos = pos
    return best, best_pos


def ray_z(model: mujoco.MjModel, data: mujoco.MjData, x: float, y: float, exclude_body: int) -> tuple[float, str]:
    geomid = np.zeros(1, dtype=np.int32)
    dist = mujoco.mj_ray(model, data, np.array([x, y, 1.0]), np.array([0.0, 0.0, -1.0]), None, 1,
                         exclude_body, geomid)
    return 1.0 - dist, model.geom(int(geomid[0])).name


def build_scene(on: str, dofs: str) -> dict:
    """``on``: 'bump' (corner on the top terrace of a large bump) or 'strip'
    (corner on the flat of a strip, away from every bump); ``dofs``: 'z' or 'yz'."""
    world = build_world(TERRAINS["lab"])
    spec = world.spec
    bump_name, base = large_bump_target(spec)
    body_spec = next(b for b in spec.bodies if b.name == BUMP_BODY)
    # Probe spot: the bump's base centre, or a strip point between two bumps
    # of the same strip (half a pitch along x from the bump, on its strip).
    if on == "bump":
        x, y = float(base[0]), float(base[1])
    else:  # the back pad: one 50 m box, flat, nothing to creep into
        x, y = 0.0, -2.0
    brick = spec.worldbody.add_body(name="probe_brick")
    brick.pos = [x, y, 0.5]  # placed exactly later, from a ray
    if dofs == "yz":
        brick.add_joint(name="probe_y", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 1, 0])
    brick.add_joint(name="probe_z", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 0, 1])
    geom = brick.add_geom(
        name="probe_brick", type=mujoco.mjtGeom.mjGEOM_BOX, size=[BRICK_HALF] * 3,
        mass=BRICK_MASS, quat=corner_down_quat(), friction=[1.0, 0.005, 0.0001],
    )
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    brick_body = model.body("probe_brick").id
    top_z, hit = ray_z(model, data, x, y, brick_body)
    mat = bump_geom_ids(model)
    bumps = mat[model.geom_type[mat] == mujoco.mjtGeom.mjGEOM_MESH]
    strips = mat[model.geom_type[mat] == mujoco.mjtGeom.mjGEOM_BOX]
    if on == "bump":
        assert hit == bump_name, (hit, bump_name)
    else:
        assert hit == "floor", hit
        pad = model.geom("floor").id
        model.geom_friction[pad] = model.geom_friction[bumps[0]]  # the mat's 0.70 / 0.01 / 0.0001
        model.geom_condim[pad] = model.geom_condim[bumps[0]]  # 4
    # The brick's corner sits exactly on the surface at z0 (penetration 0 at t = 0).
    z0 = top_z + HALF_DIAGONAL
    model.body_pos[brick_body] = (x, y, z0)
    return dict(model=model, data=data, brick=brick_body, bumps=bumps, strips=strips,
                target=model.geom(hit).id, top_z=top_z, x=x, y=y, on=on, dofs=dofs,
                geom=model.geom("probe_brick").id, bump_name=bump_name)


def set_contact(scene: dict, solref, solimp) -> None:
    model = scene["model"]
    rows = scene["bumps"] if scene["on"] == "bump" else np.array([scene["target"]])
    model.geom_solref[rows] = solref
    model.geom_solimp[rows] = solimp


def reset(scene: dict) -> None:
    mujoco.mj_resetData(scene["model"], scene["data"])


def penetration_mm(scene: dict) -> float:
    model, data = scene["model"], scene["data"]
    corner_z = data.xpos[scene["brick"]][2] - HALF_DIAGONAL
    return (scene["top_z"] - corner_z) * 1e3


def contact_rows(scene: dict) -> list[dict]:
    model, data = scene["model"], scene["data"]
    out = []
    force = np.zeros(6)
    for i in range(data.ncon):
        c = data.contact[i]
        if scene["geom"] not in (c.geom1, c.geom2):
            continue
        mujoco.mj_contactForce(model, data, i, force)
        other = c.geom2 if c.geom1 == scene["geom"] else c.geom1
        out.append(dict(other=model.geom(other).name, dist_mm=float(c.dist) * 1e3,
                        normal=np.round(c.frame[:3], 4).tolist(), fn=float(force[0]),
                        solref=c.solref.tolist(), solimp=c.solimp.tolist(), dim=int(c.dim)))
    return out


def run_penetration(scene: dict, solref, solimp, seconds: float = 1.5) -> dict:
    model, data = scene["model"], scene["data"]
    set_contact(scene, solref, solimp)
    reset(scene)
    weight = BRICK_MASS * abs(model.opt.gravity[2])
    data.xfrc_applied[scene["brick"]] = (0, 0, -(LOAD_N - weight), 0, 0, 0)
    n = int(round(seconds / model.opt.timestep))
    trace = np.empty(n)
    for k in range(n):
        mujoco.mj_step(model, data)
        trace[k] = penetration_mm(scene)
    final = float(trace[-1])
    tail = trace[-50:]
    ripple = float(tail.max() - tail.min())
    # settling time: the last step at which the penetration is more than
    # max(5 % of the final value, 0.02 mm) away from it
    tol = max(0.05 * abs(final), 0.02)
    away = np.flatnonzero(np.abs(trace - final) > tol)
    t95 = (int(away[-1]) + 1) * model.opt.timestep if len(away) else 0.0
    peak = float(trace.max())
    rows = contact_rows(scene)
    fn = sum(r["fn"] for r in rows)
    return dict(solref=list(map(float, solref)), solimp=list(map(float, solimp)), penetration_mm=final,
                settle_ms=t95 * 1e3, overshoot_mm=peak - final, ripple_um=ripple * 1e3, fn=fn,
                ncon=len(rows), contacts=rows)


def run_creep(scene: dict, solref, solimp, settle: float = 0.5, window: float = 0.5) -> dict:
    model, data = scene["model"], scene["data"]
    set_contact(scene, solref, solimp)
    reset(scene)
    weight = BRICK_MASS * abs(model.opt.gravity[2])
    tilt = math.radians(TILT_DEG)
    fz = -(LOAD_N * math.cos(tilt) - weight)
    fy = LOAD_N * math.sin(tilt)
    data.xfrc_applied[scene["brick"]] = (0, fy, fz, 0, 0, 0)
    y_joint = model.joint("probe_y").qposadr[0]
    n0 = int(round(settle / model.opt.timestep))
    n1 = int(round(window / model.opt.timestep))
    for _ in range(n0):
        mujoco.mj_step(model, data)
    y_start = float(data.qpos[y_joint])
    half = n1 // 2
    for _ in range(half):
        mujoco.mj_step(model, data)
    y_mid = float(data.qpos[y_joint])
    for _ in range(n1 - half):
        mujoco.mj_step(model, data)
    y_end = float(data.qpos[y_joint])
    rows = contact_rows(scene)
    v1 = (y_mid - y_start) / (half * model.opt.timestep) * 1e3
    v2 = (y_end - y_mid) / ((n1 - half) * model.opt.timestep) * 1e3
    return dict(creep_mm_s=(y_end - y_start) / window * 1e3, creep_halves=(v1, v2),
                penetration_mm=penetration_mm(scene), fn=sum(r["fn"] for r in rows), ncon=len(rows),
                travel_mm=(y_end - y_start) * 1e3)


def main() -> None:
    quick = "--quick" in sys.argv
    out_dir = str(Path(__file__).resolve().parent)  # the log and json land beside the script
    t0 = time.perf_counter()
    scene = build_scene("bump", "z")
    creep_scene = build_scene("strip", "yz")
    model = scene["model"]
    print(f"world: lab course, {model.ngeom} geoms, timestep {model.opt.timestep}, solver {model.opt.solver}, "
          f"iterations {model.opt.iterations}, cone {model.opt.cone}, impratio {model.opt.impratio}, "
          f"enableflags {model.opt.enableflags}, built in {time.perf_counter() - t0:.2f} s")
    print(f"brick: 10 cm cube, {BRICK_MASS} kg, corner down (half diagonal {HALF_DIAGONAL:.5f} m), "
          f"load {LOAD_N} N (a0 = {LOAD_N / BRICK_MASS:.0f} m/s^2); large bump {scene['bump_name']} at "
          f"({scene['x']:.4f}, {scene['y']:.4f}), top z by ray {scene['top_z']:.6f} (expect 0.012 = slab 0.001 "
          f"+ strip 0.002 + 0.009)")
    print(f"creep scene: corner on {creep_scene['model'].geom(creep_scene['target']).name} at "
          f"({creep_scene['x']:.4f}, {creep_scene['y']:.4f}), top z {creep_scene['top_z']:.6f} (the back pad, "
          f"slot 0's slab height), its friction/condim set to the mat's "
          f"{creep_scene['model'].geom_friction[creep_scene['target']].tolist()} / "
          f"{int(creep_scene['model'].geom_condim[creep_scene['target']])}; load {LOAD_N} N tilted {TILT_DEG} deg "
          f"(tangential {LOAD_N * math.sin(math.radians(TILT_DEG)):.2f} N, limit "
          f"{0.7 * LOAD_N * math.cos(math.radians(TILT_DEG)):.2f} N); settle 0.5 s, window 0.5 s")
    print(f"rigid defaults: solref {BUMP_RIGID_SOLREF}, solimp {BUMP_RIGID_SOLIMP}")

    d0, dw, width, mid, power = BUMP_RIGID_SOLIMP
    settings: list[tuple[str, tuple, tuple]] = []
    tcs = [0.02, 0.0225, 0.025, 0.0275, 0.03, 0.0325, 0.035, 0.0375, 0.04, 0.0425, 0.045, 0.0475, 0.05, 0.055, 0.06, 0.065, 0.07, 0.075, 0.08, 0.09, 0.1, 0.12, 0.15, 0.2]
    if quick:
        tcs = [0.02, 0.03, 0.05, 0.1]
    for tc in tcs:
        settings.append(("A timeconst", (tc, 1.0), BUMP_RIGID_SOLIMP))
    imps = [0.9, 0.85, 0.8, 0.75, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]
    if quick:
        imps = [0.9, 0.7, 0.5, 0.3]
    for d in imps:
        settings.append(("B impedance const", BUMP_RIGID_SOLREF, (d, d, width, mid, power)))
    for d in ([0.8, 0.6, 0.4] if not quick else [0.6]):
        settings.append(("C impedance ramp +0.05", BUMP_RIGID_SOLREF, (d, min(d + 0.05, 0.99), width, mid, power)))
    for w in ([0.0005, 0.002, 0.005, 0.01] if not quick else [0.005]):
        settings.append(("D width (default d)", BUMP_RIGID_SOLREF, (d0, dw, w, mid, power)))
        settings.append(("D width (d 0.5 const)", BUMP_RIGID_SOLREF, (0.5, 0.5, w, mid, power)))
    for tc in ([0.03, 0.04] if not quick else [0.03]):
        for d in ([0.8, 0.6, 0.4] if not quick else [0.6]):
            settings.append(("E mixed", (tc, 1.0), (d, d, width, mid, power)))
    for dr in ([0.5, 2.0] if not quick else [0.5]):
        settings.append(("F dampratio", (0.05, dr), BUMP_RIGID_SOLIMP))

    results = []
    print("\n{:<24} {:>14} {:>30} {:>9} {:>7} {:>9} {:>8} {:>7} {:>5} {:>10}".format(
        "family", "solref", "solimp", "pen mm", "settle", "over mm", "ripple", "Fn N", "ncon", "creep mm/s"))
    for family, solref, solimp in settings:
        pen = run_penetration(scene, solref, solimp)
        creep = run_creep(creep_scene, solref, solimp)
        pen["family"] = family
        pen["creep_mm_s"] = creep["creep_mm_s"]
        pen["creep_penetration_mm"] = creep["penetration_mm"]
        pen["creep_fn"] = creep["fn"]
        pen["creep_halves"] = creep["creep_halves"]
        pen["creep_ncon"] = creep["ncon"]
        results.append(pen)
        print("{:<24} {:>14} {:>30} {:>9.3f} {:>7.0f} {:>9.3f} {:>8.2f} {:>7.2f} {:>5d} {:>10.3f}".format(
            family, str(tuple(round(v, 4) for v in solref)), str(tuple(round(v, 4) for v in solimp)),
            pen["penetration_mm"], pen["settle_ms"], pen["overshoot_mm"], pen["ripple_um"], pen["fn"],
            pen["ncon"], pen["creep_mm_s"]))
    # the contact rows of the rigid case, for the record
    rigid = results[0]
    print("\nrigid contact rows:", json.dumps(rigid["contacts"]))
    with open(f"{out_dir}/probe_softness.json", "w") as fh:
        json.dump(results, fh, indent=1)
    print(f"\n{len(results)} settings in {time.perf_counter() - t0:.1f} s; json at {out_dir}/probe_softness.json")


if __name__ == "__main__":
    main()

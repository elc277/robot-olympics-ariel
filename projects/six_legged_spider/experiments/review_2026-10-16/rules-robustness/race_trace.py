"""Race-readiness traces: 30 s rollouts with per-tick leg gap, clearance,
lateral and yaw, so rule violations can be placed in time (before/after the
3 m crossing, before/after the 15 s training horizon).

    python race_trace.py race      # nominal conditions, four floors
    python race_trace.py heldout   # heldout.py's 12 scenarios x 3 floors

Read-only: writes only into this scratch directory.
"""

import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path("/Users/user/Desktop/Research Robotics")
OUT = Path(__file__).resolve().parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

from hexapod.controller import encoding_for, make_controller  # noqa: E402
from hexapod.replay import load_champion, terrain_for  # noqa: E402
from hexapod.simulation import STAND_UP_SECONDS, HexapodSim, Scenario  # noqa: E402

DURATION = 30.0
RUNS = [
    "race24-legs-forever",
    "race24-legs-forever-b2",
    "race24-contact-seeded-forever",
    "race24-cpg",
    "fast-l-robust",
    "fast-l",
]
RACE_TERRAINS = ("flat", "linoleum", "carpet", "rugged_carpet")
HELDOUT_TERRAINS = ("linoleum", "carpet", "rugged_carpet")
HALF_SWEEP = 1.25 / 2  # m, strip swept by the 24-brick body (METHODOLOGY 9.11)
LANE_HALF = 0.75  # m


def held_out_scenarios() -> list[Scenario]:
    rng = np.random.default_rng(2026)  # identical to experiments/heldout.py
    return [
        Scenario(
            friction_scale=float(rng.uniform(0.75, 1.25)),
            servo_scale=float(rng.uniform(0.85, 1.15)),
            extra_delay=float(rng.uniform(0, 0.04)),
            extra_payload=float(rng.uniform(0, 0.25)),
            phase=float(rng.uniform(0, 1)),
            bump_seed=int(rng.integers(10, 30)),
        )
        for _ in range(12)
    ]


def trace(job: tuple) -> dict:
    run, terrain_name, scenario, k = job
    spec, genome = load_champion(ROOT / "runs" / run)
    params = encoding_for(spec.controller, spec.symmetry).decode(genome)
    terrain = terrain_for(spec, terrain_name)
    if scenario.bump_seed and terrain.relief > 0:
        terrain = replace(terrain, seed=terrain.seed + scenario.bump_seed)
    sim = HexapodSim(spec.morphology, terrain, spec.sim)
    controller = make_controller(spec.controller, params, sim.control_dt)
    core = sim.core_body
    model = sim.model
    mujoco.mj_resetData(model, sim.data)
    mujoco.mj_forward(model, sim.data)
    start = sim.data.xpos[core][:2].copy()
    fwd, left = sim._heading()
    state = {"heading": math.atan2(fwd[1], fwd[0]), "yaw": 0.0}
    rows = []
    # Robot geoms: box corners (exact) or bounding spheres (conservative).
    robot = np.array([g for g in range(model.ngeom)
                      if model.geom(g).name.startswith("robot1_")])
    is_box = model.geom_type[robot] == mujoco.mjtGeom.mjGEOM_BOX
    signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)

    def extent(d) -> tuple[float, float, float]:
        """(max |lateral| of any robot point, front-most forward, rear-most forward)."""
        xy = d.geom_xpos[robot][:, :2] - start
        lat = xy @ left
        fw = xy @ fwd
        # boxes: project the 8 corners
        boxes = robot[is_box]
        R = d.geom_xmat[boxes].reshape(-1, 3, 3)
        half = model.geom_size[boxes]
        corners = np.einsum("gij,cj->gci", R, signs[None] * half[:, None, :]) if False else \
            np.einsum("gij,gcj->gci", R, signs[None, :, :] * half[:, None, :])
        cxy = (d.geom_xpos[boxes][:, None, :2] + corners[:, :, :2]) - start
        clat = (cxy @ left).ravel()
        cfw = (cxy @ fwd).ravel()
        r = model.geom_rbound[robot[~is_box]]
        olat = np.abs(lat[~is_box]) + r
        ofw_hi = fw[~is_box] + r
        ofw_lo = fw[~is_box] - r
        return (float(max(np.abs(clat).max(), olat.max() if len(olat) else 0.0)),
                float(max(cfw.max(), ofw_hi.max() if len(ofw_hi) else -np.inf)),
                float(min(cfw.min(), ofw_lo.min() if len(ofw_lo) else np.inf)))

    lat0, front0, rear0 = extent(sim.data)

    def on_step(s: HexapodSim) -> None:
        d = s.data
        pos = d.xpos[core][:2] - start
        now_f, _ = s._heading()
        now = math.atan2(now_f[1], now_f[0])
        turned = (now - state["heading"] + math.pi) % (2 * math.pi) - math.pi
        state["yaw"] += turned
        state["heading"] = now
        ext = extent(d)
        rows.append((d.time, pos @ fwd, pos @ left, state["yaw"], s.leg_gap(), s.body_clearance(),
                     *ext))

    t0 = time.perf_counter()
    result = sim.rollout(controller, DURATION, on_step=on_step, scenario=scenario, measure_legs=True)
    wall = time.perf_counter() - t0
    arr = np.array(rows)
    tag = f"{run}__{terrain_name}__{k}"
    np.save(OUT / "traces" / f"{tag}.npy", arr)
    leg_rule = spec.sim.min_leg_gap if spec.sim.min_leg_gap is not None else 0.01
    clear_rule = spec.sim.min_body_clearance
    out = summarise(run, terrain_name, k, scenario, arr, result, leg_rule, clear_rule, wall)
    t, fwd_c, lat_c, yaw, gap, clear, ext_lat, front, rear = arr.T
    t3 = result.time_to_3m
    before = t <= (t3 if t3 is not None else DURATION)
    out["rest_width_m"] = 2 * lat0
    out["rest_length_m"] = front0 - rear0
    out["max_extent_to_3m_m"] = float(ext_lat[before].max())
    out["max_extent_30_m"] = float(ext_lat.max())
    out["lane_left_true_s"] = _first(t, ext_lat > LANE_HALF)
    out["lane_left_before_3m"] = bool(out["lane_left_true_s"] is not None
                                      and out["lane_left_true_s"] <= (t3 or DURATION))
    # Crossing-point ambiguity: core 3 m (the race clock) against the front
    # edge crossing a line 3 m ahead of the front edge at rest, and the rear
    # edge crossing a line 3 m ahead of the front edge at rest ("whole robot").
    out["t3_front_edge"] = _first(t, front >= front0 + 3.0)
    out["t3_whole_robot"] = _first(t, rear >= front0 + 3.0)
    return out


def _first(t: np.ndarray, mask: np.ndarray) -> float | None:
    idx = np.flatnonzero(mask)
    return float(t[idx[0]]) if len(idx) else None


def summarise(run, terrain, k, scenario, arr, result, leg_rule, clear_rule, wall) -> dict:
    t, fwd, lat, yaw, gap, clear = arr.T[:6]
    after_stand = t > STAND_UP_SECONDS + 1e-9
    early = after_stand & (t <= 15.0)
    late = t > 15.0
    t3 = result.time_to_3m
    before_3m = after_stand & (t <= (t3 if t3 is not None else DURATION))
    i3 = int(np.argmin(np.abs(t - t3))) if t3 is not None else None
    windows = {}
    for a in range(0, 30, 5):
        w = (t > max(a, STAND_UP_SECONDS)) & (t <= a + 5)
        windows[f"{a}-{a+5}"] = (float(gap[w].min() * 100) if w.any() else None,
                                 float(clear[w].min() * 100) if w.any() else None)
    return {
        "run": run, "terrain": terrain, "k": k, "scenario": scenario.to_dict(), "wall": wall,
        "failed": result.failed, "fitness15_like": None,
        "t3": t3,
        "lat_at_3m": float(lat[i3]) if i3 is not None else None,
        "yaw_at_3m_deg": float(np.degrees(yaw[i3])) if i3 is not None else None,
        "max_abs_lat_to_3m": float(np.abs(lat[t <= (t3 or DURATION)]).max()),
        "lat_30": float(lat[-1]), "yaw_30_deg": float(np.degrees(yaw[-1])),
        "max_abs_lat_30": float(np.abs(lat).max()),
        "max_abs_yaw_30_deg": float(np.degrees(np.abs(yaw).max())),
        "fwd_30": float(fwd[-1]),
        "leg_min_early_cm": float(gap[early].min() * 100),
        "leg_min_late_cm": float(gap[late].min() * 100) if late.any() else None,
        "leg_min_to_3m_cm": float(gap[before_3m].min() * 100) if before_3m.any() else None,
        "leg_frac_rule_early": float((gap[early] < leg_rule).mean()),
        "leg_frac_rule_late": float((gap[late] < leg_rule).mean()) if late.any() else None,
        "leg_frac_touch_early": float((gap[early] <= 0).mean()),
        "leg_frac_touch_late": float((gap[late] <= 0).mean()) if late.any() else None,
        "leg_first_rule_s": _first(t, after_stand & (gap < leg_rule)),
        "leg_first_touch_s": _first(t, after_stand & (gap <= 0)),
        "clear_min_early_cm": float(clear[early].min() * 100),
        "clear_min_late_cm": float(clear[late].min() * 100) if late.any() else None,
        "clear_min_to_3m_cm": float(clear[before_3m].min() * 100) if before_3m.any() else None,
        "clear_frac_rule_early": float((clear[early] < clear_rule).mean()),
        "clear_frac_rule_late": float((clear[late] < clear_rule).mean()) if late.any() else None,
        "clear_first_rule_s": _first(t, after_stand & (clear < clear_rule)),
        "lane_left_s": _first(t, np.abs(lat) + HALF_SWEEP > LANE_HALF),
        "windows_min_leg_clear_cm": windows,
        # Leg rule from t = 0 (new runs check it from the start).
        "leg_first_rule_from0_s": _first(t, gap < leg_rule),
        "leg_first_touch_from0_s": _first(t, gap <= 0),
        "leg_min_from0_to_3m_cm": float(gap[t <= (t3 or DURATION)].min() * 100),
        "leg_frac_rule_from0_to_3m": float((gap[t <= (t3 or DURATION)] < leg_rule).mean()),
        "leg_rule_broken_before_3m": bool((gap[t <= (t3 or DURATION)] < leg_rule).any()),
        "leg_touch_before_3m": bool((gap[t <= (t3 or DURATION)] <= 0).any()),
        "clear_broken_before_3m": bool((clear[before_3m] < clear_rule).any()) if before_3m.any() else False,
        "forward_at_1s": float(fwd[np.argmin(np.abs(t - 1.0))]),
    }


def fmt(v, spec=".1f", none="-"):
    return none if v is None else format(v, spec)


def print_table(rows: list[dict]) -> None:
    print(f"{'run':30s} {'floor':13s} {'k':>2s} {'3m s':>5s} {'lat@3m':>7s} {'yaw@3m':>7s} "
          f"{'lat30':>6s} {'yaw30':>6s} {'|lat|max':>8s} "
          f"{'leg<1..15':>9s} {'leg>15':>7s} {'leg@3m':>7s} {'%rule<15':>8s} {'%rule>15':>8s} "
          f"{'%touch>15':>9s} {'1st<1cm':>7s} {'1st touch':>9s} "
          f"{'clr<15':>6s} {'clr>15':>6s} {'%low<15':>7s} {'%low>15':>7s} {'1st low':>7s} {'lane':>5s}")
    for r in rows:
        print(f"{r['run']:30s} {r['terrain']:13s} {r['k']:>2d} {fmt(r['t3']):>5s} "
              f"{fmt(r['lat_at_3m'], '+.2f'):>7s} {fmt(r['yaw_at_3m_deg'], '+.1f'):>7s} "
              f"{r['lat_30']:+6.2f} {r['yaw_30_deg']:+6.1f} {r['max_abs_lat_30']:8.2f} "
              f"{r['leg_min_early_cm']:9.2f} {fmt(r['leg_min_late_cm'], '.2f'):>7s} "
              f"{fmt(r['leg_min_to_3m_cm'], '.2f'):>7s} "
              f"{100*r['leg_frac_rule_early']:8.1f} {fmt(None if r['leg_frac_rule_late'] is None else 100*r['leg_frac_rule_late']):>8s} "
              f"{fmt(None if r['leg_frac_touch_late'] is None else 100*r['leg_frac_touch_late']):>9s} "
              f"{fmt(r['leg_first_rule_s']):>7s} {fmt(r['leg_first_touch_s']):>9s} "
              f"{r['clear_min_early_cm']:6.2f} {fmt(r['clear_min_late_cm'], '.2f'):>6s} "
              f"{100*r['clear_frac_rule_early']:7.1f} {fmt(None if r['clear_frac_rule_late'] is None else 100*r['clear_frac_rule_late']):>7s} "
              f"{fmt(r['clear_first_rule_s']):>7s} {fmt(r['lane_left_s']):>5s}"
              + ("  FAILED" if r["failed"] else ""))


def main() -> int:
    mode = sys.argv[1] if len(sys.argv) > 1 else "race"
    runs = sys.argv[2:] or RUNS
    (OUT / "traces").mkdir(exist_ok=True)
    if mode == "race":
        jobs = [(run, terrain, Scenario(), 0) for run in runs for terrain in RACE_TERRAINS]
    elif mode == "heldout":
        scen = held_out_scenarios()
        jobs = [(run, terrain, s, k) for run in runs for terrain in HELDOUT_TERRAINS
                for k, s in enumerate([Scenario(), *scen])]
    else:
        raise SystemExit(f"unknown mode {mode}")
    workers = min(4, len(jobs))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(trace, jobs, chunksize=1))
    (OUT / f"{mode}_summary.json").write_text(json.dumps(rows, indent=1))
    print_table(rows)
    if mode == "race":
        print("\nper-5 s window minimum leg gap / clearance (cm):")
        for r in rows:
            w = r["windows_min_leg_clear_cm"]
            cells = "  ".join(f"{k}: {fmt(v[0], '.1f')}/{fmt(v[1], '.1f')}" for k, v in w.items())
            print(f"{r['run']:30s} {r['terrain']:13s} {cells}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

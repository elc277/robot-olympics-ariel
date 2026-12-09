"""Skeptic checks, read-only on the project. usage: check.py table|deep TAG..."""
import json, math, sys, time
from dataclasses import replace
from pathlib import Path

ROOT = Path("/Users/user/Desktop/Research Robotics")
PH6 = Path("/private/tmp/claude-501/-Users-user-Desktop-Research-Robotics/ca37bd99-58be-4332-8953-78b779ad7dcf/scratchpad/phase6")
sys.path.insert(0, str(ROOT))
import numpy as np, mujoco
from hexapod.controller import encoding_for, make_controller
from hexapod.replay import load_champion
from hexapod.simulation import HexapodSim, Scenario, NOMINAL
from hexapod.terrain import TERRAINS, floor_geom_ids
from hexapod.morphology import LEG_NAMES, foot_geom_name, joint_names, build_hexapod

RUNS = {
    "H1-legs-noslew-2": PH6 / "runs/legs-noslew-2",
    "H3-L-ns2": PH6 / "runs/L-ns2",
    "H3-Cb1-ns2": PH6 / "runs/Cb1-ns2",
    "H3-C-ns-both": PH6 / "runs/C-ns-both",
    "H2-t3s3": PH6 / "runs/bl-t3s3-legs",
    "H2-t4s4": PH6 / "runs/bl-t4s4-legs",
    "H2-t5s5": PH6 / "runs/bl-t5s5-legs",
    "base-race24": ROOT / "runs/race24-legs-forever",
    "R1-repro": PH6 / "sk/runs/sk-legs-noslew-2",
    "R2-repro": PH6 / "sk/runs/sk-bl-t3s3-legs",
    "R3-repro": PH6 / "sk/runs/sk-L-ns2",
    "R1-seed7": PH6 / "sk/runs/sk7-legs-noslew-2",
}


def mk(tag, cfg=None, floor="flat"):
    spec, g = load_champion(RUNS[tag])
    cfg = cfg or spec.sim
    sim = HexapodSim(spec.morphology, TERRAINS[floor], cfg)
    params = encoding_for(spec.controller, spec.symmetry).decode(g)
    return spec, sim, make_controller(spec.controller, params, sim.control_dt)


class Stock:
    """ARIEL's Controller: new = 0.5 old + 0.5 output every 50 physics steps (10 Hz)."""
    def __init__(s, c):
        s.c = c; s.old = np.zeros(12)
    def reset(s):
        s.c.reset(); s.old = np.zeros(12)
    def __getattr__(s, k):
        return getattr(s.c, k)
    def __call__(s, t):
        out = np.clip(s.c(t), -np.pi / 2, np.pi / 2)
        if int(round(t / .02)) % 5 == 0:
            s.old = .5 * s.old + .5 * out
        return s.old


def row(label, r):
    f = lambda v, k=1: float("nan") if v is None else round(float(v) * k, 3)
    return dict(c=label, t3=r.time_to_3m, fwd=f(r.forward), v=f(r.forward / r.duration), lat=f(r.lateral), yaw=f(r.yaw),
                body=f(r.min_clearance, 100), low=f(r.body_too_low), legs=f(r.min_leg_gap, 100), close=f(r.legs_too_close),
                lane=f(r.lane), fail=bool(r.failed), div=bool(r.diverged), fit=f(r.fitness))


def table(tag, dur=30.0):
    spec, sim0, _ = mk(tag)
    rows = []
    def run(label, cfg=None, floor="flat", scen=NOMINAL, tweak=None, on_step=None, wrap=None, d=dur):
        _, sim, ctl = mk(tag, cfg, floor)
        if tweak:
            tweak(sim)
        if wrap:
            ctl = wrap(ctl)
        r = sim.rollout(ctl, d, on_step, scen, measure_legs=True, measure_lane=True)
        rows.append(row(label, r))
        return r
    run("nominal 15 s", d=15.0)
    run("nominal 30 s")
    a = run("repeat 30 s")
    for fs in (0.9, 1.1):
        run(f"friction x{fs}", scen=Scenario(friction_scale=fs))
    for p in (0.05, 0.1, 0.25, 0.5, 0.75):
        run(f"phase {p}", scen=Scenario(phase=p))
    for ss in (0.95, 1.05):
        run(f"servo x{ss}", scen=Scenario(servo_scale=ss))
    run("delay +20 ms", scen=Scenario(extra_delay=0.02))
    run("payload +0.1 kg", scen=Scenario(extra_payload=0.1))
    # physics numerics
    def dt1(s):
        s.model.opt.timestep = 0.001; s.substeps = 20; s.control_dt = 20 * 0.001
    run("dt 1 ms", tweak=dt1)
    def dt05(s):
        s.model.opt.timestep = 0.0005; s.substeps = 40
    run("dt 0.5 ms", tweak=dt05)
    def cone(s):
        s.model.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    run("elliptic cone", tweak=cone)
    def nos(s):
        s.model.opt.noslip_iterations = 20
    run("noslip 20", tweak=nos)
    def nos2(s):
        s.model.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC; s.model.opt.noslip_iterations = 20
    run("elliptic+noslip", tweak=nos2)
    def imp(s):
        s.model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    run("implicitfast", tweak=imp)
    def rk(s):
        s.model.opt.integrator = mujoco.mjtIntegrator.mjINT_RK4
    run("RK4", tweak=rk)
    def hard(s):
        s.model.opt.timestep = 0.001; s.substeps = 20
        s.model.geom_solref[s._floor, 0] = 0.005
    run("floor solref 5 ms", tweak=hard)
    def soft(s):
        s.model.geom_solref[s._floor, 0] = 0.04
    run("floor solref 40 ms", tweak=soft)
    # floor orientation: the pyramid friction cone is not isotropic
    for deg in (20, 45):
        def yaw(s, deg=deg):
            th = math.radians(deg)
            q = np.array([math.cos(th / 2), 0, 0, math.sin(th / 2)]); out = np.zeros(4)
            mujoco.mju_mulQuat(out, q, s.model.qpos0[3:7].copy())
            s.model.qpos0[3:7] = out
            s.model.qpos_spring[3:7] = out
        run(f"spawn yaw {deg}", tweak=yaw)
    # pushes
    def kick(step, dv):
        def f(s):
            s._k = getattr(s, "_k", -1) + 1
            if s._k == step:
                s.data.qvel[:3] += dv[:3]
                s.data.qvel[5] += dv[3]
        return f
    run("push lateral 0.2 m/s at 1.5 s", on_step=kick(75, (0.2, 0, 0, 0)))
    run("push yaw 0.3 rad/s at 1.5 s", on_step=kick(75, (0, 0, 0, 0.3)))
    # control path
    if spec.sim.max_joint_speed is None:
        run("slew 5.82 (project default)", cfg=replace(spec.sim, max_joint_speed=5.82))
        run("slew 12 rad/s", cfg=replace(spec.sim, max_joint_speed=12.0))
    else:
        run("no slew", cfg=replace(spec.sim, max_joint_speed=None))
    run("ARIEL stock filter 10 Hz a=.5", cfg=replace(spec.sim, max_joint_speed=None), wrap=Stock)
    run("control 100 Hz", cfg=replace(spec.sim, control_hz=100.0))
    run("control 25 Hz", cfg=replace(spec.sim, control_hz=25.0))
    # other floors
    for fl in ("linoleum", "carpet", "rugged_carpet"):
        run(f"floor {fl}", floor=fl)
    for mu in (0.6, 0.8, 1.2, 1.5, 2.0):
        run(f"mu {mu}", scen=Scenario(friction_scale=mu))
    # chaos: tiny joint velocity noise at t = 0, gives a noise estimate on the time itself
    ts = []
    for seed in range(16):
        rng = np.random.default_rng(seed)
        def n(s, rng=rng):
            s._k = getattr(s, "_k", -1) + 1
            if s._k == 0:
                s.data.qvel[6:] += rng.normal(0, 1e-3, s.model.nv - 6)
        _, sim, ctl = mk(tag)
        r = sim.rollout(ctl, 15.0, n, NOMINAL, measure_legs=True, measure_lane=True)
        ts.append((r.time_to_3m, r.forward, r.min_clearance * 100, r.min_leg_gap * 100, r.lane))
    a = np.array([[np.nan if x is None else x for x in t] for t in ts], float)
    rows.append(dict(c="noise 1e-3 x16", t3_min=float(np.nanmin(a[:, 0])), t3_med=float(np.nanmedian(a[:, 0])), t3_max=float(np.nanmax(a[:, 0])),
                     t3_sd=float(np.nanstd(a[:, 0])), fwd_sd=float(np.nanstd(a[:, 1])), body_min=float(a[:, 2].min()), legs_min=float(a[:, 3].min()), lane_max=float(a[:, 4].max())))
    return rows


def deep(tag, dur=15.0):
    """Record the commands in HexapodSim, replay them open loop by raw mj_step in a plain ARIEL world,
    measuring every physics step."""
    from ariel.simulation.environments import SimpleFlatWorld
    spec, sim, ctl = mk(tag)
    ctrls, core = [], []
    def on(s):
        ctrls.append(s.data.ctrl.copy()); core.append(s.data.xpos[s.core_body].copy())
    r = sim.rollout(ctl, dur, on, NOMINAL, measure_legs=True, measure_lane=True)
    w = SimpleFlatWorld()
    w.spawn(build_hexapod(spec.morphology).spec, position=(0.0, 0.0, 0.0))
    m = w.spec.compile(); d = mujoco.MjData(m)
    cmap = [m.actuator(f"robot1_{j}_servo").id for j in joint_names()]
    omap = [sim.model.actuator(f"robot1_{j}_servo").id for j in joint_names()]
    floor = m.geom("floor").id
    feet = [m.geom("robot1_" + foot_geom_name(l, spec.morphology)).id for l in LEG_NAMES]
    fidx = {g: i for i, g in enumerate(feet)}
    core_b = m.body("robot1_core").id
    mass = m.body_subtreemass[core_b]
    weight = mass * 9.81
    mujoco.mj_resetData(m, d); mujoco.mj_forward(m, d)
    start = d.xpos[core_b].copy()
    fw = d.xmat[core_b].reshape(3, 3)
    # same heading convention as HexapodSim: use the recorded path's own direction check
    head3 = None
    fwd_axis = np.array(sim._heading()[0]) if False else None
    mujoco.mj_resetData(sim.model, sim.data); mujoco.mj_forward(sim.model, sim.data)
    h = sim._heading()[0]; fwd_axis = np.array([h[0], h[1]]); left_axis = np.array(sim._heading()[1])[:2]
    S = dict(n=0, nonfoot_floor={}, self_pairs={}, pen_foot=0.0, pen_other=0.0, fmax=0.0, ftot=0.0, ftot_p=[], qd_h=0.0, qd_k=0.0, qacc=0.0,
             act_h=0.0, act_k=0.0, over132_h=0, over132_k=0, flights=0, feet_sum=0, contact_steps=0, stick1=0, stick2=0, slip_sum=0.0, slip_fwd=0.0,
             imp_fwd=0.0, pow_act_pos=0.0, pow_act_neg=0.0, pow_fric=0.0, footmax=0.0, zs=[], tilt=[], vz=[], vy=[], foot_contact=np.zeros(6), foot_z=[[] for _ in range(6)], foot_hd=[[] for _ in range(6)])
    T0 = 1.0
    dt = m.opt.timestep
    f6 = np.zeros(6); vel = np.zeros(6)
    joint_ids = [int(m.actuator_trnid[a, 0]) for a in cmap]; hips = np.array([m.jnt_dofadr[j] for j in joint_ids])
    is_hip = np.tile([True, False], 6)
    pos_err = 0.0
    k = 0
    for ci, c in enumerate(ctrls):
        d.ctrl[cmap] = c[omap]
        for _ in range(sim.substeps):
            mujoco.mj_step(m, d)
            k += 1
            if t3_ok(d, core_b, start, fwd_axis) and head3 is None:
                head3 = d.time
            if d.time < T0:
                continue
            S["n"] += 1
            feetdown = set()
            tot = 0.0
            for i in range(d.ncon):
                con = d.contact[i]
                g1, g2 = con.geom1, con.geom2
                if con.efc_address < 0:
                    continue
                if floor in (g1, g2):
                    other = g2 if g1 == floor else g1
                    sign = 1.0 if g2 == other else -1.0
                    mujoco.mj_contactForce(m, d, i, f6)
                    fr = con.frame.reshape(3, 3)
                    Fn = f6[0]; tot += Fn
                    S["fmax"] = max(S["fmax"], Fn)
                    F = sign * (fr.T @ f6[:3])  # force on the robot, world
                    S["imp_fwd"] += (F[:2] @ fwd_axis) * dt
                    if other in fidx:
                        S["pen_foot"] = max(S["pen_foot"], -con.dist)
                        fi = fidx[other]
                        feetdown.add(fi)
                        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_GEOM, other, vel, 0)
                        rr = con.pos - d.geom_xpos[other]
                        vp = vel[3:] + np.cross(vel[:3], rr)
                        hs = float(np.hypot(vp[0], vp[1]))
                        S["contact_steps"] += 1
                        S["stick1"] += hs < 0.01
                        S["stick2"] += hs < 0.03
                        S["slip_sum"] += hs
                        S["slip_fwd"] += vp[:2] @ fwd_axis
                        Ft = F.copy(); Ft -= (F @ fr[0]) * fr[0]
                        S["pow_fric"] += (Ft @ vp) * dt
                    else:
                        nm = m.geom(other).name or f"g{other}"
                        S["pen_other"] = max(S["pen_other"], -con.dist)
                        S["nonfoot_floor"][nm] = S["nonfoot_floor"].get(nm, 0) + 1
                else:
                    a, b = sorted((m.geom(g1).name or str(g1), m.geom(g2).name or str(g2)))
                    S["self_pairs"][a + "|" + b] = S["self_pairs"].get(a + "|" + b, 0) + 1
            S["ftot"] = max(S["ftot"], tot); S["ftot_p"].append(tot)
            S["feet_sum"] += len(feetdown); S["flights"] += len(feetdown) == 0
            for i in feetdown:
                S["foot_contact"][i] += 1
            qd = d.qvel[hips]
            S["qd_h"] = max(S["qd_h"], np.abs(qd[is_hip]).max()); S["qd_k"] = max(S["qd_k"], np.abs(qd[~is_hip]).max())
            S["qacc"] = max(S["qacc"], np.abs(d.qacc).max())
            af = d.actuator_force[cmap]
            S["act_h"] = max(S["act_h"], np.abs(af[is_hip]).max()); S["act_k"] = max(S["act_k"], np.abs(af[~is_hip]).max())
            S["over132_h"] += (np.abs(af[is_hip]) > 1.32).mean(); S["over132_k"] += (np.abs(af[~is_hip]) > 1.32).mean()
            p = af * qd
            S["pow_act_pos"] += p[p > 0].sum() * dt; S["pow_act_neg"] += p[p < 0].sum() * dt
            S["zs"].append(d.xpos[core_b][2])
            mat = d.xmat[core_b].reshape(3, 3)
            S["tilt"].append(math.degrees(math.acos(min(1.0, mat[2, 2]))))
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, core_b, vel, 0)
            S["vz"].append(vel[5]); S["vy"].append(vel[3:5] @ fwd_axis)
            for i, g in enumerate(feet):
                S["foot_z"][i].append(d.geom_xpos[g][2])
        pos_err = max(pos_err, float(np.abs(d.xpos[core_b] - core[ci]).max()))
    n = S["n"]
    cmd = np.array(ctrls)[:, omap]
    dc = np.abs(np.diff(cmd, axis=0))
    flips = np.sum(np.sign(cmd[1:] - cmd[:-1]) * np.sign(cmd[:-1] - np.roll(cmd, 1, axis=0)[:-1]) < 0, axis=0) / dur

    tp = S["ftot_p"]
    fz = [np.array(z) for z in S["foot_z"]]
    lift = [float(np.percentile(z, 99) - np.percentile(z, 1)) for z in fz]
    v_mean = float(np.mean(S["vy"]))
    out = dict(tag=tag, mass=float(mass), official_t3=r.time_to_3m, official_fwd=r.forward, official_body_cm=r.min_clearance * 100,
        official_legs_cm=r.min_leg_gap * 100, official_lane=r.lane, plain_t3=head3, plain_max_pos_diff=pos_err,
        jnt_limited=bool(m.jnt_limited[joint_ids].any()), forcelimited=bool(m.actuator_forcelimited.any()), kp=float(m.actuator_gainprm[0, 0]), kv=float(-m.actuator_biasprm[0, 2]),
        penetration_foot_mm=S["pen_foot"] * 1e3, penetration_nonfoot_mm=S["pen_other"] * 1e3,
        nonfoot_floor_contact_frac={k: round(v / n, 4) for k, v in sorted(S["nonfoot_floor"].items(), key=lambda kv: -kv[1])[:8]},
        self_contact_pairs={k: round(v / n, 4) for k, v in sorted(S["self_pairs"].items(), key=lambda kv: -kv[1])[:8]},
        peak_single_Fn_N=S["fmax"], peak_total_Fn_N=S["ftot"], weight_N=weight, p99_total_over_weight=float(np.percentile(tp, 99) / weight), mean_total_over_weight=float(np.mean(tp) / weight),
        qd_hip_max=S["qd_h"], qd_knee_max=S["qd_k"], qacc_max=S["qacc"], act_hip_max=S["act_h"], act_knee_max=S["act_k"],
        frac_hip_over_1p32=S["over132_h"] / n, frac_knee_over_1p32=S["over132_k"] / n,
        feet_down_mean=S["feet_sum"] / n, flight_frac=S["flights"] / n, foot_duty=(S["foot_contact"] / n).round(3).tolist(), foot_lift_mm=[round(x * 1e3, 1) for x in lift],
        stick_lt1cm=S["stick1"] / S["contact_steps"], stick_lt3cm=S["stick2"] / S["contact_steps"], stance_speed_mean=S["slip_sum"] / S["contact_steps"], stance_v_forward=S["slip_fwd"] / S["contact_steps"],
        core_v_mean=v_mean, slip_share=float(S["slip_fwd"] / S["contact_steps"] / v_mean), core_v_max=float(np.max(S["vy"])), core_vz_max=float(np.abs(S["vz"]).max()), core_z_range=[float(min(S["zs"])), float(max(S["zs"]))], tilt_max=float(max(S["tilt"])), tilt_p50=float(np.median(S["tilt"])),
        friction_impulse_over_mdv=float(S["imp_fwd"] / (mass * (S["vy"][-1] - S["vy"][0]))) if abs(S["vy"][-1] - S["vy"][0]) > 1e-3 else None, friction_impulse_Ns=S["imp_fwd"], mdv_Ns=float(mass * (S["vy"][-1] - S["vy"][0])),
        work_pos_J=S["pow_act_pos"], work_neg_J=S["pow_act_neg"], friction_work_J=S["pow_fric"],
        cot=float(S["pow_act_pos"] / (weight * (dur - T0) * v_mean)),
        cmd_max_step_rad=float(dc.max()), cmd_hip_mean_abs=float(np.abs(cmd[:, ::2]).mean()), cmd_hip_rate_at_clip=float((np.abs(cmd[:, ::2]) > 1.5).mean()), cmd_turns_per_s_hip=[round(float(x), 2) for x in flips[::2]], cmd_turns_per_s_knee=[round(float(x), 2) for x in flips[1::2]],
        warnings=[int(d.warning[getattr(mujoco.mjtWarning, n)].number) for n in dir(mujoco.mjtWarning) if n.startswith("mjWARN") and n != "mjNWARNING"])
    return out


def t3_ok(d, core_b, start, fwd):
    return (d.xpos[core_b][:2] - start[:2]) @ fwd >= 3.0


def show(rows):
    for x in rows:
        if "t3_med" in x:
            print(f"  {x['c']:32s} t3 {x['t3_min']:.2f}/{x['t3_med']:.2f}/{x['t3_max']:.2f} sd {x['t3_sd']:.3f} fwd_sd {x['fwd_sd']:.3f} body {x['body_min']:.2f} legs {x['legs_min']:.2f} lane {x['lane_max']:.3f}")
        else:
            print(f"  {x['c']:32s} t3 {x['t3'] if x['t3'] is not None else float('nan'):6.2f} v {x['v']:.3f} lat {x['lat']:+.2f} yaw {x['yaw']:+.2f} body {x['body']:5.2f} low {x['low']:.3f} legs {x['legs']:5.2f} close {x['close']:.3f} lane {x['lane']:.2f} fail {x['fail']}")


if __name__ == "__main__":
    mode = sys.argv[1]
    for tag in sys.argv[2:]:
        t0 = time.time()
        if mode == "table":
            rows = table(tag)
            print(f"== {tag} ({time.time()-t0:.0f} s)", flush=True); show(rows)
            (PH6 / f"sk/table_{tag}.json").write_text(json.dumps(rows, indent=0))
        else:
            o = deep(tag)
            print(json.dumps(o, indent=None, default=float), flush=True)
            (PH6 / f"sk/deep_{tag}.json").write_text(json.dumps(o, indent=0, default=float))

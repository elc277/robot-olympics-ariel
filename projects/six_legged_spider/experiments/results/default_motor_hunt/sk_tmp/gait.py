"""Is it walking? Gait structure, load-weighted slip, torque-cap dependence, Euler, mu map, render."""
import sys, json, math
sys.path.insert(0, ".")
from check import *
import numpy as np, mujoco
from dataclasses import replace

def analyse(tag):
    spec, sim, ctl = mk(tag)
    m, d = sim.model, sim.data
    feet = sim._feet
    hipdof = [m.jnt_dofadr[m.actuator_trnid[a, 0]] for a in sim._actuators]
    hipq = [m.jnt_qposadr[m.actuator_trnid[a, 0]] for a in sim._actuators]
    rec = dict(cmd=[], q=[], qd=[], foot=[], core=[], cont=[], fn=[], vf=[], mat=[])
    forward = None
    vel = np.zeros(6); f6 = np.zeros(6)
    floor_ids = set(int(x) for x in sim._floors)
    def on(s):
        c = np.zeros(6); fn = np.zeros(6); vf = np.zeros((6, 2))
        for i in range(d.ncon):
            con = d.contact[i]
            g = None
            if con.geom1 in floor_ids and con.geom2 in feet: g = con.geom2
            elif con.geom2 in floor_ids and con.geom1 in feet: g = con.geom1
            if g is None or con.efc_address < 0: continue
            k = feet.index(g)
            mujoco.mj_contactForce(m, d, i, f6)
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_GEOM, g, vel, 0)
            vp = vel[3:] + np.cross(vel[:3], con.pos - d.geom_xpos[g])
            c[k] = 1; w = max(f6[0], 0.0); vf[k] += w * vp[:2]; fn[k] += w
        vf = np.where(fn[:, None] > 0, vf / np.maximum(fn[:, None], 1e-9), 0.0)
        rec["cont"].append(c); rec["fn"].append(fn); rec["vf"].append(vf)
        rec["cmd"].append(d.ctrl[sim._actuators] * sim.servo_signs)
        rec["q"].append(d.qpos[hipq] * sim.servo_signs); rec["qd"].append(d.qvel[hipdof] * sim.servo_signs)
        rec["foot"].append(d.geom_xpos[feet][:, :3].copy()); rec["core"].append(d.xpos[sim.core_body].copy())
    mujoco.mj_resetData(m, d); mujoco.mj_forward(m, d)
    fw = np.array(sim._heading()[0])[:2]
    r = sim.rollout(ctl, 15.0, on, measure_legs=True, measure_lane=True)
    a = {k: np.array(v) for k, v in rec.items()}
    i0 = 150  # 3 s on: steady
    dt = sim.control_dt
    cmd, q, qd = a["cmd"][i0:], a["q"][i0:], a["qd"][i0:]
    core = a["core"][i0:]; foot = a["foot"][i0:]; cont = a["cont"][i0:]; fn = a["fn"][i0:]; vf = a["vf"][i0:]
    v = ((core[-1] - core[0])[:2] @ fw) / (len(core) * dt)
    freq = getattr(ctl, "frequency", None)
    # dominant frequency of hip joint
    h = q[:, ::2]; spec_f = np.abs(np.fft.rfft(h - h.mean(0), axis=0)).mean(1); fs = np.fft.rfftfreq(h.shape[0], dt)
    f_dom = float(fs[1:][np.argmax(spec_f[1:])])
    hc = cmd[:, ::2]
    zc = (np.sign(hc[1:]) * np.sign(hc[:-1]) < 0).sum(0) / (len(hc) * dt)
    bigj = (np.abs(np.diff(hc, axis=0)) > 1.0).sum(0) / (len(hc) * dt)
    kc = cmd[:, 1::2]; zck = (np.sign(kc[1:]) * np.sign(kc[:-1]) < 0).sum(0) / (len(kc) * dt)
    # command power above 3 x f: dither measure
    Sc = np.abs(np.fft.rfft(hc - hc.mean(0), axis=0))**2; fc = np.fft.rfftfreq(hc.shape[0], dt)
    dither = float(Sc[fc > 3.5 * f_dom].sum() / Sc[1:].sum())
    swing = float(np.mean([np.percentile(h[:, j], 99) - np.percentile(h[:, j], 1) for j in range(6)]))
    rate = float(np.abs(qd[:, ::2]).mean())
    kq = q[:, 1::2]; kswing = float(np.mean([np.percentile(kq[:, j], 99) - np.percentile(kq[:, j], 1) for j in range(6)]))
    # load-weighted slip: forward foot velocity weighted by normal force
    W = fn.sum()
    slip_f = float((vf @ fw * fn).sum() / W)
    slip_abs = float((np.hypot(vf[..., 0], vf[..., 1]) * fn).sum() / W)
    # per-stance forward foot travel on the ground vs body travel per stance
    feet_tripod = [(0, 3, 4), (1, 2, 5)]  # L1 R2 L3 / L2 R1 R3 by LEG_NAMES order
    groups = []
    names = list(LEG_NAMES)
    tr = [[names.index(x) for x in ("L1", "R2", "L3")], [names.index(x) for x in ("L2", "R1", "R3")]]
    sync = float(np.mean(cont[:, tr[0]].mean(1) * cont[:, tr[1]].mean(1) ))
    corr = float(np.corrcoef(cont[:, tr[0]].mean(1), cont[:, tr[1]].mean(1))[0, 1])
    # foot displacement over a stance on the ground (load > 0 for at least 5 steps)
    trav = []; dur = []
    for k in range(6):
        c = cont[:, k] > 0; s = 0
        while s < len(c):
            if c[s]:
                e = s
                while e + 1 < len(c) and c[e + 1]: e += 1
                if e - s >= 5:
                    trav.append(float((foot[e, k, :2] - foot[s, k, :2]) @ fw)); dur.append((e - s + 1) * dt)
                s = e + 1
            else: s += 1
    # force-limit dependence
    return dict(tag=tag, v_steady=round(v, 3), f_clock=freq, f_hip_dom=f_dom, stride_m=round(v / f_dom, 3), hip_swing_rad=round(swing, 3), knee_swing_rad=round(kswing, 3),
        hip_rate=round(rate, 3), v_over_rate=round(v / rate, 3), hip_cmd_zero_cross_per_s=np.round(zc, 2).tolist(), hip_cmd_jumps_gt1rad_per_s=np.round(bigj, 2).tolist(), knee_cmd_zc_per_s=np.round(zck, 2).tolist(), hip_cmd_power_above_3p5f=round(dither, 4),
        stance_slip_load_weighted_fwd=round(slip_f, 4), stance_slip_load_weighted_abs=round(slip_abs, 4), slip_share_load_weighted=round(slip_f / v, 3),
        tripod_contact_corr=round(corr, 3), mean_stance_s=round(float(np.mean(dur)), 3), mean_stance_foot_travel_m=round(float(np.mean(trav)), 4), n_stances=len(trav))

def extra(tag):
    spec, _, _ = mk(tag)
    rows = []
    def run(label, cfg=None, tweak=None, scen=NOMINAL):
        _, sim, ctl = mk(tag, cfg)
        if tweak: tweak(sim)
        r = sim.rollout(ctl, 30.0, None, scen, measure_legs=True, measure_lane=True); rows.append(row(label, r))
    def euler(s): s.model.opt.integrator = mujoco.mjtIntegrator.mjINT_EULER
    run("Euler", tweak=euler)
    for lim in (1.32, 1.5, 2.0, 2.5, 3.0):
        def cap(s, lim=lim):
            s.model.actuator_forcelimited[:] = 1; s.model.actuator_forcerange[:] = [-lim, lim]
        run(f"force cap {lim} N m (zero-shot)", tweak=cap)
    for mu in (1.05, 1.15, 1.25, 1.3, 1.35, 1.4, 1.45):
        run(f"mu {mu}", scen=Scenario(friction_scale=mu))
    for p in (0.02, 0.15, 0.2, 0.3, 0.35, 0.4):
        run(f"phase {p}", scen=Scenario(phase=p))
    return rows

if __name__ == "__main__":
    for tag in sys.argv[1:]:
        print(json.dumps(analyse(tag), default=float), flush=True)
        show(extra(tag))

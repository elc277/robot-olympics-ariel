import json, glob, numpy as np, math, sys
S = sys.argv[1]
rows = []
for f in sorted(glob.glob(S + "/traces_*.json")):
    rows += json.load(open(f))
# recompute stand-up / sweep from npz
def extra(run, floor):
    d = np.load(f"{S}/trace_{run}_{floor}.npz")
    t, z, xy, heading = d["t"], d["z"], d["xy"], d["heading"]
    h0 = heading[0]; fwd0 = np.array([math.cos(h0), math.sin(h0)]); left0 = np.array([-fwd0[1], fwd0[0]])
    forward = (xy - xy[0]) @ fwd0; lateral = (xy - xy[0]) @ left0
    dt = t[1]-t[0]
    stand_z = z[int(5/dt):int(15/dt)].mean()
    z0 = z[0]
    i = np.nonzero(z >= z0 + 0.9*(stand_z - z0))[0]
    t_stand = t[i[0]] if len(i) else None
    i = np.nonzero(forward >= 0.1)[0]; t_10cm = t[i[0]] if len(i) else None
    # time lost at start = t3m - 3/steady
    return dict(z0=float(z0), stand_z=float(stand_z), t_stand=float(t_stand), t_10cm=float(t_10cm),
                fwd_at_1s=float(forward[int(1/dt)]), fwd_at_2s=float(forward[int(2/dt)]), fwd_at_3s=float(forward[int(3/dt)]))
print(f"{'run':30s}{'floor':14s}{'t3m':>6s}{'t1m':>6s}{'t2m':>6s}{'vst':>6s}{'v15-30':>7s}{'defic':>6s}{'tstand':>7s}{'t10cm':>6s}{'f@1s':>6s}{'f@3s':>6s}{'lat30':>7s}{'yaw30':>7s}{'Hz':>5s}{'rhip':>6s}{'rknee':>6s}{'lag':>5s}{'slew':>5s}{'clip':>5s}{'qv99':>5s}{'feet':>5s}{'<3':>5s}{'gap15-30':>9s}{'clr15-30':>9s}{'torq>1.32':>10s}")
for r in rows:
    e = extra(r["run"], r["floor"])
    print(f"{r['run']:30s}{r['floor']:14s}{r['t_3m'] or 0:6.2f}{r['t_1m'] or 0:6.2f}{r['t_2m'] or 0:6.2f}{r['steady_speed_5_15']:6.3f}{r['speed_15_30']:7.3f}{r['accel_deficit_s'] or 0:6.2f}{e['t_stand']:7.2f}{e['t_10cm']:6.2f}{e['fwd_at_1s']:6.2f}{e['fwd_at_3s']:6.2f}{r['lateral_at_30']:7.2f}{r['yaw_deg_at_30']:7.1f}{r['fundamental_hz_L1_hip']:5.2f}{r['exec_ratio_hip']:6.2f}{r['exec_ratio_knee']:6.2f}{r['lag_s_L1_hip']:5.2f}{r['slew_limited_frac']:5.2f}{r['clip_frac']:5.2f}{r['p99_abs_qvel_rad_s']:5.2f}{r['mean_feet_down']:5.2f}{r['frac_lt3_feet']:5.2f}{r['min_leg_gap_15_30_cm']:9.2f}{r['min_clearance_cm']:9.2f}{r['frac_torque_over_1.32']:10.3f}")
print()
for r in rows:
    if r['floor']=='flat':
        print(r['run'], 'cmd hip p2p', r['cmd_p2p_hip_rad'], 'act', r['act_p2p_hip_rad'], '\n   cmd knee', r['cmd_p2p_knee_rad'], 'act', r['act_p2p_knee_rad'], '\n   lever', r['lever_hip_to_foot_m'][:3], 'contact', r['foot_contact_frac'], 'sweep0-15', round(r['sweep_width_0_15_m'],2), 'sweep30', round(r['sweep_width_m'],2), 'mass', r['mass_kg'], 'power W', round(r['mech_power_mean_W'],2), 'height', round(r['mean_height_5_15'],3))
        print('   speed/s', [round(x,2) for x in r['speed_per_second'][:12]])

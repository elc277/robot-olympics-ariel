"""Baselines for the robot-in-the-loop dry run: champions under other servo models."""
import sys, time, json, dataclasses
sys.path.insert(0, "/Users/user/Desktop/Research Robotics")
from pathlib import Path
import numpy as np
from hexapod.simulation import HexapodSim
from hexapod.controller import GaitEncoding, OscillatorController
from hexapod.replay import load_champion
R = Path("/Users/user/Desktop/Research Robotics/runs")
GEARED = dict(servo_armature=0.005, servo_frictionloss=0.1)
def sim_for(spec, floor, **over):
    return HexapodSim(spec.morphology, spec.terrain(floor), dataclasses.replace(spec.sim, **over))
def run(sim, spec, genome, dur=15.0):
    enc = GaitEncoding(spec.symmetry); ctrl = OscillatorController(enc.decode(genome))
    t = time.time(); r = sim.rollout(ctrl, dur, measure_legs=True); dt = time.time() - t
    return dict(t3m=r.time_to_3m, fwd=round(r.forward, 2), legs_cm=round((r.min_leg_gap or 0)*100, 1),
                clear_cm=round(r.min_clearance*100, 1), fail=r.failed, fit=round(r.fitness, 2), wall_s=round(dt, 2))
ds_spec, ds_g = load_champion(R / "speed-datasheet-thigh1-spine1")
ge_spec, ge_g = load_champion(R / "speed-geared-thigh1-spine1")
fl_spec, fl_g = load_champion(R / "fast-l-robust")
print("datasheet spec.sim:", ds_spec.sim)
for floor in ("linoleum", "carpet"):
    print(f"--- {floor}")
    print("datasheet champ @ datasheet      ", run(sim_for(ds_spec, floor), ds_spec, ds_g))
    print("datasheet champ @ geared         ", run(sim_for(ds_spec, floor, **GEARED), ds_spec, ds_g))
    print("geared champ    @ geared         ", run(sim_for(ge_spec, floor), ge_spec, ge_g))
    print("datasheet champ @ datasheet stall1.0", run(sim_for(ds_spec, floor, servo_torque_limit=1.0), ds_spec, ds_g))
    print("datasheet champ @ datasheet speed4.5", run(sim_for(ds_spec, floor, max_joint_speed=4.5), ds_spec, ds_g))
    print("fast-l-robust   @ ariel          ", run(sim_for(fl_spec, floor), fl_spec, fl_g))
    print("fast-l-robust   @ geared         ", run(sim_for(fl_spec, floor, servo_kp=13.0, servo_kv=0.23, servo_torque_limit=1.32, **GEARED), fl_spec, fl_g))

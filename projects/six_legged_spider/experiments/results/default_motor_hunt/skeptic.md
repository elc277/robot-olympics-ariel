**Verdict:** the 5.72 s result holds, but only under one definition of "default motor". It is real walking on `flat` at kp = kv = 1, with all rules kept at the nominal start. It needs `max_joint_speed` null and commands written directly to `data.ctrl` at 50 Hz. Treat it as level with 5.8 s, not ahead: the median is 5.74 s with the start phase fixed and 5.82 s with it random.

## Which results survive

| Result | Time is real | Rules kept when perturbed | Verdict |
|---|---|---|---|
| Hunt 1, `legs-noslew-2`, 5.72 s | yes | mostly (table below) | **Survives** |
| Same protocol, seed 7 (new run), 5.72 s | yes | yes at fixed phase, half at random phase | **Survives**: it is the search, not one lucky seed |
| Hunt 3, `L-ns2`, 6.00 s | yes | only at nominal: friction x1.1 gives body 1.85 cm | Time survives, "rules kept" does not |
| Hunt 3, `Cb1-ns2`, 6.04 s (foot switches) | yes | no: legs 0.86 cm over 30 s, -0.27 cm under tiny noise | Time survives, rules do not |
| Hunt 3, mid-stride start, 5.80 s | yes | breaks the rule at nominal (body 1.9 cm) | Breaks the body rule, as the hunt reported |
| Hunt 1, open-loop `rules2`, 6.06 s | yes | lane 1.43 m at 15 s, 1.52 m at 20 s, 1.68 m at 30 s | Lane rule holds only in the 15 s window |
| Hunt 1, open-loop `free2`, 5.98 s | yes | body 1.84 cm, legs -0.12 cm | Rule-free, as labelled |
| Hunt 2, t3s3, 7.66 s | at nominal start only | no; `hexapod.replay` flags LEGS TOO CLOSE (0.87 cm over 30 s) | **Does not survive as a rule-keeping result** |
| Hunt 2, t4s4 and t5s5, 7.30 s | at nominal start only | outside the lane (1.67 / 1.85 m); t4s4 had 7 DNF of 40 | Explains a time at most, not a race option |

On t3s3, a start phase of 0.02 gives legs -0.36 cm and lane 1.96 m. A phase of 0.05 gives 2.09 rad of yaw and lane 10.56 m. Friction x0.9 gives legs -0.12 cm and lane 1.75 m.

## Robustness

Each gait got 40 combined draws: friction ±10 %, servo ±5 %, delay 0-20 ms, payload 0-0.1 kg (seed 31, 15 s, `mc.py` and `mc0.py`). "Rules" means all of body 2 cm, legs 1 cm and lane 1.5 m.

| Gait | Time p10/med/p90, phase fixed | Rules, phase fixed | Time p10/med/p90, phase random | Rules, phase random |
|---|---|---|---|---|
| `legs-noslew-2` | 5.70 / 5.74 / 5.80 | 37/40 | 5.70 / 5.82 / 5.96 | 28/40 |
| seed 7 | 5.72 / 5.78 / 5.86 | 40/40 | 5.76 / 5.85 / 6.02 | 12/40 |
| `L-ns2` | 6.02 / 6.11 / 6.24 | 11/40 | 6.04 / 6.21 / 6.38 | 5/40 |
| t3s3 | 7.62 / 7.74 / 7.88 | 28/40 | 7.81 / 9.02 / 10.43 | 0/40 |
| `race24-legs-forever` | 8.98 / 9.08 / 9.20 | 35/40 | 9.04 / 9.36 / 9.62 | 2/40 |

The old champion is no more robust than the new gait. Its 9.02 s also moves with the timestep: 9.14 s at 1 ms, 9.24 s at 0.5 ms, 9.40 s at 0.25 ms. The 5.72 s gait stays at 5.70-5.72 s across those steps.

## Evidence that `legs-noslew-2` is real walking

- **Reproduction:** rerunning each hunt's commands gave the same genome (max difference 0.0) for `legs-noslew`, `legs-noslew-2`, `L-ns`, `L-ns2` and `bl-t3s3-legs`. That held with 2 workers instead of 4.
- **Plain ARIEL world:** the recorded commands replayed by raw `mj_step` in `SimpleFlatWorld` differ by 0.0 in core position. The core crosses 3 m at 5.702 s on 2 ms sampling; the official clock reads 5.72 s on 20 ms sampling.
- **Numerics:** 5.70 s at 1 ms and 0.5 ms; 5.72 s with both Euler and RK4 at 0.25 ms; no MuJoCo warnings.
- **Integrator limit:** Euler and RK4 at 2 ms diverge at about t = 0.016 s on every gait, including the old champion, so this is a model property. `implicitfast` is the default integrator here, so that row tested nothing.
- **Stride geometry:**
  - Measured stride is 0.305 m per cycle, against 2 x 0.39 m x 0.387 rad = 0.302 m.
  - A stance foot travels about 2 cm.
  - Load-weighted slip is 8 % of body speed (old champion 3.6 %).
  - No exploit shows up here.
- **Gait:** tripod contact correlation -0.95, 3.18 feet down, flight 0 %. A contact sheet shows the same (`sheet_h1.png`). Over 60 s it holds 0.556 m/s steadily.
- **Contacts:** no non-foot part touches the floor and no leg touches another leg. Peak total normal force is 56 N (1.5 x weight). Foot penetration is 6.8 mm against 6.3 mm for the old champion. Spawn yaw 20 / 45 deg gives 5.74 / 5.78 s, so friction-cone anisotropy is not being used. Tiny noise gives sd 0.005 s.
- **Command:** a clean square wave, 3.6 zero crossings per second (2f), with no dither.
- **Joint speed:** peaks at 1.97 rad/s (hip) and 2.51 rad/s (knee), below 5.82 rad/s.
- **ARIEL limits:** `MAX_SPEED` is defined at `ariel/parameters/ariel_modules.py:51` and used nowhere else in the package.

## Weak points in the 5.72 s gait

- **The definition of "default motor" decides everything (zero-shot).**
  - ARIEL's stock `Controller` filter (10 Hz, alpha 0.5): 25.48 s, seed 7 16.50 s, `L-ns2` 19.06 s.
  - Project slew 5.82 rad/s: no finish in 30 s, 0.03 m/s.
  - Slew 12 rad/s: 0.087 m/s.
  - If the other team uses the stock `Controller`, this is not a like-for-like comparison.
  - First-order free-air hip rate at 0.75 Hz: direct 1.52 rad/s, stock filter 1.15, slew 0.92. That suggests about 7-8 s under the stock filter on this body (assumption, not searched).
- **Torque:** hip peaks at 3.23 N m (seed 7 3.43, `L-ns2` 3.67), against 1.19 N m for the old champion. It is above ARIEL's listed stall of 1.32 N m for 7 % of the time, and the simulator permits this.
  - Capped at 2.0 N m: no time loss, rules kept.
  - Capped at 1.32 N m: 6.16 s, legs 0.52 cm, lane 2.07 m.
  - So the time does not rely on the spikes, but the rules do.
- **Friction model:**
  - Elliptic cone: 6.00 s, legs -0.40 cm.
  - Elliptic with noslip: 6.28 s, legs -0.34 cm, lane 2.67 m.
  - The old champion stays at 9.02 s in both, with legs 1.33 and -0.09 cm.
  - This is a real dependence on MuJoCo's default friction, though not a collapse.
- **High friction:** at mu 1.25 the body drops under 2 cm. Mu 1.45 gives 1.09 rad of yaw and lane 5.95 m, and mu 2 does not finish in 30 s. Seed 7 slows more smoothly (mu 1.5 6.74 s without spinning, mu 2 14.98 s, with body under 2 cm from mu 1.25). The old champion does 12.5 s at mu 2.
- **Start phase:** phase 0.15-0.3 costs up to 0.3 s and pushes the lane to 1.73-1.91 m. Phase 0.5 is the mirror image, at the same time. Training only ever saw phase 0.

## Corrections to the hunt reports

- Hunt 3's "project change needed" is wrong: `--calibration noslew.json` already works, and the run stores `max_joint_speed` null.
- Hunt 3's untested assumption about `hexapod.replay` holds: it prints 6.0 s.
- Hunt 1's open-loop "lane 1.43 m" needs its 15 s qualifier (first table).
- Hunt 1's hip rate of 1.303 rad/s reads 1.341 in my 3-15 s window, a difference of window only.
- These all re-measure: linoleum 5.32 s, carpet 6.06 s, `L-ns2` at mu 0.6 5.82 s. `L-ns2` on linoleum is 5.60 s with body 1.96 cm (0.7 % of steps over 30 s).

## Not established

- All no-slew lineages branch from `race24-legs-forever`; no from-scratch no-slew search was run.
- Nothing here was tested on `lab` or `race`.
- The stock-filter time is a bound, not a search.
- Any rule's separate cost at the new no-slew speed was not measured by me.
- None of this is a real-robot time. The no-slew gait fits only the ARIEL comparison.

## Decision for you

`PLAN.md` says never to keep a no-slew champion in `runs/` unlabelled. I kept everything in scratch. If you want one in `runs/`, seed 7 is the better pick: 40/40 on rules at fixed phase against 37/40, at the same 5.72 s. The catch is a smaller leg margin (1.81 cm against 5.27 cm), and it keeps the rules less often at random phase (12/40 against 28/40).

```
Report:
Status: COMPLETE (all hunts' fastest results reproduced and audited; about 19 min, 09:25-09:44)
Files modified: none in the project
Files created: scratch only, /private/tmp/claude-501/-Users-user-Desktop-Research-Robotics/ca37bd99-58be-4332-8953-78b779ad7dcf/scratchpad/phase6/sk/ (check.py, gait.py, mc.py, mc0.py, more.py, long.py, ol.py, ol2.py, table_*.json, deep_*.json, deep2.jsonl, sheet_h1.png, runs/sk-legs-noslew, runs/sk-legs-noslew-2, runs/sk-L-ns, runs/sk-L-ns2, runs/sk-bl-t3s3-legs, runs/sk7-legs-noslew, runs/sk7-legs-noslew-2)
Tests: project test suite not run (no code changed); 5 of 5 reproduced genomes identical (difference 0.0); 3 replays PASS on time (t3s3 flagged LEGS TOO CLOSE over 30 s); about 1,700 rollouts of 15 s or more
Issues encountered: two small script bugs fixed; RK4 and Euler at 2 ms diverge on every gait, so they were run at 0.25 ms; race-legs not signalled, still running at the end; at most 4 workers (idle evolve parent processes not counted)
```
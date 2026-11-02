**Yes, in simulation: 5.72 s on `flat` with all rules kept. I am sure of that only if "default motor" means kp = kv = 1 with no command speed limit. I am unsure the other team ran that, and it is not a robot time.**

| Run | Limit | 3 m | Rules at nominal | Rules kept of 40 perturbed runs (fixed / random start phase) |
|---|---|---|---|---|
| `race24-legs-forever` | on | 9.02 s | kept | 35 / 2 |
| `legs-noslew-2` | off | 5.72 s | kept | 37 / 28 |
| same recipe, seed 7 | off | 5.72 s | kept | 40 / 12 |
| open-loop `free2` | off | 5.98 s | broken (body 1.84, legs -0.12 cm) | not run |

Call it level with 5.8 s: perturbed median 5.74 s, or 5.82 s with random phase.

Rule cost, limit on: all rules 8.78 s, no body rule 8.78, no leg rule 8.54, neither 8.52. Limit off: dropping both gained nothing beyond noise (±0.25 s). Lane cost not measured.

**The gap:** our own `max_joint_speed` (5.82 rad/s) limits the target; ARIEL has none. Lifting it took hip rate from 0.86 to 1.30 rad/s, same motor. Also possible: a slippier floor (linoleum 5.32 s) or a finish at the robot's front (old champion 6.32 s). If they use ARIEL's stock `Controller`, this gait takes 25.48 s and the comparison is open. Ask them.

**Start now (14 workers; each ends itself, about 25-40 min, assumption):**
```bash
S=/private/tmp/claude-501/-Users-user-Desktop-Research-Robotics/ca37bd99-58be-4332-8953-78b779ad7dcf/scratchpad/phase6
mkdir -p runs/noslew; cp -R $S/runs/legs-noslew-2 $S/noslew.json runs/noslew/
.venv/bin/python -m hexapod.evolve --name sprint-noslew --out runs/noslew --branch-from runs/noslew/legs-noslew-2 --terrains flat --generations 1500 --seed 1 --workers 4 &
.venv/bin/python -m hexapod.evolve --name hard-noslew --out runs/noslew --branch-from runs/noslew/legs-noslew-2 --terrains flat linoleum carpet --randomize --randomize-samples 4 --validation-samples 12 --generations 200 --seed 2 --workers 6 &
.venv/bin/python -m hexapod.evolve --name fresh-noslew --out runs/noslew --controller neural-legs --cma-diagonal --terrains flat --knee-rotation 45 --upper-leg-bricks 2 --spine-spacer-bricks 2 --min-leg-gap 0.01 --legs-from-start --calibration runs/noslew/noslew.json --generations 1500 --stall-generations 0 --workers 4 &
```
Goals, in order: faster; robust to start phase; from scratch (all lineages so far share one ancestor).

**Code changes:** none needed. Optional: a sharper CPG waveform, about 9 to 6 s (scratch only), safe with a lenient default (assumption).

**Dropped by the skeptic:** t3s3 7.66 s, t4s4/t5s5, `L-ns2`, `Cb1-ns2`, mid-stride 5.80 s, open-loop `rules2`.

## EVIDENCE

All paths are under `/private/tmp/claude-501/-Users-user-Desktop-Research-Robotics/ca37bd99-58be-4332-8953-78b779ad7dcf/scratchpad/phase6/`, written below as `$S`.

**Recipe for 5.72 s (motor unchanged, kp = kv = 1), from the project root**
- `.venv/bin/python -m hexapod.evolve --name legs-noslew --out $S/runs --branch-from runs/race24-legs-forever --terrains flat --calibration $S/noslew.json --generations 45 --sigma0 0.15 --stall-generations 0 --workers 4`
- `.venv/bin/python -m hexapod.evolve --name legs-noslew-2 --out $S/runs --branch-from $S/runs/legs-noslew --terrains flat --generations 110 --sigma0 0.1 --stall-generations 0 --workers 4`
- `.venv/bin/python -m hexapod.replay $S/runs/legs-noslew-2 --terrains flat --race` prints 5.7 s, 55.1 cm/s, body 2.2 cm, legs 5.3 cm, lane 1.29 m.
- Reproduction: rerunning gave the identical genome (difference 0.0). The official clock reads 5.72 s; raw `mj_step` in `SimpleFlatWorld` crosses at 5.702 s.
- Seed 7: `$S/sk/runs/sk7-legs-noslew-2`.

**Why the 5.72 s gait is real walking (`$S/sk/`: `check.py`, `gait.py`, `mc.py`, `mc0.py`, `more.py`, `sheet_h1.png`)**
- Stride is 0.305 m measured against 0.302 m from geometry; load-weighted slip is 8 %.
- Tripod contact correlation is -0.95, and no non-foot contact occurs.
- Time stays at 5.70-5.72 s down to a 0.25 ms timestep.

**Weak points of the 5.72 s gait**
- Hip torque peaks at 3.23 N m, above ARIEL's listed 1.32 N m stall for 7 % of the time. Capped at 1.32 N m: 6.16 s, legs 0.52 cm, lane 2.07 m.
- Elliptic friction cone: 6.00 s, legs -0.40 cm.
- High friction: body under 2 cm from mu 1.25; mu 1.45 gives lane 5.95 m; mu 2 does not finish in 30 s.
- Start phase 0.15-0.3 pushes the lane to 1.73-1.91 m. Training only saw phase 0, which is why `hard-noslew` exists.
- Nothing was tested on `lab` or `race`.

**Rule costs**
- `$S/rs/` holds the runs `L-flat`, `L-nobody`, `L-noleg` and `L-both` (limit on, 80 generations; `L-both` 60).
- Limit off: `L-ns` 6.22 s against `L-ns-both` 6.48 s (60 generations).
- Single-rule costs with the limit off and the lane's cost on this body were not measured.

**Physics of the limit**
- `$S/th.py`: mean hip rate at 0.8 Hz is 0.886 rad/s with the limit and 1.523 without.
- Joints peak at 2.51 rad/s, under 5.82.
- `MAX_SPEED` is defined at `ariel/parameters/ariel_modules.py:51` and used nowhere else in the package.

**Stock `Controller` filter**
- Short emulated search: `$S/cma_stock.json` reached 9.66 s with rules broken. This is not a bound on what the other team can do.

**Why each result was dropped**
- t3s3 7.66 s: legs 0.87 cm over 30 s, 0/40 rules at random phase. Paths: `$S/bl/`, `$S/runs/bl-t3s3-legs`.
- t4s4/t5s5: lane 1.67 / 1.85 m.
- `L-ns2` 6.00 s: body 1.85 cm at friction x1.1.
- `Cb1-ns2` 6.04 s: legs 0.86 cm over 30 s.
- Mid-stride 5.80 s: body 1.9 cm.
- `rules2` 6.06 s: lane 1.68 m at 30 s.
- Hunt 3's claim that a new flag is needed is wrong: `--calibration` already works.

**Checks of the three commands above (1-2 generations, 1 worker each, output in `$S/plan_check/`, logs `a.log`, `b.log`, `c.log`)**
- All three started and saved, with `max_joint_speed` null and rule settings gap 1 cm and clearance 2 cm in `config.json`.
- They ran from a scratch copy with absolute paths, not from `runs/noslew`, so the exact relative paths are untested.
- Speed on 1 worker: `sprint-noslew` and `fresh-noslew` 4 s per generation; `hard-noslew` 54 s for generation 0, 82 s for the whole 1-generation run.
- The durations in the plan scale those by worker count (assumption).
- `hard-noslew`'s first validation already shows legs 0.5-0.9 cm on some `carpet` draws, so it has rule work to do.

**Labelling and safety**
- `PLAN.md` (item 12 and the stop-doing list) forbids a no-slew champion in `runs/` unlabelled, because it cannot transfer and would top every table.
- `runs/noslew/` plus the `-noslew` names satisfy this: `hexapod/report.py` only globs `runs/*/best.json`.
- Your call: the same `PLAN.md` line reads "do not evolve or keep" unlabelled, so starting these is your explicit exception.
- Scratch under `/private/tmp` can vanish, hence the copy step first.
- Never stop these with `pkill -f hexapod.evolve`: that also hits `race-legs`, which is still running (PIDs 8581, 14429 at last check) and was not signalled.
- To read a result: `.venv/bin/python -m hexapod.replay runs/noslew/sprint-noslew --terrains flat --race`.

```
Report:
Status: COMPLETE (plan written; 5.8 s level on flat under the no-limit definition; training runs not started, they are yours to start)
Files modified: none in the project
Files created: scratch only, /private/tmp/claude-501/-Users-user-Desktop-Research-Robotics/ca37bd99-58be-4332-8953-78b779ad7dcf/scratchpad/phase6/plan_check/ and /private/tmp/claude-501/-Users-user-Desktop-Research-Robotics/ca37bd99-58be-4332-8953-78b779ad7dcf/scratchpad/phase6/plan_body.txt
Tests: project suite not run (no code changed); 3 of 3 commands passed a 1-2 generation dry run from a scratch copy
Issues encountered: the other team's setup is unknown (open question); no from-scratch no-limit search yet; no robot relevance
```
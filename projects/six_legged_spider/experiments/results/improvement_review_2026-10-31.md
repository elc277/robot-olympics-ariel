# Improvement review, 31 Oct 2026 (read-only; simulation unless marked)

Paths under the session scratchpad are temporary; the analyses and the skeptic are in the json beside this file.

**Biggest risk:** no gait has ever run on the real robot, and no on-robot code exists. About 30 days and perhaps 4-5 one-hour visits remain (assumption), probably for one race run. Every time below is simulation.

**At the lab, in this order**
1. Run our own script on the Pi; log loop timing, servo rail voltage and which battery. The published library shuts the Pi down under 11.24 V, above a 2S pack [1]. Makes a race possible; sure of the code, not what is flashed.
2. One-leg sine test, then stall torque and speed under load. Stiff CPG: 4.0 s at full torque, 15 of 25 finish at 0.8 N m [2]. Decides which gait to train; largest effect, simulation only.
3. Weigh; stand on six legs, then a tripod. Clearance 3.55 cm at 1.32 N m, 0.67 cm at 0.8 [3]. Avoids a body that cannot hold itself.
4. Build a straight-start guide; film a wall touch. With build errors (size guessed) the 24-brick body stays between the walls on 1-4 of 24 runs [4]. Seconds at stake: unknown.

By e-mail: number of attempts, finish rule.

**On the computer now**
1. Write the bridge: gait export, control loop, simulator dry run (1-2 days). One wrong gyro sign: 7 of 7 no finish on `race-ds-legs` [5]. Without it, no race.
2. Your decision: in new runs, count the body and leg rules and the walls only up to 3 m. The body is low on 17.9 % of race steps but 3.8 % of scored steps [6]. A plain branch may not fix the rules: 0 of 64 sampled gaits kept both.
3. Harden stiff CPGs, 24-brick and short body (no thigh brick), steering on. 3.9 s against 12.9 s for `race-ds-legs` [2]. Maybe 4-6 s with rules kept (assumption, untested). Race fallback.
4. Seed a network from it, small step size. Untrained fit: 3.8-4.0 s [7]. Races only if it walks 3 m on the real course by the last visit.

**Not worth doing:** more soft-servo training (your decision; checkpoints stay), foot switches now, grip cover for speed (0.2 s), start phase, higher frequency cap, more samples per generation (double cost, +15 %), special real-time code, hand-lowering knees (refuted: trades one rule for the other).

**Corrected by the checks:** the short body is not "same time": 1-2 s slower on one servo, and its wall margin varies by gait [4]. The 16.2 s for `race-ds-legs` was partly course luck.

**Cores (18):** today, no code: CPG branches 4 + 4 (a test of today's score), `experiments/race_datasheet_run.sh` 6, 4 free. After the code: seeded network 7, CPGs 3 + 3, no-clock test 3 (stop at 300 generations unless ahead), 2 free.

---

# EVIDENCE

No project file was changed and no training was started. Everything is simulation unless marked as code reading. Results are deterministic. Each median covers only 7-36 courses, so the spread given per gait below is the noise to compare against.

Beyond the analyses, I reran two rollout jobs:
- The skeptic's placement job had died without results, so I reran it (1044 rollouts, 3 min, 4 processes).
- I added a same-servo body test (432 rollouts).

## [1] On-robot path (code reading; nothing timed on hardware)

**Missing code:** there is no exporter, control loop, PCA9685 or IMU code in the repo.

**github.com/ci-group/robohat, main branch** (read by the real-robot analyst, confirmed by the skeptic in `/private/tmp/claude-501/-Users-user-Desktop-Research-Robotics/ca37bd99-58be-4332-8953-78b779ad7dcf/scratchpad/phase4/skeptic/gh`):
- `drivers/PCA9685.py`: `i2c_write_bytes` sits inside the 16-channel loop, 576 bytes per update, which is 51.8 ms at 100 kHz or 13.0 ms at 400 kHz by arithmetic.
- `RobohatConfig.py:159`: 100 kHz. `setup_files/config.txt`: 400 kHz.
- `ServoBoard.py:220-222`: one angle outside 0-180 drops the whole list.
- `LSM6DS33.py:358-360`: no sign handling.
- `PowerManagement.py:228-237` and `367`: `sudo shutdown -h now` under 11.24 V.
- `ServoDriver.py`: direct mode only stores angles, and a background thread keeps resending them.

**Battery:** the photographed packs are 2S, 4S and 1S (`experiments/real_course.md`). If the shutdown path is active, a 2S pack starts under the threshold (assumption; an unread startup counter sits at line 62).

**Weakened by the skeptic:** "timed mode stops every gait" holds for the default of 1 degree per pass only (`ServoDriver.py:121` `set_update_value`). Direct mode is still the advice.

**Runtime test:** a 60-line numpy runtime matches `ModularNeuralController` exactly over 750 ticks, 21-22 us per tick on this Mac, in `/private/tmp/claude-501/-Users-user-Desktop-Research-Robotics/ca37bd99-58be-4332-8953-78b779ad7dcf/scratchpad/phase4/rp_e8_export.py`. A Pi 5-10 times slower stays under 2 % of the tick (assumption).

**Changed since `PLAN.md` item 8:** it was blocked on an unknown board, and the library is now readable. Its "10 % per fault" figure is replaced: jitter, 5 % dropped ticks and 10-60 ms delay are within noise, while 10 Hz costs about 5 s on the network (`/private/tmp/claude-501/-Users-user-Desktop-Research-Robotics/ca37bd99-58be-4332-8953-78b779ad7dcf/scratchpad/phase4/e2_loop_faults.py`).

**Visit plan:** dates and order are in the real-robot analysis, lever 8. No lab schedule is on record.

## [2] Servo and which gait

**Zero-shot, 25 courses** (`/private/tmp/claude-501/-Users-user-Desktop-Research-Robotics/ca37bd99-58be-4332-8953-78b779ad7dcf/scratchpad/phase4/sweep.jsonl`, `/private/tmp/claude-501/-Users-user-Desktop-Research-Robotics/ca37bd99-58be-4332-8953-78b779ad7dcf/scratchpad/phase4/sweep2.jsonl`):

| gait | base | 0.8 N m | speed 3.5 rad/s |
|---|---|---|---|
| CPG `speed-geared-knee45-thigh2-spine2` | 3.96 s, 25/25 | 15/25 finish | 13/25 finish |
| `race-legs` (soft) | 12.3 s, 25/25 | 5/25 | 18/25 |
| `race-ds-legs-forever` | 13.1 s, 25/25 | 0/25 | 20/25 |

0.8 N m and 3.5 rad/s together give 0/13 for the CPG.

**`race-ds-legs-forever` median time:** 16.24 s on the 12 seed-2029 courses, 12.03 s on 24 fresh ones, 12.87 s pooled over 36 (bootstrap of the 12: 13.04-17.76 s). Source: `/private/tmp/claude-501/-Users-user-Desktop-Research-Robotics/ca37bd99-58be-4332-8953-78b779ad7dcf/scratchpad/phase4/walls`.

**Skeptic's physics job (13 courses, seed 5077)**, `/private/tmp/claude-501/-Users-user-Desktop-Research-Robotics/ca37bd99-58be-4332-8953-78b779ad7dcf/scratchpad/phase4/skeptic/x1.out`. This settles the skeptic's open "could not check": the claim holds in narrowed form. What matters is gearbox load, torque and speed, not solver settings.

| change | short body (`speed-datasheet-knee45-spine1`) | 24-brick (`speed-geared-knee45-thigh2-spine2`) | `race-ds-legs-forever` |
|---|---|---|---|
| base | 3.86 s | 3.88 s | 14.68 s |
| kp x0.5 to x8 | 3.92-4.16 | 3.82-4.00 | 13.82-17.16 |
| kv 0.1 / 0.5 | 3.78 / 4.34 | 4.24 / 3.88 | 14.68 / 14.28 |
| elliptic cone | 4.02 | 3.84 | 20.60 |
| timestep 1 ms | 3.84 | 3.90 | 19.18 |
| contact softness x0.5 / x2 | 3.90 / 3.96 | 4.02 / 3.84 | 15.60 / 14.20 |
| armature 0.01 (friction 0.1) | 6.38 | 4.14 | not run |
| armature 0.02 | 9.10 | 5.28, 3 no finish | not run |
| armature 0.04 | 10/13 no finish | 8/13 no finish | not run |
| friction 0.3 | 7.10 | 5.58 | not run |
| pessimistic mix | 8.62, 5 no finish | 7.96, 1 no finish | 13/13 no finish |

- The pessimistic mix is geared servo, 1.1 N m, 5 rad/s, +0.3 kg, 20 ms delay.
- The armature in `experiments/geared_servo.json` (0.005) is itself a guess, so the one-leg test should bound it.
- `race-ds-legs-forever` moves up to 6 s on numerical settings alone, which is another reason not to rely on it.

**Rule counts depend on the model while times do not:** the short body's leg-rule courses range 0-12 of 13 across kv settings (`/private/tmp/claude-501/-Users-user-Desktop-Research-Robotics/ca37bd99-58be-4332-8953-78b779ad7dcf/scratchpad/phase4/skeptic/x1.out`). Sim rule breaches are therefore a rough guide only.

**One-leg test predictions** (`/private/tmp/claude-501/-Users-user-Desktop-Research-Robotics/ca37bd99-58be-4332-8953-78b779ad7dcf/scratchpad/phase4/e4_bench.py`):
- Hip gain at 0.8 Hz: soft 0.21, stiff 1.03.
- Knee step to 63 %: soft 1.08 s, stiff 0.14-0.20 s.

**Transfer between servos (real-robot, 7 courses):** `race-ds-legs` finishes 7/7 on datasheet and 1/7 with a gearbox added (`/private/tmp/claude-501/-Users-user-Desktop-Research-Robotics/ca37bd99-58be-4332-8953-78b779ad7dcf/scratchpad/phase4/e1_transfer.py`).

**Rail voltage, 7.2 V vs 6 V:** -0.54 s on the CPG, -0.80 s on `race-legs`, -3.44 s on `race-ds-legs` (25 courses, physical-levers). Estimated peak current is about 17 A (assumption). Regulator rating is unknown.

## [3] Standing

Source: `/private/tmp/claude-501/-Users-user-Desktop-Research-Robotics/ca37bd99-58be-4332-8953-78b779ad7dcf/scratchpad/phase4/rp_e7_tripod.py`.
- Tripod at knee -0.9, 3.76 kg: mean knee torque equals the stall limit at every limit tested up to 1.47 N m.
- Clearance: 3.55 / 1.78 / 0.67 cm at 1.32 / 1.0 / 0.8 N m.
- At +0.5 kg: 3.33 / 1.13 / 0.61 cm.

## [4] Walls and bodies

**Build-error test.** The robot starts on the mat, with nominal plus 5 courses x 4 robot draws, which gives 24 runs per row. "Inside" means every robot corner stays within +-0.75 m in the world frame, up to the real course end (core y = 2.6 m) and up to core 3 m. The error sizes are my assumptions.
- Mild: 2 deg, 2 cm, trim sd 2 deg, torque sd 5 %.
- Real: 4 deg, 4 cm, trim sd 4 deg, torque sd 10 %.

Rerun `/private/tmp/claude-501/-Users-user-Desktop-Research-Robotics/ca37bd99-58be-4332-8953-78b779ad7dcf/scratchpad/phase4/skeptic/x2_rerun.out` (each gait on its own servo):

| gait | no errors (of 6) | mild | real | real, steering 2 | median time, real |
|---|---|---|---|---|---|
| `speed-datasheet-knee45-spine1` | 5 / 5 | 23 / 21 | 22 / 16 | 23 / 20 | 3.95 s |
| `speed-geared-knee45-thigh2-spine2` | 3 / 2 | 7 / 4 | 1 / 1 | 4 / 4 | 3.86 s |
| `race-ds-legs-forever` | 4 / 4 | 10 / 9 | 3 / 1 | n/a | 14.34 s |
| `race-legs` | 5 / 3 | 15 / 11 | 5 / 2 | n/a | 13.53 s |

Each cell is inside to 2.6 m / inside to 3 m.

**Same servo (geared), new test** `/private/tmp/claude-501/-Users-user-Desktop-Research-Robotics/ca37bd99-58be-4332-8953-78b779ad7dcf/scratchpad/phase4/skeptic/x5.out`, script `/private/tmp/claude-501/-Users-user-Desktop-Research-Robotics/ca37bd99-58be-4332-8953-78b779ad7dcf/scratchpad/phase4/skeptic/x5_bodies.py`:

| body | time none / real | inside to 2.6 m, mild / real | with steering 2, mild / real |
|---|---|---|---|
| 0 thigh, 1 spacer (`speed-geared-knee45-spine1`) | 4.90 / 5.88 s | 14 / 9 | 24 / 13 |
| 1 thigh, 1 spacer (`speed-geared-knee45-thigh1-spine1`) | 3.83 / 3.82 s | 11 / 6 | 17 / 7 |
| 1 thigh, 1 spacer, 90 deg knee (`speed-geared-thigh1-spine1`) | 4.84 / 4.89 s | 7 / 0 | 10 / 8 |
| 2 thigh, 2 spacers (`speed-geared-knee45-thigh2-spine2`) | 3.77 / 3.86 s | 7 / 1 | 5 / 4 |

**What this means:**
- Narrower helps but does not solve it. Two short-body gaits on different servos differ by 22 vs 9 of 24. Steering helps the short body most. One seed per body, none hardened.
- Same-servo times (`/private/tmp/claude-501/-Users-user-Desktop-Research-Robotics/ca37bd99-58be-4332-8953-78b779ad7dcf/scratchpad/phase4/skeptic/x1.out`):
  - Datasheet: short 3.86 s, 24-brick 3.26 s (inside to 3 m on 12 vs 0 of 13).
  - Geared: short 5.00-5.50 s, 24-brick 3.88 s (11-13 vs 4 of 13).
  - Geared at 1.0 N m: short 6.96-7.28 s, 24-brick 6.14 s.
- So "same time" is refuted, and "6-7 s faster on a weak servo" (stiff-servo) mixed servo models. Time at weak torque does not favour the short body; finishes under weak torque were not settled here.
- Physical-levers' T0.8 finishes favour smaller bodies (11 / 9 / 6 / 5 of 13), with the same one-seed caveat.
- Untested idea (assumption): draw start angle and trim per rollout in training, plus a lane score. Today's training has neither.

**Lane rule ranking:** objective-walls ranked an opt-in lane rule first for the datasheet line, and that part is downgraded. Its 9/36 vs 29-32/36 was not reproduced by the skeptic and assumes a perfect robot. With build errors the soft lines fall too (`race-legs` 2-5 of 24). The rule now sits inside the score decision [6] and its price is unmeasured.

**Wall contact in simulation:** two scratch wall boxes change median time by 0.00-0.09 s, range -7.62 to +3.42 s per course. The simulation cannot price this, which contradicts your "very problematic", hence the filmed test.

**Lane reporting (cheap, measured):** 30 s lane vs lane at 3 m on the 12 courses, count over 1.5 m:
- `race-legs`: 8 vs 2.
- `lab-legs-forever`: 5 vs 1.
- `race-ds-legs-forever`: 11 vs 10.

CLAUDE.md's "lane > 1.5 m on 8" overstates the race problem for perfect robots. About 15 lines in `hexapod/replay.py` and `experiments/heldout.py`.

**Arithmetic only:** 4 deg over 3 m is 21 cm, against 15 cm of margin at rest on the 24-brick body (`/private/tmp/claude-501/-Users-user-Desktop-Research-Robotics/ca37bd99-58be-4332-8953-78b779ad7dcf/scratchpad/phase4/mass.py`: width 1.20 m vs 0.80 m short).

**Leg collisions** (`/private/tmp/claude-501/-Users-user-Desktop-Research-Robotics/ca37bd99-58be-4332-8953-78b779ad7dcf/scratchpad/phase4/skeptic/x4_contacts.py`, 6 courses):
- 24-brick: same-side legs hit on 6 of 6 courses, peak 18.6 N median.
- Short body: none.

## [5] IMU and loop faults

On `race-ds-legs` under datasheet, baseline 16.4 s, 0/7 no finish (`/private/tmp/claude-501/-Users-user-Desktop-Research-Robotics/ca37bd99-58be-4332-8953-78b779ad7dcf/scratchpad/phase4/e2_loop_faults.py`):
- Gyro sign flipped: 7/7 no finish.
- Tilt sign flipped: 6/7.
- IMU zero: 6/7.
- Repeats of harmless faults span 13-17 s on this gait.

`race-legs` is far less sensitive: IMU zero gives 1/7 and 13.8 s.

## [6] Score

Source: `/private/tmp/claude-501/-Users-user-Desktop-Research-Robotics/ca37bd99-58be-4332-8953-78b779ad7dcf/scratchpad/phase4/skeptic/x3.out`.

**Short body, fitness vs knee offset:** knee 0 scores 12.20 (low on 13/13 courses); -0.4 scores 9.62 (low on 1/13). Today's score pays for speed over rules.

**Dilution:** low on 17.9 % of race steps vs 3.8 % of the 15 s window (short body); 28.3 % vs 12 % (24-brick).

**One generation-style sample,** 32 genomes per gait: 0 of 64 kept both rules on any of 5 courses. Spearman of fitness with forward distance: 0.86 and 0.94. One generation only, so this does not prove search cannot do it.

**Limit on objective-walls:** distance ranks time well (-0.90 to -0.97), but only for gaits near 25 cm/s. At about 1 m/s the race is about 22 % of scored distance. The correlation was not re-run for fast gaits.

**Refuted:** knee offset as a cheap fix.
- Short body: the leg gap goes from +0.79 to -0.53 cm.
- 24-brick: 7-10 of 13 no finish at -0.4 / -0.5.

**Needs your word:** CLAUDE.md says fitness gains no term. New fields must default to off so old runs stay bit-identical.

**Separate question for you:** whether one brief breach should cost about 2 s of race time (fixed 0.5 m penalty; ranks full fitness vs time at -0.25 / -0.90 / -0.36 against -0.97 / -0.90 / -0.92 for distance, walls cohort scripts).

## [7] Network from the CPG

**Fits:**
- `/private/tmp/claude-501/-Users-user-Desktop-Research-Robotics/ca37bd99-58be-4332-8953-78b779ad7dcf/scratchpad/phase4/clone.py` and `/private/tmp/claude-501/-Users-user-Desktop-Research-Robotics/ca37bd99-58be-4332-8953-78b779ad7dcf/scratchpad/phase4/e4_clone.py`: 3.8-4.0 s, no no-finish, 13 courses.
- `/private/tmp/claude-501/-Users-user-Desktop-Research-Robotics/ca37bd99-58be-4332-8953-78b779ad7dcf/scratchpad/phase4/search/seed2.json`: 4.3 s, 2 of 12 not done.

Use the first. Both inherit the rule breaches, so the order is score decision, CPG hardening, then clone.

**Step size** (`/private/tmp/claude-501/-Users-user-Desktop-Research-Robotics/ca37bd99-58be-4332-8953-78b779ad7dcf/scratchpad/phase4/e7_sigma.py`), median fitness at sigma 0 / 0.02 / 0.05 / 0.1:
- Short clone: 11.20 / 11.27 / 8.73 / 2.66.
- 24-brick clone: 9.55 / 8.34 / 2.79 / 1.25.

Start at 0.02. Search-setup's 0.05-0.1 is contradicted by these samples. CMA-ES's own scales may differ, so test first.

**Code needed:** a seed-run writer, or a `--start-genome` flag (`hexapod/evolve.py:1319` already takes `start_genome`), 1-2 h. The fit uses Adam or least squares, which is a seed rather than the search. Your call against the "learning stays evolutionary" rule.

**Still a clocked network.** No no-clock result is near it: a hand-built no-clock genome keeps a tripod but scores about 0 (`/private/tmp/claude-501/-Users-user-Desktop-Research-Robotics/ca37bd99-58be-4332-8953-78b779ad7dcf/scratchpad/phase4/search/noclock.py`). That is why it gets a gated research slot only.

## Core allocation detail

**Today:**
- Branch `runs/speed-datasheet-knee45-spine1` (4 workers) and `runs/speed-geared-knee45-thigh2-spine2` (4 workers) onto `race` with the bands of `experiments/race_datasheet_run.sh`, for 100-150 generations. Whether `--branch-from` accepts these runs has not been tried (assumption: yes).
- These are a test of today's score, not expected to finish the job.
- `experiments/race_datasheet_run.sh` (6 workers) only as the comparison until the seeded run exists. Stiff-servo and physical-levers oppose continuing it; search-setup measured the best recent gain (+1.875 in 100 generations, 0.51 per core-hour vs 0.00-0.08 on soft lines).

**Soft-servo runs:** do not run `experiments/lab_runs.sh` or `experiments/race_branch_run.sh`. The evidence is executed hip swing of about 28 % of commanded on soft vs 87-90 % on datasheet (`/private/tmp/claude-501/-Users-user-Desktop-Research-Robotics/ca37bd99-58be-4332-8953-78b779ad7dcf/scratchpad/phase4/search/sensors.py`), and `lab-legs-forever` stalled since generation 781 of 1208 (skeptic read `history.csv`; the 0.007 vs 0.34 noise split is not independently rerun). This rests on the real servo being nearer datasheet (assumption), so the one-leg test can reverse it.

**Compute:** about 23 s per generation at 6 workers under the old load; about 8 s at 7 workers unloaded (assumption, untimed).

## Levers checked that did not matter

Source is physical-levers unless noted.
- **Start phase:** within noise.
- **Mat start position:** within noise.
- **Battery weight:** +0.11 kg gives +0.04-0.06 s.
- **Command delay:** 30 ms gives -0.28 to +0.04 s.
- **Turf height 6-16 mm:** CPG 0-0.04 s except one 14 mm course at +14.3 s. Measure it, but after the servo.
- **Grip x1.5:** CPG -0.22 s, `race-ds-legs` +5.80 s, `race-legs` +0.30 s.
- **Frequency x1.15 / x1.3:** 3.9-4.7 s, no gain (stiff-servo).
- **More samples:** +0.30 to +0.34 selection gain for double cost; hopeless on `lab-legs-forever` (search-setup).
- **Low-pass or hip scaling to rescue soft gaits:** legs still -1.3 to -2.5 cm (`/private/tmp/claude-501/-Users-user-Desktop-Research-Robotics/ca37bd99-58be-4332-8953-78b779ad7dcf/scratchpad/phase4/rp_e10.py`).
- **Foot switches:** assumed real-world values cut `lab-contact-forever` from +1.14 to +0.29 (`/private/tmp/claude-501/-Users-user-Desktop-Research-Robotics/ca37bd99-58be-4332-8953-78b779ad7dcf/scratchpad/phase4/search/last.py`).
- **Mass at full torque:** small (0.1-0.3 s), large at 1.0 N m (+0.5 kg: 12.2 s, 7/13).

## Not determined

- Anything real: torque, speed, gearbox, rail, masses, friction, and how a roughly 1 m/s gait treats hollow printed bricks. Peak foot force in sim is 48-73 N median.
- Whether any search keeps speed while meeting the rules. No search ran.
- Attempts and finish rule (`PLAN.md:709` says one run, `experiments/user_decisions.md` notes this is not a user entry). With one run the bad tail matters more than the median (assumption), so rank final candidates by worst courses.
- Size of real build errors; my bands are guesses.
- Number of lab visits, and whether a robot is assembled or shared.

```
Report:
Status: COMPLETE
Files modified: none in the project
Files created: /private/tmp/claude-501/-Users-user-Desktop-Research-Robotics/ca37bd99-58be-4332-8953-78b779ad7dcf/scratchpad/phase4/skeptic/x5_bodies.py, /private/tmp/claude-501/-Users-user-Desktop-Research-Robotics/ca37bd99-58be-4332-8953-78b779ad7dcf/scratchpad/phase4/skeptic/x5.out, /private/tmp/claude-501/-Users-user-Desktop-Research-Robotics/ca37bd99-58be-4332-8953-78b779ad7dcf/scratchpad/phase4/skeptic/x5.json, /private/tmp/claude-501/-Users-user-Desktop-Research-Robotics/ca37bd99-58be-4332-8953-78b779ad7dcf/scratchpad/phase4/skeptic/x2_rerun.out, /private/tmp/claude-501/-Users-user-Desktop-Research-Robotics/ca37bd99-58be-4332-8953-78b779ad7dcf/scratchpad/phase4/skeptic/x2.json, /private/tmp/claude-501/-Users-user-Desktop-Research-Robotics/ca37bd99-58be-4332-8953-78b779ad7dcf/scratchpad/phase4/short.txt
Tests: test suite not run; 1476 rollouts by me, no training
Issues encountered: the skeptic's placement job had died without results, rerun and read; its physics job completed and was read; all results are simulation
```

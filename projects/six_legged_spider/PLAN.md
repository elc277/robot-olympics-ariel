# Improvement plan (16 Oct 2026, updated 17 Oct with the user's answers)

What could make the spider faster on the real course, within the rules, and
the write-up solid; and in which order. Based on a review of the code and
every run on 16 Oct: six reviewers (race speed, sim-to-real, search
efficiency, rules and robustness, controller architecture, methodology), a
critic for what they missed, one or two sceptics per recommendation who
tried to refute it with their own measurements, and one synthesis. 45
recommendations: 28 confirmed, 10 contested, 7 refuted. The full result is
in `experiments/results/improvement_review_2026-10-16.json`; the scripts
and numbers behind every claim are in `experiments/review_2026-10-16/`.

Fitness is roughly metres walked in 15 s minus penalties. Race times are
time to 3 m on flat / linoleum / carpet / rugged carpet. "Soft servo" is
ARIEL's default motor model (kp = kv = 1); "geared", "datasheet" and "weak"
are assumed stiff-servo models (`experiments/geared_servo.json`,
`datasheet_servo.json`; weak = 0.8 N m stall, 3.5 rad/s). Every number
under a stiff model is a **model assumption** until the servo is measured.

## 1. What the review found

### 1.1 The big one: every gait is tuned to a motor we have not measured

- Under ARIEL's default servo the joints execute only 13-29% of the
  commanded hip swing, 0.26-0.42 s late (a 1 rad step reaches 63% after
  about 1 s; a 0.8 Hz sine comes through at gain 0.20). Walking speed is
  set by that motor: speed ~ leg length x commanded amplitude / (pi x 1 s),
  independent of frequency. That is why every CPG champion has its hip
  amplitude genes pinned at the 1.3 rad cap, and why the networks (which
  command +-90 deg with a square-ish waveform) are faster on the race body.
- Under the stiff models a gait re-evolved from scratch does 3 m in
  3.2 s (3.4 s with all race rules, legs >= 2 cm, body >= 5 cm). But none of
  our champions transfers: under geared/datasheet their legs collide (-1.6 to
  -2.7 cm), under the weak servo they all fail to finish. Gaits do not
  transfer between servo models in either direction.
- What matters in the real motor, by sensitivity of the stiff gait: stall
  torque (1.32 -> 1.0 / 0.8 N m: 3.2 -> 4.5 / 6.1 s) and speed under load
  (5.8 -> 4.5 / 3.5 rad/s: 5.3 / 8.1 s; both low: 10 s). Gains, delay
  (<= 60 ms), gearbox inertia and friction each move it < 0.4 s. Mass is
  first-order for the soft-servo gait (+0.45 / +1.0 / +1.8 s per
  0.3 / 0.6 / 1.0 kg of unmodelled payload; the hinge mass may be
  double-counted: 0.12 kg in the model vs 0.06 nominal).
- So the real 3 m time is anywhere between 3 s and more than 10 s, decided
  by two numbers nobody has measured. The calibration machinery
  (`--calibration`, `calibration.example.json`, range checks) is complete;
  only the numbers are missing.

### 1.2 Speed in simulation: where the time goes

- Steady speed decides the race: 3 m time = 3 m / steady speed + a start
  deficit of 0.3-0.9 s. `fast-l-robust` walks 0.27-0.30 m/s. Lateral drift
  and yaw are a non-issue for 3 m (CPG within 4 cm and 1.5 deg at the
  line; un-steered networks within 2-9 cm). A time-to-3 m objective,
  30 s training, soft start and a race-shaped selection gate would each
  gain < 0.5 s or nothing (refuted or dropped).
- Free win: start the CPG's clock a quarter cycle in (phase 0.25).
  `fast-l-robust` goes from 11.26 / 10.20 / 10.84 / 11.52 s to
  10.96 / 10.00 / 10.58 / 11.36 s, the smallest leg gap grows from 2.0-2.7
  to 3.2-4.9 cm, and its only held-out rule breaks (body scrapes on rugged
  in 4 of 12) disappear. Won in 47 of 48 perturbed scenarios. Under stiff
  models the phase barely matters, so re-sweep it on the robot.
- The 26-brick body (2 thigh bricks + 3 spine spacers) has the same
  1.20 m width as `fast-l` (spacers add length, not width), and its legs
  are 4-6 cm apart instead of 2 cm; the race-body networks transfer to it
  zero-shot at a cost of 0.06-0.26 s with legs >= 7 cm. Whether "24 bricks"
  is a parts limit or only the lane rule is a question for you.
- What does not help: raising the 2.0 Hz frequency cap (refuted: the bound
  is the physical optimum under stiff servos), gripping feet (3-5 s slower
  or DNF under the soft servo, ~0.1 s under stiff), slippery feet (0.2-0.8 s
  faster only under the soft servo, reversed under stiff), a 16-servo
  double hip (contested: +1.6-1.9 s under the soft servo, zero under
  stiff; only worth it if the real motor is slow but not torque-limited).

### 1.3 The race-body networks are not race-ready (a correction)

- Nominally no champion breaks a rule before its 3 m crossing, and the
  earlier "legs touch after 15 s" statement was marginal: the closest gap
  in a 30 s race is 0.97 cm at 26.5 s on flat and 0.24 cm on rugged, never
  an actual touch.
- The real problem is perturbation: in the held-out set `race24-legs-forever`
  breaks the leg rule before 3 m in 35 of 36 rollouts, the legs actually
  touch in 30 of 36 (min -0.63 cm), the body is under 2 cm in 17-19 of 36.
  `fast-l-robust`: 0 touches in 36. Under the training perturbation ranges
  the unhardened network (4.05 +- 0.45) and the hardened CPG (4.09 +- 0.23)
  tie; the headline "5.23 vs 4.42" is not like-for-like. No race-body
  network has ever been hardened (`--randomize`); the branch + `--randomize`
  path works for them (smoke-tested).
- The network keeps its speed under perturbation (held-out medians
  8.6 / 9.3 / 9.7 s vs the CPG's 10.6 / 11.2 / 12.1 s) and holds heading
  without steering (|lateral| 5 cm, yaw <= 3.8 deg over 30 s).

### 1.4 Compute was not spent well

- The rugged floor is one fixed bump layout (seed 0). At small step sizes
  its response is chaotic (fitness std 0.1-0.3 across a population whose
  genes differ by < 0.01) while the other floors barely discriminate, so
  every long run ends as a lottery on one layout. Scored on unseen
  layouts, `race24-cpg` drops 4.19 -> 2.90 +- 0.33 on rugged and
  `race24-legs-forever` 5.07 -> 3.87 +- 0.23; `fast-l-robust` (hardened with
  random layouts) only 3.91 -> 3.76. The drop is penalties, not speed
  (unseen 3 m times within 0.1-0.4 s).
- On unseen layouts `race24-legs-forever` stopped improving at generation
  ~500; the remaining 2,500 generations (240k rollouts) bought nothing.
  All 9 stall branches scored below their parent (a 0.1 step on 179 genes
  drops the first generation by 0.7-1.3 m and takes 280-490 generations to
  recover).
- NEAT needs ~6x the rollouts of CMA-ES for a worse gait; tuned PPO took
  off in 1 of 3 runs and has been flat since. Neither deserves more
  compute.
- CMA-ES itself is fine (common random numbers, validation set, exact
  resume, diagonal CMA-ES for the networks, popsize 24). Running several
  jobs at once made each ~3x slower; one 16-worker run at a time is right.
  ARIEL's databases are 5.4 of 5.6 GB in `runs/` (+0.75 GB/day while
  networks train); disk is not a constraint (1 TB free).

### 1.5 The write-up has holes

- `METHODOLOGY.md` has nothing on the race-body runs, NEAT or PPO; finding
  18 ("the network only matches the CPG") is outdated; `heldout.txt`
  predates the rows the text quotes; several claims rest on one seed
  (seed-to-seed spread 0.1-0.2 fitness, up to 0.4-1.0 for the less
  converged runs).
- The "13 s" comparison is convention-sensitive: `fast-l-robust` on flat is
  11.3 s timed at the core centre, 10.2 s without the project's command
  slew limit (stock ARIEL), 11.6 s tail-to-tail, 12.7 s tail-from-core,
  14.8 s strict whole-robot, 10.7 s from a standing start. The text says
  both "also in ARIEL" and "unknown" about the other group.
- PPO/NEAT are compared at unequal budgets (PPO 50.8k rollouts vs CMA-ES
  257k); at 21.6k rollouts the one taken-off PPO seed equals CMA-ES.

### 1.6 Already fine: do not redo

Steering gain 2 (gain 1 as good, 4 slightly worse); the fitness function
and the 15 s horizon (rank correlation 0.94-0.995 with the 3 m time); the
per-leg network family and the 16 -> 24-brick transfer; the servo model's
structure (PD + torque-speed line + gearbox + delay + payload); the
calibration file format; CMA-ES settings; reproducibility (pinned ARIEL,
seeds, exact resume, 427 tests); `fast-l-robust` is race-ready as it is
(0 of 36 touches, lane kept, yaw <= 2.6 deg); per-floor specialist gaits
(a linoleum-only branch is 0.04 s faster there and slower elsewhere).

## 2. The plan

Order: your decisions (phase 0) -> an idle-machine week of code prep, sim
runs and write-up (1) -> one lab measurement session (2) -> the final gait
under the measured servo (3) -> robot sessions with gates (4) -> write-up
(5). Items are numbered by priority in section 3.

### Phase 0: decisions (done 17 Oct, see section 5)

The answers changed the plan in four ways: (1) the real course is one 3 m
run over three ~1 m sections of different friction, possibly with a uniform
ramp of <= 15 deg, and no bumpy ground, so the training objective moves from
"mean over four floors" to a composite course and `rugged_carpet` leaves the
training set (new item 0); (2) the start pose is ours to choose, so the
robot starts standing in the gait's own posture (new item 15; ~0.5 s); (3)
the 26-brick body is allowed (item 7 goes ahead); (4) the lab visit may be
next week, so the measurement checklist comes first and the servo rehearsal
stays small. The grade is mainly the race result: whatever is fastest and
reliable on the real robot races; if that is the hardened network, so much
the better for the professor.

### Phase 1: before and around the first lab visit (about a week; one 16-worker run at a time)

1. Lab checklist (item 1 as a one-page list for a one-hour visit, ordered
   by value per minute, with a "bring" list: phone for slow-motion video of
   a 60 deg step, kitchen or luggage scale and a lever for torque, tape
   measure, pad samples): identify and photograph everything (servo label,
   board, IMU, kit), try to borrow a servo, servo step and stall test,
   masses, floor tilt tests, course and ramp, organisers' questions.
   Hours. First, since the lab may be next week.
2. Item 0: the course model (three friction sections in one run, optional
   ramp, randomised order/frictions/ramp, validation set, held-out on random
   courses); zero-shot check of the current champions on it. ~1-2 days.
   DONE 29 Oct (see item 0's status).
3. Item 2: code prep for stiff-servo runs (speed/sag randomisation,
   datasheet file fix, transfer matrix; the rugged runway fix is moot once
   `rugged_carpet` leaves the training set, keep it only for old runs).
   ~1 day.
4. Item 15: standing start in the simulator (`--start-pose`), re-time the
   champions. Hours.
5. Item 6: `--start-phase` for replay/report (now mostly a sim convenience;
   with a standing start the robot is simply placed in that posture).
6. Item 4: harden `race24-legs-forever` on the course model with
   `--randomize` (2 seeds + control, ~1-2 h each); item 7: the 26-brick
   branches (~1 h); both scored on the course held-out set.
7. Item 5: CPG vs network under the geared and geared-slow models, on the
   course model (8 x 300 generations, ~3 h); pre-registered decision rule.
8. Item 3, rehearsal half: three stiff anchors on the course model with a
   0 deg-knee variant each in case the +-45 deg mount is impossible
   (~4-6 h); gates G0-G3 written.
9. Item 8, Python half: `hexapod/export.py` + test, the on-robot contract
   (Raspberry Pi: measure loop jitter at 50 Hz under Linux, use a
   hardware-timer or a real-time scheduling class), gyro paragraph. Hours.
10. Item 9: METHODOLOGY (race24/NEAT/PPO sections, budget-matched curve,
    13 s convention table, course and start-pose rules, regenerated
    artefacts). 1-1.5 days.
11. Items 10 and 11 (seeds/baselines; ramp and friction sensitivity rows)
    when nothing else is queued; item 13 pre-check (minutes); item 12 only
    on request. Operations: `runs` -> `runs.nosync` + symlink, delete or
    prune finished runs' databases, kill the orphan workers (all approved).

Exit: the checklist is in the user's hands before the lab visit; the course
model exists with tests and the champions' course times are known; the
stiff-servo code is in; a hardened course-model network either passes the
held-out criteria or is written up as faster-but-not-hardened; the
controller-under-stiff-servos table exists; METHODOLOGY has the missing
sections.

### Phase 2: lab measurement session (one session + an hour at the computer)

- Item 1 on an assembled hinge at race-battery voltage: stall torque, speed
  under 0.49 and 0.98 N m, 60 deg step time, back-drive torque, command
  delay, voltage sag with 6 servos stalled; weigh a hinge module, a brick
  and the core with battery and board.
- Tilt/drag friction tests with the foot brick corner-down on all three
  floors, plus 2-3 pad candidates; ask whether pads are allowed.
- Bench direction test for the servo signs; servo bus update rate; gyro
  drift at rest (60 s log).
- Photograph and measure the course: the three surfaces, the ramp (angle,
  height, where), the walls; confirm the timing point and time cap with
  the organisers.
- Same day: `hexapod.report --race --calibration calibration.json` on the
  three anchors, `fast-l-robust` and `race24-cpg`; the model-structure check
  (real step/sine vs the simulated one, within 20%); the decision rule:
  stall >= 1.2 N m, speed >= 5.2 rad/s and a proportional band <= 15 deg
  -> branch from the geared anchor, otherwise evolve from scratch.

Exit: `calibration.json` loads, every value recorded with the battery
voltage, nearest anchor known.

### Phase 3: the final gait under the measured servo (1-2 days of compute, a day of analysis)

- Item 3: 4-8 seeds x 250-300 generations under `calibration.json` on the
  course model with the race rules (2 cm legs, 3 cm body, steering 2, legs
  from t = 0, standing start),
  plus a branch of the nearest anchor; pick the top 2-3 on the validation
  set; harden with `--randomize` plus the measured speed/sag band; held-out
  test; transfer matrix at stall and speed x0.75 / x1.25 and the sag corner;
  lane strip; phase re-pick.
- If item 5 showed the network winning under the stiff models too: the
  same protocol with `--controller neural-legs --cma-diagonal` and item 4's
  hardening; otherwise the CPG is the race controller.
- Conditional: item 13 (double hip) only if the servo is slow and not
  torque-limited; foot pads only if the best pad is >= 0.3 s faster on the
  slowest floor with the rules intact; item 11's contact-softness rows; a
  relief-randomised branch only if the real course is >= 5 cm; item 8's
  tolerance protocol and a steering-gain sweep on the final gait.

Exit: a hardened gait with, on all four floors, legs >= 2 cm, body >= 3 cm,
strip <= 1.30 m with steering on, |lateral| at 3 m < 0.2 m; at every
uncertainty extreme legs > 0, body > 0, finishes 3 m, < 13 s on flat;
held-out legs >= 1 cm always and body < 2 cm in <= 3 of 36.

### Phase 4: robot sessions with gates (>= 2 half-day sessions + firmware days)

- Item 8 firmware: 50 Hz hard-real-time loop, +-90 deg clip and the slew
  limit with the same number as `calibration.json`, bench sign test, joint
  zero pulses, loop-jitter and delay measurement, gyro rest zeroing; diff
  the firmware's 12 x 750 command table against `hexapod/export.py`
  within 1e-3 rad.
- Gates: G1 stand up without scraping; G2 1 m straight on linoleum within
  1.3x the simulated time; G3 3 m on each floor. Fallback at any gate: the
  next anchor, then from scratch under the measured file (~15 min + 12 min
  hardening). If a gate still fails: the session becomes a measurement run
  (IMU and video of the champion and 3-5 frequency variants), re-fit the
  servo/delay/payload/friction, re-branch in sim with `--randomize` widened,
  re-test. Never hand-tune a gait on the robot (a 72-point hand grid
  reached 1.16 m in 30 s vs 8.26 m for the champion).
- After G3, optional on-robot polish of 2-3 meta-genes (frequency scale,
  amplitude scale, knee offset), 3 repeats x 15 s per point; re-sweep 4
  start phases x 2 trials.

Exit: timed 3 m runs on all three floors within the rules, recorded with
the calibration file, firmware version and start phase.

### Phase 5: write-up (1-2 days)

Final numbers into every section (race24/NEAT/PPO, the prior-knowledge
ladder with ablations, the budget-matched curve, the controller-under-three-
servo-models table, hardened-vs-hardened, the 13 s table, measured servo /
floor / mass rows); timeline, gates, limitations, CLAUDE.md status. Exit:
no number without a file behind it; the controller conclusion, the 13 s
claim and the real-robot result each stated with budget, servo model and
timing convention.

## 3. The items, ranked

Effort is wall time for one person plus compute on this machine. "Test"
is the success criterion.

**0. Model the real course: three friction sections in one run, with an
optional uniform ramp.** (new, from the user's answers of 17 Oct; days.) The
course is ~1 m of carpet, ~1 m of a second surface and ~1 m of a third, of
different and unknown friction, walked in one 3 m run between physical
walls 1.5 m apart; no bumpy ground; possibly one uniform ramp up and down of
<= 15 deg, probably in the carpet section, not decided. Today's training
objective (mean over flat / linoleum / carpet / rugged_carpet) rewards the
wrong things: it never sees a friction change mid-run, it spends a quarter
of every evaluation on a 3 cm random bump field that will not exist (and
whose single layout was the compute lottery of 1.4), and it never sees a
slope. Build a `course` terrain in `hexapod/terrain.py`: three floor
segments along x with their own friction and priority (MuJoCo takes the
higher-priority geom's friction, so a priority-1 floor per segment works
like today's floors), an optional ramp as a sloped box (uniform slope,
angle 0-15 deg, up then down, position and length as parameters; the
heightfield machinery is not needed), and a small step (a few mm, carpet
edge) at the section borders as an option. Randomise per generation through
`Scenario` (new fields, lenient defaults, drawn after the existing ones so
old runs' validation sets and exact resume are unchanged): section order,
each section's friction from a wide band (the real values are unknown;
0.3-1.2 sliding, torsional 0.005-0.05), ramp on/off, angle, position; a
fixed validation set of ~12 courses; `experiments/heldout.py` gains a
random-course block. Fitness stays distance in 15 s minus the same
penalties; the race clock (`--race`) stays time to 3 m. Keep `flat` (ARIEL's
default floor) in the validation and race tables for the 13 s comparison.
Test: `fast-l-robust`, `race24-cpg` and `race24-legs-forever` zero-shot on
12 random courses (time to 3 m, rules, lane) before any training; then the
hardening of item 4 and every later run use the course model. Risk: the
carpet-edge step and the ramp geometry are guesses until the lab visit
(measure them there, item 1); a ramp changes body clearance at its foot and
crest (the clearance measure is geometric and handles slopes, but check the
corner cases with a test); the training set loses the hardest floor, so a
gait may look faster than before for that reason alone (report both).
Depends on: nothing; the first thing to build in phase 1 after the
checklist.
**Status (29 Oct): done.** Built as specified in
`experiments/course_design.md` (tasks 0-10; the code tasks 0-9 reviewed; 551 tests pass).
What exists: `--terrains course` (1 m sections of linoleum / carpet / flat
repeated along +y over a 50 m runway, a 50 m back pad; boxes, one geom per
static body, priority 1 each), `--ramp DEG RUN AT` (two sloped boxes, once,
resting on the slot under its foot), `--course-step M` (carpet edge),
`--randomize-course` with the bands above (`--course-friction`,
`--course-torsional`, `--ramp-probability`, `--ramp-angle`, `--ramp-run`,
`--ramp-at`, `--no-course-shuffle`; rotated permutations, systematic ramp
sampling; the course draws follow the old ones and only when the block is
on, so old runs are bit-identical, guarded by `tests/test_compat_guards.py`),
`--validation-samples K`, the champion check split one scenario per worker
(2.9 -> 1.05 s per generation), replay/report `--scenario N` /
`--random-course SEED` / `--ramp` and a `lane m` column, and
`experiments/heldout.py course`. Fitness and the race clock gained no term;
`flat` stays in every table. Cost: 1.14x the plane per rollout. Zero-shot
test (METHODOLOGY 9.14): `fast-l-robust`, `race24-cpg` and
`race24-legs-forever` keep their single-floor times on every random course
without a ramp (`fast-l-robust` 10.4-11.2 s, both rules kept every time);
every DNF is a ramp course (`fast-l-robust` clears 6.3-10.7 deg in
13.1-16.5 s, stalls on 12.3 and 14.9 deg; the network drifts to a 1.4-2.6 m
lane on ramps). So the ramp, not the frictions, is what item 4's hardening
must solve. **29 Oct, afternoon: the lab answered most of lab questions
6-7** (`experiments/real_course.md`, METHODOLOGY 4.6): cardboard, fake
grass and a bumpy rubber mat (stepped pyramids 0.5-0.9 cm high, 2-3 cm
wide, ~4-6 cm apart on 5-6 cm strips); the incline is 10 deg, in the fake
grass section; foot switches can be obtained. The three presets, the mat's
representation and the ramp are being designed in
`experiments/surface_design.md`; until it lands, hardening runs on the
generic course with the ramp always on: started 29 Oct ~13:50,
`runs/course-fl` (branch of `fast-l-robust`) and `runs/course-legs` (branch
of `race24-legs-forever`, item 4's first half, now under the full
`--randomize` too), `--ramp-probability 1 --ramp-angle 8 12
--randomize-samples 4 --validation-samples 12 --generations 1000 --workers
8` each (logs `experiments/results/course-*.log`). Branch both onto the real
presets when they exist. Still open: slope length / flat top / turf on the
ramp, section order and lengths, thickness steps, friction (tilt test with
a foot brick), whether the dense tile pattern is in the course, the switch
type.

**1. Measure the servo, floor friction and masses; fill `calibration.json`.**
(sim-to-real; confirmed; one lab session, no code.) Why: see 1.1; the
achievable real time is 3-10 s depending on stall torque and speed under
load; mass is +0.45-1.8 s; floor friction placeholders are 0.4 / 0.9.
Gain: none in simulation; removes a 3-4x uncertainty and decides the gait
family. Risk: a digital servo may have an internal speed limiter or a
non-linear curve (fit the 0.5 N m point); horn play (measure on an
assembled hinge); needs the real servo (SER0019?), race battery, floor
samples. Test: real 60 deg step (no load and 0.49 N m) and a 0.8 Hz 1 rad
sine agree with the simulated ones within 20% on t63, t90 and gain.
Depends on: lab access.

**2. Code prep for stiff/measured-servo runs.** (sim-to-real; confirmed;
~1 day.) (a) `Scenario.speed_scale` and `Randomization.speed` / `.sag`
(`--randomize-speed F`, `--randomize-sag F`; sag drawn in [1 - sag, 1] and
scaling torque and speed together): `servo_scale` today scales kp, kv and
the torque limit but never `max_joint_speed`, the dominant sensitivity
(the stiff gait loses 0.6 s at -15% speed, 3.1 s and the body rule at the
coupled -15% corner). New random draws must come after the existing ones
and only when non-zero, so old runs' validation sets and exact resume are
unchanged (guard test: `Randomization(**fast-l-robust's config).draw(...)`
reproduces its `validation_scenarios` bit-exactly). (b) Rugged runway: the
heightfield silently fails any rollout beyond |x|, |y| > 19.25 m
(`terrain.py:30-35`, `simulation.py:649-659`); geared champions already
cover 16-17 m in 15 s and fail every 30 s rugged race. Add an opt-in start
offset (new runs -18.25 m) and per-generation `off_terrain` / `failed`
counts in `history.csv`; old rugged scores must stay bit-identical. (c)
`experiments/datasheet_servo.json` lacks `servo_armature` /
`servo_frictionloss`, so the "datasheet" cells of the 10 geared-evolved
runs in `spacing_speed_summary.txt` are copies of their geared cells; add
the keys (0.0) and re-run `--summary`. Promote the review's
`transfer_matrix.py` to `experiments/`. Test: three 80-generation arms from
`runs/speed-geared-knee45-thigh2-spine2` (A speed+sag randomised, B plain
`--randomize`, C a fixed de-rated calibration), raced at speed x0.75-1.25:
A keeps legs >= 1 cm and body >= 2 cm everywhere, is <= 0.5 s slower
nominally and >= 1 s faster than the parent at x0.75; if C matches A the
new code is unnecessary. Depends on: nothing; must land before item 3's
hardening.

**3. Rehearse the final-gait pipeline now; evolve the final gait last,
under the measured servo.** (sim-to-real; confirmed; phase 1: ~3-4 h of
compute + an hour writing gates; phase 3: 2-4 h of compute.) Why: a stiff
gait is qualitatively different (1.6 Hz, 56-100% executed amplitude vs
0.9 Hz and 12-17%); the exact command with all race rules already gives
3.36 / 3.22 / 3.36 / 3.40 s under the geared model with legs >= 2 cm and
body >= 5 cm; a 10-50 generation branch from the nearest anchor reaches
91-98% of a from-scratch run in minutes, except the weak corner, which
needs its own anchor. Now: for geared (1.32 N m / 5.82 rad/s), mid (1.0 /
4.5) and weak (0.8 / 3.5):
`python -m hexapod.evolve --name anchor-<servo>-s42 --calibration <file> --knee-rotation 45 --upper-leg-bricks 2 --spine-spacer-bricks 2 --terrains flat linoleum carpet rugged_carpet --steering 2 --legs-from-start --min-leg-gap 0.02 --min-clearance 0.03 --generations 300 --seed 42 --workers 16`,
then `--branch-from runs/anchor-<servo>-s42 --name anchor-<servo>-robust --randomize --randomize-speed 0.15 --randomize-sag 0.15 --generations 80 --stall-generations 0`;
coverage: 9 grid points (stall x speed) each a 50-generation branch from
the nearest anchor, within 0.5 s of a from-scratch run at two spot checks.
After item 1: the same with `--calibration calibration.json`, seeds 42, 1,
2, 3 (up to 8), harden at the measured band, `heldout.py`, transfer matrix
at the extremes, plus a 7-gene `--symmetry tripod` run as the hand-tunable
fallback (reported, not raced). Gain: if the motor is near the datasheet,
3 m in ~3.2-3.6 s in simulation ("under 13 s if the servo is anywhere near
the datasheet", not "3 s"); if weak, 5-10 s, still ahead of the 10 s a
transplanted gait would get. Risk: the +-45 deg knee mount on the right
legs is unverified hardware; stiff gaits sweep 1.32-1.38 m of the 1.5 m
lane. Depends on: item 1 (phase 3), item 2 (hardening), the team's
answers on the knee mount, battery and timeline.

**4. Harden the race-body network with `--randomize`; re-score every
champion under perturbation.** (rules / architecture / methodology;
confirmed; hours of setup, ~1-2 h per arm at 16 workers.) Why: 1.3. Arms,
one at a time: `python -m hexapod.evolve --branch-from runs/race24-legs-forever --name race24-legs-robust --randomize --stall-generations 0 --sigma 0.03 --generations 400 --workers 16`
(inherits the 1 cm rule, 4 floors, legs from t = 0, diagonal CMA-ES), the
same with `--seed 1`, a control at `--sigma 0.1`, and only if legs still
dip under 1 cm a `--min-leg-gap 0.02` variant branched from
`race24-legs-forever-b2`. Stop an arm when the validation champion has not
moved 0.01 in 150 generations. Add the race-body runs to `heldout.py`'s
RUNS and report 20 fresh training-range scenarios as mean +- sd with the
rule-break share, with the start phase forced to 0 and random. Test:
held-out legs never touch before 3 m (0 of 36), < 1 cm after the stand-up
second <= 3 of 36, body < 2 cm <= 5 of 36, lane kept 36 of 36, flat <=
10.3 s nominal, held-out medians >= 0.5 s under 10.6 / 11.2 / 12.1 s, 30 s
race rule-clean. Gain: a rule-compliant network at ~9.5-10.3 s on flat,
~1-1.5 s ahead of `fast-l-robust` and `race24-cpg` (60-70% chance it stays
> 0.5 s ahead); the only hardened-vs-hardened comparison for the write-up.
If it fails after one more 80-generation branch with `--randomize-samples 5`,
the CPG stays the race controller and the network is written up as
faster-but-not-hardened. Risk: the network's edge is partly bang-bang (hips
at the slew limit 76% of steps, +-90 deg clip 20%) and may shrink more than
the CPG's 0.7 s under hardening; a 0.1 step drops the first generation by
0.7-1.3 m (hence 0.03). Depends on: nothing.

**5. Decide CPG vs network under the geared and geared-slow models before
betting the race on either.** (architecture; confirmed; ~2-3 h at 16
workers.) Why: the network's soft-servo edge is the CPG's 1.3 rad cap
(+17% command range) plus its square waveform (+9%); under the geared model
the CPG already executes 56-67% and both families end slew-limited, so the
edge probably shrinks to seed noise (my estimate 60-70%). All 17 stiff-servo
runs are oscillator; no network has ever been evolved under a calibration;
zero-shot transfer collapses, so this needs re-evolution. Runs: for
`geared_servo.json` and geared-slow (same file + `"max_joint_speed": 3.5`),
oscillator `--symmetry bilateral --steering 2` and `--controller neural-legs
--cma-diagonal`, seeds 42 and 1, the race24 flags, 300 generations
(`--out` scratch until promoted). Pre-registered rule: the network wins
under a model only if its worst seed beats the best CPG seed by >= 5%
fitness and >= 0.3 s on all four floors with the rules kept; within +-5%
at 300, extend both to 800. Same winner under soft, geared and geared-slow
-> harden that controller; ranking flips -> defer to the measured servo and
keep the hardened CPG. Report executed/commanded amplitude, evolved
frequency and the 30 s leg gap. Gain: avoids 1-2 weeks of hardening the
wrong family; the best-evidenced answer to "CPGs are outdated". Risk: both
stiff models are assumptions until item 1; under the datasheet model every
clocked CPG sits at the 2.0 Hz cap.

**6. Race the CPG with the clock started at phase 0.25; add `--start-phase`
to replay/report.** (race speed; confirmed; hours.) Why: 1.2. Add
`--start-phase` (fraction of a cycle, default 0) to `hexapod/replay.py` and
`hexapod/report.py` (passes `Scenario(phase=...)`; `_rollout` only adds a
clock offset, so it cannot cheat) with a test. Selection rule for any
champion: sweep {0, 0.125, 0.25, 0.375} on the symmetric floors and all
eight on rugged, nominal + the 12 held-out scenarios, 30 s; pick the best
median time subject to legs >= 1 cm and body >= 2 cm in every rollout.
Record the chosen phase next to the race numbers, never in `best.json`;
re-pick whenever gait, body or servo model changes (unhardened
`race24-cpg` only keeps its legs apart at phases 0 and 0.5;
`race24-legs` is best at 0). Do not make the phase a gene. Gain: -0.24 to
-0.38 s per floor for free and no held-out rule breaks; unknown on the
robot (re-sweep there). Open question: may the controller start with a
clock offset?

**7. If "24 bricks" is only the lane rule: the 2-thigh + 3-spacer body.**
(critic; confirmed; ~30 min of compute per seed.) Why: 1.2. After your
answer: `python -m hexapod.evolve --name l3 --branch-from runs/speed-ariel-knee45-thigh2-spine3 --steering 2 --terrains flat linoleum carpet rugged_carpet --legs-from-start --min-leg-gap 0.02 --generations 150 --workers 16`
(and from `...-seed1` as `l3-s1`), then `--branch-from runs/l3 --name
l3-robust --randomize --generations 80`; `report --race` against
`fast-l-robust`; add to `heldout.py`. Test: not more than 0.3 s slower on
any floor, nominal legs >= 3 cm, held-out legs >= 2 cm in 36 of 36, body
< 2 cm <= 3 of 36, strip <= 1.27 m with steering on. Gain: 0.1-0.4 s per
floor after hardening (seed noise ~0.3 s, a null result is possible) and
the 2 cm leg rule essentially for free; the networks' collision failure
mode gone without retraining. Risk: a 1.04 m body must fit the start area;
a 4-brick cantilever with two legs on it may sag in the real kit (the sim
is rigid). Depends on: your reading of the rule; item 1 for the final gait.

**8. The on-robot controller contract now; firmware after the final gait
exists.** (sim-to-real / architecture; confirmed; hours now, days later,
blocked on the unknown board.) Why: no robot-side code exists and ARIEL has
no hardware interface. The servo never gets the oscillator's waveform but a
clipped, slew-shaped one (`fast-l-robust` exceeds the 5.82 rad/s slew in 85%
of ticks and hits the +-90 deg clip in 32-85%); omitting the slew changes
3 m by ~1 s and the leg gap by 1-1.5 cm, omitting the clip sends knees to
-137 deg, a wrong sign walks backwards. A residual gyro bias b costs
~0.19 m x b[deg/s] of lateral at the 3 m line (lane margin kept for |b|
<= 0.5 deg/s). A fielded clocked network needs a hard-real-time 50 Hz loop
(dropped ticks or +-2 ms jitter cost it ~10% each, 20 ms delay 6-13%, a
raw accelerometer tilt makes the legs touch 3-29% of steps) while the CPG
loses 0.1-0.2% from the same faults: this supports racing the CPG. Now:
`hexapod/export.py` writes the 12 x 750 command table (steering 0 and an
injected yaw ramp) from `best.json` with the exact `_rollout` arithmetic
(clip then slew, zeros at t = 0); the contract text (50 Hz, hardware-timer
clock, clip and slew with the calibration file's number as the single
source of truth, servo directions from a bench test, joint zero pulses per
hinge, measured jitter and delay); gyro procedure (>= 2 s rest average
before the start, gyro-only yaw, no magnetometer; requirement < 0.3 deg/s).
Later, on the final gait: the tolerance protocol (float32, delay 20/40 ms,
2% dropped ticks, +-2 ms jitter, tilt variants, heading drift; median loss
< 5%, rules kept in >= 33 of 36) and a steering-gain sweep 0.5-4 under the
measured servo. Depends on: team answers on board, bus, IMU, loop rate;
items 1 and 3.

**9. Bring METHODOLOGY up to date.** (methodology; confirmed; 1-1.5 days of
editing, < 15 min of compute.) Why: 1.5. (a) Extend
`experiments/plot_cpg_vs_network.py` to a rollouts x-axis with all
algorithms (CPG, per-leg networks, contact, NEAT, tuned and original PPO,
random search) and a table at matched budgets; add the race-body lineages.
(b) Copy the review's ablation, saturation, held-out-network and
timing-convention scripts into `experiments/` so every table regenerates.
(c) Text: a 9.12 round-6 "race body" subsection with the ablation table
("inputs the champion depends on": the clocked network is 97% feed-forward,
its coupling is the neighbour-command inputs); NEAT/PPO with budgets ("1 of
2 tuned tripod seeds took off; the contact variant did not"); rewrite the
9.12 closing paragraph, finding 18 and the "outdated" row; the held-out
caveat for the networks; the slew caveat; in 9.10 the 7-row timing table
and the no-slew sentence; fix the "also in ARIEL" vs "unknown"
contradiction and the "about 3 s" (it is 1.5 s centre-to-rear); the gyro
bias table. (d) Artefacts: re-run `heldout.py` into `heldout.txt`,
`spacing_speed.py --summary --seeds 42 1 2` after item 2c, the `flat-short`
repeat with `--min-leg-gap off` and state the flag, a noise paragraph from
measured values ("gait differences under ~0.5-0.8 s are within one held-out
scenario sd"), one source-file line per table. (e) Send the other group the
6-item questionnaire (floor, sim vs real, start pose, timing point,
sampling rate, controller and physics step) and offer a champion swap. The
13 s claim becomes: "11.3 s by core-centre timing on ARIEL's default floor,
stock physics; 10.2 s under stock command handling; the other group's
conditions unconfirmed". Depends on: items 4 and 5 for the closing
sentence.

**10. Write-up compute: seeds and baselines.** (methodology / search
efficiency; confirmed; ~8-10 h of 16-worker compute, ~1 h of code, ~2 h of
writing; after items 3-5.) (1) `race24-legs` seeds 1 and 2 at 800
generations (claim goes from n = 1 to n = 3; expect 4.9-5.3). (2)
`cvn-cpg` seeds 2-4 at 800 (via `cpg_vs_neural.py`); rewrite finding 18 as
"the CPG settles at 3.67-3.87 by ~300 generations; the per-leg network
equals it at 800 and passes the best CPG seed at ~900-2400; on the race
body the network leads at every matched budget". (3)
`experiments/baselines.py`: random search (7,200 genomes per sampler,
uniform and around the prior; the review's scratch run gave 0.49-0.75 vs
CMA-ES 3.48 at 2,400 evaluations) and a (mu + lambda) GA on `ariel.ec.EA`
with ARIEL's mutation/crossover, 3 seeds each. (4) A prior-free CPG
(`--start random`, to be added; 3 seeds, 300 generations): the generation
each seed first reaches the tripod-start scores. (5) `--symmetry tripod`
(7 genes, never run) and `--symmetry none` on the cvn protocol, 2 seeds;
tripod also on the race body as the hand-tuning cost. (6) An IPOP-restart
CPG (`--stall-generations 30`, 800 generations, 2 seeds) compared at matched
evaluations. (7) popsize 48 x 150 and `--sigma 0.5` x 300, 2 seeds. Report
NEAT/PPO at equal rollouts from the existing histories (no new compute).
Risk: results may weaken the narrative (fine either way).

**11. Held-out extensions that cost nothing.** (rules; confirmed; hours.)
The rugged model is 3 cm bumps of 0.4 m; ARIEL's own arena is 7 cm with
0.16 m features and a 15 deg incline. `fast-l-robust` on rugged: 11.5 s at
3 cm, 12.3-13.4 s at 5 cm, 13.1-15.0 s at 7 cm (body on the floor 25% of
ticks); the networks break the leg rule from 4 cm; a single layout misleads
(at 5 cm, layout alone moved `race24-legs` from 12.4 to 9.5 s). Add to
`heldout.py`: a relief x layout grid (0.03 / 0.05 / 0.07 x >= 3 layouts,
arena-like bumps, feature size 0.2 / 0.8 m, friction 0.2 / 1.5); a
lane-extent column (max corner of any box on the lateral axis before 3 m;
the steered CPG and `race24-legs` stay inside 0.75 m in 35-36 of 36, the
exception a leg corner 9-11 mm over); report unseen-layout held-out numbers
as the headline for every champion. On the final gait: contact softness
(solref 0.05-0.1: +1.4 s to DNF on carpet) and carpet torsional friction
(0.05: +3.9 s) sensitivity rows: larger unknowns than sliding friction.
Build relief randomisation only if the real course is >= 5 cm (then a
branch of `fast-l-robust` with `--min-clearance 0.03` first). Depends on:
the team's answer on the course.

**12. (Contested) Sim-only write-up experiment: hip-amplitude cap pi/2 x
slew limit 2x2 on the CPG.** (race speed; hours of code, 1-2 h of compute.)
All CPG hip amplitudes sit at the 1.3 rad cap; raising it by replay gains
only 0.2-0.3 s and breaks the leg rule, but without the slew limit the CPG
reaches 8.4-9.2 s on flat, parity with the network: a clean answer to how
much of the network's edge is the gene range. Zero gain on the robot (the
5.8 rad/s no-load speed is physical), so only if you want the paragraph.
Needs the cap as a per-run `EvalSpec` field with lenient default 1.3 (the
global `_RANGES` would re-decode every old run) and re-encoding on branch.
Never keep a no-slew champion in `runs/` unlabelled.

**13. (Contested, conditional) A second hip hinge in series on the four
outer legs (16 servos).** (critic.) Zero-shot under the soft servo: 3 m in
9.4 / 8.4 s on flat/linoleum (vs 11.2 / 10.2) with the rules intact, after
evolution probably 8-9 s on all floors, i.e. parity with the 12-servo
network; under both stiff models zero gain (hip torque already at stall).
Worth it only if the measured servo is slow (<= ~4 rad/s under load) but
not torque-limited. Now (minutes): the review's `double_hip.py` under the
geared file with `max_joint_speed` 3.5 and 4.5. After item 1: build the
per-leg morphology option only if it beats a re-evolved 12-servo gait by
>= 1 s on linoleum and carpet. Needs 16 channels, power, a hinge-on-hinge
mount, +0.37 kg, and relaxing the 12-hinge rule.

**14. (Contested) Protocol hygiene for any future lineage.** (search
efficiency; hours each, only when they pay.) `train_forever.py`'s gain
threshold 0.0005 counts +0.003 as progress (raise to 0.01-0.03 as a CLI
option; check offline that it cuts `race24-legs-forever` at generation
~1000-2000 and not `race24-contact-seeded-forever` before ~1500); rank
branches on held-out layouts, not the training champion; a smaller branch
step (0.02-0.03) untested. Databases: measure iCloud/Spotlight daemon load
for 10 minutes during a training session before moving `runs/` to
`runs.nosync` + symlink or pruning to the top 8 per generation (both your
decision). Parallelising the per-generation champion validation under
`--randomize` saves ~3 min per 80-generation run; `--workers 12` matches 16
at popsize 24 with no code.

**15. Standing start.** (new, 17 Oct; hours.) The start pose is ours to
choose. Today the simulated robot starts as ARIEL spawns it (on its belly)
and spends 0.3-0.9 s standing up; from a standing start `fast-l-robust` does
3 m in 10.7 s instead of 11.3 s (review's timing-convention table). Add
`SimConfig.start_pose` (`spawn` = today, lenient default; `standing` =
place the robot in the posture the controller commands at t = 0, settle it
for a fixed time with the clock stopped, then start the clock), so training,
validation, replay and the race all use the same start; the on-robot
procedure is "place the robot in that posture, then go". Test: with
`standing` the first-second distance rises and the leg gap at t = 0 equals
the posture's gap; old runs replay bit-identically with `spawn`. The clock
offset of item 6 becomes a simulator convenience only (the robot is placed
in the posture that the chosen phase implies). Depends on: nothing; do it
before the hardening runs so they train on the real start.

## 4. Stop doing

- Do not resume `race24-legs-forever` (-b1/-b2), `race24-contact-seeded-
  forever` (-b1) or `race24-contact-forever` (-b1): stalled at 5.227 (+0.003
  in 500 generations), 5.154, and never walked (0.51 after ~3,200
  generations); 9 of 9 stall branches scored below their parent.
  `resume_all.sh` / `race24_neural.sh` restart all of them (and duplicates
  if any run).
- Do not resume NEAT (3.52 after 148k rollouts, stagnant 80 generations;
  contact 1.43) or PPO (4 of 5 runs at 0.40-0.42, the taken-off seed flat
  at 3.6 since iteration ~950) without a rollout cap you agree to; report
  them at equal rollouts from the existing histories.
- Stop the sigma-0.1 stall-branch loop on 179-gene networks.
- No evolution budget on foot friction, hip-amplitude caps, double hips,
  servo-hypothesis grids or more stiff-servo body grids before the servo is
  measured: the sign of several of these flips between soft and stiff.
- Do not build gripping feet (3-5 s slower under the soft servo, ~0.1 s
  under stiff, no model where they help).
- Do not evolve or keep a champion with `max_joint_speed` null (no slew
  limit) in `runs/` unlabelled; it cannot transfer and would top every table.
- Do not adopt `race24-legs-forever-b2` as the lineage best (slower).
- Do not plan hand-tuning or a 19-gene on-robot CMA-ES as the recovery on
  the robot; recovery is model-level (re-fit, re-branch in sim).
- Do not change `LATERAL_WEIGHT` / `YAW_WEIGHT`, `STALL_TOLERANCE`, `_RANGES`
  or the randomisation RNG order globally: each rescores or re-decodes old
  runs or breaks exact resume; every new setting is a per-run field with a
  lenient default.
- Never more than ~16 workers in total; one 16-worker run or three
  4-worker runs.
- Do not quote the no-slew 10.2 s, zero-shot 26-brick numbers,
  single-layout relief results or nominal network fitness as like-for-like
  results.
- Do not continue `fast-xl` (lane) or 800-generation extensions of the
  noclock / leaky / sync rungs.
- Do not start new training on the four-floor set with `rugged_carpet`:
  the real course has no bumpy ground; use the course model (item 0).

## 5. Answers (17 Oct) and what is still open

Answered by the user on 17 Oct:
- Brick/body limit: only the 1.5 m lane; there is a physical wall on each
  side, touching it is not penalised but would disturb the gait. No weight
  limit (but the motor is expected to be weak, so weight is watched).
  Spare bricks are available: the 26-brick body (item 7) is allowed.
- Servo: unknown; the lab visit (possibly next week) will tell. Servo
  count and the board's channel count: lab question. The "12, max 16
  servos" note in CLAUDE.md is of unverified origin.
- Timeline: race at the end of November; lab visits start in the coming
  weeks, possibly next week.
- Knee mount at +-45 deg: lab question on 17 Oct; ANSWERED 29 Oct, the mount
  exists (`experiments/real_course.md`; the 0 deg-knee fallback is no longer needed).
- Controller: a Raspberry Pi (as understood; unverified). IMU: unknown.
- Start: the robot starts from any pose we choose (item 15: standing).
  The clock probably starts on "go" (unsure). Crossing point and time cap
  unknown.
- Course: one 3 m run over three ~1 m sections of different surfaces and
  friction, carpet being one; no bumpy ground; possibly one uniform ramp
  up and down of <= 15 deg, probably in the carpet section, not decided.
  Floor friction unknown until the lab. (item 0)
- Scoring: one run; the course grade is mainly the race result.
- Foot material: pads ("gloves", other materials) have been discussed and
  are allowed in principle; materials to be tried at the lab.
- The other group's 13 s: an ARIEL simulation; nothing else known. Write-up
  comparison: 11.3 s (with the command slew limit) as the headline, 10.2 s
  under stock ARIEL cited, timing point stated.
- The professor's remark applies to us: current studies point to networks,
  CPGs are "boring". The race result still decides which controller races.
- The >= 15 s rule is a course rule (so a tall robot cannot just tip over
  the line); the ARIEL requirement is the course's.
- Operations: new runs may go into `runs/`; `runs` may move to
  `runs.nosync` with a symlink; finished runs' databases may be deleted or
  pruned; the old orphan workers may be killed; one run may use 16 of the
  18 cores.
- Robot-side software: we can probably run our own controller program on
  the Raspberry Pi (a standalone 50 Hz loop; the exported command table is
  the fallback for any provided interface).
- Lab time: about one hour per visit, so the checklist is ordered by value
  per minute, the "lab-day branch" is dropped (loop: measure, evolve at
  home, test on the next visit, weekly), and the best outcome of visit one
  is to borrow one servo or learn its exact model so the real measurements
  happen at home.
- The other two surfaces: unknown; the user will ask. Until then the
  course model randomises sliding friction over 0.3-1.2.
- Write-up: no formal report or presentation is due; `METHODOLOGY.md` is
  the running record of everything done and planned and must stay complete
  (item 9).

Lab checklist (to settle on the first visit; item 1 has the measurement
procedures):
1. Servo model and datasheet; PWM or serial bus (and any built-in speed
   or acceleration limit); battery voltage under load and whether the
   servo rail is regulated; stall-current budget.
2. Servo torque-speed curve on the race battery (stall torque both ways,
   speed under 0.49 and 0.98 N m, no-load 60 deg step time, back-drive
   torque, command-to-motion delay, voltage sag with 6 servos stalled).
3. Whether a hinge can be mounted at +-45 deg (or any angle); how many
   servos and channels the kit has.
4. The board (Raspberry Pi?), its IMU (model, rate, fused tilt or raw,
   heading gyro-only or magnetometer), and the loop jitter at 50 Hz.
5. Masses: one hinge module with servo, one brick, the core with battery
   and board.
6. The three floor materials: tilt or drag test with the foot brick
   corner-down and 2-3 pad candidates (bare PLA, PTFE/UHMWPE tape, rubber);
   the carpet's thickness and edge; whether the surfaces are fixed to the
   floor.
7. The ramp: angle, height, length, where in the course; the walls.
8. Timing: crossing point, clock start, time cap; whether the robot may be
   placed standing.
9. Gyro drift at rest (60 s log) if there is an IMU.

## 6. Considered and dropped

Racing without the slew limit as an "improvement" (changes the ruler, not
the gait; legs touch in 2 of 12 held-out starts); an 18-run servo-hypothesis
grid (a 10-50 generation branch from one anchor does 91-98% of it);
genome-level on-robot CMA-ES (recovers nothing when the start gait breaks a
rule); a torque-only scale and a gyro-bias training field; a `--bump-seeds`
flag (the layout gap is penalties; `--randomize` covers it); adopting
branch b2; a standalone parallel validation; database pruning as a model
improvement; gyro steering bolted onto networks; a lane penalty before any
candidate breaches the lane; a sensorless "neural CPG" variant (already in
hand: `race24-legs-forever` with its IMU inputs zeroed scores 5.08 and is
rule-clean for 30 s); steering-off and extra CPG seeds on the race body; 30 s
training and fitness-weight ablations; a NaCPG rerun (optional); foot
material as a sim campaign. Refuted outright: raising the frequency cap;
"real-robot speed is decided by torque and mass, not gait"; fewer floors in
the main search; a 30 s selection gate; a separate race-measurement item;
the hybrid CPG + modulation network; a reflex/clock-fading bootstrap for the
foot-switch network.

## 7. Where the evidence is

`experiments/results/improvement_review_2026-10-16.json` (every item with
its sceptics' verdicts) and `experiments/review_2026-10-16/<lens or
sceptic>/` (scripts, JSON outputs, logs). Key ones: `race-speed/` (traces,
stride law, phase sweep), `sim-to-real/` (servo step/sine checks, transfer
matrix, stiff sensitivity), `search-efficiency/` (unseen-layout rescoring,
throughput), `rules-robustness/` (30 s race traces, held-out sweeps),
`controller-architecture/` (ablations, saturation, held-out networks),
`methodology/` (noise, seeds, timing conventions), `critic/` (double hip,
26-brick body, feet), `sceptic2-final-gait/` (the geared gait with all race
rules), `sceptic2-timing/` (the 7 timing conventions).

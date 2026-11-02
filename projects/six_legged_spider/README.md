# Six-legged ARIEL spider

A hand-designed hexapod built from [ARIEL](https://ci-group.github.io/ariel/)
modules whose walking gait is evolved with CMA-ES in MuJoCo. Every fitness
evaluation, replay and video lasts **at least 15 simulated seconds**; shorter
requests are rejected in code (`MIN_EVAL_SECONDS` in `hexapod/simulation.py`).

`METHODOLOGY.md` explains in plain language what was done, why, and what came
out of it.

This is a research project for the Evolutionary Computing course's "Robot
Olympics": walk 3 m as fast as possible, in simulation first and then on a real
ARIEL modular robot, in a race at the end of November 2026.

## Where things stand (2 November 2026)

**No gait has walked on the real robot yet.** Every time here is simulated, none
is cleared to race, and nothing is training now. The real servo has not been
measured, and the best choice of gait depends on it.

| Gait | Brain | Simulated motor | Test | Median 3 m | Both rules kept up to 3 m |
|---|---|---|---|---|---|
| `race-clean-legs-forever` | network | datasheet servo, 1.32 N m (assumed) | 12 held-out race courses | 3.63 s | 9 of 12 |
| `race-clean-cpg-short-forever` | CPG | datasheet servo (assumed) | same | 4.17 s | 7 of 12 |
| `weak-legs-forever-b1` | network | weak guess, 1.0 N m + gearbox | same | 5.31 s | 6 of 12 |
| `weak-cpg-short-forever-b2` | CPG | weak guess | same | 5.48 s | 10 of 12 |
| `hard-noslew` | network | ARIEL's default motor, our speed limit off | 24 start phases per floor | 5.36 s linoleum, 5.78 s flat, 5.82 s carpet | 24 of 24 on each floor (whole 15 s, body from 1 s, lane included) |

The two rules are: the legs stay 1 cm apart, and the body stays 2 cm above the
floor. The race courses model the real course (a bumpy mat, cardboard, and fake
grass with a 10 degree ramp) with the surfaces and heights varied. The real
course has walls 1.5 m apart. The simulator has no walls: it only reports how wide
a lane the robot needs. `hard-noslew`'s count does not compare with the other rows,
since it is judged over the whole 15 s. `hard-noslew` answers another team's reported 5.8 s on the
default motor; it relies on that soft motor, so it is not a robot gait.

* If the real servo matches the datasheet model (1.32 N m with no gearbox losses),
  `race-clean-legs-forever` is the best gait. If it is weaker or loses power in its
  gearbox, `weak-cpg-short-forever-b2` is the safest (all those tests used the
  gearbox model).
* `bridge/` takes a gait to the robot's Raspberry Pi. It has only run against
  fake chips and in the simulator.
* The friction values, two surface heights and the servo model are assumptions
  until they are measured in the lab (`LAB_CHECKLIST.md`).
* Known flaw: `experiments/train_forever.py` compares scores across restarts
  that use different validation courses, so judge its runs on the held-out
  courses (`METHODOLOGY.md` section 9.20).

Graphs of the whole research are in `experiments/results/training_graphs/`
(start with `1_what_made_it_faster.png`). Videos of gaits on the course are
kept locally in `experiments/results/lab_track/`, since the GitHub repository ignores
`.mp4` files. The numbers above come from
`experiments/results/weak_servo/times.py`,
`experiments/results/rules_window/times_final.py` and
`experiments/results/default_motor_hunt/phase_check.py`. Commands that name a
stored run need the `runs/` folder, which is 7.9 GB and is not in the GitHub
repository.

## Setup

```bash
uv sync
```

ARIEL is pinned to commit `fdf454c` in `pyproject.toml`. Python 3.12 is
required (one ARIEL dependency has no wheel for 3.13).

## Quick start

```bash
# 1. Evolve a gait on the flat ARIEL floor (~30 s on 16 cores, a few minutes on a laptop)
uv run python -m hexapod.evolve --name first-try --terrains flat   # a new name: an existing one is refused, and --overwrite deletes that run

# 2. Test the champion on the default floors (flat, linoleum, carpet, rugged_carpet, course, lab) and record videos
uv run python -m hexapod.replay runs/first-try --video

# 3. Compare all finished runs on the same terrains
uv run python -m hexapod.report

# Tests
uv run pytest -q
```

## Running until you stop it

```bash
# runs/marathon is a stored run, so use your own name. Resuming it would change it.
# Evolve until Ctrl-C (here on the three early floors; the real course is `race`, below)
uv run python -m hexapod.evolve --name my-marathon --terrains linoleum carpet rugged_carpet --forever

# Any time, also while it runs: look at the best gait so far
uv run python -m hexapod.replay runs/my-marathon --video

# Continue a stopped run where it left off
uv run python -m hexapod.evolve --resume runs/my-marathon
```

* After every generation the run saves `checkpoint.pkl`, rewrites
  `best.json` if the gait improved and appends to `history.csv`. `replay`
  works on the run directory at any time.
* **Stopping.** Ctrl-C, `kill <pid>` and closing the terminal all do the same
  thing: finish the current step, re-check the best candidates and save.
  This takes a few seconds, and repeated Ctrl-Cs are ignored while it saves.
  Even `kill -9` loses at most the generation in progress; the worker
  processes notice and exit on their own. A stop before the first generation
  finishes saves nothing and leaves the run name free to use again.
* **Restarts.** The first CMA-ES instance keeps finding 1 cm gains for about
  150-300 generations. After 30 generations without one
  (`--stall-generations`), it restarts from a random gait with twice the
  population, up to 8x. This is the IPOP-CMA-ES restart strategy. The best
  gait found so far is always kept, so running longer explores other gait
  families instead of idling.
* **Resuming.** `--resume` continues the same search exactly (same random
  numbers, as if it had never stopped), using the settings in the run's
  `config.json` and its worker count unless `--workers` is given. It can also
  extend a finished run: `--resume runs/NAME --forever` or
  `--generations 300`. Each resumed session writes its own ARIEL database,
  `database-2.db`, `database-3.db`, ...
* Disk use grows by about 1 kB per evaluated gait: roughly 18 kB per
  generation at population 24, up to 8x that after restarts.

Watching live in the MuJoCo viewer on macOS needs `mjpython`, which cannot
find uv's Python library until it is linked into the venv once:

```bash
ln -sf "$(uv run python -c 'import sysconfig; print(sysconfig.get_config_var("LIBDIR"))')/libpython3.12.dylib" .venv/libpython3.12.dylib
uv run mjpython -m hexapod.replay runs/flat-short --terrains flat --viewer
```

## The robot

```
          front
    L1 --[brick]-- R1
    L2 --[core ]-- R2        forward = +y of the core
    L3 --[brick]-- R3
          back
```

* 6 legs, 3 per side, mirror-symmetric. The ARIEL core has only four side
  faces, so a brick on its front and back face carries the front and rear
  leg pairs.
* 12 hinges, 2 per leg: a **hip** with a vertical axis (swings the leg
  fore/aft) and a **knee** with a horizontal axis (lifts the foot).
* Each leg is `hip -> [upper bricks] -> knee -> [lower bricks]`.

Presets (`--morphology`), all overridable with `--upper-leg-bricks`,
`--lower-leg-bricks`, `--hip-rotation`, `--knee-rotation`,
`--spine-spacer-bricks`:

| preset | legs | note |
|---|---|---|
| `short` (default) | hip, knee, 1 brick | the "short legs" design |
| `long_shank` | hip, knee, 2 bricks | longer lower leg |
| `long_thigh` | hip, 1 brick, knee, 1 brick | longer upper leg |
| `long` | hip, 1 brick, knee, 2 bricks | both |
| `short_wide_spine` | as `short` | legs 0.25 m apart instead of 0.15 m |
| `knee45` | as `short` | knee hinge rolled 45 degrees |
| `bare` | hip, knee only | cannot lift itself, see below |

A leg of two bare hinges does not work in ARIEL's geometry: the part after
the knee joint is only 4 cm long and its tip stays above the belly of the
core, so the feet never reach the floor. One brick after the knee is the
minimum, as in ARIEL's own prebuilt spider.

Hinge rotations are applied mirrored on the right-hand legs, so the body stays
mirror-symmetric at any angle. Angles that leave a hip unable to swing the
foot fore/aft or a knee unable to lift it (for example `--knee-rotation 0` or
`--hip-rotation 90`) are rejected.

## The controller and the genome

An open-loop CPG: one clock per leg, hip and knee locked to it.

```
psi  = warp(2 pi f t + leg_phase, duty)      # first half stance, second half swing
hip  = hip_offset  + hip_amplitude  * cos(psi)
knee = knee_offset + knee_amplitude * sin(psi + knee_lag)
```

Evolved: frequency, duty factor, and per joint an amplitude, an offset and
the phase relationships (between legs and between hip and knee). Genomes live
in `[-1, 1]^D`; the CMA-ES start point is a tripod gait (L1, R2, L3 together,
R1, L2, R3 half a cycle later).

* `--symmetry bilateral` (default, 19 genes): left and right leg of a row
  share genes and run half a cycle apart. A mirror-symmetric gait cannot spin
  or crab on a symmetric body.
* `--symmetry none` (37 genes): every leg on its own.
* `--symmetry tripod` (7 genes): one set of genes for all legs and fixed
  tripod phases. Few enough to fine-tune by hand on the real robot.
* `--controller oscillator` (default): the closed-form equations above.
* `--controller neural` / `neural-noclock`: not a CPG. A small neural network
  (16 hidden units) reads only sensors the real robot has (IMU tilt, gyroscope,
  heading change, its own previous command, plus a clock for `neural`) and
  outputs the 12 joint targets; its 541 / 508 weights are the genome. In the
  test of 13-14 October, on the same body and budget, it walked 30-40% slower than the CPG, and without a
  clock it did not walk (`experiments/cpg_vs_neural.py`, `METHODOLOGY.md`
  section 9.12).
* `--controller neural-legs`: one small network (8 hidden units, 179 genes)
  shared by all six legs. Each leg sees the IMU mirrored to its side, its own
  and its neighbours' previous commands, its row, and the clock shifted to
  its tripod phase; `--start tripod` starts it walking like the CPG prior.
  So it has the tripod timing built in.
* `--controller neural-legs-sync` / `neural-legs-noclock` /
  `neural-legs-contact`: the same shared network with no tripod rules
  (standing start only): one clock for all legs, no clock, or no clock plus a
  switch under each foot (`HexapodSim.foot_contacts`; the real robot has no
  foot switches yet). A +-1 side input lets the network treat the two sides
  differently; the timing between the legs is up to evolution.
  `neural-legs-alternate` keeps only the CPG's own rule (left and right half a
  cycle apart) and `neural-legs-leaky` gives a clockless network commands
  with an evolved time constant.
  Results of 13-14 October, on ARIEL's soft servo (`experiments/cpg_vs_neural.py`, `METHODOLOGY.md` section 9.12): at
  300 generations the CPG wins; at 800 the shared network with tripod clocks
  matches it (3 m on ARIEL's floor in 12.5-12.9 s against 11.9-12.9 s), the
  half-cycle network nearly does, and the clockless network with foot
  switches learns to walk by itself (13.3 s). Without a clock or foot
  switches no rhythm appears. Later, on `race`, a network was the best on the
  assumed datasheet servo: `race-clean-legs-forever` 3.63 s median against 4.17 s
  for `race-clean-cpg-short-forever` (section 9.18). With a gearbox,
  `race-clean-cpg-24-forever`, which trained on it, takes 4.32 s and the network
  4.44 s (sections 9.18, 9.20).
* `python -m hexapod.neat --name NAME --variant {tripod,contact,...}`: the
  same per-leg network evolved with NEAT, which also evolves its shape
  (starts from inputs wired straight to the outputs and adds neurons and
  connections), built on ARIEL's NEAT genome and EA engine. `--race RUN`
  races a champion over 3 m.
* `python -m hexapod.ppo --name NAME --variant {tripod,contact,...}`: the same
  network trained with PPO (reinforcement learning), as a comparison only;
  its per-step rewards add up exactly to the fitness above. Runs go to
  `runs/ppo/`. `--tuned` switches on settings for ARIEL's slow servo: the
  policy decides at 10 Hz and holds its command, and the critic (training
  only) also sees the simulator state; the defaults are the original
  baseline's. `experiments/neat_ppo_runs.sh` starts or continues all of them.
* `--controller nacpg`: ARIEL's `NaCPG` network driven by the same genome.
  About 15x slower per evaluation. Its frequency is capped at 1.2 Hz (above
  about 1.5 Hz ARIEL's network lets hips and knees drift apart) and its
  stance fraction only roughly follows the duty gene.

Commands are clipped to the hinge range of +-90 degrees, updated at 50 Hz and
slew-limited to the real servo's speed (5.8 rad/s, the `SER0019` figure ARIEL
lists but does not enforce). This limit is our own addition
(`SimConfig.max_joint_speed`, on by default; `runs/noslew/noslew.json` turns it
off). With it off the same soft motor walks 3 m in about 5.4-5.8 s (`hard-noslew`,
`METHODOLOGY.md` section 9.17), but those gaits are not robot candidates.
Evolution often pushes the knee past those limits, so in `best.json`
the `gait` block holds the nominal parameters and `executed_command_range`
the angles each servo was actually sent.

## Fitness

One rollout from rest per terrain, measured on the core in its start frame:

```
fitness = forward - 0.5 * |lateral| - 0.2 * |yaw|      (m, m, rad)
          - (0.5 + 5 * too_low)                         if too_low > 0
          - (0.5 + 5 * legs_too_close)                  if legs_too_close > 0
```

**The body must not scrape the floor.** After a 1 s stand-up (the robot
starts lying on its belly, as ARIEL spawns it), the body (core and spine
bricks) must stay at least `--min-clearance` above the floor, 2 cm by
default. `too_low` is the fraction of the rollout it spends closer than that.
Any violation costs at least 0.5 m of fitness, so evolution removes low-body
moments completely. The gap is measured against the local floor height, so
bumps under the belly count on the rugged terrain.

Evolution pushes the body down to exactly the limit, because a lower body
walks faster. The clearance you set is the margin you get, so choose one you
trust on the real floor (carpet pile, servo sag). A gait evolved only on a
flat floor keeps its clearance there but will hit the bumps of
`rugged_carpet`; include that terrain when evolving if the robot has to cross
it.

**The legs must not hit each other.** A robot that stumbles over its own
legs loses steps on the real floor. After the stand-up second, any two legs on
the same side (front-middle, middle-rear, front-rear) must stay at least
`--min-leg-gap` apart, 1 cm by default for new runs (`0` = only no touching,
`off` = not checked). `legs_too_close` is the fraction of the rollout they
spend closer than that, penalised like a low body. The gap is measured
geometrically between every part of the two legs, including the hip of the
other leg. Runs made before this rule (all runs up to `marathon-robust`) do
not check it, and most of their champions' legs touch: `marathon` in 11-18%
of control steps (closer than 1 cm in 41-46%), `flat-short` in up to a third,
`flat-long` in up to 91%; only the wide-spine and bare bodies never touch.
`replay` shows the gap for every run (`legs cm`) and `report` marks touching
legs `!`.
More distance between the leg rows comes from `--spine-spacer-bricks N`
(rows 0.15 + 0.10 N m apart).

**The rules window (`--rules-until M`, off by default).** A 15 s rollout dilutes
a breach during a 3 s race: a body too low on 17.9 % of the race counts as 3.8 %.
With `--rules-until 3` the score judges both rules from the start up to the first
step the core is 3 m ahead along the start heading (the race clock's projection;
the whole rollout if it never gets there), and the fractions are of that window.
The body rule's first judged state is then at 0.26 s instead of 1 s, the leg rule
follows `--legs-from-start` (a branch inherits its parent's setting: without the
flag the legs go unjudged for the first second, about a quarter of a fast race, and
the CLI says so). Each breach costs `--rules-penalty X` times the formula above
(default 4, so 2 m plus 20 m per unit fraction). Rollouts stay 15 s and distance
still pays over all of them. A branch inherits both settings, can set them on a
parent without them, and `--rules-until off` drops them. Scores with and without
the window, or at different strengths, do not compare. For such a run `replay`
and `heldout` show the window's numbers, `replay` the whole rollout's on the line
under each row, and `report` marks `*` and `!` for the window. Measurements in
METHODOLOGY 9.18. `experiments/race_clean_runs.sh` starts or continues three
branches on `race` with `--rules-until 3 --rules-penalty 4 --legs-from-start`
(`race-clean-legs`, `race-clean-cpg-24`, `race-clean-cpg-short`; 18 workers in
all; they ran on 31 October and are stopped and saved). On the 12 held-out race
courses, on the assumed stiff servo, `race-clean-legs-forever` has a 3.63 s
median and keeps both rules on 9 of 12.

A robot that flips over, walks off the rugged terrain or the course's runway,
or whose simulation diverges scores -1 (with a rules window -1 - 11 X, so falling
never pays against breaking the rules). With several terrains the fitnesses are averaged
(`--aggregate min` takes the worst). `replay` shows each run's lowest body
clearance (`clear cm`) and time spent too low (`too low`) per terrain.

## Terrains

| name | sliding friction | surface |
|---|---|---|
| `flat` | 1.0 | stock ARIEL floor |
| `linoleum` | 0.4 | flat, slippery |
| `carpet` | 0.9 | flat, resists twisting |
| `rugged_carpet` | 0.9 | 3 cm Perlin bumps |
| `course` | 0.4 / 0.9 / 1.0 | generic placeholder course of 17-29 Oct: 1 m of `linoleum`, `carpet`, `flat`, repeated; optional ramp; kept for `course-fl` / `course-legs` |
| `cardboard` | 0.35 | flat, the real cardboard's material as a plain floor |
| `turf` | 0.40 | flat, the real fake grass's material as a plain floor |
| `bumpmat` | 0.70 | flat, the real mat's material as a plain floor: **no bumps** |
| `lab` | 0.35 / 0.40 / 0.70 | the real course: 1 m of `cardboard`, `turf` with the 10 deg ramp, `bumpmat` with its exact bumps, repeated |
| `race` | 0.70 / 0.35 / 0.40 | the real course as described on 30 Oct: the robot starts on the mat (`start_offset` 0.40 m into `bumpmat`, 1.6 m wide), then `cardboard`, `turf` with the ramp, in an order still unknown |

The friction values are guesses until measured on the lab floors (the three
real surfaces: literature values until the tilt tests); edit `TERRAINS` in
`hexapod/terrain.py`. `cardboard`, `turf` and `bumpmat` alone are quick looks,
not race floors (`--terrains bumpmat` has no bumps and is 0.6-1.2 s too fast
over 3 m), so `replay` and `report` tables leave them out unless named: their
default is the five older floors plus `lab`
(`DEFAULT_TABLE_TERRAINS`). `--randomize-friction LOW HIGH` adds
flat-floor rollouts whose friction is redrawn every generation.
`--foot-friction-scale` models the foot material as a multiplier on the
terrain friction for the six feet only (on a course it is folded into every
floor section instead, see below).

The flat floors are infinite. The rugged terrain is a 40 m square with the
robot in the middle, and rollouts on it are capped at 38.5 s so that even a
robot walking 0.5 m/s cannot reach the edge (2.5x the best gait when this was
set; stiff-servo gaits now do about 1 m/s and can, and leaving the floor fails the
rollout). Its
heightfield costs each worker process about 0.2 GB of memory.

### The race course (`--terrains course`)

The real race is one 3 m run over three 1 m sections of different surfaces,
with one ramp up and down, between walls 1.5 m apart. `course` is the generic
model of it, written before the surfaces were known (design and verified
MuJoCo facts in `experiments/course_design.md`). Its placeholder surfaces stay
so that `course-fl` / `course-legs` keep replaying; the real course is `lab` and,
with the real start, `race` (next two sections), and everything here applies to
all three unless it says otherwise:

* **Forward is world +y** (the robot spawns facing +y at the origin; the
  start line is y = 0, x is sideways). Slot k, y in [k, k + 1) m, carries
  section `k mod 3` of (`linoleum`, `carpet`, `flat`), so the pattern repeats
  every 3 m over a 50 m runway ahead; the 50 m behind the start is one pad
  with the first section's surface, so the whole robot starts on one surface.
  Every section is its own box with its own friction, torsional friction and
  `condim` (priority 1, as the single floors), 40 m wide; a foot astride a
  border gets a contact from each box.
* **Why repeated, not extended:** fitness is distance in 15 s and gaits do
  4-5 m (10-17 m under a stiff servo), so with "extend the last section" the
  score would be dominated by whichever surface came last. Repeating keeps the
  three surfaces equally weighted and a friction change every metre at any
  speed. The first 3 m, what the race clock sees, are exactly the real course.
* **The ramp** (`--ramp DEG RUN AT`): two sloped boxes, up then down, slope
  `DEG` (0 = none, at most 30), horizontal run `RUN` per side and the foot
  `AT` metres from the start line (at least 1 m). It appears once, rests on
  the section under its foot and carries that section's friction. Default:
  none. **The carpet step** (`--course-step M`, at most 1 cm) raises the
  `carpet` section, so a foot meets a real edge at its borders.
* **Rollouts are capped at 32.8 s** (32.57 s on `race`; the 50 m runway at a
  1.5 m/s bound; `--race`'s 30 s fits); leaving the runway or the 40 m width fails the
  rollout like leaving the rugged floor. The section boxes take the colour of
  the surface they carry in each rollout, with no effect on the physics.
* **Fitness and the race clock are unchanged.** The 3 m are measured
  horizontally along the start heading (not along the slope), what a tape on
  the floor measures; the clearance and leg rules apply as on any floor
  (clearance is the vertical gap to the local floor, a slight overestimate on
  a slope). A course rollout costs about 14% more than one on the plane.
  `flat` stays a preset and in every `replay`/`report` table, for comparing
  with other groups' times (one reported 13 s; another team later reported 5.8 s
  in simulation, on linoleum as the user recalls, `METHODOLOGY.md` section 9.17);
  course scores are not comparable with four-floor
  scores (no rugged floor, other frictions).
* **Randomising the course** (`--randomize-course`, implies `--randomize`):
  per rollout, the section order is shuffled, every surface's sliding friction
  is drawn from 0.3-1.2 (`--course-friction LO HI | off`; the absolute band
  replaces the +-20% scale on the course, the scale still applies to plain
  floors of the same run) and its torsional friction from 0.005-0.05
  (`--course-torsional`), and a ramp is placed in half of the rollouts
  (`--ramp-probability P`, systematic: exactly floor or ceil of K x P of every
  K draws) with slope 5-15 deg (`--ramp-angle`), 0.3-0.5 m runs
  (`--ramp-run`) and its foot 1-2 m from the start (`--ramp-at`);
  `--no-course-shuffle` keeps the nominal order. Permutations rotate so that
  every surface sits in every slot once per three rollouts. These draws come
  after the old ones, only when the course block is on, so every old run's
  validation set and exact resume are unchanged. `--validation-samples K`
  (default: `--randomize-samples`) sizes the fixed set champions are checked
  on; the check runs one scenario per worker, so 13 rollouts cost about as
  much as one. `--randomize-samples 4` is enough on a course (4 rollouts per
  gait instead of 12 on four floors).
* **Replay and report:** `replay --scenario N` replays validation scenario N
  of a randomised run (0 = nominal; one that names sections only on a course
  with the run's own sections in the run's own order, so name it with
  `--terrains`), `--random-course SEED` a fixed random
  course (`report` too, so every champion meets the same one), `--ramp` puts
  a nominal ramp on the course, `--friction` sets every section. `replay`
  prints `lane m`, the narrowest lane centred on the start line that held
  every part of the robot (the real lane is 1.5 m; walls are not modelled);
  `report` measures it but keeps its one-column-per-floor table.
  `experiments/heldout.py course` tests champions zero-shot on the nominal
  course plus 12 random courses (6 with a ramp).
* Calibration: a course has no friction of its own; measured values for
  `linoleum`, `carpet` and `flat` reach its sections by name.

### The real course (`--terrains lab`)

`lab` is the same course model with the real surfaces (lab sessions of 28-30
October, `experiments/real_course.md`; design and probes in
`experiments/surface_design.md`; numbers in `METHODOLOGY.md` sections 4.6 and
9.15). Anything not said here is as on `course`, including the 32.8 s cap.

* **Sections:** `cardboard` (friction 0.35, top at 4 mm), `turf` (0.40, 8 mm)
  and `bumpmat` (0.70, flat base at 3 mm). The frictions are literature values
  and the 4 and 8 mm are assumptions until the lab measures them. The nominal
  order is a placeholder: **the real robot starts on the mat** (30 October, the
  `race` preset below) and the order of the other two is open. `--course-order NAME NAME NAME` sets
  the nominal order (and switches the shuffle off unless `--course-shuffle` is
  given); `--section-height NAME M` sets a section's height, at most 1 cm.
* **The ramp is tied to the turf** (`ramp_in`): 10 deg, 0.5 m up and 0.5 m down,
  no flat top, crest 8.8 cm, its foot at the start of the turf's slot under
  every section order, with the turf's friction. `--ramp-in SECTION DEG RUN
  OFFSET` ties a nominal ramp (`--ramp` unties it again); `--ramp-top M` adds a
  flat top, a third box built only when the nominal top is above 0. On `lab`,
  with the turf drawn into the first slot, the ramp's foot is on the start line
  and the robot drops onto the slope at t = 0 (`race` refuses that).
* **The mat is exact geometry**, not a friction value: strips with grooves
  across the course and stepped, rounded pyramids of 5, 7 and 9 mm
  (`BumpPattern`), as 18 strip boxes + 540 mesh bumps per 1 x 1.5 m patch, two
  patches (the first two occurrences of the mat's slot, 1116 geoms), all in one
  static body `bumpmat` that is moved per rollout. `--bumps PATTERN|off`,
  `--bump-strips across|along`, `--bump-patches N` and `--bump-seed N` change
  it; all four are stored in `config.json`, so a run always rebuilds its own
  mat. Heightfields were rejected (MuJoCo tilts the contact normals).
* **What the rules see on the mat:** inside a patch the floor height is the
  plane through the bump tops, 12 mm up (so "2 cm above the floor" means 2 cm
  above the tops, a conservative reading between bumps; a body 2.5 cm above the
  strips reads 1.6 cm). Everywhere else a mat slot is its flat slab at 1 mm
  with the mat's friction: the pad behind the start, outside the 1.5 m width and
  from the third occurrence on (past 6 m, which the 3 m clock never sees). So a
  mat drawn into the first slot of `lab` starts the robot on a smooth pad with
  the bumps beginning at the start line; the real standing start on the mat is
  the `race` preset below.
* **Randomising it:** `--randomize-course` alone draws the generic bands of the
  previous section. The lab's are given by flags (`experiments/lab_runs.sh`;
  the same values are `evolve.LAB_COURSE_BLOCK`, used by `replay` / `report`
  `--random-course` and `experiments/heldout.py lab`): sliding friction
  `cardboard` 0.25-0.50, `turf` 0.25-0.60, `bumpmat` 0.45-1.00
  (`--course-friction-of NAME LOW HIGH`, repeatable;
  `--course-torsional-of` likewise), torsional 0.005-0.03 (acts on the grass and the mat only:
  the cardboard is condim 3, sliding only), the ramp always on
  at 8-12 deg and 0.45-0.55 m per side. `--ramp-offset LOW HIGH` and
  `--ramp-top-band LOW HIGH` exist for a ramp the lab finds elsewhere in its
  section or with a flat top. `--bump-shift` shifts the mat by up to one pitch and
  turns it half round in half of the rollouts. `--bump-softness LOW HIGH` (lab
  block 0-1.5, at most 3) squeezes the bump tops, in mm beyond the rigid build's
  own penetration on the S12 probe's scale (a 0.055 kg brick loaded to 12 N:
  the lab's brick + bottle reads about a tenth of it; convert with
  `experiments/results/s12_softness/probe_a0.log`, section 3). A rollout's course
  is written into the compiled model and restored bit for bit, as on `course`.
* **Replay and report:** `lab` is in the default tables; `--random-course SEED`
  draws from the lab block; `--scenario N` works as on `course` (a `lab` run's scenario is refused on `race`, whose sections are in another order: use `--random-course`, whose course SEED is the same physical course on every run, each band on its own surface even when a run's `--course-order` differs from the preset's); `--ramp-in` ties
  a nominal ramp to a section of the course. `experiments/heldout.py lab` tests the champions
  of `LAB_RUNS` zero-shot on the nominal course + 12 random ones (seed 2028).
* **Calibration:** `terrain_friction` takes `cardboard`, `turf` and `bumpmat`
  by name; `lab` has no key of its own (`calibration.example.json`).
* **Foot switches:** `Scenario.switch_*` (delay, threshold, gap, flip, debounce,
  all ideal by default) and `Randomization.switches` make the `-contact`
  network's switches realistic. There are no CLI flags and no bands from a real
  sensor yet.
* **Not modelled:** the turf is a rigid sheet at an assumed loaded height of
  8 mm (the real turf is 14 mm thick unloaded). In the probe softness alone
  stalled nothing, but a firm top 2-3 mm higher stalls `race24-legs-forever` and
  `course-fl` in the nominal order
  (`experiments/results/s6a_turf_probe/probe_summary.md`), so the loaded height
  is measured on the next lab day, right after the bridge's steps (`LAB_CHECKLIST.md` 7.6), and
  `race` draws a height band meanwhile. Also not modelled: the walls (`lane m`
  reports the lane needed), a lip at the ramp's foot, sheets that slide. Unequal
  sections are not needed (all are 1 m, 30 October).
* **Cost:** a 15 s rollout takes 2.2-2.7x the plane (T61), one world build 35 ms.

### The race preset (`--terrains race`)

`race` is `lab` with the start the user described on 30 October: the robot
stands on the mat, which is the first section, and walks over the other two
(design: `experiments/surface_design.md` S14; decisions and reasons:
`METHODOLOGY.md` section 9.16). Surfaces, heights, ramp and bands are `lab`'s;
anything not said here is as in the previous section. `lab` itself is
unchanged, so that the four runs trained on it keep replaying. `race` is not in the default tables:
name it with `--terrains`. (In the simulator the robot still spawns as ARIEL does,
low on its belly, and rises within the first second of the rollout; the real robot
starts standing.)

* **Order:** `bumpmat`, `cardboard`, `turf` with the ramp. The order of the last
  two is still unknown (`LAB_CHECKLIST.md` 7.6), so training draws both.
* **The start line lies 0.40 m into the mat** (`Terrain.start_offset`): slot k
  covers y in [k - 0.40, k + 0.60) m, so the mat ends at y = 0.60 m and the 3 m
  of course at y = 2.60 m. The compiled race body at spawn reaches y -0.337 to
  +0.537 m, so the whole robot stands on the mat, 0.063 m from each of its ends.
  The slabs, the pad behind the mat (it ends at y = -0.40 m), the bump patches,
  the ramp, the floor height, the spawn (highest floor within 0.55 m, not 1 m,
  so it does not clear the ramp ahead), the runway edge and the cap (32.57 s)
  all follow it. At offset 0, `lab` and `course`, the code computes the old
  numbers exactly.
* **The mat is 1.6 m wide** on `race` (`bump_width`; `lab` keeps 1.5 m), so that
  the per-rollout shift leaves no flat stripe along a wall.
* **The ramp** is tied to the turf as on `lab`: its foot is at y = 0.60 or
  1.60 m, never under the robot. A course that would put the turf in the first
  slot is refused by `Terrain` (nominal order), `preflight` (a block whose draws
  could do it) and `course_layout` (any other scenario).
* **`--course-keep-first`:** the shuffle keeps the first section in slot 0 and
  draws the other two in both orders: exactly 6 and 6 of 12 scenarios, 2 and 2
  of 4, with the same random numbers as the plain shuffle. On `race` a shuffle
  without it is refused.
* **`--section-height-of NAME LOW HIGH`** (repeatable) draws one surface's height
  per rollout, by section name, at most 1.6 cm (`--section-height`, the nominal
  height, stays at most 1 cm). Drawn after everything else, so adding it changes
  no other number. `race` uses `--section-height-of turf 0.006 0.014`: the turf's
  firm top at 6-14 mm around the nominal 8 mm, an assumption until the loaded
  height is measured. The turf stays a rigid sheet; no soft pile is modelled.
* **The bands** are `evolve.RACE_COURSE_BLOCK`, used by `--random-course` and
  `experiments/heldout.py race`: `lab`'s, by surface, plus the two above. A fresh
  run gives them by flags (`experiments/race_datasheet_run.sh`), since
  `--randomize-course` alone keeps the generic bands. A branch of a `lab` run
  inherits them, each band following its surface by name. `runs/race-legs` was
  made with these flags on 30 October (`experiments/race_branch_run.sh`):

  ```bash
  uv run python -m hexapod.evolve --name my-race-branch --branch-from runs/lab-legs-forever --terrains race --course-keep-first --section-height-of turf 0.006 0.014 --generations 300 --workers 4
  ```

* **Replay and report:** `report --race --terrains race`, `replay RUN --terrains
  race --random-course SEED --race`; `--scenario N` only for a run whose own
  course is `race`. `experiments/heldout.py race` tests the champions of
  `heldout.RACE_RUNS` on the nominal course + 12 random ones (seed 2029).
* **The race clock is unchanged**, the core's 3 m along the start heading. At
  that moment the robot's rear is about 2.66 m along, past the end of the course,
  so the time is conservative; judged at the robot's front the finish would be
  about 2.06 m of core travel. The rule is still unknown (FILL-Q8). Fitness and
  penalties gain no term either.

## Experiment plan (the first experiments, done)

These are kept as examples. The run names are taken, so use your own `--name`.

```bash
# Evolve on flat terrain
uv run python -m hexapod.evolve --name flat-short --terrains flat

# Test on linoleum, carpet and rugged terrain
uv run python -m hexapod.replay runs/flat-short

# Re-evolve on several terrains, or with randomised friction
uv run python -m hexapod.evolve --name multi-short --terrains linoleum carpet rugged_carpet
uv run python -m hexapod.evolve --name randfric-short --terrains --randomize-friction 0.3 1.2

# Compare leg length, hinge angle, foot material
uv run python -m hexapod.evolve --name flat-long --morphology long
uv run python -m hexapod.evolve --name flat-knee45 --morphology knee45
uv run python -m hexapod.evolve --name lino-grippy-feet --terrains linoleum --foot-friction-scale 2.0
uv run python -m hexapod.report
```

Each run writes `runs/<name>/`: `config.json`, `history.csv` (appended every
generation), `best.json` (champion genome, decoded gait, per-terrain result),
`fitness.png`, `checkpoint.pkl` (for `--resume`) and `database.db` (every
individual, logged by ARIEL's EA engine; use `time_of_birth` as the
generation).

Ctrl-C stops a run and still saves the best gait found so far (`best.json`
then has `"interrupted": true`; while a run is going it has
`"in_progress": true`). Re-using a run name needs `--overwrite`, which
deletes that run's previous results first. `replay` uses the duration the run
was evolved with unless `--duration` is given.

## The bridge to the real robot

`bridge/` takes a stored champion to the Pi: an exporter, a numpy-only gait runtime, a 50 Hz control loop
and drivers for the servo and IMU chips, one tool per lab step, and a dry run in the simulator. **None of it
has run on the Pi or the robot.** It is tested against fake chips written from the datasheets and in the
simulator, which is not the same thing. No gait in `gaits/` is cleared to race. The lab guide, with the safety
rules and what must be verified first, is `bridge/README.md`.

```bash
# on the Mac
uv run python -m bridge.export runs/<run> -o gaits/<name>.json                   # --steering-gain 2: CPG only
uv run python -m bridge.dryrun gaits/<name>.json --terrain race flat             # exact: 0.0 rad against training
uv run python -m bridge.dryrun gaits/<name>.json --terrain race --mode raw       # the real sensor arithmetic
uv run python -m bridge.dryrun gaits/<name>.json --terrain race --mode loop      # also the real loop, on fake chips
uv run python -m bridge.lab run gaits/<name>.json --fake --cap 3                 # practise any tool: nothing moves
uv run pytest -q tests/test_bridge*.py

# to the Pi, on a USB stick (or by rsync once its address is known: guide section 4)
COPYFILE_DISABLE=1 tar --exclude __pycache__ --exclude bridge/dryrun.py --exclude bridge/export.py -czf /Volumes/STICK/bridge_run.tar.gz bridge gaits

# on the Pi, in ~/bridge_run, in this order
python3 ~/bridge_run/bridge/stop.py            # practise it first, from a fresh login; the same in an emergency
python3 -m bridge.lab check                    # no motion
python3 -m bridge.lab identify                 # one channel at a time, +-5 deg; writes robot.json
python3 -m bridge.lab imu                      # you move the core
python3 -m bridge.lab scale                    # one joint, by protractor
python3 -m bridge.lab sine                     # one leg, against the predicted servo models
python3 -m bridge.lab stand                    # six legs, then a tripod
python3 -m bridge.lab run gaits/<name>.json --cap 5
```

## From simulation to the real robot

The workflow follows the plan in our slides: measure, simulate around the
measurements, evolve and branch, then build and tune.

**1. Measure and calibrate.** ARIEL's hinge is a soft servo (`kp = kv = 1`, no
torque limit): joints lag their command by about a second and only reach
about 20% of the commanded swing at the evolved ~0.8 Hz. Every gait evolved on
this servo depends on that, and most of them stop working with a stiff,
torque-limited servo. Later runs (`race-ds-legs`, `race-clean-*`, `weak-*`) trained
on assumed stiffer servos instead, and the real servo is still unmeasured.
Before trusting speeds or comparing bodies, measure the real robot and put the
values in a calibration file:

```bash
cp calibration.example.json calibration.json   # then fill in your measurements
uv run python -m hexapod.evolve --name calibrated --calibration calibration.json --terrains linoleum carpet rugged_carpet
uv run python -m hexapod.replay runs/marathon --calibration calibration.json   # old champions under the measured model
```

`calibration.example.json` lists every value (servo gain, damping and torque
limit, speed, command delay, battery/payload mass, floor friction) with how
to measure it. Every key in the file overrides the run's own value, so leave
out what you have not measured; as it stands it holds the default settings (ARIEL's, plus our 5.82 rad/s speed limit) and
changes nothing for runs evolved with default settings. With a torque limit
the servo behaves like a DC motor: full torque at standstill, falling to zero
at the no-load speed, so joints can't move faster than the real servo.
`servo_armature` and `servo_frictionloss` add the servo's gearbox (reflected
rotor inertia and gear friction), which ARIEL's hinge lacks; without them a
stiff servo swings the light legs unrealistically fast. Delays are simulated
to the nearest 2 ms.

**How much the servo matters.** With a stiff servo shaped like the datasheet
(`experiments/datasheet_servo.json`, plus a gearbox in
`experiments/geared_servo.json`; both assumptions until measured) evolved
gaits are several times faster than with ARIEL's soft servo: about 0.7-1.2
m/s instead of 0.2-0.35 m/s (that is with our speed limit on; with it off the soft
motor reaches about 0.55 m/s). An independent check found this is real for the
model, not a simulator exploit: the hips swing the sprawled legs flat along
the floor at nearly the servo's no-load speed, so body speed is roughly hip
speed x the 0.2-0.3 m lever to the foot. How fast the real robot is depends
mostly on the real servo's speed under load, which is the first thing to
measure.

The calibration is stored with the run. `replay` and `report` use it on every
floor, including ones the run was not evolved on, and branches keep it.
`--calibration` on `replay`/`report` puts another file on top.

**2. Randomise around the measurements.** `--randomize` rolls every genome out
under a few perturbed conditions per terrain: friction ±20%, servo strength
±15%, up to 30 ms extra delay, up to 0.2 kg extra payload, a random start
phase, and one of three bump layouts on rugged terrain
(`--randomize-samples K`, default 3). Random-friction floors
(`--randomize-friction`) get the same draws. The whole generation shares the
same draws, so no genome wins by luck. Champions are re-checked on a fixed set
(nominal plus K fixed draws), so a lucky generation can't crown one either;
restarts also judge progress on that set. This addresses Emre's concern that
randomisation keeps weak offspring alive. In `history.csv` and `fitness.png`,
`best` and `best_ever` remain scores under that generation's draws;
`champion` is the validated one. On the race course `--randomize-course`
adds the section order, per-surface frictions and a ramp to every draw, and
`--validation-samples K` sizes the fixed set (see "The race course").

**3. Evolve and branch.** Start a run from another run's best gait with
different settings. The CMA-ES search starts at that gait with a small step
size (`--sigma0`, default 0.1 for branches):

```bash
# Harden the marathon gait: randomised conditions and gyro steering, no
# restarts (marathon has them, but a restart would leave the marathon gait)
uv run python -m hexapod.evolve --branch-from runs/marathon --name robust-repeat --randomize --steering --stall-generations 0 --generations 80   # how runs/marathon-robust was made; that name is taken
# Test another body with the gait found at generation 300
uv run python -m hexapod.evolve --branch-from runs/marathon --from-generation 300 --morphology long_thigh
```

Settings you don't give are copied from the parent, including its
calibration and restarts (`--stall-generations 0` turns restarts off).
Exceptions: the run length (`--generations`, default 100, or `--forever`)
and `--workers`. The new run's `config.json` records where it came from, and
every setting that changed, under `branched_from`. `--from-generation` reads
the parent's ARIEL databases; for a randomised parent it re-scores the top 8
gaits up to that generation on the parent's fixed validation set, because
their training scores came from different random draws. A branch can't change
`--symmetry`, because the genomes would not fit, and can't overwrite its
parent.

`runs/marathon-robust` is that first example (80 generations). On 12
conditions none of the runs trained on (friction ±25%, servo ±15%, up to
40 ms delay and 0.25 kg payload, random start phase, unseen bump layouts)
times 3 floors, 30 s each: its body came closer than 2 cm in 23 of 36
rollouts against 32 of 36 for `marathon`, its drift stayed within 3 cm
(`marathon`: 11-25 cm), and it was about 1 to 2.4 s slower over 3 m.

**4. Onboard behaviour for the real robot:**

* `--steering [GAIN]`: gyroscope steering. The robot reads its heading and
  lengthens the stride on one side to correct it. At the default gain of 2
  the marathon gait's sideways drift over 30 s drops from 31 cm to 1 cm, for
  0.16 s on the 3 m time. Gains above about 4 slow it down.
* `--soft-start S`: ramp the gait up over S seconds. Reduces the heading kick
  of the first steps, but less reliably than steering.
* `--measure-from S`: count distance and drift from where the robot is after
  S seconds, so a fall or lunge forward at the start earns nothing (the
  professor's suggestion). The course direction stays the heading at the
  start, as for steering and the race, so veering early still costs.

**Leg spacing and speed (13 October).** `experiments/spacing_speed.py`
evolves a grid of bodies (thigh bricks x spine spacers, 45 degree knee) with
the leg rule under ARIEL's servo, the datasheet-like servo and the geared one.
The best body, 45 degree knee + 1 thigh brick + 1 spine spacer, wins under
every servo (3 seeds with ARIEL's servo). Its refined gait `runs/fast-k45t1s1`
covers 3 m in 10.7 / 12.2 / 13.1 s (linoleum / carpet / rugged carpet) with
`steering_gain` 2 and is the most robust in `experiments/heldout.py`.
Details and caveats are in `METHODOLOGY.md` section 9.9. Later the same day
the real 1.5 m lane capped the body at 2 thigh bricks + 2 spine spacers (24
bricks); its hardened gait `runs/fast-l-robust` covers 3 m in 11.3 s on
ARIEL's default floor (sections 9.10-9.13).

**The race clock.** `replay --race` and `report --race` run 30 s rollouts
(unless `--duration` is given) and show the time to cover 3 m from the start
position along the start heading (column `3 m in`), the actual competition
metric; on a course the 3 m are horizontal, whatever the ramp. `replay` also
shows the lane the robot needed (`lane m`, 1.5 m in the real race).

**5. Harden on the race course (29 October).** The course model exists
(`--terrains course`, above). Zero-shot, without any course training,
`fast-l-robust` keeps its times and both rules on the six random courses
without a ramp (of 12) and stalls on the two steepest ramps (12-15 deg); the
ramp, not the frictions, is what needs training (`METHODOLOGY.md` section
9.14). The first hardening runs finished the same day, with the ramp always on at
8-12 deg. `course-fl` (CPG, from `fast-l-robust`, that day's champion) reached
+2.07 and stalls on the steeper ramps. `course-legs` (network, from
`race24-legs-forever`) reached +3.42, but its legs come closer than the 1 cm rule.
The commands, for `course-fl`:

```bash
uv run python -m hexapod.evolve --name course-fl --branch-from runs/fast-l-robust --terrains course --randomize-course --randomize-samples 4 --validation-samples 12 --ramp-angle 8 12 --ramp-probability 1 --generations 1000 --workers 8   # how runs/course-fl was made; the name is taken, so use a new --name to repeat it
uv run python -m hexapod.report --race --terrains flat linoleum carpet rugged_carpet course
uv run python -m hexapod.replay runs/course-fl --terrains course --scenario 3 --race   # one validation course
uv run python experiments/heldout.py course course-fl   # after adding the run to RUNS and COURSE_RUNS in experiments/heldout.py
```

The branch keeps the parent's calibration, steering and leg rule, trains on
the course alone (about 96 + 13 rollouts per generation) and is scored on
`flat` as well in the report, for the 13 s comparison.

**6. Harden on the real course (30 October).** Zero-shot on `lab`
(`METHODOLOGY.md` section 9.15) the ramp again decides: every DNF but one is a
stall on it (`race24-legs-forever` gets over the 10.6 deg ramp at the start line
after 17 s, drifts, lane 2.80 m, and reaches only 2.68 m in 30 s). `course-legs`, the network hardened on the generic course, finishes 11 of
12 random courses in 10.5-12.1 s but touches its legs on all of them, has its
body under 2 cm on 11 of 12 (on 9 only for moments over the mat, where the rule
reads to the bump tops; on 2 on the ramp) and needs more than the 1.5 m lane on 8; the CPGs stall on 4 or more. Four runs trained on
`lab` with the lab bands, 4 workers each (started 30 October 14:57; 300
generations, then on through `experiments/train_forever.py`). All are stopped and
saved. Best validated scores, each on its own set: `lab-legs-forever` +3.21,
`lab-fl-forever-b2` +1.91, `lab-cpg-forever` +1.33, `lab-contact-forever` +1.14.

```bash
bash experiments/lab_runs.sh   # lab-fl, lab-legs, lab-contact (branches), lab-cpg (fresh search); running it while they run starts duplicates
pkill -TERM -f experiments/train_forever.py   # stop them; each saves first; the script continues them exactly
uv run python experiments/heldout.py lab   # the champions of `heldout.LAB_RUNS` on the nominal course + 12 random ones (zero-shot but for the four lab runs)
uv run python -m hexapod.report --race --terrains flat linoleum carpet rugged_carpet course lab
uv run python -m hexapod.replay runs/lab-legs --terrains lab --scenario 3 --race
# the race preset (surface_design.md S14). The next line holds the flags `race-legs` was made with on 30 October (through experiments/race_branch_run.sh). That run is stopped and the name is taken, so a new branch needs a new --name
uv run python -m hexapod.evolve --name my-race-branch --branch-from runs/lab-legs-forever --terrains race --course-keep-first --section-height-of turf 0.006 0.014 --generations 300 --workers 4
uv run python -m hexapod.report --race --terrains race
uv run python -m hexapod.replay runs/lab-fl --terrains race --random-course 7 --race
uv run python experiments/heldout.py race   # nominal race course + 12 random ones (seed 2029)
```

Each branch keeps its parent's settings and starts at its champion with
sigma 0.1, so what `course-fl` / `course-legs` learned about the ramp stays;
`lab-contact` also gets the `--randomize` its parent never had. Their scores are
on the shuffled order and the unmeasured frictions and heights, and do not
compare with `course` or four-floor scores. The branch above put `lab-legs` on the
real start (`race-legs-forever`, validated +3.01, on the soft servo), with the mat
first and the turf's height drawn; the other three were not branched. To go on until
stopped, start it through `experiments/train_forever.py` with the same options,
as `experiments/lab_runs.sh` does. Once the lab numbers
exist: set the heights, replace the frictions, narrow the bands, fix the order
after the mat with `--course-order` and branch again.

**7. Fast gaits under stiff servo guesses (31 October to 2 November).** Runs on
`race` under the assumed datasheet servo reached about 3.2 s but broke the rules.
Judging the rules up to the 3 m line (`--rules-until`, above) gave
`race-clean-legs-forever`, 3.63 s and clean on 9 of 12. A 12-hour unattended hedge
on a weaker guess, `experiments/weak_geared_servo.json`, gave the `weak-*` gaits
(`METHODOLOGY.md` sections 9.18 and 9.20). All of them are stopped and saved:

```bash
bash experiments/race_clean_runs.sh   # continues the three clean-score runs; running it while they run starts duplicates
pkill -TERM -f "train_forever.py race-clean"   # stop them; each saves first
bash experiments/weak_servo_overnight.sh   # continues the stored weak-* runs and can change their best.json, including weak-cpg-short-forever-b2; stops itself at 12 h, on a macOS heat warning or off mains power
uv run python experiments/results/weak_servo/times.py   # time the weak-servo gaits on the 12 race courses (about a minute)
uv run python -m bridge.export runs/race-clean-legs-forever -o gaits/race-clean-legs.json   # a gait for the robot
```

Next: run the bridge on the robot, fit the servo to the lab's measurements, choose
the gait, and train it on the fitted servo with varied top speed
(`METHODOLOGY.md` section 12).

Still open: the spine hinge and gripping feet from the slides; on the course,
the measurements of `LAB_CHECKLIST.md` section 7 (frictions, the turf's loaded
height, section order, the ramp's foot edge, mat compliance, which part of the
robot must cross the line).

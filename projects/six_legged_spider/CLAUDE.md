# CLAUDE.md — Six-legged ARIEL spider

Research project (Evolutionary Computing, "Robot Olympics": walk 3 m as fast
as possible, later on a real ARIEL modular robot). Hand-designed hexapod body,
gait evolved with CMA-ES in MuJoCo. See `README.md` for usage.

## Hard constraints

- **Every walking simulation lasts >= 15 simulated seconds.** Enforced by
  `MIN_EVAL_SECONDS` in `hexapod/simulation.py` (`HexapodSim.rollout` raises)
  and `EvalSpec.__post_init__`. Never add a code path that steps the robot
  for less; tests in `tests/test_simulation.py` / `tests/test_evolve.py` pin it.
- **Body, world and EA engine come from ARIEL** (`ariel` pinned to commit
  `fdf454c` in `pyproject.toml`). Learning must stay an evolutionary algorithm
  (the one exception, at the user's request: `hexapod/ppo.py`, reinforcement
  learning kept strictly as a comparison baseline, never the race controller).
- Morphology: 6 legs, 3 per side, 12 hinges (hip = vertical axis, knee =
  horizontal axis), mirror-symmetric. Leg/spine lengths and hinge rotations
  are parameters of `HexapodConfig`, not hard-coded. Right-hand hinges roll
  the opposite way (`side * rotation` in `morphology._attach_leg`); a right
  leg is a left leg turned 180 degrees, not its mirror image.

## Layout

| file | owns |
|---|---|
| `hexapod/morphology.py` | `HexapodConfig`, `MORPHOLOGIES`, `build_hexapod()`, `LEG_NAMES`, tripod groups |
| `hexapod/terrain.py` | `Terrain` (single floor, or a course: `sections`, `section_length`, `height` = carpet step, `ramp_angle_deg`/`ramp_run`/`ramp_at`; `as_course`, `with_sections`, `to_dict` writes the 8 old keys + non-default course keys), `TERRAINS` (incl. `course` = linoleum, carpet, flat; `lab`; `race` = `lab` with the real start), `build_world()` (course: ARIEL's plane -> 50 m back-pad box, 50 `floor_k` boxes, 2 parked ramp boxes, one geom per static body, all priority 1), `spawn_height(terrain=)`, `floor_geom_ids`, `max_rollout_seconds`, pure course geometry (`CourseLayout`, `course_layout`, `ramp_boxes`, `course_floor_height`, `course_spawn_height`) and the `COURSE_*` constants; the real course: presets `cardboard` / `turf` / `bumpmat` / `lab`, `DEFAULT_TABLE_TERRAINS`, tied-ramp fields (`ramp_in`, `ramp_offset`, `ramp_top`, `ramp_surface`, `ramp_top_box`), per-section bump fields, `BumpPattern`, pure `bump_patch_geometry`, `_add_bump_body`, `bump_geom_ids`, `bump_contact_params` + `BUMP_SOFTNESS_TABLE`; the race course (S14): preset `race`, `Terrain.start_offset`, section field `bump_width`, `course_edges`, `COURSE_START_SPAWN_RADIUS_M`, `MAX_SECTION_HEIGHT_M`; `Terrain.pile` is the S6a probe's field (validated and serialised, no consumer: nothing reads it, the probe has its own copy) |
| `hexapod/controller.py` | `GaitEncoding` (genome <-> `GaitParams`), `OscillatorController`, `NaCPGController`; non-CPG `NeuralEncoding`/`NeuralController` and the per-leg shared network `ModularNeuralEncoding`/`ModularNeuralController` (`MODULAR_CONTROLLERS`); `encoding_for(controller, symmetry)` |
| `hexapod/simulation.py` | `HexapodSim.rollout()`, `RolloutResult.fitness`, servo sign calibration; `Scenario` (6 old + 6 course + 4 surface + 6 switch fields + `section_heights`, `from_dict`), `FootSwitches`; course support: `_apply_course`/`_write_course` (per-scenario in-place model writes, restored in `rollout`'s `finally`), `floor_height`, `_left_the_terrain` course edge rule, `foot_contacts` over every floor geom and the mat's, `foot_switches` (what `-contact` networks read), `rollout(measure_lane=True)` -> `RolloutResult.lane`; the rules window: `SimConfig.rules_until_m` / `rules_penalty`, `RULES_BODY_FROM_SECONDS`, `DEFAULT_RULES_PENALTY`, `WORST_RULES_COST`, `RolloutResult.window_*`, `judged_*` |
| `hexapod/evolve.py` | `EvalSpec`, `Evaluator`, `evolve()` (pycma + `ariel.ec.EA`), CLI; `CourseRandomization`, `Randomization.course`/`validation_samples`, `Randomization.draw` (old draws, then the course tail), `random_course(seed)`, `preflight` course checks, the course flags (`--ramp`, `--course-step`, `--randomize-course`, band flags, `--validation-samples`); `LAB_COURSE_BLOCK`, `RACE_COURSE_BLOCK`, `COURSE_BLOCKS`, `CourseRandomization.keep_first` / `.section_height` (`--course-keep-first`, `--section-height-of`), `_followed_band` (per-surface bands by section name on a branch), `SwitchRandomization` / `Randomization.switches` (no CLI flags), the real-course flags (`--ramp-in`, `--ramp-top`, `--course-order`, `--section-height`, `--bumps`, `--bump-strips`, `--bump-patches`, `--bump-seed`, `--course-friction-of`, `--course-torsional-of`, `--ramp-offset`, `--ramp-top-band`, `--bump-shift`, `--bump-softness`); `EvaluationPool.evaluate` splits a champion check into one job per scenario (`_merge_scenario_parts`, bit-identical) |
| `hexapod/neat.py` | NEAT on the per-leg network: `NeatGenome` (subclass of ARIEL's `cppn_neat.Genome`, fixes its crossover/cycles/RNG), speciation, compiled `Phenotype`, `NeatController`, loop on `ariel.ec.EA`; runs `runs/<name>` with `best.json["algorithm"] == "neat"`; `--race` |
| `hexapod/ppo.py` | PPO comparison baseline on the per-leg network (torch): `PpoController`, `FitnessReward` (per-step rewards summing exactly to `RolloutResult.fitness`), runs in `runs/ppo/<name>`; `--race`; `--tuned` (decisions at 10 Hz, privileged critic, ...; every option defaults to the original, old runs resume bit-identically; checkpoint history rows keep the original 17 columns, new diagnostics under `checkpoint['diagnostics']`) |
| `hexapod/replay.py` | re-evaluate a champion, mp4, viewer; `--scenario N` (validation scenario of best.json; `check_scenario_surfaces` refuses one that names sections on a course with other sections or another order), `--random-course SEED` (draws from `COURSE_BLOCKS`, the same physical course on a reordered run: `evolve.on_own_sections`, also in `report` and `heldout`), `--ramp DEG RUN AT`, `--ramp-in SECTION DEG RUN OFFSET`, `--friction` on a course sets every section; default tables `DEFAULT_TABLE_TERRAINS`; `lane m` column; helpers `with_ramp`, `with_ramp_in`, `bumped`, `scenario_label`, `validation_scenario` |
| `hexapod/report.py` | cross-run comparison table (`--race`: time to 3 m); `--random-course SEED`, `--ramp`, `--ramp-in`; `champion_results(run, terrains, duration, calibration=None, *, scenario=NOMINAL, ramp=None)` (positional part fixed: experiments call it so) |
| `hexapod/calibration.py` | measured servo/mass/friction values (`--calibration`, `calibration.example.json`) |
| `bridge/`, `gaits/` | the path to the real robot, untested on hardware; `bridge/README.md` is the lab guide. Mac: `export.py` (`best.json` -> `gaits/<name>.json`; refuses nacpg, neural, neural-noclock, NEAT, PPO), `dryrun.py` (`--mode exact`, `raw`, `loop`, `--imu-errors`). Pi: `gait.py` (`load_gait`, `CommandShaper`), `mapping.py` + `robot.example.json` (`RobotMap`, the wiring), `imu.py`, `hardware.py` (PCA9685, LSM6DS33, battery ADC, potentiometers, read-only expander), `safety.py` (one stop path, guard process), `loop.py` (`ControlLoop`, `TickLog`), `lab.py` (`check`, `identify`, `imu`, `scale`, `sine`, `stand`, `run`, `stop`), `stop.py`; both: `fake_hw.py` (`--fake`). Tests: `tests/test_bridge*.py` |
| `experiments/heldout.py` | read-only held-out robustness test of the champions (fixed seed 2026; numbers quoted in `METHODOLOGY.md`); course block (`course` selector, `COURSE_RUNS`, `course_scenarios()` from its own seed 2027, nominal course + 12 random courses with the lane; the seed-2026 rows and the `i % 13` stride are untouched); lab block (`lab` selector, its own `LAB_RUNS`, `lab_scenarios()` from seed 2028 with `LAB_COURSE_BLOCK`; numbers in METHODOLOGY 9.15); race block (`race` selector, `RACE_RUNS` = `LAB_RUNS`, `race_scenarios()` from seed 2029 with `RACE_COURSE_BLOCK`; no numbers recorded yet); `main` skips an absent run of these two blocks |
| `experiments/cpg_vs_neural.py` | CPG vs neural controllers on the `fast-steer` body: rounds 1-4 at 300 generations, round 5 copies continued to 800 (`runs/cvn-*`, `*-800`); restartable, skips finished runs |
| `experiments/neat_ppo_runs.sh` | starts or continues the NEAT/PPO runs (tripod, contact; PPO also `--tuned`, 2 tripod seeds + contact) on the `cvn-*` protocol; running it while they run starts duplicates |
| `experiments/race24_neural.sh` | starts or continues the 24-brick race-body runs (`race24-legs`, `race24-contact` until stopped; `race24-cpg` 800 generations) |
| `experiments/lab_runs.sh` | starts or continues the four runs on `lab` (`lab-fl`, `lab-legs`, `lab-contact`, `lab-cpg`; 4 workers each, lab bands, 300 generations, then until stopped via `train_forever.py`); running it while they run starts duplicates |
| `experiments/train_forever.py` | continues a copy of a finished run until stopped (`runs/<name>-forever`), never restarting CMA-ES from random; after `--stall` (500) generations without a new lineage best, or on convergence, branches from the lineage's best run (`-b1`, `-b2`, ..., step size 0.1, seed 1000 + k) |
| `experiments/race_branch_run.sh` | starts or continues `race-legs`: branch of `runs/lab-legs-forever` onto `race` (soft servo, 4 workers), `train_forever.py`; running it while it runs starts a duplicate |
| `experiments/race_stiff_cpg_runs.sh` | starts or continues `race-cpg-24` and `race-cpg-short`: branches of `speed-geared-knee45-thigh2-spine2` and `speed-datasheet-knee45-spine1` onto `race`, keeping their assumed stiff servos, steering 2, 4 workers each, `train_forever.py`; running it while they run starts duplicates |
| `experiments/race_clean_runs.sh` | starts or continues `race-clean-legs` (branch of `runs/race-ds-legs-forever`, 8 workers), `race-clean-cpg-24` (of `runs/race-cpg-24-forever`, 5), `race-clean-cpg-short` (of `runs/race-cpg-short-forever`, 5) on `race`: `--rules-until 3 --rules-penalty 4 --legs-from-start`, 300 generations, then until stopped via `train_forever.py`; sourcing it starts nothing; running it while they run starts duplicates |
| `experiments/weak_servo_overnight.sh`, `experiments/weak_geared_servo.json` | unattended hedge for a weak real servo: `weak-cpg-short`, then `weak-legs`, branches of the clean-score runs on 1.0 N m + gearbox (a guess); stops itself at 12 h, or earlier on a macOS thermal or performance warning or off AC |
| `experiments/noslew_runs.sh` | starts `sprint-`, `hard-` and `fresh-noslew` in `runs/noslew/` (default motor without our command speed limit, for the 5.8 s comparison; not robot candidates, kept out of default report tables); each ends by itself |
| `experiments/race_datasheet_run.sh` | starts or continues `race-ds-legs`: a fresh `neural-legs` search on `race` under `experiments/datasheet_servo.json`, the race bands by flags, 6 workers, 300 generations, then until stopped; running it while it runs starts a duplicate |
| `experiments/spacing_speed.py` | leg spacing x servo model experiment grid (`runs/speed-*`; `experiments/datasheet_servo.json` / `geared_servo.json` = assumed stiff servo without / with gearbox) |
| `experiments/course_design.md` | the judged specification of the course model (17 Oct; verified MuJoCo facts, geometry, data model, draw order, task and test lists T1-T41); the code follows it, the docs describe the code |
| `experiments/real_course.md`, `experiments/real_course_photos/`, `experiments/real_robot_photos/` | dated record of everything the user said about the physical course and robot (surfaces, ramp, mat measurements, switches, the bricks), our photo observations marked (assumption), the open questions; overrides the presets' assumptions. `experiments/surface_design.md` is the judged design of the real surfaces (implemented 30 Oct; FILL names the lab answers still open; the code follows it, the docs describe the code). Evidence: `experiments/results/s12_softness/` (softness calibration, the 9.15 rows), `experiments/results/s6a_turf_probe/` (turf compliance) |
| `METHODOLOGY.md` | plain-language write-up of the whole project; update its numbers when results change |
| `PLAN.md` | improvement review and plan of 16 Oct 2026 (phases, ranked items, stop-doing list, open questions); evidence in `experiments/results/improvement_review_2026-10-16.json` and the read-only review scripts in `experiments/review_2026-10-16/` |

## Conventions

- Canonical joint order everywhere: `L1_hip, L1_knee, L2_hip, ... R3_knee`
  (`morphology.joint_names()`); legs numbered front (1) to rear (3).
- Controllers output **normalised** targets: hip > 0 = foot forward,
  knee > 0 = foot up, same on both sides. `HexapodSim.servo_signs` (measured
  on the model, not assumed) maps them to the mirrored servos. Resolve
  actuators by name, never by index.
- Genomes are in `[-1, 1]^D`; gene ranges and the tripod prior live in
  `controller._RANGES`.
- Rollouts step MuJoCo explicitly. Do not use `mujoco.set_mjcb_control`,
  ARIEL's `simple_runner` (seeds `data.ctrl` from a global RNG) or ARIEL's
  `Controller` (10 Hz, float-based tick detection) for evaluations.
- Forward is world **+y** at spawn (`HexapodSim._heading()`; left = -x, the
  core starts at the origin), so the course runs along +y and the start line
  is y = 0. Everything (yaw, steering, race clock, lateral, lane) still uses
  the measured t = 0 heading, never the axis.
- Fitness is maximised (metres); CMA-ES is told `-fitness`. A failed rollout
  (`RolloutResult.failed`: flipped, diverged, left a finite floor: the
  heightfield or the course runway/width, `_left_the_terrain`) scores
  `FAILURE_FITNESS` (with a rules window `FAILURE_FITNESS - rules_penalty * WORST_RULES_COST`). The race clock and `forward` are horizontal
  projections along the t = 0 heading (3 m on a ramp = 3 m of course).
- **The course model** (`TERRAINS["course"]`, `experiments/course_design.md`):
  a `Terrain` with `sections`; `start_offset` s in [0, L) puts the start line
  y = 0 s into slot 0 (default 0; `race` 0.40, whole robot on the mat): slot
  k (y in [kL - s, (k+1)L - s)) carries section `k mod n`, periodic over
  `COURSE_AHEAD_M` = 50 m, one back-pad box over the 50 m behind (ending at
  y = -s) with slot 0's surface; slabs, ramps, the mat body, `floor_height`,
  spawn, the edge rule and the cap follow s, and s = 0 computes the old
  floats. One ramp (two sloped boxes, up then down, resting on the slot under
  its foot; an absolute foot >= 1 m from the start line, a tied one, `ramp_in`,
  in its section's slot) at most; with s > 0 the ramp's section in slot 0 is
  refused by `Terrain` (nominal order), `preflight` (a drawn block) and
  `course_layout` (any other scenario). Per-section `height` (carpet step,
  <= 1 cm; a drawn `section_height` band up to `MAX_SECTION_HEIGHT_M` = 1.6
  cm) and the mat section's `bump_width` (1.5 m; `race` 1.6 m, so a shift
  leaves no stripe in the lane). A scenario's `course_order` and per-surface
  bands index the sections of the course it was drawn for: never apply a
  stored one to a course with other sections or another order (`replay
  --scenario` refuses; `--random-course` draws from the course's own block).
  Cap `max_rollout_seconds` = 49.25 / 1.5 = 32.8 s (32.57 s at s = 0.40;
  `--race` fits, `--duration 40` refused). Fitness, penalties and the race clock gain no term;
  clearance stays the vertical gap to `floor_height` (an upper bound on a
  slope); `flat` stays a preset and in every replay/report table (13 s
  comparison). Course scores never compare with four-floor scores. Walls
  are not modelled: `rollout(measure_lane=True)` -> `RolloutResult.lane`
  (replay/report/heldout only; `None` in training records). Foot pads
  (`foot_friction_scale`) are folded into every floor geom on a course
  (feet stay priority 0), unlike single floors (feet priority 2). A course
  has no calibration key: calibrate its sections by name. New Terrain /
  Scenario / Randomization fields have plain defaults (no factories) and
  `to_dict` writes a Terrain's new keys only when non-default, so old
  config.json / best.json / pickles are byte- and bit-identical
  (`tests/test_compat_guards.py` pins draws, loads and stored-champion
  replays).
- **`lab` vs `course`** (`experiments/surface_design.md`): `TERRAINS["course"]` is the generic placeholder of 17-29 Oct (linoleum, carpet, flat), untouched and kept for `course-fl` / `course-legs` (T42 replays them bit for bit, T43 pins the literal); `TERRAINS["lab"]` is the real course: `cardboard` 0.35 / 4 mm, `turf` 0.40 / 8 mm, `bumpmat` 0.70 / 3 mm, nominal order a placeholder. The three plain presets are "quick look" floors (no bumps on a plain `bumpmat`), outside `DEFAULT_TABLE_TERRAINS`. The ramp is tied (`ramp_in="turf"`, 10 deg, 0.5/0.5 m, offset 0): the effective foot always comes from `course_layout`, never `Scenario.ramp_at` (drawn and ignored). `--randomize-course` alone draws the generic bands on `lab` too: the lab's are flags (`experiments/lab_runs.sh`), `LAB_COURSE_BLOCK` holds the same values for `--random-course` and heldout. `cardboard` is condim 3, so the torsional band acts on `turf` and `bumpmat` only. Calibrate by the section names; `lab` has no key.
- **`race` vs `lab`** (`experiments/surface_design.md` S14, METHODOLOGY 9.16): `TERRAINS["race"]` is `lab` with the real start: `bumpmat`, `cardboard`, `turf` (same surfaces, heights and tied ramp; the order after the mat is FILL-Q7), `start_offset` 0.40 (whole robot on the mat, compiled body y -0.337 to +0.537 m), `bump_width` 1.6 m. `COURSE_BLOCKS["race"]` = `RACE_COURSE_BLOCK`: `lab`'s bands by surface name, `keep_first` (`--course-keep-first`; same RNG draws, 6:6 of 12, 2:2 of 4; a shuffle without it is refused on `race`), turf height band 6-14 mm (assumption; `CourseRandomization.section_height`, `Scenario.section_heights`, `--section-height-of NAME LOW HIGH`, drawn after every other draw, nominal cap stays 1 cm, band cap `MAX_SECTION_HEIGHT_M` 1.6 cm). A branch's inherited bands follow their surface by name (`_followed_band`), a random course's too (`on_own_sections`). The turf stays rigid: `Terrain.pile` has no consumer. Slab colours follow the section on every course (`geom_rgba`, no physics). `race` is outside `DEFAULT_TABLE_TERRAINS`.
- **The mat body** (`BUMP_BODY = "bumpmat"`): the only multi-geom static body. A section with `bumps` set builds strip boxes + stepped Reuleaux mesh hulls (3 mesh assets, 558 geoms per 1 x 1.5 m patch, `bump_patches` = 2 occurrences of its slot, 1116 geoms) in one body moved per scenario by `body_pos` / `body_quat` (`bump_shift` = shift + half turn; the layout itself is baked from `bump_seed`), priority 1 with the mat's friction and condim. They are NOT in `floor_geom_ids` (53 on `lab` too) but in `bump_geom_ids`, both marked in `_is_floor`. `bump_softness` (mm beyond the rigid 0.533 mm on the S12 probe's scale, a0 = 218 m/s^2, cap 3; not the lab's brick + bottle, which reads ~0.1 x) writes hull `geom_solref` through `BUMP_SOFTNESS_TABLE`; `None` or 0 = MuJoCo's defaults, bit-identical. The four bump keys are written to disk for a section with `bumps`, so a run always rebuilds its own mat. `BumpPattern` numbers are pinned by a literal (T44): changing them changes every lab run's world.
- **The envelope rule** (`course_floor_height`): `floor_height`, clearance and spawn use what is built: inside `layout.bump_windows` and the patch width, the plane through the apexes (`base + bump_height`, 12 mm on `lab`, so the 2 cm rule is measured to the bump tops); everywhere else on a mat slot the flat slab at `slab_height` (1 mm: the back pad, |x| > 0.75 m, past the last patch, >= 6 m). Never add the apex height to a whole mat slot (it would make the rule 3.1 cm over the pad). With `start_offset` 0 (`lab`), a mat in slot 0 starts the robot on the smooth pad; `race` (`start_offset` 0.40, S14) starts it on the mat itself.
- **In-place course mutation** (`HexapodSim._apply_course(scenario)`): resolve
  `terrain.course_layout(terrain, scenario, friction_override, foot_scale)`
  (pure; a bad scenario raises before any write), then `_write_course`
  writes `geom_friction`, `geom_condim`, `geom_pos[:, 2]` per slab, the ramp
  boxes' `geom_pos`/`geom_quat`/`geom_size` + `geom_rbound` + `geom_aabb`,
  and `qpos0[2]` (spawn follows slot 0's height); `geom_sameframe` of the
  ramp geoms is zeroed in `__init__` and again after every `mj_setConst`
  (`set_payload`). No recompile (~0.2 ms vs ~20 ms build). `rollout` applies
  the scenario and restores `NOMINAL` in its `finally` (same arithmetic on
  the same floats = bit-exact restore; T20 compares nine arrays). Old
  floors execute exactly the pre-course statements (`set_friction`). Never
  write `bvh_aabb`; never touch `geom_priority` after the build.
- **The body must not scrape the floor** (user requirement): after
  `STAND_UP_SECONDS`, the core + spine bricks must stay
  `SimConfig.min_body_clearance` (default 2 cm) above the local floor;
  violations cost `LOW_BODY_PENALTY + LOW_BODY_WEIGHT * body_too_low`.
  Clearance is measured geometrically (`HexapodSim.body_clearance`): MuJoCo
  contact margins change the physics, and `mj_geomDistance` is wrong on
  heightfields.
- **Legs must not hit each other** (user requirement, "stumbling"): with
  `SimConfig.min_leg_gap` set (CLI default 0.01 m for new runs via
  `DEFAULT_SPEC`; `None` for old runs, which keeps their scores), any two
  legs of one side closer than that after the stand-up second cost
  `LEG_GAP_PENALTY + LEG_GAP_WEIGHT * legs_too_close`. `HexapodSim.leg_gap`
  uses `mj_geomDistance` (fine between boxes) over `SAME_SIDE_LEG_PAIRS`
  with bounding-sphere culling; it only reads state. `rollout(measure_legs=True)`
  reports the gap without scoring it (replay/report always do).
- **The rules window** (`--rules-until M`, `--rules-penalty X`, user approved 31 Oct, METHODOLOGY 9.18): off by default. Set, `RolloutResult.fitness` judges both rules from each rule's start up to and including the first step the core is M ahead along the t = 0 heading (the race clock's projection), or the whole rollout if it never is, fractions of that window, at X times the old flat and fraction costs. The body rule's first judged state is at `RULES_BODY_FROM_SECONDS` (0.26 s, step 12: step k reads the state at (k + 1) dt; pinned), the leg rule follows `leg_gap_from_start` (a branch inherits it: without `--legs-from-start` the legs go unjudged for the first second, and the CLI prints a note). A failed rollout scores -1 - 11 X (`WORST_RULES_COST`), so a walker never ranks below a fall through the rules alone; only its distance term can (under -1: walking backwards or spinning, the same limit as without the window). It only reads the robot (physics bit-identical). `min_clearance`, `body_too_low`, `min_leg_gap`, `legs_too_close` stay the whole rollout's; the score reads `window_*`; tables read `judged_*` (the window's, or the whole rollout's without one). `SimConfig.to_dict` writes both settings only with a window on, and always both; `RolloutResult.to_dict` writes `window_*` only then, so every other record keeps its keys. A strength without a window is refused; `--rules-until off` drops an inherited window. `FitnessReward` (PPO) refuses it. Scores with and without the window, or at different strengths, never compare. The heldout row stays 9 long (`tests/test_course_evolve.py` pins it). Walls and the lane are not in the score. Real runs with it: `experiments/race_clean_runs.sh`.
- Validate settings in the dataclasses (`SimConfig`, `EvalSpec`,
  `EvolutionConfig`, `Terrain.__post_init__` for the course fields only,
  `CourseRandomization`, `Randomization`) and `evolve.preflight` (a course
  block needs a course terrain with the same section count; every course
  terrain of the spec is built once, 20 ms), so the CLIs fail with
  `error: ...` / exit 2 before any file is written. `--ramp`, `--course-step`,
  `--randomize-course` and the band flags (`--course-keep-first` and
  `--section-height-of` among them) need a course terrain (`course`, `lab`, `race`); the band
  flags imply `--randomize-course`, which implies `--randomize`;
  `--no-randomize-course` drops an inherited block; `--validation-samples`
  needs a randomisation.
- `hexapod/evolve.py` must not use `from __future__ import annotations`
  (ARIEL's `EAOperation` checks the real `Population` annotation).
- Runs can go on until Ctrl-C (`EvolutionConfig.generations=None`, requires
  `stall_generations` for IPOP restarts) and be resumed. All run state lives
  in `RunState`, pickled to `checkpoint.pkl` after every generation at the
  point "evaluated, CMA-ES not yet told"; anything new that the search
  depends on must go in `RunState` or resume stops being exact. A stop in
  the middle of a generation restores the last complete checkpoint.
  `python -m hexapod.evolve` re-imports itself as `hexapod.evolve` so the
  pickle does not reference `__main__`.
- Stops: `graceful_stops()` turns SIGINT/SIGTERM/SIGHUP into
  KeyboardInterrupt; the handler in `_run` ignores further stop signals while
  it saves, and always reloads the last checkpoint (the stop may land between
  `es.tell` and `es.ask`, inside a restart, ...). The checkpoint is saved
  before the history row is written, and `history.csv` is rebuilt from it on
  every resume. Workers are spawned with SIGINT ignored and exit when their
  parent disappears.
- Real-robot settings live in `SimConfig` (servo kp/kv/torque limit, gearbox
  `servo_armature`/`servo_frictionloss` added to the hinge dofs, control
  delay, payload, soft start, steering gain, measure_from), all defaulting to
  ARIEL's behaviour except `max_joint_speed` (5.82 rad/s command slew limit, ON by default; ARIEL has none; `null` turns
  it off), so old `config.json` files load unchanged. A stiff servo
  without a gearbox is not an exploit but overstates speed by ~25%; speed
  scales with servo no-load speed x the hip-to-foot lever. With a torque
  limit, `HexapodSim._advance` steps physics one 2 ms step at a time to apply
  the torque-speed line (ends at `max_joint_speed`); delays are applied at
  2 ms resolution by switching commands inside a control step. Everything
  (yaw, steering, race clock, lateral) uses the t = 0 heading; `measure_from`
  only moves the start point. Per-rollout perturbations are `Scenario`s
  (`HexapodSim.rollout(scenario=...)` restores the nominal model afterwards);
  `--randomize` draws them per generation from `RunState.friction_rng`
  (common random numbers) for terrains and random-friction floors alike.
  Under any randomisation, training scores never compare across generations:
  champions, IPOP stall progress and `--from-generation` picks all use the
  validation set (`_randomised`, `validation_scenarios`, `validation_frictions`).
  Draw order (`Randomization.draw`): the six old draws per scenario first,
  verbatim and never conditional; then, only with `Randomization.course`
  set, the course tail: one ramp phase per call (systematic sampling: exactly
  floor/ceil(K p) ramps per K), one `permutation(n)` per n scenarios rotated
  in between, `uniform(lo, hi, n)` friction and torsional bands, and the
  three ramp draws whether or not the ramp is on. The draw count depends on
  the configuration only, never on outcomes. `validation_samples` (`None` =
  `samples`) sizes the fixed set; `random_course(seed)` (replay/report) and
  `heldout.course_scenarios()` (seed 2027) use course-only randomisations.
  Course fields on a non-course sim are ignored, so one draw serves
  `--terrains course flat`; on the course the absolute friction band
  replaces `friction_scale`. The champion check (one genome, several
  scenarios, no random frictions) is split one job per scenario in
  `EvaluationPool.evaluate` and merged bit-identically; the public signature
  stays (test spies count calls on it).
- A calibration is stored in the run (`EvalSpec.calibration`, lenient
  `.get` for old runs) and applied to floors the run was not evolved on
  (`EvalSpec.terrain`). Calibration values are checked in
  `Calibration.from_dict` (numbers only, no bools; `null` only for the torque
  limit and speed).
- Branches (`--branch-from`) are new runs whose CMA-ES starts at the parent's
  champion (or best gait up to `--from-generation`, from the ARIEL databases)
  with `sigma0` 0.1; lineage goes in `config.json["branched_from"]`. They copy
  every setting not given except the run length and workers (restarts
  included; `--stall-generations 0` turns them off) and can't overwrite the
  parent.
- Neural controllers read sensors through an optional `observe(sim)` hook,
  called by `_rollout` before each control step; they may only use what the
  real robot has (IMU tilt, gyro, integrated heading, own previous command,
  clock): hobby servos report no joint angle. Sensor inputs are scaled to
  their walking range (`TILT_SCALE`, `GYRO_SCALE`, `HEADING_SCALE`). They have
  no `params`, so steering/soft start are rejected in `EvalSpec`; always use
  `encoding_for` (never `GaitEncoding(spec.symmetry)` directly).
  Every per-leg controller subclasses `PerLegController` (builds each leg's
  inputs in `leg_inputs`, applies `network(inputs) -> (6, 2)` outputs in
  [-1, 1]): `ModularNeuralController` (CMA-ES), `NeatController`,
  `PpoController`. The start-phase shift applies to any controller with an
  `observe` hook and a clock frequency.
  `MODULAR_CONTROLLERS` maps each shared per-leg network to (clock, side
  input, foot switches): `neural-legs` (clock at each leg's tripod phase,
  179 genes) must keep its exact input/gene layout, since its runs decode
  with it; `neural-legs-sync` / `-noclock` / `-contact` have no tripod rules
  (one clock / none / none + foot switches, standing start only, `--start
  tripod` refused in `preflight`). Foot switches (`HexapodSim.foot_contacts`,
  contact of each leg's `foot_geom_name` geom with the floor) are a what-if
  sensor: the real robot has none yet. Networks read `HexapodSim.foot_switches()`:
  `foot_contacts()` at the `Scenario.switch_*` defaults (bit-identical), else the
  rollout's `FootSwitches` (delay, threshold, gap, flip, debounce).
- After unpickling, `_rekey_solution_archives` must run: pycma keys its
  solution archive by `hash(bytes)`, which Python salts per process.
  `tests/test_stopping.py` checks resume in a new process against an
  uninterrupted run.
- The project is deliberately not an installed package (`[tool.uv] package =
  false`): run tools as `python -m hexapod.<tool>` from the project root.
  macOS hides files inside `.venv` on the iCloud-synced Desktop, and Python
  3.12 skips hidden `.pth` files, so an editable install silently stops
  importing.
- **The bridge** (`bridge/README.md`, METHODOLOGY 9.19): nothing in it has run on the Pi or the robot, and "tested against a fake chip" is not "works on the robot": anything inferred about the hardware is marked (assumption) in the code and in section 9 of the guide. Stored runs stay bit-identical: it adds no change to `hexapod/` or `experiments/`. Code that runs on the Pi must parse as Python 3.11 and import only the standard library and numpy (smbus2, spidev lazily inside the drivers), never mujoco, ariel, torch or hexapod; `tests/test_bridge.py` proves it, and joint order, leg names, scales and the variant table are local copies a test holds equal to `hexapod`. A gait file carries exact floats and a checksum; EXACT means 0.0 rad against the training controller. One tick (`ControlLoop`) serves the robot, `--fake` and the dry run. Clip before any driver call. Walking refuses an unverified joint, and an unverified IMU mount for a gait that reads it. Every exit goes through one stop path (`stop_outputs`: MODE2, full ON = pin low under the library's INVRT, one PWM period, sleep; never "full OFF"); a stop that cannot write prints `CUT THE POWER` and exits 3. Do not use robohatlib's servo path (576 bytes per update, timed mode) or start its `Robohat` (`PowerManagement` runs `sudo shutdown -h now` under 11.24 V).

## ARIEL facts that are easy to get wrong

- Module box sizes (edge lengths; MuJoCo stores half of them): core =
  0.20 m cube (half-extent 0.10, 1 kg), brick = 0.10 m cube (half-extent
  0.05, 0.055 kg; verified on the compiled model 29 Oct). A foot is one
  brick, so it touches the floor with a 10 cm edge or a corner, not 20 cm.
  Hinge = 0.10 m long, joint unlimited, position servo
  `kp = kv = 1`, `ctrlrange` +-pi/2.
- Timestep is MuJoCo's 0.002 s (`MujocoConfig.timestep = 0.02` is never applied).
- All geoms have friction 1.0 / priority 0 and MuJoCo takes the max, so floor
  friction only matters with `priority = 1` on the floor.
- `world.spawn` assumes the floor is at z = 0; on heightfields pass the local
  terrain height (`terrain.spawn_height`). Heightfields are finite: the rugged
  floor is 40 m and `terrain.max_rollout_seconds` caps rollout length on it
  (38.5 s). `simulation.check_duration` is the one place durations are checked.
- `NaCPG.forward` never reads its `b` parameter and `set_flat_params` only
  accepts torch tensors; use `set_param_with_dict`. Its derivative clamp
  decouples hips from knees above ~1.5 Hz (`NaCPGController.MAX_LOCKED_HZ`).
- MuJoCo takes `condim` as well as friction from the higher-priority geom;
  anything given a priority above the floor must copy the floor's condim.
- MuJoCo auto-resets the state on BADQPOS/BADQVEL/BADQACC, so divergence
  must be detected from `data.warning`, not from `qpos` alone.
- Runtime mutation of static geometry (MuJoCo 3.14, verified 17 Oct, pinned
  by `tests/test_course.py`): only **one geom per static child body** can be
  moved, rotated and resized in place (world-body geoms and multi-geom static
  bodies are baked); a rotation is ignored until `geom_sameframe[g] = 0`
  (the compiler sets 3, and `mj_setConst` recomputes it); after a resize
  write `geom_aabb[g] = (0, 0, 0, *size)` and `geom_rbound[g] = |size|`;
  `bvh_aabb` is never read for a one-geom body (writing it does nothing);
  static-static pairs never collide (the ramp boxes overlap the section
  boxes freely); ARIEL's plane geom `floor` can be converted to a box in
  the spec (`type`, `size`, `pos`; textures survive). `geom_pos` writes need
  no bookkeeping. A geom astride two boxes gets one contact per box with
  that box's friction and condim. A whole multi-geom static body does move
  live through `body_pos` / `body_quat` (restore bit-exact, survives
  `mj_setConst`; verified 29 Oct, the mat). A geom's `solref` / `solimp` also
  apply to its friction rows and MuJoCo 3.14 has no `geom_solreffriction`, so
  under the pyramidal cone a soft surface creeps sideways inside its friction
  cone (S6a: a 12 N brick on a 10 deg soft slope, 80-165 mm in 5 s).
- Importing ARIEL creates `./__data__` in the working directory.

## Commands

```bash
uv run pytest -q
uv run python -m hexapod.evolve --name <run> --terrains flat
uv run python -m hexapod.replay runs/<run> --video
uv run python -m hexapod.report
# course hardening (PLAN item 0): branch the champion onto the randomised course, then race on every floor
uv run python -m hexapod.evolve --name course-fl --branch-from runs/fast-l-robust --terrains course --randomize-course --randomize-samples 4 --validation-samples 12 --ramp-angle 5 10 --ramp-probability 0.25 --workers 16
uv run python -m hexapod.report --race --terrains flat linoleum carpet rugged_carpet course
uv run python experiments/heldout.py course   # zero-shot: nominal course + 12 random courses per champion
# the real course
bash experiments/lab_runs.sh   # the four lab runs; stop: pkill -TERM -f experiments/train_forever.py
uv run python experiments/heldout.py lab   # zero-shot: nominal lab course + 12 random ones (seed 2028)
uv run python -m hexapod.report --race --terrains flat linoleum carpet rugged_carpet course lab
# the race course: the robot starts on the mat (surface_design.md S14)
uv run python -m hexapod.evolve --name race-legs --branch-from runs/lab-legs-forever --terrains race --course-keep-first --section-height-of turf 0.006 0.014 --generations 300 --workers 4
uv run python -m hexapod.report --race --terrains race
uv run python -m hexapod.replay runs/lab-fl --terrains race --random-course 7 --race
uv run python experiments/heldout.py race   # nominal race course + 12 random ones (seed 2029)
# the rules judged up to 3 m (stopped and saved 31 Oct; this continues them; stop: pkill -TERM -f "train_forever.py race-clean")
bash experiments/race_clean_runs.sh
# the bridge (bridge/README.md; never run on the robot)
uv run python -m bridge.export runs/<run> -o gaits/<name>.json
uv run python -m bridge.dryrun gaits/<name>.json --terrain race flat
uv run python -m bridge.lab run gaits/<name>.json --fake --cap 3
```

## Status

Pipeline complete and tested in simulation; the team's plan (slides,
brainstorming doc) is mirrored: calibration file, randomisation, branching,
tripod encoding, gyro steering. Since 13 Oct the reference champion is
`runs/fast-k45t1s1` (body: knee 45 deg + 1 thigh brick + 1 spine spacer,
leg rule 1 cm; ARIEL servo; 3 m in 10.7/12.2/13.1 s with steering gain 2,
best held-out robustness). The body wins under every servo model
(`experiments/spacing_speed.py`, 3 seeds); gaits do not transfer between
servo models. `runs/marathon`/`marathon-robust` are older references (legs
touch). User goals: no stumbling over own legs; beat another group's 3 m in
13 s (an ARIEL simulation, details unknown; compare on ARIEL's default
floor `flat`). Real course (user, 17 Oct): one 3 m run over three ~1 m
sections of different, unknown friction (carpet is one), between physical
walls 1.5 m apart (touching is not penalised but disturbs the gait); no
bumpy ground, possibly one uniform ramp up and down of <= 15 deg (probably
in the carpet section, undecided); start pose is ours to choose; clock
probably starts on "go"; crossing point and time cap unknown; foot pads
allowed in principle. Grade is mainly the race result; the professor
prefers networks (CPGs "boring"). Race end of November 2026; lab visits
from ~late October (servo, knee mount, servo count, board/IMU, floors, ramp
and masses are all lab questions; the board is believed to be a Raspberry
Pi; own controller code on it is probably allowed; lab visits are ~1 hour
each, so measurements are prioritised and a servo is to be borrowed for
measuring at home). No formal report is due: `METHODOLOGY.md` is the
running record of everything done and planned. Body limit is the lane only (no weight limit, spare bricks exist):
`fast-l` size (45 deg knee, 2 thigh bricks, 2 spine spacers, 24 bricks,
sweeps ~1.25 m) and the 26-brick 2-thigh + 3-spacer body (same width);
`fast-xl` (3 thigh bricks, 1.45 m) is rejected as too tight. Width comes
from thigh bricks, length from spine spacers. The servo count (12, max 16?)
is unverified. Operations approved 17 Oct: new runs in `runs/`, `runs` ->
`runs.nosync` + symlink, delete/prune finished runs' databases, kill the
old orphan workers, 16 workers per run. Current best within limits: `runs/fast-l-robust` (branch of
`fast-l` with --randomize; 3 m in 11.3 / 10.2 / 10.8 / 11.5 s on flat /
linoleum / carpet / rugged carpet; legs >= 2 cm, body >= 2.6 cm nominal; in
`experiments/heldout.py` legs never < 1.2 cm, body < 2 cm in 3 of 36; sweeps
1.24-1.27 m). `experiments/cpg_vs_neural.py` compares the CPG with the neural
controller (`--controller neural`, IMU + previous command + clock) on the
`fast-steer` body.

CPG vs neural network (`experiments/cpg_vs_neural.py`, all rounds finished
14 Oct, METHODOLOGY 9.12; summary in `experiments/results/cpg_vs_neural.json`):
at 300 generations the CPG wins (3.66 / 3.86; full 541-gene network 2.0-3.0
whatever its start or CMA-ES variant; shared per-leg `neural-legs` 3.4-3.5).
Removing tripod rules one at a time (standing start, diagonal CMA-ES): the
tripod start does not matter (3.54 / 3.51); the leg timing does (alternate
2.1 / 3.0, sync 1.7-1.8, no clock or leaky ~0.33 and standing still, foot
switches 0.7 / 2.1). At 800 generations (copies `*-800`) the CPG has settled
(3.67 / 3.87, step size 0.001-0.002) while networks keep improving: tripod
clocks 3.71-3.82 (3 m on flat 12.5-12.9 s vs CPG 11.9-12.9 s), alternate
3.59 / 3.69, clockless + foot switches 3.20 / 3.43 (13.3 s). The CPG stays the
race controller (a third of the compute, simpler on the robot, hardened);
foot switches (pads over the foot brick's lower front corner) are the sensor
to ask the team about. Open: measure the real servo (speed under load
matters most), check +-45 deg knee mounts and the bricks, evolve the final
gait under the measured servo, on-robot controller code (written 31 Oct, `bridge/`, never run on the Pi), spine hinge /
gripping feet, the course geometry (lab). Note from meetings: the professor
called CPGs outdated (recorded under the Hunger Games project). Full test
suite: 1318 passed, 0 failed, 0 skipped (31 Oct, with the bridge, one pytest process,
14 min 44 s, nothing training; 793 passed in 21 min 34 s before the bridge, 14 cores training). The timing test `test_benchmark_course_rollout_overhead` (limit 1.25 x) passed
this time; on 30 Oct it failed under a heavier load, also on the pre-race code (3 of 8
against 4 of 8), so it reads as load noise; not timed on an idle machine.
16 Oct: improvement review done (`PLAN.md`): every gait is tuned to
ARIEL's soft servo (joints execute 13-29% of the commanded swing); the real
3 m time is 3-10+ s depending on the unmeasured stall torque and speed
under load; the race-body networks break the rules in 35/36 held-out
conditions (never hardened); the race24 forever runs and NEAT/PPO should
not be resumed. 17 Oct: the user's answers are in PLAN.md section 5; the
training objective moves to a course model (three friction sections, optional
ramp; `rugged_carpet` leaves new training sets) with a standing start. Next:
PLAN.md phase 1 (lab checklist, course model, stiff-servo code prep).
29 Oct: PLAN item 0, the course model, is DONE (tasks 0-10 of
`experiments/course_design.md`; code tasks 0-9 reviewed; METHODOLOGY 4.5 / 9.3 / 9.14,
README "The race course"): `--terrains course`, `--ramp`, `--course-step`,
`--randomize-course` + bands, `--validation-samples`, replay/report
`--scenario` / `--random-course` / `--ramp` + `lane m`, `heldout.py course`,
the split champion check (16 workers, pop 16, 12 validation courses: 2.9 s
-> 1.05 s per generation). Course rollout cost 1.14x the plane (108 -> 123
ms per 15 s, race body). Zero-shot (`experiments/heldout.py course`, seed
2027, 30 s): `fast-l-robust` nominal course 10.6 s, no-ramp courses
10.4-11.2 s with both rules kept, DNF on the 12.3 and 14.9 deg ramps (clears
6.3-10.7 deg in 13.1-16.5 s); `race24-cpg` 10.1 s nominal, DNF on 5 of 6
ramps; `race24-legs-forever` 8.6 s nominal, DNF on 2, drifts to a 1.4-2.6 m
lane on ramps. The ramp, not the frictions, needs training.
29 Oct (afternoon): the REAL COURSE is known (lab 28 Oct; dated record with
photo observations and open questions in `experiments/real_course.md`,
photos in `experiments/real_course_photos/`; METHODOLOGY 4.6): three
surfaces, one per section: cardboard (friction unmeasured, "less than fake
grass", user 30 Oct), fake grass, and a bumpy rubber mat (tiles in 5-6 cm strips,
one stepped rounded-triangular pyramid at a time, 2-3 cm gap between
bumps; sizes 0.9 cm high x 3 cm wide / 0.7 x 2.5 / 0.5 x 2, 1 mm terraces,
base 0.3 cm, firm but squeezes slightly; tiles taped to each other and to
the floor); the incline is 10 deg in the fake grass section, expected as
0.5 m up + 0.5 m down with no flat top (= `--ramp 10 0.5 AT`, crest 8.8
cm; turf over the ramp and AT open); foot switches can be obtained. One
tile pattern; the robot walks ACROSS the mat's grooves. Bricks (photos
`experiments/real_robot_photos/`): hollow printed cubes with a round
opening on every face, plenty of them; the +-45 deg knee mount EXISTS;
NOTHING CAN BE GLUED TO A FOOT (foot pads are out for good,
`foot_friction_scale` stays 1; a foot switch needs a mechanical fixing).
THE SERVO IS CONFIRMED (photo 29 Oct, `experiments/real_robot_photos/
servo_*.jpg`): DFRobot SER0019 / DSS-M15, the servo the code assumed
(`datasheet_servo.json`: 1.32 N m, 5.82 rad/s at 6 V; 1.47 N m, 6.54
rad/s at 7.2 V; 4.8-7.2 V; stall 1.8-2 A). Open: supply voltage, driver
board, behaviour under load (lab A-D). Still open: band width, turf and
cardboard thickness, section order, start position and the 3 m measuring
point, module masses/sizes/material (next lab day, `LAB_CHECKLIST.md`
7.6). The surface presets, the mat's representation (geometry vs
friction-only, decided by an experiment on the real bump geometry) and the
10 deg ramp were designed in `experiments/surface_design.md` (judged
like `course_design.md`) and are implemented as `TERRAINS["lab"]` (below);
`TERRAINS["course"]` keeps the placeholders. Hardening runs started 29 Oct ~13:50 on the generic course with
the ramp always on (`--ramp-probability 1 --ramp-angle 8 12`, 4 samples, 12
validation courses, 1000 generations, 8 workers each, logs
`experiments/results/course-fl.log` / `course-legs.log`): `runs/course-fl`
(branch of `fast-l-robust`) and `runs/course-legs` (branch of
`race24-legs-forever`, which also gets the full `--randomize` it never had).
RESULTS (both finished 29 Oct ~15:00-15:15, logs in
`experiments/results/`): `course-fl` (CPG) converged early (tolstagnation,
last champion gen 541) at a validated +2.07 on the 12 ramp courses
(3.4 / 1.2 / 2.6 m in 15 s on courses 0-2: it stalls on the steeper
ramps; rules kept); `course-legs` (network) ran 1000 gens to +3.42
(5.1 / 4.3 / 4.1 m, 28-34 cm/s up and over the ramps) but breaks the leg
rule 2-8 % of the time (gap -0.4 to -0.6 cm) and the body rule once. So
the network climbs 8-12 deg ramps and the branched CPG does not; the CPG
needs either a fresh (non-branch, bigger sigma) course run or a different
gait prior, and the network needs the leg rule hardened. Branch both onto
the real surfaces once the presets exist (keeps the ramp skill). Then the
rest of PLAN phase 1 (stiff-servo code prep, standing start).
PAUSED 29 Oct ~15:45 (user left; both runs had already finished, nothing
is training). The surfaces design workflow was stopped during its last
stage (the fix round after two reviews; `experiments/surface_design.md`
exists, 60 KB, reviews recorded in the journal of run wf_6b85f144-2d2):
resume with Workflow({scriptPath: "/Users/user/.claude/projects/
-Users-user-Desktop-Research-Robotics/ca37bd99-58be-4332-8953-78b779ad7dcf/
workflows/scripts/real-course-surfaces-v2-wf_6b85f144-2d2.js",
resumeFromRunId: "wf_6b85f144-2d2"}) (facts, design and reviews replay
from cache; only the fix agent re-runs). REMIND THE USER ON RETURN: (1)
send the remaining photos (cardboard, turf, ramp, section joints, an
assembled leg with the 45 deg knee standing on the floor); (2) the servo
supply voltage and power source are a lab question (they did not know);
(3) ask the lab how many servos a robot carries (they think 12, must
ask); (4) bring the scale and do `LAB_CHECKLIST.md` 7.6 next lab day. The
driver board is a Raspberry Pi (confirmed 29 Oct). 30 Oct, user back:
HEAD UNIT photos (`experiments/real_robot_photos/head_0*.jpg`): the 20 cm
core holds a Pi + TWO SERVO HATS (model open; 2 x 16 channels assumed), a
camera, battery space; reached by HDMI first, then a fixed IP (do not
lose it; "Lily" helps); photograph which socket drives which servo. THE
HEAD UNIT HAS AN IMU (user, 30 Oct), so the networks can run as designed.
First tilt tests 30 Oct used the iPhone's GLASS as the slider (glass on
turf 10 deg = 0.18; glass on bricks 2.3-2.5 deg = 0.04; on a sock-covered
brick 2.5-2.8 deg): pair-specific, NOT brick-vs-surface; redo with the
brick as the slider (checklist rows added 30 Oct). "The sock" = a
3D-PRINTED TREAD COVER slipped over a foot brick (not glued): a legal
foot grip change is possible after all (measure its friction per
surface; ask if allowed in the race). 30 Oct course facts: THE ROBOT
STARTS STANDING ON THE MAT (mat = section 1; order of cardboard/grass
open), all sections exactly 1 m, the grass covers the ramp, grass ~1.4
cm thick (above the 1 cm step cap: use the loaded height or raise the
cap, design 2.4), cardboard 4-5 mm, walls 1.5 m apart confirmed, the
yellow lab floor is NOT used. Follow-ups for the sim: the whole body inside
section 1 with the mat first is done (S14, `race`, below; it replaces design
S10's lab-floor pad and a fixed `--course-order`), S11 (section lengths)
dropped; still to do: a cover calibration file. Open: which part of the robot must cross the
finish (~1.5 s).
The stack is the CI Group's ROBOHAT (verified 30 Oct in
github.com/ci-group/robohat, `robohatlib` v0.6.x; details and file
references in `experiments/real_course.md` section 4): 2 servo boards x
PCA9685 (32 ch, 50 Hz, 500-2500 us / 180 deg, no clamping), a MAX11137
ADC per board that READS THE SERVO POTENTIOMETERS as angles (joint
feedback, if wired: verify; would contradict the "hobby servos report no
joint angle" convention for this robot), IMU = Pololu MinIMU-9 v5
(LSM6DS33 at 1.66 kHz, LIS3MDL; the library returns raw counts x 0.1,
convert to g / rad/s ourselves; register vs comment mismatch on ranges:
check 1 g at rest), battery thresholds written for a 3S pack (12.6 V
full, shutdown at 11.24) while the lab's photographed packs (30 Oct,
`battery_*.jpg`) are 2S 7.4 V LiPos (1500 mAh 25C Deans; Gens Ace 2200
mAh 60C XT60, ~0.11 kg), a 4S 750 mAh and a 1S 18650 pack: WHICH PACK
THE ROBOT RUNS ON AND WHETHER THE PI ACCEPTS 2S IS OPEN; servo rail
voltage NOT in the code (lab question), login `robo`. User
instruction 30 Oct: look parts up on the web on my own initiative, but
verify (2+ sources, the photos); record in `experiments/real_course.md`.
The surface design is DONE and reviewed (30 Oct,
`experiments/surface_design.md`, 1180 lines, 20 findings fixed):
presets `cardboard` 0.35 / `turf` 0.40 / `bumpmat` 0.70 (literature
nominals, bands 0.25-0.50 / 0.25-0.60 / 0.45-1.00 until the tilt tests),
the real course as a NEW preset `TERRAINS["lab"]` (`course` untouched;
course-fl / course-legs stay valid), the mat as exact convex geometry in
one movable static body `bumpmat` (strip boxes + stepped Reuleaux mesh
hulls, ~560 geoms per 1 x 1.5 m patch, 2 patches, moved per scenario by
body_pos/body_quat; heightfields rejected: prism-normal artefacts), the
windowed apex envelope for clearance/spawn, the ramp tied to the turf
(`ramp_in`, 10 deg, 0.5/0.5 m, probability 1, band 8-12 deg), optional
plateau body, `bump_shift` / `bump_softness` scenario fields, tasks
S0-S13 with tests T42-T62. IMPLEMENTED 30 Oct (S0-S6, S6a, S12, S9, S8):
the real surfaces are in the code, `--terrains lab` (final check 18:05, 679 passed; the fork session's duplicate build ran 09:08-10:11 and was stopped, its S1 fix round is kept). Zero-shot
(METHODOLOGY 9.15, seed 2028, 12 random courses): every DNF but one a stall on
the ramp (`race24-legs-forever` gets over the 10.6 deg ramp at the start line
after 17 s, lane 2.80 m, but reaches only 2.68 m in 30 s); `course-legs` 11.6 s median, 1 DNF, legs touch on all 12, body under 2 cm on 11 of 12 (9 only for moments over the
mat, where the rule reads to the bump tops; 2 on the ramp; `experiments/results/s12_softness/body_rule_positions.log`), lane > 1.5 m
on 8; `fast-l-robust` 16.1 s, 4 DNF; `course-fl` 18.0 s, 4 DNF. RUNNING since
30 Oct 14:57 (`experiments/lab_runs.sh`, S7 widened to four runs, logs
`experiments/results/forever_lab-*.log`; stop only at the user's word):
`lab-fl`, `lab-legs`, `lab-contact` (branches), `lab-cpg` (fresh search).
STILL FILL (placeholders in the code until the lab answers,
`surface_design.md` 1.5, `LAB_CHECKLIST.md` 7): friction nominals and bands
(tilt tests, FILL-Q10); `turf` 8 mm / `cardboard` 4 mm loaded heights
(FILL-Q3); the order after the mat (FILL-Q7; `race` has the mat first and trains
both orders, `lab` shuffles all three and its nominal order is not mat first); `BumpPattern` pitch, strips, grooves
(FILL-Q4); ramp start, foot edge (FILL-Q6, S13 if above 1 cm), runs 0.5 m to
confirm; the `bump_softness` band (FILL-7.3-r8); the finish point (FILL-Q8);
the foot-switch sensor (FILL-Q9, bands of `Randomization.switches`). TURF
HEIGHT (S6a, `experiments/results/s6a_turf_probe/probe_summary.md`, METHODOLOGY
9.16): a soft pile is not adopted (softness alone stalls nothing, per-geom
softness creeps), but a firm turf top 2-3 mm higher stalls `race24-legs-forever`
and `course-fl` in the nominal order (mat first they tolerate more), so `race`
draws the firm top at 6-14 mm; the lab runs stay on the rigid 8 mm. The band's
width is an assumption, the probe left it to the user, and no answer is on
record (the default noted that day was that the band goes in unless the user
says otherwise): ask. The measured loaded height replaces it: next lab day, right
after the bridge's steps, with the ramp's foot edge (`LAB_CHECKLIST.md` 7.6).
30 Oct evening, S14 DONE (`surface_design.md` S14, tests T63-T91, two reviews
fixed; convention "`race` vs `lab`" above, METHODOLOGY 4.6 and 9.16, README "The
race preset"). The race clock stays core 3 m: conservative, about 2.06 m of core
travel if the finish is judged at the front (FILL-Q8). The lab runs keep
training on `lab`. Two runs on `race`: `race-ds-legs` (user, 30 Oct evening,
`experiments/race_datasheet_run.sh`: a fresh `neural-legs` search under the
datasheet servo, 6 workers, randomises torque and gains +-15 % but NOT the
no-load speed; champion +1.12 at generation 290) and `race-legs`
(`experiments/race_branch_run.sh`: branch of `lab-legs-forever`, 4 workers, on
the soft servo, validated +2.21 at generation 0). 26 workers share the 18 cores;
stopping any run is the user's call. Zero-shot on `race` (METHODOLOGY 9.16,
`experiments/results/race_zero_shot/`): `lab-legs-forever` 12.4 s, 0 DNF of 12.
PAUSED 30 Oct 21:57 (user asleep; all six saved gracefully, nothing is training).
Resume all with `bash experiments/lab_runs.sh; bash
experiments/race_branch_run.sh; bash experiments/race_datasheet_run.sh`; running
them while they run starts duplicates. Open user decision on return: stop
`lab-cpg` and `lab-contact` to free 8 workers (recommended; 26 workers on 18
cores). At the pause, validated: `lab-legs` +3.21 (no new best for ~300 gens),
`race-ds-legs` +3.21, `race-legs` +2.73, `lab-fl` +1.91 (b2), `lab-cpg` +1.33,
`lab-contact` +1.14. On the 12 race courses at the pause: `race-legs` 12.5 s
median, 0 DNF, lane > 1.5 m on 8; `race-ds-legs` 16.2 s median, 0 DNF, 11.5 s
nominal with both rules kept, but lane > 1.5 m on 11 (up to 3.31 m) and 23.7 s
on flat. So it is not yet the fast stiff-servo gait: its drift comes first.
31 Oct: read-only improvement review (`experiments/results/improvement_review_2026-10-31.md`, analyses
and skeptic in the `.json`; nothing changed, nothing started). Biggest risk: no gait has ever run on the
robot and no on-robot code exists. Existing stiff CPGs, never trained on the course, cross `race` in 3.9-4.0
s median, 0 DNF of 12 (re-measured; `speed-datasheet-knee45-spine1`, `speed-geared-knee45-thigh2-spine2`),
against 12.9 s for `race-ds-legs`, but they break the body rule on 12 of 12. It recommends the on-robot bridge,
then a user decision on counting rules and walls only up to 3 m in new runs, then hardening stiff CPGs and
seeding a network from them; more soft-servo training is not worth it (user's call).
31 Oct, user: the on-robot bridge is POSTPONED ("many changes until we get to the point of the bridge"; its build
was stopped before writing a file). Goal now: faster times; another team got 5.8 s in simulation on the default
motor, on linoleum as the user recalls (their friction value, body and rules unknown). FOUND 31 Oct
(`experiments/results/default_motor_hunt/`, METHODOLOGY 9.17): the 33 cm/s wall was OUR command slew limit
(`SimConfig.max_joint_speed` 5.82 rad/s defaults ON; plain ARIEL has none), not the motor. With it off
(`runs/noslew/noslew.json`, kp = kv = 1 unchanged) `neural-legs` does 3 m in 5.7 s on flat, 5.3 s on linoleum, 6.1 s on
carpet, 5.6 s on `course`, rules kept at nominal, but DNF on `lab` and `race` (never trained there). Every earlier
"default motor" number has the limit on. If the other team uses ARIEL's stock `Controller` (10 Hz filter) the comparison
is open: ask. Hip torque peaks at 3.2 N m, so these are NOT robot candidates and stay in `runs/noslew/`
(`experiments/noslew_runs.sh`: `sprint-`, `hard-`, `fresh-noslew`, all finished 31 Oct). Best: `hard-noslew`, 5.3 s
linoleum, 5.7 s flat, 5.8 s carpet, all rules on 24 of 24 random start phases per floor. 1 Nov 12:16 - 2 Nov 00:17: `experiments/weak_servo_overnight.sh` ran to its 12 h clock, no heat warning or crash, nothing is training now (`weak-cpg-short` 2 h, then `weak-legs`, 16 workers, on `experiments/weak_geared_servo.json`, 1.0 N m + gearbox, a guess). On that servo, 12 race courses (METHODOLOGY 9.20, `experiments/results/weak_servo/`): `weak-cpg-short-forever` 5.47 s, clean 9; `-b2` 5.48 s, clean 10, and 12 of 12 at 1.2-1.32 N m + gearbox; `weak-legs-forever-b1` 5.31 s, clean 6; the untrained parents 6.22 s (2 DNF), clean 0 and 5.91 s, clean 1. On the datasheet servo `race-clean-legs-forever` stays best (3.63 s, clean 9). Top speed 3.5 rad/s costs every gait seconds and no run randomises it. None of the weak gaits is exported to `gaits/` (first lab visit is no walking). Next lab visit Monday 2 Nov. 2 Nov: `METHODOLOGY.md` and `README.md` audited against the code and results (111 findings, status at the top of each), for sharing with friends; both hold the methods the 28 Oct rule keeps from rival teams. A copy for GitHub is at `projects/six_legged_spider/` in the local clone `~/Desktop/robot-olympics-ariel` (branch `Emre`; no `runs/`, videos, photos or `experiments/user_decisions.md`); the user commits and pushes it, with no AI attribution lines. KNOWN FLAW, not fixed (network restarts b2-b8 gave nothing better than b1: b3 is 4.75 s but clean on none, and b4, b7, b8 saved gaits that finish none of the 12): `train_forever.py` compares scores across restarts although each restart's seed gives other validation courses (the same gait scores 14.47-16.33), and `best.json` can replace a cleaner gait, so judge a lineage on `heldout.race_scenarios()` and fix this before relying on its restarts. Stopped and saved: `race-clean-legs` (restarts b1-b6), the other runs; `race-clean-legs`, `race-clean-cpg-24`,
`race-clean-cpg-short` (rules judged up to 3 m at x4, stiff servo model). On 12 race courses at the stop: `race-clean-legs-forever` 3.63 s median, 0 DNF, clean on 9; `race-clean-cpg-24-forever` 4.32 s, 1 DNF, clean on 9; `race-clean-cpg-short-forever` 4.17 s, 0 DNF, clean on 7, lane always under 1.2 m. Also saved:
`race-cpg-24`, `race-cpg-short`, `race-ds-legs` (old score), `race-legs`, the four lab runs.
Next: the four lab runs' results through `heldout.LAB_RUNS` (`experiments/heldout.py
lab` and `race`: no result recorded yet; their validated scores at generations
0 and 299 are in METHODOLOGY 9.15), then branching them onto `race` (README item
6, `runs/lab-legs-forever` first, whose validated score is the highest so far, on its own set;
not started, each branch adds workers, and the lab runs stop only at the user's
word); on the next lab day the bridge steps first (`LAB_CHECKLIST.md` 7.6, review lever 8), then the
turf's loaded height and the ramp's foot edge, then S13 if the edge is above 1 cm; S11 dropped (all sections 1 m).
31 Oct, THE BRIDGE IS BUILT (`bridge/`, `gaits/`, `tests/test_bridge*.py`, METHODOLOGY 9.19; two review rounds, 35
findings fixed). NOTHING HAS RUN ON THE PI OR THE ROBOT: fake chips and the simulator only. EXACT (0.0 rad against the
training controller) holds on the four files in `gaits/` on `race` and `flat`; `raw` and `loop` agree on nominal + 6 courses.
No file in `gaits/` is cleared to race: all four break the leg rule on nominal `race`. The bring-up gait is
`speed-geared-steer2` (lever 5, never trained with steering 2). `gaits/race-clean-legs.json` and `gaits/race-clean-cpg-short.json` were exported after that (EXACT; `race-clean-legs-forever` 3.48 s on nominal `race` with no rule flag, on the assumed stiff servo), so `gaits/` now holds six files. Conflict
left open: the potentiometers are not verified, so "hobby servos report no joint angle" stands until `check` reads them.
First real test: `python3 -m bridge.lab check --fake --seconds 2` on the Pi, then `check`, then `stop.py` from a fresh login.
31 Oct: the RULES WINDOW exists (convention above, METHODOLOGY 9.18, evidence
`experiments/results/rules_window/`); no live run uses it. Probe on the 12 held-out
race courses, 80 generations, branches of `race-ds-legs-forever` (3.20 s, 5.8 knocks,
13.0 % of race steps legs under 1 cm), final champions, 3 m / knocks / legs %: x2 seed 42
3.46 s, 5.9, 14.0 %; x4 seed 42 4.05 s, 3.6, 6.4 %; x4 seed 43 3.68 s, 6.5, 12.7 %; x8
seed 42 3.90 s, 2.6, 5.1 %; x8 seed 43 4.04 s (1 DNF), 8.1, 11.1 %. None clears the rules
in that time (contact on 12 of 12 courses in all), the halving of seed 42 did not repeat
on seed 43, and none beats the parent's held-out score at x4. Default x4 is a judgement
call: the two seeds do not separate x4 from x8. Failed rollouts now score -1 - 11 X (seed 42
reproduced number for number after that fix, so no training rollout had failed). Branches of
`race-cpg-24` / `race-cpg-short` with the window need `--legs-from-start`.
`experiments/race_clean_runs.sh` ran 31 Oct 18:09-22:28, stopped and saved (x4, `--legs-from-start`, 18 workers on top
of the 14 running; each flag set dry-checked by a 1-generation scratch branch, exit 0). Starting it, and
stopping anything to make room, is the user's call. Its network starts from the parent's current
champion (generation 2120 at the dry check), not the probed generation 1032.
Open idea from
the user: explore the no-clock network further (see PLAN.md); the user
intends to build foot switches for the real robot (28 Oct), so the
foot-switch network becomes a real candidate once hardened on the course;
the sim's switches are ideal (no latency/threshold) until measured.
PPO/NEAT have no `--terrains` flag (floors fixed in `ppo.FLOORS` /
`neat.PROTOCOL_FLOORS`); putting them on the course needs code (PPO's floor
one-hot in `ppo.privileged_inputs` is all zeros on it); they are not resumed.
PAUSED 15 Oct 23:40 (user asleep; all saved gracefully) and NOT to be resumed
(`PLAN.md` stop-doing list; `experiments/resume_all.sh` would restart the race24
networks, NEAT and `ppo-tuned-tripod`, and start duplicates if they run). Stop:
`pkill -TERM -f "experiments/train_forever.py|hexapod.neat|hexapod.ppo"`.
Stopped at the user's request and not resumed: the two 16-brick CMA-ES
networks (4.11 / 4.10) and four PPO runs stuck at ~0.4 (`ppo-tripod`,
`ppo-contact`, `ppo-tuned-tripod-s1`, `ppo-tuned-contact`). State at the pause:
- 24-brick race body (`experiments/race24_neural.sh`, all four floors, legs
  from t = 0): `race24-legs-forever` best 5.227 (gen ~2500; stalled, now in
  stall branch `-b2`, gen 233, 5.12; last race check 3 m in 9.0 / 8.3 / 9.0
  / 9.0 s, against `fast-l-robust` 11.3 / 10.2 / 10.8 / 11.5; not hardened,
  legs touch after 15 s in a 30 s race); `race24-contact-seeded-forever`
  (`--branch-from runs/cvn-contact-diag-seed1-forever`: the 16-brick
  foot-switch network transfers zero-shot, 4.42) best 5.154, stalled, now in
  branch `-b1` (gen 80, 4.54); `race24-contact-forever` never learned to walk
  from scratch (0.51, branch `-b1` gen 1884); `race24-cpg` finished (800
  gens, 4.42, 3 m 10.5 / 9.6 / 10.5 / 11.1 s).
- NEAT (`experiments/neat_ppo_runs.sh`, 16-brick `cvn-*` protocol):
  `neat-tripod` 3.52 at gen 531, `neat-contact` 1.43 at gen 460.
- PPO: `ppo/ppo-tuned-tripod` 3.60 at iteration 2117 (flat ~3.5 since
  ~950). Tuned PPO (`--tuned`, user request; diagnosis: ARIEL's soft servo
  filters 50 Hz white exploration noise, the critic cannot see the servo
  state, gamma 0.99 at 50 Hz is shorter than the servo lag; reviewed 15 Oct,
  old runs bit-identical): seed 42 took off around iteration 160, seed 1
  and contact never did (0.42 / 0.40 after ~1,300 iterations, the original
  PPO's plateau: 0.41 / 0.42 after 2,700 / 2,400). Take-off real but not
  reliable per seed.
Running all of them oversubscribes the 18 cores (~3x slower each); the runs
add GBs per day of ARIEL databases on the iCloud-synced Desktop. The user allowed
killing the old idle orphan multiprocessing workers on 17 Oct; none were left
on the machine when checked on 30 Oct.

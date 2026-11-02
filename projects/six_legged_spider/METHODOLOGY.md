# Methodology: the six-legged ARIEL spider ("Robot Olympics")

*Written 7 October 2026, last updated 2 November 2026 (the weak-servo hedge, section 9.20). Covers the work from 30 September to 2 November 2026.*

**Before you read:**
- **Everything here happened in simulation.** No real robot has walked yet.
- **"(assumption)"** marks something inferred rather than checked. Everything else comes from the code, the saved runs, or measurements on the simulated robot. A few numbers come from earlier analyses whose files were not kept; they are marked "(reported)".
- **Time.** "Seconds" means simulated seconds unless it says "compute time" (real time on the computer).
- **Units.** Angles are often in **radians (rad)**: 1 rad ≈ 57°, and π rad = 180°. **Hz** means "per second".
- **Terms.** Technical words are explained the first time they appear and collected in the glossary (section 13).
- **"The user"** is the project member who ran this work with the AI assistant (section 10.4).
- **Dates.** Sections 8 and 9 are a dated record, so a result or a plan there is what was true that day. For today's state, read the start of section 1 and sections 9.20, 11.2 and 12.

---

## 1. Summary

**Where we stand (2 November 2026).** No gait has walked on the real robot. Every time below is simulated, and none is cleared to race. Nothing is training now. The real servo has not been measured, and the best choice of gait depends on it.

| Gait | Brain | Simulated motor | Test | Median 3 m | Both rules kept up to 3 m |
|---|---|---|---|---|---|
| `race-clean-legs-forever` | Neural network | Datasheet servo, 1.32 N·m (assumed) | 12 held-out race courses | **3.63 s** | 9 of 12 |
| `race-clean-cpg-short-forever` | CPG | Datasheet servo (assumed) | Same | 4.17 s | 7 of 12 |
| `weak-legs-forever-b1` | Neural network | Weak guess, 1.0 N·m + gearbox | Same | 5.31 s | 6 of 12 |
| `weak-cpg-short-forever-b2` | CPG | Weak guess | Same | 5.48 s | 10 of 12 |
| `hard-noslew` | Neural network | ARIEL's default motor, our speed limit off | 24 start phases per floor | 5.36 s linoleum, 5.78 s flat, 5.82 s carpet | 24 of 24 on each floor (whole 15 s, body from 1 s, lane included) |

The race courses model the real course: a bumpy mat, cardboard, and fake grass with a 10° ramp. `hard-noslew` is the answer to another team's reported 5.8 s on the default motor (on linoleum, as the user recalls; their setup is unknown). It is not a robot gait (section 9.17). If the real servo matches the datasheet model (1.32 N·m with no gearbox losses), the first row is the best gait. If it is weaker or loses power in its gearbox, the fourth is the safest (section 9.20; all those tests used the gearbox model). The code that takes a gait to the robot exists but has not run on it (section 9.19).

**How we got here.** The Robot Olympics task is to walk 3 m as fast as possible. The brief names floors like linoleum, carpet and bumpy carpet, and we started with those. The real course became known on 28 October (section 4.6). We built a six-legged "spider" from ARIEL robot modules: a central core block, two spine bricks, and six legs with two motorised hinges each (12 hinges).

We did not program the walk by hand. In the CPG gaits, each leg follows a repeating rhythm, and the rhythms of all six legs are described together by **one list of 19 numbers**. The network gaits in the table use 179 numbers (section 9.12). An evolutionary algorithm called **CMA-ES** searches for the numbers that make the robot walk furthest in the **MuJoCo** physics simulator. Every test walk lasts at least 15 simulated seconds (the code refuses shorter ones). Gaits whose body dips below 2 cm above the floor are heavily penalised, though nothing physically stops them.

**What evolution achieved in the first days (to 1 October):**
- The hand-made starting gait moves 0.26 m in 15 s on the flat floor.
- After 100 generations (about half a minute of compute), evolved gaits move about 2.3 m in 15 s, roughly 9 times further.
- The fastest gait of that period, `marathon`, was found at generation 644 (after 62,544 tested gaits). The run went on to 1,169 generations (163,152 gaits) without finding anything better. In simulation it covers 3 m in **16.2 s on linoleum**, 18.7 s on carpet and 18.7 s on bumpy carpet (on bumpy carpet its body briefly dips under 2 cm).
- A second version, `marathon-robust`, was trained further under randomly varied conditions, with gyroscope steering switched on. It is about 1 to 2.4 s slower over 3 m. In conditions it never saw, it walks straight (the steering does that) and dips under 2 cm less often than `marathon`. One older gait (`flat-knee45`) dips under 2 cm even less often, but it is slower.

**New on 13 October: legs must not touch, and a faster body** (section 9.9).
- Stumbling over its own legs is a real risk, and our old champions did it: their legs touched in up to a third of all control ticks. A new rule now keeps any two legs on the same side at least 1 cm apart.
- With that rule, a new body is much faster: **45° knee + a longer thigh (one brick between hip and knee) + one extra spine brick** at each end (leg rows 25 cm apart). With ARIEL's standard motor and gyroscope steering it covers 3 m in **10.7 s on linoleum, 12.2 s on carpet and 13.1 s on bumpy carpet**, and at that point it was also the most robust gait in conditions it had never seen. Three separate runs (seeds) confirm the body is better.
- With a stiff servo shaped like the datasheet, every body is several times faster (3 m in about 3 to 5 s), and the same body wins. An independent check found this is real for the model, not a simulator trick, but it depends on how fast the real servo is under load, which nobody has measured.
- **Later the same day** (sections 9.11 and 9.12): longer thighs and more spine bricks were faster still, but the real course is a **1.5 m wide lane**, so the body is limited to **2 thigh bricks + 2 spine bricks (24 bricks, 1.2 m wide)**. Its hardened gait **`fast-l-robust`** covers 3 m in **11.3 s on ARIEL's default floor** (10.2 / 10.8 / 11.5 s on linoleum / carpet / bumpy carpet), keeps its legs at least 2 cm apart, and was the most robust gait in conditions it never saw. The other group, also in ARIEL, reports 13 s.
- **CPG or neural network?** (13–14 October, section 9.12) Neural networks that use only the robot's real sensors (gyroscope/IMU and their own previous commands), evolved with the same CMA-ES, were raced against our CPG on the same body. On the same 300-generation budget the CPG was clearly faster. One small network shared by all six legs closed most of the gap, and **after 800 generations it matched the CPG** (3 m on ARIEL's floor in 12.5–12.9 s against 11.9–12.9 s; the CPG had stopped improving). The built-in tripod start turned out not to matter; the built-in leg timing matters most, but evolution can learn it given time. Without a clock no rhythm appeared, except with (simulated) foot switches: then a network with no rhythm signal and no tripod rule learned to walk by itself (13.3 s).

- **The race course in the simulator** (29 October, sections 4.5 and 9.14): the real course is three ~1 m surfaces of unknown friction in one 3 m run, possibly with a ramp. A `course` floor now models it (1 m sections repeated, an optional two-sided ramp, a carpet step), randomised per rollout (section order, each surface's friction, a ramp in some rollouts). Tested on it **without any course training**, `fast-l-robust` keeps its times and both rules on every random course without a ramp (3 m in 10.4–11.2 s) and stalls on the two steepest ramps (12–15°). The ramp is what the next training run has to solve.

- **The real course in the simulator** (30 October, sections 4.6 and 9.15): the lab sessions named the surfaces, so a `lab` floor now models them: cardboard, fake grass with the 10° ramp, and the bumpy mat with its exact bumps. Tested on it without training on it, the ramp again decides: nearly every failure is a stall on it (one gait gets over it and is then too slow). The best is `course-legs`, the network hardened on the generic course, at 11.6 s (median of 12 random courses, 11 finished), but its legs touch on all of them, its body under 2 cm on 11 of 12 (on 9 only for moments over the mat, where the rule reads to the bump tops; on 2 on the ramp) and it needs more than the 1.5 m lane on 8. Four runs trained on `lab` from 30 October. A second preset, `race`, adds the real start, the robot standing on the mat, and a band for the grass's unmeasured height (section 9.16); New runs meant for the robot train on it. The `lab` runs went on training on `lab`, and the no-limit comparison runs of section 9.17 do not use it. The frictions and two heights are still unmeasured.

- **The bridge to the real robot** (31 October, section 9.19): the code that takes a gait to the robot's Raspberry Pi now exists, with a guide for the lab. It is tested against fake chips and in the simulator only. It has not run on the Pi or moved a servo.

- **The speed wall was our own limit** (31 October, section 9.17): the 33 cm/s wall came from a command speed limit we had added, not from ARIEL's motor. Without it the same motor does 3 m in 5.36 s on linoleum, with all rules kept. Those gaits rely on the soft motor, so they do not transfer to a real servo.

- **Judging the rules on the race itself** (31 October, section 9.18): a breach during a 3 s race was diluted over a 15 s score. With the rules judged up to the 3 m line at four times the cost, long runs on the assumed stiff servo keep both rules on up to 9 of 12 courses, at a cost of about 0.5 s.

- **A hedge against a weak servo** (1–2 November, section 9.20): 12 unattended hours on a weaker servo guess took the clean count from 1 to 9–10 of 12 on the CPG and from 0 to 6 on the network, and made both faster on that servo.

**What is still unknown.** All of this is simulation only. The simulated motors (ARIEL's soft default or an assumed stiff one) are not measured, and the floor friction values are guesses. A gait evolved for one motor does not work on the other, so the real servo must be measured before the final gait is evolved.

**Next steps:** run the bridge on the real robot, measure the real servo and floors, choose and re-train the gait under the measured motor, then test and tune on the real course (section 12).

---

## 2. The goal and the rules we set ourselves

### 2.1 The course task

The course is Evolutionary Computing 2026/27, project 3, "Robot Olympics: breed a champion" (supervisor Guszti Eiben; brief: `Research assignments.pdf`).

- **Task:** walk 3 m in the lab as fast as possible.
- **Surfaces:** several, for example flat linoleum, flat carpet, and rugged terrain covered with carpet. We used these three at first. The real course, known since 28 October, is a bumpy mat, cardboard and fake grass (section 4.6).
- **Design freedom:** the body may be hand-designed or evolved; the controller (the "brain" that moves the legs) may be evolved or learned; the foot material may be optimised.
- **Competition:** three teams. A real robot is built later.

### 2.2 Where the design came from

The starting point was **Luca's idea** in the team brainstorming document:
- six symmetric legs, three per side, two hinges per leg (12 hinges), short legs at first;
- a controller tuned by CMA-ES, starting from a "tripod" gait (section 5.6);
- evolve on a flat floor, test on the three surfaces, re-evolve on several surfaces or random friction, then compare leg lengths, hinge angles and foot material.

We changed three things during implementation:
1. **One brick after each knee.** A leg of only two hinges is too short to lift the body (section 3.6). ARIEL's own prebuilt spider uses the same fix.
2. **A simpler controller by default.** Our own rhythm generator instead of ARIEL's NA-CPG network: about 15 to 17 times faster to simulate and easier to copy onto a real robot. NA-CPG is still available as an option (section 5.7). The slides still name NA-CPG; this switch has not been discussed with the team yet (assumption).
3. **The body was not evolved.** The slides list leg length as something CMA-ES optimises and then freeze the best body. We instead compared 7 hand-made body versions, evolving one gait for each (section 8.2).

### 2.3 Our rules

| Rule | Where it comes from | How it is enforced |
|---|---|---|
| Use **ARIEL** for the body, the world and the evolution engine | Set at the start of the project ("We need to use ARIEL") | ARIEL is fixed to one exact version (git commit `fdf454c`), so results do not change when ARIEL changes |
| Learning must be **evolutionary computing** | Set at the start | CMA-ES (an evolution strategy) runs inside ARIEL's evolution engine; NEAT, also evolutionary, was tried on it too. One exception, at the user's request: PPO, reinforcement learning, kept only as a comparison baseline and never the race controller |
| **Every walking test lasts at least 15 simulated seconds** | Set at the start | The code refuses any shorter walk; automated tests check this |
| **The body must not scrape the floor** | The user's request ("We do not want the head to scrape on the floor") | After a 1 s stand-up, the core and spine bricks should stay at least **2 cm** above the floor, or the score is heavily penalised (section 6.3). The 2 cm value was chosen by the coding assistant when the rule was added |
| Evolution can **run until we stop it** | The user's request | A "forever" mode with safe stopping and exact resuming (section 7.6) |
| **The legs must not hit each other** (13 October) | The user's request: stumbling over its own legs is a real problem | After the stand-up second, any two legs on the same side must stay at least **1 cm** apart, or the score is penalised like a low body (section 6.4). On by default for new runs; older runs keep their scores |

The written course brief does not mention ARIEL or a 15 s minimum (it allows "evolved or learned" controllers). The user confirmed on 17 October that both are course rules: the 15 s minimum stops a tall robot from just tipping over the line (`PLAN.md` section 5).

The team slides add more goals: at most 16 servos (we use 12), a physically valid construction, reliability on all terrains, about 5 to 8 tunable parameters for hand-tuning on the real robot, gyroscope steering, and the workflow **measure → simulate → evolve & branch → build & tune**.

---

## 3. The robot (body)

### 3.1 The parts (ARIEL modules)

ARIEL is a kit of modular robot parts. Each part exists as a real 3D-printed module and as a simulated one.

| Part | Size | Mass (in the simulator) | Role |
|---|---|---|---|
| **Core** | 20 cm cube | 1.0 kg | Central block with 4 side faces to attach things to |
| **Brick** | 10 cm cube | 0.055 kg | Passive spacer block |
| **Hinge** | 10 cm long (a 6 cm fixed part and a 4 cm moving part), 5 × 5 cm cross-section | 0.12 kg | A motorised joint (a **servo**: a motor that turns to a commanded angle) |

**The real servo** is the SER0019: top speed 60° in 0.18 s (about 5.8 rad/s), maximum torque 13.5 kg·cm (about 1.32 N·m) at 6 V, range about 180° in total (±90°). The simulator uses the same ±90° (section 4.3).

**Hinge mass.** ARIEL gives each hinge 0.06 kg as a whole and another 0.02 + 0.04 kg to its two halves, so the simulated hinge weighs 0.12 kg. Whether ARIEL meant to count it twice, and what the real hinge weighs, is unknown.

### 3.2 How the six legs are attached

The core has only four side faces, so three legs per side need extra attachment points. We added a short **spine**:
- one brick on the core's front face and one on its back face;
- each spine brick carries the front or rear pair of legs on its left and right faces;
- the middle legs attach directly to the core's left and right faces.

Top view. L = left leg, R = right leg, numbered front (1) to rear (3):

```
                         FRONT (walking direction)
                                   ^
     foot  knee  hip           +-------+           hip  knee  foot
L1   [##]--(K)---(H)-----------| brick |-----------(H)---(K)--[##]   R1
                               +-------+
                             +-----------+
L2   [##]--(K)---(H)---------|   CORE    |---------(H)---(K)--[##]   R2
                             +-----------+
                               +-------+
L3   [##]--(K)---(H)-----------| brick |-----------(H)---(K)--[##]   R3
                               +-------+
                                 BACK

(H) = hip hinge    (K) = knee hinge    [##] = foot brick
```

### 3.3 One leg

Each leg is **hip hinge → knee hinge → one brick (the foot)**.
- **Hip:** turns around a **vertical** axis, so it swings the leg **forward and backward**.
- **Knee:** turns around a **horizontal** axis, so it **lifts and lowers** the foot. Pushing the feet down lifts the body.

**Left and right.** A right leg is built as a left leg turned 180°, not as its mirror image, so its hinges turn the opposite way. The code handles this: it **measures** on the simulated robot which way each motor really moves the foot (section 5.8), and it mirrors any tilt of the hinges on the right side.

### 3.4 Size and mass of the default body (`short`)

| Property | Value |
|---|---|
| Mass | **2.88 kg**: core 1.0 + 8 bricks (2 spine + 6 feet) 0.44 + 12 hinges 1.44 |
| Size at rest (legs straight out) | 0.8 m wide × 0.4 m long × 0.2 m high |
| Hip axis to foot centre | 0.19 m |
| Distance between neighbouring leg rows | 0.15 m |
| Start position | Lying on its belly, lowest point 1 cm above the floor |
| Highest possible stance (feet straight down) | Body 9 cm above the floor |
| Standing still (knee commanded to −0.9 rad) | Body 5.6 cm above the floor |
| Walking the starting gait on the flat floor | Body on average 6.5 cm up; lowest moment about 2 to 3 cm |

The soft simulated motors sag under the robot's weight (section 4.3): a knee commanded to −0.9 rad only reaches about −0.45 rad while standing.

### 3.5 Body versions we tried ("presets")

| Preset | Leg (from the body outwards) | Mass | Width at rest | Notes |
|---|---|---|---|---|
| `short` (default) | hip, knee, 1 brick | 2.88 kg | 0.8 m | Our first main body and still the code's default. The race runs use bodies not in this table: a 45° knee with 2 thigh + 2 spine bricks (section 9.11), or with 1 spine brick and no thigh brick (`race-clean-cpg-short`, section 9.18) |
| `long_thigh` | hip, 1 brick, knee, 1 brick | 3.21 kg | 1.0 m | Longer upper leg |
| `long_shank` | hip, knee, 2 bricks | 3.21 kg | 1.0 m | Longer lower leg |
| `long` | hip, 1 brick, knee, 2 bricks | 3.54 kg | 1.2 m | Both longer |
| `short_wide_spine` | like `short`, +1 spacer brick at each spine end | 2.99 kg | 0.8 m | Leg rows 0.25 m apart instead of 0.15 m |
| `knee45` | like `short`, knee axis tilted 45° | 2.88 kg | 0.8 m | Lifting the foot also moves it backward/forward |
| `bare` | hip, knee only | 2.55 kg | 0.6 m | Cannot lift itself (see below) |

The code checks every body before using it and rejects hinge angles that would make a joint move the foot less than 20% in its intended direction (for example a knee that cannot lift the foot).

### 3.6 Why legs with no bricks (`bare`) cannot work

The legs attach 5 cm above the belly, and beyond the knee axis there is only the 4 cm moving part of the hinge. Even pointing straight down, the leg tip stays about 1 cm above the belly, so the feet never lift the body. In the test run `flat-bare` the body lay on the floor 100% of the time and moved 3 cm in 15 s.

---

## 4. The simulator and the floors

### 4.1 Software

| Component | Version | Role |
|---|---|---|
| MuJoCo | 3.14.0 | Physics engine (forces, contacts, motion) |
| ARIEL | git commit `fdf454c` | Robot modules, worlds, evolution engine and database |
| pycma | 4.5.0 | The CMA-ES algorithm |
| Python | 3.12 | ARIEL does not install on 3.13 |
| PyTorch | 2.14.0 | Only for the optional NaCPG controller and the PPO comparison baseline |

### 4.2 How a simulation runs

- **Physics** advances in **physics ticks of 2 ms** (500 per simulated second).
- **The controller** sends new motor targets every **control tick of 20 ms** (50 times per second, every 10 physics ticks).
- A 15 s walk is 750 control ticks and 7,500 physics ticks.

We step MuJoCo directly instead of using ARIEL's ready-made runner, because that runner draws starting values from a shared random generator and ARIEL's controller only runs at 10 Hz. Our way, the same gait always gives exactly the same result, and many walks can run in parallel safely.

### 4.3 The simulated motors (servos), and the biggest catch

**How a position servo works.** You give it a target angle and it pushes towards it. In the simulator:

> torque = kp × (target − current angle) − kv × (current speed)

**kp** sets how hard it pulls towards the target; **kv** sets how much it resists moving fast (damping).

**ARIEL's default is very soft:** kp = 1 and kv = 1, with no torque limit. The joint behaves like a slow spring with about a 1-second lag. For a step command with the robot floating (no gravity):

| Time after the command | 0.1 s | 0.5 s | 1 s | 2 s | 3 s |
|---|---|---|---|---|---|
| Share of the move completed | 9.5% | 39% | 63% | 86.5% | 95% |

**What this means for walking.** A joint asked to swing back and forth only follows a small part of the swing. On the starting gait (flat floor, measured peak to peak after 5 s), the hip moved 18% of what was commanded and the knee 30%.

**The early gaits, and the later `race24-*`, `course-*`, `lab-*` and `race-legs` runs, rely on this soft motor.** Evolution learned to command very large swings, because only about a fifth of the swing actually happens. The real SER0019 is much stiffer, and most of those gaits stop working when the simulator uses a stiff servo with a torque limit (section 8.6). The `speed-*`, `race-ds-legs`, `race-cpg-*`, `race-clean-*` and `weak-*` runs train on assumed stiff servo models instead, and gaits do not transfer between the two. The real servo is still unmeasured, so this remains the **biggest gap between simulation and the real robot**.

**Other motor details:**
- **Speed limit.** Targets may change by at most 5.8 rad/s (the real servo's top speed), which is 0.116 rad per control tick. ARIEL lists this speed but has no such limit: this one is our own addition. It is on by default, so every "default motor" number in this document has it on unless it says otherwise. With it off the default motor is far faster (3 m in about 5.4 s on linoleum), but those gaits do not suit the real servo (section 9.17).
- **Angle range.** Targets are clipped to ±90°. Many evolved gaits press against this clip (the early champions' left-front knee is sent −90° at some point), so the on-robot code applies the same clip (`bridge/gait.py`, section 9.19).
- **What was actually sent.** For each champion, the range of commands each servo really received is saved (`executed_command_range` in `best.json`).

### 4.4 The floors

**Friction** is how much two surfaces resist sliding. The coefficient μ ("mu") is roughly the sideways force needed to slide something, divided by its weight. Low μ is slippery; high μ is grippy.

| Floor | Friction μ | Surface | Used for |
|---|---|---|---|
| `flat` | 1.0 | ARIEL's standard floor | Early experiments (not a competition floor) |
| `linoleum` | 0.4 | Flat, slippery | Named in the course brief, used in training and still in the comparison tables. Not on the real course |
| `carpet` | 0.9 | Flat, also resists twisting of the feet | Named in the course brief, used in training and still in the comparison tables. Not on the real course |
| `rugged_carpet` | 0.9 | Carpet with gentle bumps up to 3 cm high | Named in the course brief, no longer in new training sets, still in the comparison tables. Not on the real course, whose only bumps are the mat's (section 4.6) |
| `course` | 0.4 / 0.9 / 1.0 | The generic race course: 1 m of linoleum, 1 m of carpet, 1 m of ARIEL's floor, repeated, with an optional ramp (section 4.5) | Training on 29 October; kept for the runs made on it |
| `cardboard` | 0.35 | Flat: the real cardboard's material as a plain floor | Quick look only, and a section of `lab` |
| `turf` | 0.40 | Flat: the real fake grass's material as a plain floor | Quick look only, and a section of `lab` |
| `bumpmat` | 0.70 | Flat: the real mat's material as a plain floor, **without its bumps** | Quick look only, and a section of `lab` |
| `lab` | 0.35 / 0.40 / 0.70 | The real surfaces: 1 m of cardboard, 1 m of fake grass with the 10° ramp, 1 m of the bumpy mat with its exact bumps, repeated, order shuffled in training (section 4.6) | Training from 30 October, now stopped; kept for the runs made on it |
| `race` | 0.70 / 0.35 / 0.40 | `lab` with the real start: the robot on the mat, then cardboard and grass in either order (sections 4.6 and 9.16) | The race; the floor of the `race-*` and `weak-*` runs |

**The friction values are placeholders**, not measurements of the lab floors (the three real surfaces: values from the literature until the tilt tests, section 4.6).

**A trap we had to fix.** Every ARIEL part has friction 1.0, and MuJoCo uses the larger of the two touching values, so lowering only the floor's friction changed nothing. We gave the floor priority, so its friction always wins in robot–floor contacts.

**The rugged floor:**
- a 40 m × 40 m height map (a floor described by a grid of heights) with a point every 5 cm;
- bumps made with Perlin noise (a standard way to make smooth, natural-looking random hills), about 0.4 m wide and 0 to 3 cm high;
- the robot always starts at the centre, raised just enough to clear the highest bump within 1 m;
- unless randomisation is on, **every run trained on the same bump layout** (layout number 0).

The map is finite, so walks on it are capped at 38.5 s: the time needed to reach the edge at 0.5 m/s, about 2.5 times the fastest soft-motor gait of early October. Stiff-motor gaits go faster (up to 1.3 m/s) and can leave the map in a long walk, which counts as a failure, though a 3 m time set before that stands (section 6.7).

### 4.5 The course model (29 October)

This section describes the generic course of 29 October, written before the lab facts reached the code; the real surfaces and layout are in section 4.6. The real race (section 2.1, PLAN.md item 0, the user's answers of 17 October) was then known as **one 3 m run over three sections of about 1 m, each a different surface of unknown friction** (carpet is one), between walls 1.5 m apart, with **possibly one uniform ramp** up and down of at most 15°, probably in the carpet section. None of the four single floors looks like that: a gait trained on them never meets a change of friction mid-walk, never meets a slope, and spends a quarter of its training on bumps that do not exist. The `course` floor models what was known then. Its design, the alternatives considered and the simulator facts it rests on are written up in `experiments/course_design.md`; this section says what the code does.

**Geometry.** The robot is spawned at the origin facing world +y; the start line is y = 0 and x is sideways. Ahead of the start line lie 50 one-metre "slots": slot k (from y = k to k + 1 m) carries section `k mod 3` of (linoleum, carpet, ARIEL's floor), so the three surfaces **repeat every 3 m** over a 50 m runway. Behind the start line one 50 m pad carries the first section's surface, so the whole robot (it is 0.84 m long) starts on one surface. Every section is a flat box 40 m wide with its own sliding friction, twisting friction and contact type, and it outranks the robot's parts (priority 1) exactly as the single floors do; a foot standing across a border gets one contact from each box, each with that box's friction. Carpet is the middle section because the ramp, if any, is "probably in the carpet section".

**Why repeat the pattern instead of extending the last section?** Fitness is distance in 15 s, and our gaits cover 4–5 m in that time (10–20 m with a stiff motor). If the course simply continued on its last surface, the score would be dominated by whichever surface happened to come last, and a fast gait would see at most two changes of friction. Repeating keeps the three surfaces equally weighted and gives a friction change every metre at any speed. The first 3 m, which is all the race clock sees, are exactly the real course: two changes of surface and at most one ramp. (Switching to "extend the last section" is a one-line change.)

**The ramp** (`--ramp DEG RUN AT`) is two tilted boxes, one up and one down, with slope `DEG` (0 = no ramp; up to 30° is accepted, the lab says at most 15°), a horizontal run of `RUN` metres per side and its foot `AT` metres from the start line (at least 1 m, so the robot never starts on it). It appears once, rests on the section under its foot and carries that section's friction; a 15° ramp with 0.4 m runs is a hump 10.7 cm high. **The carpet step** (`--course-step M`, at most 1 cm) raises the carpet section, so the feet meet a real edge at its borders (the carpet's thickness is a lab question). Without those flags the course is flat with no ramp.

**Runway and failure.** A walk on the course is capped at 32.8 s: the time to reach the end of the 50 m runway at 1.5 m/s, faster than any gait so far (the stiff-motor gaits do up to 1.3 m/s); the 30 s race fits. A robot that reaches the end of the runway or its 40 m width has failed, like one leaving the bumpy floor (section 6.5). The lane walls are **not** modelled (touching them is not penalised in the race, and a wall would disturb the gait in ways we cannot predict); instead every replay reports **the lane the robot needed**, the narrowest strip centred on the start line, along the start heading, that held every corner of the robot during the whole walk (the real lane is 1.5 m; the 24-brick body standing still needs 1.20 m).

**What stays the same.** The fitness formula, the two rules and the race clock (sections 6.2–6.7) are unchanged: the course adds no term. The 3 m of the race are measured horizontally along the start heading, not along the slope, which is what a tape measure on the floor would say. The clearance rule measures the vertical gap to the local floor, on a slope a slight overestimate of the true gap (at most 3.5 % at 15°, 0.7 mm at the 2 cm rule). ARIEL's `flat` floor stays a preset and stays in every replay and report table, so the other group's 13 s can still be compared. Course scores and four-floor scores are **not** comparable with each other (no bumpy floor, other frictions): every table says which it reports.

**Cost.** Fifty-three floor boxes instead of one plane make a 15 s walk about 14 % slower to simulate (108 ms against 123 ms for the race body, measured by the test `test_benchmark_course_rollout_overhead`); building the world takes 16 ms. A course run with 4 random courses per gait still costs a third of the old four floors × 3 scenarios.

**How a random course is applied.** Each rollout's course (section order, frictions, ramp, step) is written straight into the compiled MuJoCo model, into the arrays that hold each box's friction, contact type, position, tilt and size, and the original values are written back afterwards, bit for bit (a test compares nine arrays before and after). Nothing is recompiled, so changing the course costs a fraction of a millisecond. Five MuJoCo facts, each verified by a probe and pinned by a test, make this possible: a box can be moved, tilted and resized at run time only if it is the single shape of its own fixed body; a tilt is ignored until the box's "same frame as its body" flag is cleared; after a resize its bounding sphere and box must be rewritten by hand; two fixed boxes never collide with each other, so the ramp may overlap the sections freely; and ARIEL's plane floor can be turned into a box when the world is built. The spawn height follows the surface the robot starts on (a shuffled order that puts the raised carpet first lifts the start by the step).

**Calibration and randomisation.** A course has no friction of its own: measured values for linoleum, carpet and ARIEL's floor (section 9.2) reach its sections by name. How the course is randomised during training, and the fixed set champions are checked on, is in section 9.3; how the champions of 29 October fared on random courses without any course training is in section 9.14.

### 4.6 The real course: facts from the lab (28–30 October), and what the code does

The lab session of 28 October settled most of what section 4.5 had to guess. The real surfaces are now courses of their own, `lab` and, with the real start, `race` (end of this section); the generic `course` with its three placeholder surfaces (linoleum, carpet, ARIEL's floor) stays, for the runs made on it. The dated record of everything the user has told us, with our reading of the photos and the questions still open, is `experiments/real_course.md`; the photos are in `experiments/real_course_photos/`. The facts so far:

- **Three surfaces, one per section: cardboard, fake grass (artificial turf), and a bumpy rubber mat.** The cardboard's friction is unmeasured; the user first said about the same as the turf's (29 October), then less than the turf's (30 October, after the tilt tests), and the later statement holds.
- **The incline is 10°, and it lies in the fake grass section.** The user expects a 0.5 m climb and a 0.5 m descent, both at 10° and with no flat top (the organisers' build is not confirmed): exactly the two-slope ramp of section 4.5 with 0.5 m runs, a crest 8.8 cm high. The grass covers the ramp (confirmed 30 October).
- **The layout (30 October):** all three sections are exactly 1 m; **the robot starts standing on the bumpy mat**, which is therefore the first section, and walks forward through the other two (their order is still open); walls 1.5 m apart run the whole length; the smooth yellow lab floor is not part of the course. Grass about 1.4 cm thick, cardboard 4–5 mm, the mat's base 3 mm with bumps to 12 mm. Still open: which part of the robot has to cross the 3 m line, about 1.5 s of difference.
- **A printed foot cover exists** ("the sock": a 3D-printed sleeve with tread that slips over a foot brick, not glued), so a change of foot grip is possible after all; its friction on each surface has to be measured with the cover on, and whether it is allowed in the race asked.
- **The bumpy mat** (18 photos, user's measurements of 29 October): black rubber-like tiles with parallel grooves that divide them into strips of about 5–6 cm (fold hinges), each strip carrying one stepped, rounded-triangular pyramid at a time in a loose zigzag, with a gap of 2–3 cm between neighbouring bumps (centre to centre about 4.5–6 cm). Three bump sizes, all with terraces of about 1 mm: 0.9 cm high and 3 cm wide, 0.7 cm and 2.5 cm, 0.5 cm and 2 cm, on a base 0.3 cm thick, so the tallest bumps stand 1.2 cm above the floor. The material is firm but the bumps squeeze slightly under weight. All tiles share the one pattern, they will be taped to each other and to the floor, and the robot will walk **across** the grooves, so a foot meets a groove edge every 5–6 cm. The flat base between the bumps is exposed, so a brick corner can stand on it and push against the flank of a bump: the mat is not a uniform floor, and its bumps need geometry in the simulation, not only a friction value (section 9.15). A second, denser tile pattern is visible in the photos, but the user says all the tiles of the course share the one pattern.
- **Foot switches can be obtained** (the user intends to engineer them), so the foot-switch network of section 9.12 becomes a real candidate; the simulation's ideal switch will get the real sensor's latency and bounce once the sensor is chosen.
- Borrowing a servo for measurements at home is not possible (28 October).
- **The robot's parts** (photos of 29 October, `experiments/real_robot_photos/`): the bricks are hollow printed cubes with a large round opening on every face; the ±45° knee mount exists, so the race bodies can be built as simulated; there are plenty of bricks. **Nothing can be glued to a foot**, now or probably ever, so foot pads are out of the plan and the bare-plastic friction values are the ones that matter; a foot switch would have to be fixed mechanically. Masses, dimensions and material are to be measured on the next lab day (`LAB_CHECKLIST.md` 7.6).
- **The servo is the DFRobot SER0019 (DSS-M15, "metal geared 15 kg 180°")**, photographed on 29 October: the very servo the simulator's stiff-motor files had assumed from ARIEL's design (section 4.3, `experiments/datasheet_servo.json`). Datasheet: 4.8–7.2 V; stall torque 1.32 N m at 6 V and 1.47 N m at 7.2 V; no-load speed 5.8 rad/s at 6 V (0.18 s per 60°) and 6.5 rad/s at 7.2 V; stall current 1.8–2 A. So the "datasheet servo" experiments of section 9 were about the right motor; what they lacked, and the lab must still supply, is how it behaves under load (speed under a leg's torque, proportional band, gear friction) and the voltage the robot actually runs it at. Twelve such servos stalled together draw over 20 A, which bounds the power supply question.
- **The head unit** (photos of 30 October): the 20 cm core holds a Raspberry Pi with two servo HATs (the boards the servos plug into), a camera, and space for a battery; it is reached over the network at a fixed IP address (an HDMI cable for first contact), and which socket drives which servo must be photographed. **There is an IMU on board** (confirmed by the user on 30 October), so the network controllers of section 9.12, which read tilt, gyro and heading, can run on the robot as designed. The board stack is the CI Group's own **RoboHat**, and its published library told us the rest (verified in the source on 30 October, details in `experiments/real_course.md`): two servo boards with a PCA9685 chip each, 32 channels at 50 Hz, 500–2500 µs over 180°, exactly our control rate; a Pololu MinIMU-9 v5 (LSM6DS33 accelerometer and gyro, LIS3MDL magnetometer) sampled at 1.66 kHz but returned in raw counts, so our controller must convert to g and rad/s itself; battery thresholds written for a three-cell lithium pack, with the servo rail voltage set by converters whose output the code does not state (the packs photographed in the lab on 30 October are two-cell 7.4 V LiPos of 1,500 and 2,200 mAh, about 0.1 kg each, plus a four-cell drone pack and a single-cell pack, so which pack the robot runs on, and whether the Pi's shutdown threshold accepts it, is a question for the lab); and, unexpectedly, an ADC on each servo board that reads the servos' own potentiometers as an angle. If the servos are wired for it, the robot reports joint angles after all, which would let us measure the servo's tracking under load directly from the robot and give the controllers a sensor the simulation has not offered them.

**What the code does** (30 October; `TERRAINS["lab"]` in `hexapod/terrain.py`, designed and reviewed in `experiments/surface_design.md`). `lab` is the course model of section 4.5 with the real surfaces; everything said there about the runway, the 32.8 s cap, the 3 m clock, the walls and the writing of a course into the compiled model holds here too.

- **The three surfaces.** Cardboard: sliding friction 0.35, its top 4 mm above the floor. Fake grass (`turf`): 0.40, 8 mm. Mat (`bumpmat`): 0.70, a flat base at 3 mm with the bumps on top. **The frictions are nominal values from the literature (assumption), and the 4 mm and 8 mm are assumptions**, until the tilt tests and the ruler (`LAB_CHECKLIST.md` 7.3) replace them. The three also exist as plain floors for a quick look, but the plain `bumpmat` has no bumps and is 0.6–1.2 s too fast over 3 m, so the default `replay` and `report` tables leave them out and add only `lab` to the five older floors.
- **On `lab` the section order is drawn, not fixed**, because `lab` was built before the 30 October answer. Nominally the order is cardboard, grass, mat, repeated; training shuffles it. `--course-order` sets an order and `--section-height` a height, up to 1 cm.
- **`race` is `lab` with the real start** (section 9.16). The same surfaces, heights and ramp, in the order mat, cardboard, grass, with the start line 0.40 m into the mat, so the whole robot stands on the mat. The sections, the pad behind the mat, the bump patches, the ramp, floor height, spawn, runway edge and rollout cap (32.57 s) follow the start line. The mat is 1.6 m wide, so that the per-walk shift leaves no flat stripe in the lane. In training the mat stays first and the other two swap, 6 and 6 of 12 validation courses (`--course-keep-first`), and the grass's firm top is drawn at 6–14 mm (`--section-height-of`). `lab` and `course` are unchanged, and `race` appears in a table only when named.
- **The ramp is tied to the grass** (`ramp_in`): 10°, 0.5 m up and 0.5 m down, no flat top, crest 8.8 cm, its foot at the start of the grass section whichever slot that is, with the grass's friction. A flat top (`--ramp-top`) adds a third box, built only for a course that has one, so older courses keep exactly the same boxes. On `lab`, with the grass drawn first, the foot lies on the start line, so the robot starts over the ramp and drops onto the slope; the real robot never does that, because the mat comes first, and `race` refuses such a course.
- **The mat is exact geometry.** Eighteen strips across the course with 3 mm grooves between them, and 540 stepped, rounded pyramids per 1 × 1.5 m patch: three sizes (5, 7 and 9 mm high), one per position in a zigzag along each strip, turned at random (seed 2027, stored with the run). Two patches lie under the first two occurrences of the mat's slot, 1,116 shapes in all, and together they form **one** fixed body, moved at once per walk by writing its position and heading. A bump is a small convex mesh, with three meshes shared by all of them. A height map was rejected: MuJoCo collides one prism per cell, which tilts the contact directions of a walking robot far from the vertical.
- **What the rules see.** Inside a patch the floor height is the plane through the bump tops, 12 mm up (section 6.3). Outside the patches a mat slot is its flat slab at 1 mm with the mat's friction: behind the start line, beyond the 1.5 m width, and from the third occurrence on, past 6 m. So the 3 m clock is exact, and the distance in a 30 s race past 6 m is slightly optimistic. On `lab` a mat drawn into the first slot starts the robot on a smooth pad with the bumps beginning at the start line; on `race` the bumps lie under the whole robot.
- **How soft the mat is.** It is rigid at the nominal, with a band for training: `bump_softness` adds 0–1.5 mm of penetration under a test load, by raising the contact's time constant on the bump shapes. The scale was calibrated by a probe (a 0.055 kg brick corner loaded to 12 N on a large bump, `BUMP_SOFTNESS_TABLE`; the defaults' own 0.533 mm is its zero; capped at 3 mm, just below where the brick's faces drop onto the flanks). **A millimetre on this scale is not a millimetre on the real mat:** the same setting under the lab's brick and bottle reads about a tenth of it, so a measurement must be converted (`experiments/results/s12_softness/probe_a0.log`, section 3).
- **Variation per walk.** Besides order, frictions and ramp, each random course shifts the mat by up to one bump spacing, turns it half round in half of the walks and draws its softness (section 9.3). The bump layout itself is fixed by the run's seed.
- **The grass is an optimistic rigid sheet** at the assumed loaded height. The probe of the design's task S6a asked whether a soft pile changes the result. Softness alone stalled nothing (measured with hard friction rows in the solver: under the runs' solver settings a soft surface creeps sideways, an artefact), but **raising the firm top by a few millimetres did**: `race24-legs-forever` from 6 of 7 finishes to 0 of 7 at +3 mm and `course-fl` from 5 of 7 to 0 of 7 at +2 mm in the nominal order (seven nearby frictions per cell; with the mat first they tolerate more), while `fast-l-robust` holds to +6 mm and `course-legs` loses at most 0.6 s up to +6 mm. So the height matters, it is unmeasured (real grass about 14 mm unloaded), and no pile was added (`Terrain.pile` is the probe's field: it is checked and saved, and nothing reads it). Measuring the loaded height is priority 1 on the next lab day, straight after the bridge steps (`experiments/results/s6a_turf_probe/probe_summary.md`, `LAB_CHECKLIST.md` 7.6). The probe recommended a height band for training: `race` draws the firm top at 6–14 mm, an assumption (section 9.16), and the `lab` runs trained on 8 mm.
- **Old runs are untouched.** `course`, `flat` and the other floors build and draw exactly what they did. A test replays the stored records of `course-fl` and `course-legs` bit for bit, and old `config.json` files load unchanged. The bump settings and new ramp settings are written to a run's files only when a course has them.
- **Still to come from the lab:** frictions, heights, the order of the two sections after the mat, the bump spacing and the groove sizes, whether the ramp starts at the section's edge and how high its foot edge is, how much a bump squeezes, and which part of the robot must cross the 3 m line (`LAB_CHECKLIST.md` section 7). A foot edge above 1 cm would need a small model addition.

**Before `lab` existed** training used the generic `course` preset with the ramp **always on** at 8–12°, since the incline is now certain and was the only thing the champions could not do (section 9.14). On 29 October two hardening runs were started on that basis: `course-fl` (a branch of `fast-l-robust`, the CPG) and `course-legs` (a branch of `race24-legs-forever`, the per-leg network, now also under the servo, delay, payload and friction randomisation it never had), 4 random courses per gait, 12 validation courses, 1,000 generations, 8 workers each. They were then branched onto `lab`, so what they learned about the ramp is kept (section 9.15).

**Result the same afternoon** (both finished within 90 minutes, about 3 s per generation): the CPG branch converged early at 2.07 m per 15 s on the twelve validation courses, 3.4 m on an easy ramp and 1.2 m on a steep one, with both rules kept: starting from the hardened flat-ground gait with a small step size, it never found a way up the steeper ramps. The network branch reached 3.42 m per 15 s, 4.1–5.1 m on the three courses printed, climbing and descending 8–12° ramps at 28–34 cm/s, but with its legs closer than the 1 cm rule 2–8 % of the time and the body once under 2 cm. So on ramps the network leads the CPG by a wide margin after one afternoon; the CPG needs a fresh run (a larger step size or a different gait prior) rather than a branch, and the network needs the leg rule hardened. Both were then redone on `lab` from 30 October. Those runs are stopped and saved (section 9.15).

---

## 5. The "brain": how the legs are moved

### 5.1 A rhythm generator (oscillator / CPG)

Animals have nerve circuits in the spinal cord that produce walking rhythms without the brain planning each step. These are called **central pattern generators (CPGs)**. Our default controller copies the idea in its simplest form, and this section describes it. The other kind of race candidate is a small neural network shared by all six legs (`neural-legs`, 179 genes, section 9.12); the best gait on the datasheet servo, `race-clean-legs-forever`, is one. The CPG works like this:
- **Each leg has its own clock** that goes round and round, like the hand of a watch.
- The hip and knee angles are smooth waves (sine and cosine curves) read off that clock.
- The controller is **open loop**: it ignores sensors, and the commands depend only on time. The one exception is the optional gyroscope steering (section 9.5).

### 5.2 One step cycle: stance and swing

Each **step cycle** of a leg has two parts:
- **Stance:** the foot is on the ground and pushes backward, which moves the body forward.
- **Swing:** the foot is lifted and brought forward again.

The **duty factor** ("duty") is the fraction of the cycle a foot is meant to spend on the ground (0.5 = half on the ground, half in the air). The code stretches the clock so that the *commanded* stance takes exactly `duty` of the cycle; with the lagging soft servo, the real time on the ground differs.

### 5.3 What the hip and the knee do

- **Hip** = hip centre angle + hip swing size × (a wave). It sweeps the foot from front to back during stance and brings it forward during swing.
- **Knee** = knee centre angle + knee lift size × (a wave, shifted by the "knee lag"). With a lag of half a cycle, the foot is pressed down in stance and lifted in swing.
- A **negative knee centre angle** pushes the feet down and raises the body. This is how the robot stands up.

One sign rule is used on both sides: hip > 0 means foot forward, knee > 0 means foot up. The code translates this to each motor's real direction (section 5.8).

### 5.4 The genes: the numbers evolution can change

A **genome** is the full list of numbers that describes one gait; each number is a **gene**. Every gene is stored as a value between −1 and +1, and the code converts it to a physical value in a fixed range.

| Gene | Range | Starting value | Meaning |
|---|---|---|---|
| frequency | 0.2 to 2.0 Hz | 0.8 Hz | Step cycles per second. Each leg lifts once per cycle; in a tripod gait the robot takes two steps per cycle (one per group of legs) |
| duty | 0.35 to 0.8 | 0.55 | Fraction of the cycle a foot is on the ground |
| phase | −180° to +180° | 0 | How far a leg row's timing is shifted away from the tripod pattern (0 = exact tripod). The front row is the reference, so the middle and rear rows each have one |
| knee lag | 0 to 360° | 180° | Knee timing relative to the hip (180° = lift during swing) |
| hip amplitude | 0 to 1.3 rad (0 to 74°) | 0.5 rad | How far the leg swings forward and back |
| knee amplitude | 0 to 1.5 rad (0 to 86°) | 0.7 rad | How high the foot lifts |
| hip offset | −0.8 to 0.8 rad | 0 | Centre angle of the hip swing |
| knee offset | −1.57 to 0.4 rad | −0.9 rad | Centre angle of the knee (negative = body raised) |

### 5.5 How many genes: three options ("encodings")

| Option | Genes | What is shared |
|---|---|---|
| **`bilateral`** (default) | **19** | The left and right leg of each row share their genes and run half a cycle apart. Genes: frequency, duty, 2 row phases, then 5 shape genes (knee lag, hip and knee amplitude, hip and knee offset) for each of the 3 rows |
| `none` | 37 | Every leg has its own genes |
| `tripod` | 7 | One set of shape genes for all legs, with fixed tripod timing. Few enough to tune by hand on the real robot (the slides' "5 to 8 parameters") |

**Why bilateral is the default.** Sharing genes between left and right means no steady turning is built into the gait, and the search space is much smaller. Luca's plan named "spinning or sideways motion" from bad leg coordination as a risk; this answers it. It is not perfect: the first steps are not symmetric, so the robot can still drift off course at the start (section 8.6).

### 5.6 The starting gait: a tripod

A **tripod gait** moves the six legs in two groups of three:
- **Group A:** left-front, right-middle, left-rear (L1, R2, L3).
- **Group B:** right-front, left-middle, right-rear (R1, L2, R3).

While one group stands and pushes, the other swings forward. There is always a triangle of feet on the ground, so the robot cannot tip over. Insects walk like this.

Evolution does not start from random numbers. It starts from this **hand-made tripod gait** (the "prior"), with the starting values in the table in 5.4. How well it walks (15 s each):

| Floor | Distance forward | Score (fitness, section 6) |
|---|---|---|
| flat | 0.259 m (about 1.7 cm/s) | 0.252 |
| linoleum | 0.387 m | 0.379 |
| carpet | 0.268 m | 0.261 |
| rugged carpet | 0.249 m | **−0.269**: the body dipped below 2 cm, so the penalty applied |

### 5.7 The alternative brain: ARIEL's NaCPG

ARIEL ships its own CPG, NaCPG: a network of oscillators that influence each other. We kept it as an option (`--controller nacpg`), driven by the same genes. The hips are linked in a ring around the body and each knee is linked to its own hip. Problems we found: it ignores one of its own parameters (the offset, so we add it ourselves); above about 1.5 Hz the hips and knees drift out of step, so it is capped at 1.2 Hz; and it is about 15 to 17 times slower to simulate.

**Note from a meeting:** the professor called CPGs "outdated". The user confirmed on 17 October that this applies to us: current studies point to networks. The race result still decides which controller races (`PLAN.md` section 5). Section 9.12 has the test this prompted.

### 5.8 From the brain to the motors (every control tick)

1. The controller produces 12 target angles using the shared sign rule.
2. Optional extras are applied: soft start and steering (section 9.5).
3. Targets are clipped to ±90°.
4. The speed limit is applied (at most 0.116 rad of change per control tick).
5. An optional delay holds each command back, to imitate a real robot's lag.
6. Each target is multiplied by that motor's **servo sign** (+1 or −1) and sent to the motor.

**Servo signs** are measured on the model, not assumed: each joint is turned a little, and the code checks whether the foot moves forward (hip) or up (knee). For the default body: left legs hip −1, knee +1; right legs hip +1, knee −1.

---

## 6. How a walk is scored (fitness)

### 6.1 One test walk ("rollout")

A **rollout** is one simulated walk of one gait on one floor. It starts from rest with the robot lying on its belly, also on `race`. The real robot starts standing on the mat (section 4.6), so the simulated 3 m clock includes rising to stand, which the real race probably will not. On the soft motor that costs about 0.6 s (`fast-l-robust`, `PLAN.md` item 15). During training a rollout lasts **15 s**; the code refuses anything shorter and allows up to 38.5 s on the rugged floor and 32.8 s on the course (32.57 s on `race`).

### 6.2 The fitness formula

**Fitness** is the score evolution tries to maximise, in metres:

> fitness = forward − 0.5 × |sideways| − 0.2 × |turning| − (body-too-low penalty, if any) − (legs-too-close penalty, if any)

| Term | Meaning |
|---|---|
| forward | Metres the core moved along the direction it faced at the start |
| sideways (lateral) | How far it ends up to the left or right of that straight line |
| turning (yaw) | How far its final heading points away from the starting direction, in radians (left and right turns cancel; a full spin counts 2π ≈ 6.28) |
| penalties | Explained below (6.3 and 6.4) |

**In words:** walk far, walk straight, end facing forward, and keep the body up. Ending 10 cm off the line costs 5 cm of score.

### 6.3 The clearance rule (body must not scrape the floor)

- The robot gets **1 s to stand up** from lying down.
- After that, the **core and the two spine bricks** should stay at least **2 cm** above the floor directly beneath them. The legs do not count.
- **too_low** = the fraction of control ticks (after the first second) in which the body was closer than 2 cm.
- If too_low > 0, the penalty is **0.5 m + 5 × too_low**. One bad tick out of 700 already costs about 0.507 m.

**Why so harsh.** A fixed 0.5 m for any violation means evolution does not trade "a little scraping" for speed; it removes scraping completely, at least under the conditions it trains on.

**How clearance is measured.** The code places points every 2.5 cm on the surface of each body block and compares their heights with the floor height right under them, so bumps under the belly count. This is pure geometry and does not change the physics. (MuJoCo's own contact margins change the physics, and its distance function gives wrong answers on bumpy floors, so both were rejected.) On the real course's mat (section 4.6) the floor height inside a bump patch is the plane through the bump tops, so "2 cm" there means 2 cm above the tops; that is conservative between bumps, by up to 9 mm.

**History of the rule.** Before it existed, evolution carried the body only 1.5 to 6 mm above the floor, because a low body walks faster. Adding the rule cost the default body about 9% of its distance (2.54 m → 2.32 m in 15 s) (reported). Evolution still pushes the body down to *just above* 2 cm, so the safety margin is thin.

### 6.4 The leg rule (legs must not hit each other)

Added on 13 October, after the user learned that stumbling over its own legs is a real problem for walking robots.

- After the stand-up second, **any two legs on the same side** (front–middle, middle–rear, front–rear) must stay at least **1 cm** apart (`--min-leg-gap`, default 0.01 m for new runs; `0` = only forbid touching; `off` = not checked). Legs on opposite sides are kept apart by the body, which was checked.
- With `--legs-from-start` the leg rule applies from t = 0 instead. The `race24`, `course`, `lab`, `race-clean` and `weak` runs have it on; of the runs on `race` only the `race-cpg-24` and `race-cpg-short` lineages do not.
- **legs_too_close** = the fraction of control ticks closer than that; the penalty is **0.5 m + 5 × legs_too_close**, the same as for a low body.
- **How it is measured:** the true 3D distance between every part of the two legs (including the other leg's hip), using MuJoCo's distance function between the boxes, with a quick bounding-sphere pre-check so it costs only about 5 to 12% extra simulation time. It reads positions only and does not change the physics. An independent review checked it against a brute-force calculation on 2,100 random poses (no mismatch) and found no leg collision that it missed.
- **Old runs** (everything before 13 October) did not have the rule and keep their scores. `replay` and `report` still show their leg gaps.

**What we found when we measured the old champions** (control ticks after the stand-up second with two legs of one side touching, on linoleum / carpet / bumpy carpet):

| Champion | Legs touching | Closer than 1 cm |
|---|---|---|
| `marathon` | 18% / 12% / 11% | 46% / 41% / 42% |
| `flat-short` | 33% / 3% / 34% | 78% / 69% / 78% |
| `flat-knee45` | 24% / 29% / 17% | 52% / 55% / 49% |
| `flat-long` | 86% / 91% / 90% | 100% / 93% / 95% |
| `flat-short_wide_spine` (leg rows 25 cm apart) | 0% / 0% / 0% | 5% / 3% / 4% |

So the stumbling was real in our simulation too: evolution happily used gaits where the legs knock together, because nothing penalised it. With a stiff motor (full swings) the legs of every old champion touch almost all the time.

**The rules window (31 October).** With the fast servo a race lasts about 3 s of the 15 s rollout, so the fractions above are diluted about five times. `--rules-until 3` judges both rules on the race only, with a stronger penalty; it is off by default and every older run is scored as before. Section 9.18 has the rule and the measurements.

### 6.5 Failed walks

A rollout scores **−1** if the simulation "blows up" (numbers become invalid; detected from MuJoCo's warnings, because MuJoCo silently resets itself), if the robot walks off the edge of the bumpy floor or of the course's runway (section 4.5), or if it ends the walk tipped over by more than 60°. With the rules window on (section 9.18) the score is −1 − 11 X instead, where X is the penalty strength and 11 m is the most the two rules can cost at x1, so a robot never gains by falling over rather than breaking the rules.

### 6.6 Several floors

A gait trained on several floors does one rollout per floor, and the scores are **averaged** (taking the worst one instead is also possible, `--aggregate min`). Section 9.3 explains the extra rollouts used with randomisation.

### 6.7 The race clock: the real competition measure

The **race clock** records the time until the core is first 3 m ahead of where it started, measured along the direction it faced at the start, to the nearest 20 ms. If it never gets there, the result is **DNF** (did not finish). A robot that crosses 3 m and later walks off the end of the 40 m bumpy floor or the 50 m course runway (only the very fast stiff-motor gaits do) keeps its 3 m time.
- On the course the 3 m are **horizontal**, along the start heading, whatever the ramp: a tape on the floor, not a tape along the slope (section 4.5).
- Race tests run for **30 s** (`replay --race`, `report --race`). `replay` also prints the lane the robot needed (`lane m`; the real lane is 1.5 m).
- The clock starts at t = 0, so the 1 s stand-up counts.
- An analysis found that the 15 s training distance ranks gaits in almost exactly the same order as the 3 m time (rank correlation 0.995). Training on 15 s distance is therefore a good stand-in for the race.

---

## 7. How evolution finds better gaits

### 7.1 Basic words

| Word | Meaning here |
|---|---|
| **genome** | One candidate gait: the list of numbers that describes it, 19 for the default CPG and 179 for the per-leg network `neural-legs` |
| **population** | The group of genomes tested together (24 at the start) |
| **generation** | One round: create a population, test all of it, learn from the results |
| **fitness** | The score of a genome (section 6) |
| **evaluation** | Scoring one genome; it may need several rollouts (one per floor) |
| **seed** | A number that fixes all "random" choices, so a run can be repeated exactly (we use 42) |
| **worker** | One simulation process running on one processor core, so several gaits are tested at once |

### 7.2 CMA-ES in plain steps

CMA-ES stands for **Covariance Matrix Adaptation Evolution Strategy**. Picture a cloud of candidate gaits around a current best guess.

1. **Start.** The centre of the cloud is the hand-made tripod gait. Its size (**sigma**, the step size) is 0.25, about one-eighth of each gene's range.
2. **Sample.** Draw 24 genomes at random from the cloud.
3. **Test.** Simulate all 24 (in parallel) and score them.
4. **Rank.** Sort them by fitness. The best 12 become the "parents"; better ones count more.
5. **Move and reshape:** move the centre towards the good genomes; stretch the cloud in directions that paid off and narrow it in directions that did not (the "covariance matrix adaptation"); grow the cloud while progress is steady and shrink it near a peak.
6. **Repeat** from step 2.

There is no hand-written crossover or mutation; the cloud itself produces the variation. CMA-ES is built to *minimise*, so it is given *minus* the fitness. Genes are kept between −1 and +1. When the cloud has shrunk so much that new samples barely differ, CMA-ES has **converged**.

| Setting | Value |
|---|---|
| Population size | 24 (12 parents) |
| Starting step size (sigma) | 0.25 (0.1 for a branch, section 9.4) |
| Seed | 42 |
| Generations | 100 by default, or "forever" |

### 7.3 ARIEL's evolution engine: the metronome and the logbook

ARIEL's evolution engine (`ariel.ec.EA`) drives the loop, one generation per step, and records **every gait ever tested**, with its score, in an SQLite database (`database.db`). The "intelligence" is in CMA-ES; ARIEL provides the structure and the record.

### 7.4 Testing in parallel

The gaits of a generation are spread over several workers (by default the number of processor cores minus 2; 16 in our big runs). The results are identical to testing them one by one, and an automated test checks this. Each worker that simulates the bumpy floor needs about 0.2 GB of memory.

### 7.5 Restarts ("IPOP-CMA-ES")

A search can get stuck on a peak that is good but not the best (a **local optimum**). With restarts switched on:
- **Trigger:** after **30 generations without at least 1 cm of improvement**, or when CMA-ES has converged, the search starts again.
- **Fresh start:** from a **random** gait, with a **doubled population** (24 → 48 → 96 → 192, capped at 192). IPOP stands for "Increasing POPulation": a bigger population explores more widely.
- **Nothing is lost:** the best gait found so far is always kept.
- The long runs since mid-October do not use these restarts. They continue through `experiments/train_forever.py`, which never restarts from random: after 500 generations with no new best, or on convergence, it branches from the lineage's best run. Each of its restarts has other validation courses, so its scores do not compare and its `best.json` can replace a cleaner gait, a known flaw not yet fixed (section 9.20).

### 7.6 Running until stopped, stopping safely, resuming exactly

- **`--forever`** keeps evolving until you stop it, with restarts switched on automatically.
- **After every generation** the whole search state is saved to `checkpoint.pkl`: the CMA-ES cloud, the random generators, the counters and the best gaits.
- **Stopping:** Ctrl-C, `kill`, or closing the terminal all stop the run the same tidy way: it re-checks the best candidates, saves, and exits within a few seconds. Extra Ctrl-C presses are ignored while it saves. A hard kill (`kill -9`) saves nothing new but loses at most the generation in progress, and the workers shut themselves down.
- **`--resume`** continues exactly where the run stopped: same random numbers, same next step, as if it had never stopped. Tests check this, including resuming in a new process. (This needed a fix: pycma files past genomes under a code number that Python changes in every new process, so they have to be re-filed after loading.)

### 7.7 Picking the champion

The **champion** is the gait a run hands back.
- **During the run:** each generation's best genome replaces the champion only if it is strictly better. With random conditions (section 9.3) this comparison uses a fixed **validation set**: one fixed list of test conditions, the same for every candidate, so no gait wins by drawing easy conditions. Without random conditions, the validation set is simply the training floors under normal conditions.
- **At the end (or on stop):** four candidates are re-scored side by side on the validation set and the best wins: the best genome ever seen, the best of the last generation, the centre of the CMA-ES cloud, and the running champion. `best.json` records which one won (`source`).

### 7.8 What each run saves (in `runs/<name>/`)

| File | Content |
|---|---|
| `config.json` | All settings, plus where the run came from if it is a branch |
| `best.json` | The champion: genome, decoded gait, per-floor results, settings |
| `history.csv` | One row per generation: best, mean, median and worst score, best ever, champion, step size, restarts, population size, time used. With random conditions, `best` and `best_ever` are scores under that generation's random draws; `champion` is the validated score |
| `fitness.png` | Plot of the scores over the generations |
| `checkpoint.pkl` | Saved search state, for resuming |
| `database.db` (+ `database-2.db` …) | Every gait ever tested (ARIEL's logbook); one file per session |
| `*.mp4` | Videos, if made with `replay --video` |

In `runs/`, videos exist for `marathon`, `flat-short`, `multi-short` and `my-run` (one per floor), `flat-long_thigh` (flat and rugged carpet only), `fast-k45t1s1`, `fast-l`, `fast-l-robust`, `fast-steer`, `fast-xl` and a few `cvn-*` network runs. There is none in `runs/` for `marathon-robust` or for any `course`, `lab`, `race`, `race-clean`, `weak` or no-limit run. Videos of some of those on the course are in `experiments/results/lab_track/`.

---

## 8. The experiments we ran, in order, and their results

### 8.1 Timeline

| Date | What happened |
|---|---|
| 30 Sep | Built the body, controller, simulator setup, floors and evolution. First batch of 100-generation runs. Code reviews found bugs (section 10.2), so the batch was run again after the fixes |
| 30 Sep | Added the "body must not scrape the floor" rule and **re-ran every run** (all numbers below are from these re-runs; early figures such as 2.54 m for `flat-short` or 2.95 m for `flat-long_thigh` are superseded) |
| 30 Sep | Added run-until-stopped mode with restarts, checkpoints and resume. The user started the `marathon` run |
| 1 Oct | `marathon` resumed, then paused after 1,169 generations. Analysis of all results (section 8.6) |
| 1 Oct | Built the team-plan features (calibration, randomisation, branching, steering, tripod encoding, race clock). Ran `marathon-robust`. Held-out robustness test (section 9.8) |
| 1 Oct | Independent review of the new features; 21 issues fixed |
| 6 Oct | Race replay of the two main gaits (section 8.7) |
| 7 Oct | Held-out test extended to all good champions; this document |
| 13 Oct | Leg rule (legs at least 1 cm apart); body-spacing × motor-model grid; independent check of the stiff-motor speeds; gearbox settings; new fastest body and gait `fast-k45t1s1` (section 9.9); CPG versus neural network, rounds 1 and 2: the race, then start and CMA-ES variant; round 3 started (section 9.12) |
| 14 Oct | CPG versus neural network, rounds 3 to 5: one network shared by the legs (round 3 finished), the tripod rules removed one at a time, foot switches, 800-generation runs (section 9.12); presentation videos and slides |
| 16–17 Oct | Improvement review (`PLAN.md`); training moves to a course model |
| 29 Oct | Generic course model, zero-shot test, `course-fl` and `course-legs`; the lab facts (sections 4.5, 4.6, 9.14) |
| 30 Oct | The real surfaces: `lab`, then `race`; the lab runs and the first runs on `race` (sections 9.15, 9.16) |
| 31 Oct | Our own speed limit found (section 9.17); the rules window and the `race-clean-*` runs (section 9.18); the bridge written, never run on a robot (section 9.19) |
| 1–2 Nov | Weak-servo hedge, 12 h unattended (section 9.20). Nothing is training now |

### 8.2 The batch of short runs (100 generations each)

All runs used CMA-ES with population 24 and seed 42, 15 s rollouts, the 2 cm clearance rule, and the oscillator brain with the bilateral (19-gene) encoding unless the table says otherwise. "Compute" is real time on the computer (16 workers).

| Run | What it tests | Trained on | Champion fitness | Compute |
|---|---|---|---|---|
| `flat-short` | Baseline: default body | flat | 2.285 | 31 s |
| `my-run` | The user's first run (same command); re-run under the clearance rule | flat | 2.285 (bit-for-bit the same genome as `flat-short`) | 27 s |
| `flat-long_thigh` | Longer upper leg | flat | **2.422** | 35 s |
| `flat-short_wide_spine` | Leg rows further apart | flat | 2.298 | 36 s |
| `flat-knee45` | Knee tilted 45° | flat | 2.257 | 32 s |
| `flat-long_shank` | Longer lower leg | flat | 0.523 | 38 s |
| `flat-long` | Both leg parts longer | flat | 0.170 | 44 s |
| `flat-bare` | No bricks on the legs | flat | −5.472 (lay on the floor the whole time) | 39 s |
| `flat-short-free` | No symmetry (37 genes) | flat | 1.787 | 35 s |
| `flat-short-nacpg` | ARIEL's NaCPG brain (60 generations only) | flat | 1.872 | 327 s |
| `lino-grippy-feet` | Feet with double friction | linoleum | 2.433 | 34 s |
| `multi-short` | All three competition floors | linoleum + carpet + rugged | 2.381 | 140 s |
| `randfric-short` | Random slipperiness | 2 flat floors per generation, μ drawn from 0.3 to 1.2 | 2.154 (on the fixed check frictions 0.3 / 0.75 / 1.2) | 62 s |

**Caution:** fitness values from different training floors cannot be compared directly. The tables in 8.3 test every champion on all floors under the same conditions.

### 8.3 Every champion on every floor

**Distance walked in 15 s (metres).** \* = the body came within 2 cm of the floor at least once after the first second.

| Run | flat | linoleum | carpet | rugged carpet |
|---|---|---|---|---|
| `flat-short` (= `my-run`) | 2.319 | 2.623 | 2.340 | 2.054\* |
| `flat-long_thigh` | 2.462 | 2.741 | 2.524 | 1.865 |
| `flat-short_wide_spine` | 2.368 | 2.695\* | 2.398 | 2.229\* |
| `flat-knee45` | 2.329 | 2.486 | 2.103 | 2.096 |
| `flat-long_shank` | 0.524 | 0.469 | 0.433 | 0.325\* |
| `flat-long` | 0.174 | 0.187 | 0.154 | 0.139 |
| `flat-bare` | 0.028\* | 0.027\* | 0.028\* | 0.018\* |
| `flat-short-free` | 1.800 | 1.999\* | 1.838 | 1.454\* |
| `flat-short-nacpg` | 1.944 | 2.191 | 1.985 | 1.532\* |
| `lino-grippy-feet` | 1.264\* | 2.462 | 1.680\* | 1.511\* |
| `multi-short` | 2.255\* | 2.635 | 2.323 | 2.297 |
| `randfric-short` | 2.240 | 2.712 | 2.316 | 2.166\* |
| `marathon` | 2.342\* | **2.785** | 2.379 | **2.429** |
| `marathon-robust` (steering on) | 2.228 | 2.602 | 2.258 | 2.105 |

**Time to cover 3 m in a 30 s race (seconds).** DNF = did not reach 3 m in 30 s. \* as above; it shows up more often here because the race is twice as long as training.

| Run | flat | linoleum | carpet | rugged carpet |
|---|---|---|---|---|
| `flat-short` (= `my-run`) | 19.3 | 17.2\* | 19.1 | 23.1\* |
| `flat-long_thigh` | 18.0 | 16.3 | **17.6** | 23.9 |
| `flat-short_wide_spine` | 19.0 | 16.8\* | 18.8 | 20.3\* |
| `flat-knee45` | 19.3 | 18.1 | 21.9 | 22.0 |
| `flat-long_shank` | DNF | DNF | DNF | DNF\* |
| `flat-long` | DNF | DNF | DNF | DNF |
| `flat-bare` | DNF\* | DNF\* | DNF\* | DNF\* |
| `flat-short-free` | 24.9 | 24.8\* | 24.5 | DNF\* |
| `flat-short-nacpg` | 22.6 | 20.4 | 22.2 | DNF\* |
| `lino-grippy-feet` | DNF\* | 18.2 | 28.8\* | DNF\* |
| `multi-short` | 19.8\* | 17.1 | 19.3 | 19.6 |
| `randfric-short` | 19.8 | 16.7\* | 19.2 | 20.7\* |
| `marathon` | 18.9\* | **16.2** | 18.7 | **18.7\*** |
| `marathon-robust` (steering on) | 19.9 | 17.3 | 19.7 | 21.1 |

**What the good gaits have in common:**
- **Rhythm:** 0.63 to 0.87 step cycles per second (most 0.75 to 0.82), with roughly half of each cycle on the ground.
- **Swing size:** the hip swing is at or near its maximum (1.3 rad) and the knee swing is large (1.1 to 1.5 rad). This is the soft-motor effect: evolution asks for huge swings because only about a fifth actually happens.
- **Clearance:** the lowest body point is mostly 2.0 to 2.3 cm, just above the rule.
- **Gait type:** a "staggered tripod": tripod groups, but the legs of a group touch down one after another, with a wave running from the rear legs to the front (reported).
- **Fastest floor:** every working gait is fastest on slippery linoleum.

### 8.4 What the batch tells us

**One seed per setting.** Every comparison below rests on one run per setting, so small differences (a few percent) may be luck.

| Question | Answer |
|---|---|
| Does evolution work? | Yes. From 0.26 m (hand-made tripod) to about 2.3 m in 15 s on flat, roughly 9 times further, in 100 generations and about 30 s of compute |
| Longer legs? | A longer **upper** leg (`long_thigh`) scored best on flat (2.422, +6% over `short`) and is the fastest of the 100-generation runs in the race on the three flat floors (flat, linoleum, carpet). But a 4-seed check (reported; those runs were not kept) gave 2.35 ± 0.11 against 2.23 ± 0.004 (± is the spread over the seeds), with p ≈ 0.14. **p** is the chance of seeing a difference this big by luck alone; under 0.05 is the usual bar, so this is **not significant**. `long_thigh` is also slow on bumpy carpet (23.9 s), where it never trained. A longer **lower** leg (`long_shank`, `long`) is clearly worse |
| Wider spine, tilted knee? | Within about 2% of `short` on flat, too small to mean anything with one seed. (But see the held-out test in 9.8: `knee45` keeps its body up far better under changed conditions) |
| No symmetry (37 genes)? | Worse within 100 generations (1.787 vs 2.285). It was still improving in its last 20 generations, so whether more time would close the gap is unknown |
| NaCPG vs our oscillator? | NaCPG was worse at the same generation (1.835 vs 2.078 at generation 60) and about 17 times slower per gait. It was still improving, so the gap with more time is unknown |
| Grippier feet? | No benefit seen; in simulation the grippy-feet gait was slower. There was no matching run with normal feet trained only on linoleum, so the cause (feet dragging) is an assumption. Whether it holds on the real floor is unknown |
| Random friction during training? | No clear benefit; the differences are within one-seed noise |
| Train on all three competition floors? | It helps on the bump layout it trained on: `multi-short` walks 2.297 m there without scraping, against 2.054 m (scraping) for flat-trained `flat-short`; 19.6 s vs 23.1 s over 3 m. Linoleum and carpet stay within ±0.02 m. But on **new** bump layouts `multi-short` scraped in all 12 held-out rollouts (section 9.8), so this does not generalise |

### 8.5 The `marathon` run (open-ended, with restarts)

**Settings:** default body; trained on linoleum, carpet and rugged carpet with the scores averaged; `--forever` with restarts after 30 generations without progress; population starting at 24; seed 42; 16 workers.

**The run:** two sessions (about 693 generations, a stop, a resume on 1 October), paused after **1,169 generations** and **163,152 evaluations** (each is 3 rollouts, so about 490,000 walks of 15 s), using **2.34 hours** of compute.

**How the best score grew:**

| Generation | Gaits tested so far | Best fitness so far | Population |
|---|---|---|---|
| 0 | 24 | 0.375 | 24 |
| 10 | 264 | 0.869 | 24 |
| 50 | 1,224 | 2.226 | 24 |
| 100 | 2,424 | 2.381 | 24 |
| 300 | 11,952 | 2.434 | 96 |
| 500 | 34,896 | 2.445 | 192 |
| **644** | 62,544 | **2.462 (final champion)** | 192 |
| 1,168 | 163,152 | 2.462 | 192 |

**The restarts** (8 separate searches, 7 restarts):

| Search | Generations | Population | Best in this search |
|---|---|---|---|
| 0 | 0 to 129 | 24 | 2.382 |
| 1 | 130 to 287 | 48 | 2.434 |
| 2 | 288 to 461 | 96 | 2.445 |
| 3 | 462 to 659 | 192 | **2.462** |
| 4 | 660 to 830 | 192 | 2.461 |
| 5 | 831 to 965 | 192 | 2.438 |
| 6 | 966 to 1,157 | 192 | 2.434 |
| 7 | 1,158 to 1,168 | 192 | 0.570 (paused after 11 generations) |

**What we learned:**
- **Restarts helped, but only a little.** Every completed restart (searches 1 to 6) beat the first search, and the champion came from search 3. The total gain over `multi-short` is +3.4% (2.462 vs 2.381), about 0.6 to 0.9 s faster over 3 m, for 68 times more evaluations.
- **Nothing improved after generation 644.** The last 524 generations (100,608 gaits, 1.42 hours) found nothing better.
- **Reproducibility check:** the first 100 generations of `marathon` are **identical** to `multi-short` (same seed, same settings), down to the score 2.381402 at generation 99.

**The `marathon` gait:** 0.77 step cycles per second, duty 0.47. In 15 s: 2.785 m on linoleum, 2.379 m on carpet, 2.429 m on rugged carpet, drifting sideways 17, 15 and 5 cm.

### 8.6 Analysis of the results (1 October)

Five AI analyst agents studied the results, each followed by an AI "skeptic" agent that tried to refute the findings. None was refuted. The numbers below were re-checked with the current code where possible.

1. **The soft simulated motor is the bottleneck.** At the evolved frequencies, joints reach only about 20% of the commanded swing: hips are commanded about 2.6 rad front-to-back (2 × the 1.3 rad maximum) and move about 0.5 to 0.6 rad. About three-quarters of the hip-swing genes across the runs sit within 0.01 rad of their limit (29 of 42). Peak knee torque in `marathon` is 1.5 to 1.7 N·m, more than the real servo's 1.32 N·m.
2. **The champions are tuned to that soft motor ("overfitted").** With a stiff, torque-limited servo (kp 13, kv 0.23, 1.32 N·m; values chosen by the analyst, not measured), `marathon` drops from **18.6 to 1.1 cm/s** on linoleum (current code). Re-evolving under the stiff servo found faster-stepping gaits (1.5 to 2 Hz) that relied on sliding feet (reported); that was before the motor-model fix in section 9.6, so they were probably overestimated (assumption). Of the existing champions, `flat-long_thigh` held up best under the stiff servo (reported).
3. **The 2 cm clearance is only just met.** `marathon` went too low on 27 of 30 unseen bump layouts.
4. **Sideways drift comes from the start.** The drift is a turn ("heading kick") in the first second, while the robot stands up; starting half a cycle later flips its direction. A soft start helps (measured on `marathon`, 2 s ramp, 30 s, current code):

   | Floor | Sideways drift cut | Extra time over 3 m |
   |---|---|---|
   | flat | 78% | +0.50 s |
   | linoleum | 89% | +0.78 s |
   | carpet | 84% | +0.52 s |
   | rugged carpet | 30% | +1.80 s (and the body went too low 2.5% of the time) |

5. **Restarts paid off only a little** (section 8.5).
6. **No leg-length difference is established** (4-seed check in 8.4).
7. **15 s distance predicts the 3 m time** almost perfectly (rank correlation 0.995).

**Recommendations from the analysis, in order:** calibrate the servo; evaluate for robustness; add a soft start; spend compute on more seeds rather than more restarts; do not widen the hip range.

### 8.7 Where we stand: race replay (6 October)

30 s rollouts under normal conditions. Speed is the average over the whole 30 s, including the 1 s stand-up.

| Gait | Floor | Avg speed | 3 m time | Body too low | Sideways drift |
|---|---|---|---|---|---|
| `marathon` | flat | 16.3 cm/s | 18.9 s | <0.1% of the time | 32 cm |
| | linoleum | **18.6 cm/s** | **16.2 s** | never | 36 cm |
| | carpet | 16.4 cm/s | 18.7 s | never | 34 cm |
| | rugged carpet | 15.7 cm/s | 18.7 s | 0.3% of the time | 11 cm |
| `marathon-robust` | flat | 15.3 cm/s | 19.9 s | never | 2 cm |
| | linoleum | 17.2 cm/s | 17.3 s | never | 2 cm |
| | carpet | 15.4 cm/s | 19.7 s | never | 1 cm |
| | rugged carpet | 14.3 cm/s | 21.1 s | never | 9 cm |

18.6 cm/s is about 0.67 km/h. These speeds hold under the soft simulated motor; they are **not** predictions for the real robot.

---

## 9. Making it work on the real robot

### 9.1 The problem: the "sim-to-real gap"

A gait that works in simulation can fail on the real robot, because the simulation is wrong in ways evolution exploits. Our known gaps:
- **The motors.** The simulated ones are very soft (about a 1 s lag); the real servo is much stiffer and has a torque limit. This is the biggest gap.
- **Floor friction** is guessed, not measured.
- **Masses** come from ARIEL; the hinge mass may be double-counted.
- **Timing.** The real robot will have some delay between a command and the motor moving.
- **The gyroscope.** The simulated one is perfect, with no noise or bias.

The team slides' plan is **measure → simulate → evolve & branch → build & tune**. We built tools for each step.

### 9.2 Calibration file (step "measure")

This is the first part of Emre's idea of a simulation that matches the real lab as closely as possible. A **calibration file** is a small JSON file of values measured on the real robot: servo strength (kp, kv), servo torque limit and top speed, control delay and rate, extra payload mass, foot friction multiplier, and the friction of each floor. Each value present replaces the simulator's own. The calibration is stored inside the run, so later replays use the same numbers, also on floors the run was not trained on. Use it with `--calibration FILE`.

The example file, `calibration.example.json`, explains how to measure each value. It holds ARIEL's servo values, our default top speed and our placeholder floor frictions, so for a run with default settings it changes nothing. **Real measurements are still to be done.**

### 9.3 Domain randomisation (`--randomize`)

**Domain randomisation** means training under many slightly different versions of the world, so the gait does not depend on any one exact setting. It was Emre's idea in the brainstorming document (citing Peng et al., "Sim-to-Real Transfer of Robotic Control with Dynamics Randomization"). With `--randomize`, each generation draws **3 random "scenarios"**. Each one changes:

| What | Range |
|---|---|
| Floor friction | ±20% |
| Servo strength (kp, kv, torque limit) | ±15% |
| Extra control delay | 0 to 30 ms |
| Extra payload on the core | 0 to 0.2 kg |
| Starting point in the gait cycle | random |
| Bump layout on the rugged floor | one of 3 layouts |

Every floor is walked once per scenario: 3 floors × 3 scenarios = 9 rollouts per gait.

**Emre's concern, and how we answered it.** With random conditions, a weak gait might survive just by drawing easy conditions. Our answers:
1. **Common random numbers.** All gaits in one generation face *exactly the same* random conditions, so the comparison within a generation is fair.
2. **A fixed validation set.** Champions are judged on one fixed set that never changes: normal conditions plus 3 fixed random scenarios, so 4 × 3 floors = 12 rollouts. Training scores from different generations are never compared with each other (this also applies to the restart trigger and to branching from a generation).
3. **Randomisation only in a later stage.** Emre's own suggestion. We followed it by using randomisation in a branch that starts from an already good gait; the code itself would also allow it from scratch.

**Randomising the race course (`--randomize-course`, 29 October).** On the course (section 4.5) the real frictions, the order of the surfaces and the ramp are all unknown, so each scenario also draws:

| What | Range (flags) |
|---|---|
| Order of the three surfaces | shuffled (`--no-course-shuffle` keeps the nominal order) |
| Sliding friction of each surface | 0.3 to 1.2, replacing the ±20 % above on the course only (`--course-friction LOW HIGH`, or `off` for nominal × the ±20 %) |
| Twisting friction of each surface | 0.005 to 0.05 (`--course-torsional`; only acts on `carpet`, since `linoleum` and `flat` are condim 3, sliding only) |
| A ramp | in half of the scenarios (`--ramp-probability P`); slope 5–15° (`--ramp-angle`), 0.3–0.5 m per side (`--ramp-run`), foot 1–2 m from the start (`--ramp-at`) |

The carpet step and the rolling friction are not randomised. Two details keep the draws even: the ramps are placed **systematically** (every draw of K scenarios holds exactly K × P ramps, rounded down or up, instead of a coin toss per scenario), and the surface orders **rotate** (one random order per three scenarios, shifted by one slot in between), so every surface sits in every slot once per three scenarios. The course draws are made **after** the six old draws of every scenario and only when the course block is switched on, so a run without it draws exactly the numbers it always did: every old run's validation set and exact resume are unchanged (tests compare the draws against literals captured before the change, and replay the stored champions bit for bit). The same scenario serves every floor of a run; a plain floor ignores the course fields.

**The validation set.** `--validation-samples K` (default: the same as `--randomize-samples`) sizes the fixed set champions are checked on: nominal plus K fixed draws. Every randomised course run so far uses 4 random courses per gait in training and 12 in the validation set (with all three sections shuffled, 4 orders × 3 rotations; exactly K × P with a ramp: 6 of the 12 at the default 0.5, all 12 at `--ramp-probability 1`, which these runs use). A champion check on 13 scenarios used to run as one job on one worker, for about as long as the whole generation took on all of them; it now runs one scenario per worker and merges the parts into exactly what the single job returned (bit for bit, a test checks). Measured on 16 workers (population 16, 3 training scenarios, 12 validation scenarios): the check fell from 1.9 s to 0.24 s and a generation from 2.9 s to 1.05 s.

**Randomising the real course (30 October).** On `lab` (section 4.6) the bands are per surface, and the runs and the held-out test use one set of them (`evolve.LAB_COURSE_BLOCK`; a run gives them by flags, see `experiments/lab_runs.sh`, since `--randomize-course` alone keeps the generic bands above):

| What | Range (flags) |
|---|---|
| Sliding friction | cardboard 0.25–0.50, grass 0.25–0.60, mat 0.45–1.00 (`--course-friction-of NAME LOW HIGH`) |
| Twisting friction | 0.005–0.03, drawn for all three but only acts on the grass and the mat: the cardboard is condim 3 (sliding only) until the twist row of `LAB_CHECKLIST.md` 7.3 says otherwise (`--course-torsional`, or `--course-torsional-of NAME LOW HIGH`) |
| The ramp | in **every** scenario (`--ramp-probability 1`), slope 8–12°, 0.45–0.55 m per side; its foot follows the grass, so the old foot draw is made and ignored |
| The mat | shifted by up to one spacing and turned half round in half of the scenarios (`--bump-shift`), squeezed by 0–1.5 mm on the probe's scale (`--bump-softness`) |

These draws too come after the older ones and only when switched on (the per-surface friction bands consume exactly the numbers the single band did), so nothing changes for an older run. A random course of `replay`/`report --random-course` on `lab` is drawn from these same bands.

**Randomising the race preset (30 October).** `race` (section 9.16) uses the same bands, by surface name, with two additions (`evolve.RACE_COURSE_BLOCK`): `--course-keep-first` holds the mat in the first slot and rotates the other two, from the same random numbers as the plain shuffle, which gives exactly 6 and 6 of 12 validation courses and 2 and 2 of 4 training courses; `--section-height-of turf 0.006 0.014` draws the grass's firm top. The heights are drawn after every other draw, so adding the band changes no other number. A branch of a `lab` run onto `race` keeps each band on its own surface.

**Replaying a scenario.** `replay --scenario N` replays validation scenario N of a run (0 = nominal; a scenario's section order and bands index the run's own sections, so it is refused on a course with other sections or another order) and `replay`/`report --random-course SEED` put a champion, or every champion, on the same fixed random course drawn from the seed; `--ramp DEG RUN AT` puts a nominal ramp on the course and `--friction` on a course sets every section. The held-out script's course block (section 9.14) draws its 12 courses from its own seed (2027), so the seed-2026 rows of section 9.8 are untouched.

### 9.4 Branching (`--branch-from`)

A **branch** is a new run that starts from an existing run's best gait and searches close to it, usually with something changed. This is the brainstorming document's "Human Assisted Evolution" idea and the slides' "Evolve & Branch" step.
- **Start point:** the parent's champion. With `--from-generation G`, the best gait up to generation G. If the parent used random conditions, the top 8 candidates are first re-scored on its validation set, because their training scores came from different random draws.
- **Search size:** CMA-ES starts with a small cloud (sigma 0.1 instead of 0.25).
- **Settings:** everything not given is copied from the parent, **including restarts and calibration**, except the run length (100 generations unless `--generations` or `--forever` is given) and the number of workers. `--stall-generations 0` turns restarts off, which a branch that should stay near its parent's gait needs. A branch cannot change the encoding (`--symmetry`), because the genomes would not fit, and cannot overwrite its parent.
- **Record:** `config.json` stores the direct parent, the start point and every setting that changed.

### 9.5 Steering, soft start, measure-from

| Feature | What it does | Result |
|---|---|---|
| **Gyroscope steering** (`--steering`, gain 2) | The gyroscope tracks how far the robot has turned from its starting heading. If it turned left, the left hips take longer strides and the right hips shorter ones, which turns it back. The change is capped at ±50%, reached at about 14° of heading error. It keeps the heading; it does not walk the robot back to the starting line | See the table below |
| **Soft start** (`--soft-start S`) | The legs go to their standing pose, then the swing grows smoothly from zero over S seconds | Cuts the start-up drift, but costs time (section 8.6, finding 4) |
| **Measure-from** (`--measure-from S`) | Distance and drift count from where the robot is after S seconds, so a lunge or fall forward at the start earns nothing. The course direction stays the one at the start | Built from a meeting note by the professor ("implement a delay"). The note was recorded under another group, and reading it this way is our interpretation (assumption) |

**Steering on `marathon`** (30 s, gain 2):

| Floor | Sideways drift: off → on | Extra time over 3 m |
|---|---|---|
| flat | 31.5 → 1.3 cm | +0.16 s |
| linoleum | 35.9 → 1.6 cm | +0.04 s |
| carpet | 33.8 → 0.8 cm | +0.12 s |
| rugged carpet | 10.7 → 6.7 cm | +0.62 s |

High gains (above about 4) slow the robot down.

### 9.6 Other real-robot tools

- **Tripod encoding (7 genes)**, for hand-tuning on the real robot (section 5.5).
- **Realistic motor model.** With a torque limit set, the motor behaves like a DC motor: the faster it turns, the less torque it has, down to zero at its top speed (5.8 rad/s). Before this, a stiff calibrated motor reached 28 rad/s in simulation, about 5 times faster than the real one.
- **Gearbox** (13 October): `servo_armature` (the gearbox's reflected rotor inertia) and `servo_frictionloss` (gear friction) are added to every hinge. ARIEL's hinge has neither. `experiments/datasheet_servo.json` is a stiff motor shaped like the SER0019 datasheet; `experiments/geared_servo.json` adds a gearbox (0.005 kg m², 0.1 N m). Both are assumptions until the real servo is measured.
- **Payload** (extra mass in the core) and **control delay** (accurate to 2 ms).

**Built and tested, but not yet used in any saved run:** the 7-gene tripod encoding, soft start, measure-from, branching from a generation, and calibration with real (measured) values. `--aggregate min` was used once (`runs/fast-steer-min`). The stiff and geared motor models were used in the 13 October experiments and in the later race runs (sections 9.16, 9.18, 9.20). So how well a 7-gene gait walks, for example, is still unknown.

### 9.7 The robust branch: `marathon-robust`

**What changed compared with `marathon`:**

| Setting | `marathon` | `marathon-robust` |
|---|---|---|
| Start | Tripod prior | `marathon`'s champion (fitness 2.462) |
| Generations | Forever (1,169) | 80 |
| Step size (sigma) | 0.25 | 0.1 |
| Restarts | Yes | No |
| Random conditions | No | Yes (3 scenarios per floor per generation) |
| Gyroscope steering | Off | On (gain 2) |

Everything else is the same: body, floors, brain and encoding, 15 s walks, population 24. It took about 9 minutes (531 s of compute) on 16 workers.

**Progress on the fixed validation set.** The best gait of the first generation scored 2.137. The champion improved to 2.232 (generation 2), 2.298 (generation 4), 2.326 (generation 37) and **2.343 at generation 54**, with nothing better afterwards. Re-scored with the current code (after the 2 ms delay-timing fix) it gives 2.345. Its best *training* score was 2.410, but that was under one generation's random draws, so it cannot be compared with the validated scores.

**Comparison on the same 12 validation rollouts (current code):**

| Gait | Mean fitness | Rollouts too low | Mean sideways drift |
|---|---|---|---|
| `marathon`, no steering | 2.244 | 5 of 12 | 10.7 cm |
| `marathon`, steering gain 2 | 2.199 | 7 of 12 | 1.3 cm |
| `marathon-robust` | 2.345 | 0 of 12 | 2.1 cm |

`marathon-robust` should do well here, because it was selected on exactly these 12 rollouts. That is why the held-out test below matters more.

### 9.8 The held-out test (conditions no run trained on)

A **held-out test** checks a gait in conditions it has never seen. This is the honest way to measure robustness, because the validation set was used during training. The script is `experiments/heldout.py`; it is deterministic, so re-running it gives exactly these numbers. (Since 29 October the same script has further blocks, the random courses of sections 9.14, 9.15 and 9.16, each drawn from its own seed so that the rows below do not change.)

**Test design:** 12 random conditions × 3 floors (linoleum, carpet, rugged carpet), 30 s each. In each condition: friction ×0.75 to 1.25, servo strength ×0.85 to 1.15, 0 to 40 ms extra delay, 0 to 0.25 kg extra payload, a random start point in the gait cycle, and bump layouts no run trained on. Several ranges are **wider than in training**, and the walks are twice as long, so the test is deliberately harsher than training.

**Results (36 rollouts per gait):**

| Gait | Rollouts too low | Lowest body point | Mean sideways drift | Median 3 m time: linoleum / carpet / rugged |
|---|---|---|---|---|
| `marathon` | 32 of 36 | 0.4 cm | 17 cm | 16.9 / 20.6 / 20.4 s |
| `marathon` + steering only | 32 of 36 | 0.6 cm | 2 cm | 17.0 / 21.0 / 20.4 s |
| `marathon-robust` | 23 of 36 | 0 cm (touching) | 2 cm | 17.8 / 20.4 / 22.1 s |
| `multi-short` | 35 of 36 | 0 cm | 14 cm | 17.4 / 20.5 / 21.3 s |
| `randfric-short` | 30 of 36 | 0 cm | 15 cm | 17.0 / 20.8 / 23.6 s |
| `flat-short` | 32 of 36 | 0 cm | 16 cm | 17.5 / 19.7 / 24.9 s |
| `flat-long_thigh` | 26 of 36 | 1.0 cm | 19 cm | 17.1 / 18.6 / 27.0 s (1 DNF) |
| `flat-short_wide_spine` | 35 of 36 | 0 cm | 14 cm | 17.3 / 19.7 / 21.7 s |
| `flat-knee45` | **13 of 36** | **1.5 cm** | 25 cm | 17.9 / 21.5 / 22.3 s |

"Too low" counts a rollout if the body went under 2 cm **at least once** after the first second. "Lowest body point" is the minimum over all 36 rollouts. Per floor, `marathon-robust` was too low in 8 / 6 / 9 of 12 rollouts (linoleum / carpet / rugged); `flat-knee45` in 1 / 3 / 9.

**What it shows:**
- **Steering alone fixes the drift** (17 cm → 2 cm on average) at almost no speed cost. It does **not** fix the low body.
- **Re-evolving under random conditions helps clearance:** `marathon-robust` is too low in 23 instead of 32 of 36 rollouts. It costs about 1 s over 3 m on linoleum and 1.7 s on rugged carpet (no cost on carpet in this test). But in its worst rollout the body still touched the floor.
- **The tilted-knee body (`flat-knee45`) keeps its body up best** (13 of 36, never under 1.5 cm), although it was only trained on the flat floor. It is slower and drifts a lot without steering. This is one seed, so it is a lead to follow up, not a conclusion.
- **Training on the competition floors did not help on new bump layouts:** `multi-short` was too low in 35 of 36.
- **Clearance is the weak spot of every gait.**

### 9.9 Legs that don't touch, and a faster body (13 October)

**Why.** The user learned two things: stumbling over its own legs is a real problem for walking robots, so the legs need more room; and another group walks 3 m in 13 s, so we need to be faster.

**What we did:**
1. Added the leg rule (section 6.4) and measured the old champions: their legs touched a lot.
2. Ran a grid of bodies (script `experiments/spacing_speed.py`): 0 or 1 brick in the thigh × 0, 1 or 2 extra spine bricks at each end (leg rows 15, 25 or 35 cm apart), plus the 45° knee with 1 extra spine brick, with and without the longer thigh. Each body: 100 generations on linoleum, carpet and bumpy carpet, seed 42, legs at least 1 cm apart, body at least 2 cm up.
3. Ran every body with three motor models: ARIEL's standard soft motor, a stiff motor shaped like the SER0019 datasheet, and the same stiff motor with a realistic gearbox ("geared"; section 9.6).
4. Repeated the best soft-motor bodies with two more seeds, refined the winner, and ran the held-out test on it.

**Results with ARIEL's standard motor, plus our own command speed limit (section 9.17 shows what that limit costs)** (3 m race, 30 s; all keep the legs at least 1 cm apart):

| Body | Seeds | Fitness | 3 m: linoleum / carpet / bumpy |
|---|---|---|---|
| **45° knee + longer thigh + 1 spine brick** | 42 / 1 / 2 | **3.48 / 3.62 / 3.33** | 11.9 / 13.1 / 13.8 · 11.2 / 12.4 / 13.2 · 12.0 / 13.8 / 14.7 s |
| 45° knee + 1 spine brick | 42 / 1 / 2 | 2.79 / 2.68 / 2.72 | 14.2 / 16.1 / 17.9 · 14.9 / 17.0 / 18.1 · 15.0 / 16.4 / 17.5 s |
| longer thigh + 1 spine brick | 42 / 1 / 2 | 2.67 / 2.66 / 2.67 | 14.4 / 18.0 / 18.1 · 14.4 / 17.5 / 18.4 · 14.6 / 17.4 / 17.9 s |
| longer thigh + 2 spine bricks | 42 | 2.73 | 14.4 / 16.7 / 19.4 s (body sinks too low after 15 s) |
| default leg + 1 spine brick | 42 | 2.34 | 16.7 / 19.4 / 20.6 s |
| longer thigh, no spine brick | 42 | 2.33 | 16.8 / 20.1 / 19.9 s |
| default body (`short`) | 42 | 2.24 | 18.0 / 20.2 / 20.8 s |
| default leg + 2 spine bricks | 42 | 2.14 | 18.4 / 21.7 / 22.6 s |
| `marathon` (old, legs touching) | – | 2.46 | 16.2 / 18.7 / 18.7 s |

- **The combined body wins clearly:** all three of its seeds score higher than every seed of every other body (about +30%). Unlike the earlier one-seed comparisons, this difference is not luck.
- **Keeping the legs apart costs the default body little:** 2.24 with the rule against 2.38 for `multi-short` without it (about 6%).
- **Why the combined body is faster (assumption):** the longer thigh is a longer lever, so each hip swing moves the foot further; the extra spine brick gives the bigger swings room without the legs touching; and with the knee tilted 45°, lifting the foot also moves it forward or back, so the knee helps push.

**The champion, `runs/fast-k45t1s1`.** A branch of the seed-1 run with 150 more generations (step size 0.1) raised the fitness from 3.62 to 3.85 (about 6 minutes of compute in total).

| Setting | 3 m: linoleum / carpet / bumpy | Notes |
|---|---|---|
| as evolved | **10.6 / 11.9 / 12.7 s** | legs ≥ 1.1 cm apart; drifts 3 to 35 cm |
| with gyroscope steering (gain 2) | **10.7 / 12.2 / 13.1 s** | walks straight |

The body: 3.32 kg, 1.0 m wide × 0.64 m long × 0.22 m high at rest; 1 core, 16 bricks (4 in the spine, 2 per leg) and 12 hinges. The gait steps at 0.71 cycles per second with duty 0.47.

**Held-out test** (same 12 unseen conditions as section 9.8, 36 rollouts each):

| Gait | Rollouts too low | Lowest body point | Mean drift | Median 3 m: linoleum / carpet / bumpy |
|---|---|---|---|---|
| `fast-k45t1s1` | 14 of 36 | 1.4 cm | 30 cm | 10.9 / 12.2 / 13.5 s |
| **`fast-k45t1s1` + steering** | **7 of 36** | **1.9 cm** | **3 cm** | **10.9 / 12.4 / 13.6 s** |
| `fast-k45t1s1-robust` (hardened branch) | 9 of 36 | 1.8 cm | 5 cm | 12.5 / 13.5 / 14.6 s |
| `marathon-robust` (previous best) | 23 of 36 | 0 cm | 2 cm | 17.8 / 20.4 / 22.1 s |

On 13 October, at this point in the work, the fast gait with steering was both the fastest and the most robust gait we had. Section 9.11 and later sections replaced it. A hardening branch (`fast-k45t1s1-robust`: random conditions plus steering, 80 generations) made it about 1 s slower and no more robust, so it was not worth it here.

**Results with a stiff motor.** With the datasheet-like motor every body is several times faster. The same body wins:

| Body (geared stiff motor, seed 42) | 3 m: linoleum / carpet / bumpy |
|---|---|
| 45° knee + longer thigh + 1 spine brick | 3.0 / 3.3 / 3.3 s |
| longer thigh + 2 spine bricks | 3.1 / 3.6 / 3.7 s |
| longer thigh + 1 spine brick | 3.2 / 3.7 / 3.8 s |
| default body | 5.0 / 5.5 / 5.6 s |

These gaits move about 0.7 to 1.3 m/s. That looked suspicious, so four independent AI investigators plus a judge checked it:
- **Not numerical:** an 8 times smaller time step changes the distance by under 1% (default body 6%).
- **Energy balances:** the contacts only take energy away; the motors use on average about 37% of the power 12 real servos could give.
- **Feet behave:** friction never exceeds the floor's value, there is no hopping, and mid-stance feet are planted.
- **Geometry allows it:** the hips turn about a vertical axis and swing long, sprawled legs. Body speed ≈ hip speed × the 0.2 to 0.3 m lever to the foot ≈ 4.7 rad/s × 0.28 m ≈ 1.3 m/s, within what the leg can do.

**Verdict:** real for the model, but about 22 to 30% of it came from an idealised servo with no gearbox (no reflected rotor inertia, no gear friction). We added both as settings (`servo_armature`, `servo_frictionloss`), assumed at 0.005 kg m² and 0.1 N m until measured; the "geared" results above include them. What remains depends mostly on the real servo's speed under load (about 0.12 m/s of body speed per rad/s of servo speed), which nobody has measured yet.

**Gaits do not transfer between motor models.** `fast-k45t1s1`, evolved with the soft motor, still crosses 3 m with the geared stiff motor, but its legs collide and it spins (145° off course on linoleum). The body choice transfers; the gait does not. So the final gait must be evolved under the measured motor.

**About the other group's 13 s.** On 13 October we did not know whether their 13 s was in ARIEL's simulator or on a real robot. It is now recorded as an ARIEL simulation, with the details unknown. A faster figure, 5.8 s from another team, came on 31 October (section 9.17).
- In ARIEL's simulator with the standard motor and our command speed limit on, we then beat it on linoleum (10.7 s) and carpet (12.2 s) and were level on bumpy carpet (13.1 s, or 12.7 s without steering). The later comparison, another team's 5.8 s on the default motor against our 5.36 s with our limit off, is in section 9.17.
- On a real robot, the time depends on the servos. If they come anywhere near their datasheet speed, the stiff-motor results suggest the new body could be much faster than 13 s, but that is not measured.

**Can it be built?** ARIEL's own module rules allow hinges at 0°, 45° or 90°, so a 45° knee is a legal part. The right-hand legs need the mirrored angle (−45°), which ARIEL's generator does not list. Since 29 October we know the ±45° mount exists (section 4.6). What is left is to see the −45° on an assembled leg. The body needs 16 bricks (the default body needs 8).

### 9.10 Checking the fast gait (13 October, evening)

Before claiming "we beat 13 s", four independent AI checks examined `fast-k45t1s1` (three investigators and a judge):
- **Genuine:** friction never exceeds the floor's value, the robot never leaves the ground, the energy books balance, and the joints move slowly (27% of the speed limit). The speed comes from big hip swings through long legs.
- **The fair comparison is ARIEL's default floor.** Stock ARIEL has no linoleum or carpet, so a group using it would most likely race on its default floor (friction 1.0, our `flat`). Our physics, body, servo gains and start pose match stock ARIEL (checked field by field on the compiled model). That check missed one difference, found on 31 October: our command speed limit `max_joint_speed`, which plain ARIEL does not have (section 9.17). This gait ran with the limit on. On that floor the gait took 12.2 s.
- **ARIEL's 2 ms physics step flatters every gait** by 2 to 9% compared with finer steps. The other group most likely used the same default, so the comparison stays like-for-like; with converged physics the times are 0.2 to 1 s slower.
- **Timing method matters.** ARIEL's own position tracker logs once per second, which would round 12.2 s up to "13 s"; measuring "whole robot over the line" instead of the centre adds about 3 s. We do not know how the other group timed.
- **Rule gaps found and fixed:** the legs came within 0.8 cm on the default floor and touched with steering on bumpy carpet (both fixed by training with steering on all four floors, `fast-steer`), and they bumped while standing up (fixed with the new `--legs-from-start` rule, which checks the legs from t = 0).

### 9.11 Bigger bodies, the 1.5 m lane, and hardening (13 October, evening)

**More bodies.** Since longer thighs and more spine bricks kept winning, the grid grew to 2 and 3 thigh bricks and 2 and 3 spine bricks (all with the 45° knee, 2 seeds each), plus a control with a normal 90° knee:

| Body (45° knee unless noted) | Bricks | Fitness (seed 42 / 1) | 3 m: linoleum / carpet / bumpy (best seed) |
|---|---|---|---|
| 3 thigh + 3 spine | 32 | 5.22 / 4.84 | 8.3 / 9.3 / 9.6 s |
| 2 thigh + 3 spine | 26 | 4.64 / 4.51 | 9.3 / 10.0 / 10.1 s |
| 3 thigh + 2 spine | 30 | 4.55 / 4.59 | 9.1 / 10.0 / 10.7 s |
| 2 thigh + 2 spine | 24 | 4.26 / 4.54 | 9.3 / 10.2 / 10.5 s |
| 2 thigh + 1 spine | 22 | 3.24 / 4.01 | 10.5 / 11.2 / 12.3 s |
| 1 thigh + 2 spine | 18 | 3.87 / 3.85 | 11.0 / 11.9 / 12.3 s |
| 1 thigh + 1 spine | 16 | 3.48 / 3.62 | 11.2 / 12.4 / 13.2 s |
| 2 thigh + 2 spine, **90° knee** | 24 | 2.73 / 2.49 | 13.9 / 18.1 / 18.3 s |

- **The 45° knee is essential:** the same 2 + 2 body with a normal knee is about 40% slower.
- **Bigger is faster** with ARIEL's soft servo, and the servo torque stays reasonable: the hips never exceed the real servo's 1.32 N·m, and the knees exceed it in 0.3 to 4.8% of moments, about as often as the old `marathon` (2.9%).
- With the stiff geared motor, bigger bodies score slightly higher but the 3 m time stays about 3 s for all 45° bodies.

**The lane decides the size.** The real course is a 1.5 m wide lane. Width comes from the thigh bricks (spine bricks only make the robot longer), so the strip swept while walking 3 m (legs swinging, steering on) is:

| Body | Bricks | Size at rest | Strip swept over 3 m | Room per side in 1.5 m |
|---|---|---|---|---|
| 1 thigh + 1 spine (`fast-steer`) | 16 | 1.00 × 0.64 m | 1.05–1.07 m | ~22 cm |
| **2 thigh + 2 spine (`fast-l`)** | **24** | **1.20 × 0.84 m** | **1.23–1.27 m** | **~12 cm** |
| 3 thigh + 3 spine (`fast-xl`) | 32 | 1.40 × 1.04 m | 1.44–1.45 m | ~3 cm (rejected) |

**Decision (the user's):** at most the 24-brick body; the 32-brick one is too tight a fit.

**Refining and hardening.** Each body was refined like `fast-steer` (branch, 150 generations, steering on, all four floors, legs checked from t = 0), then hardened with random conditions (`--randomize`, 80 generations), because the held-out test showed every gait's legs touched now and then in unseen conditions:

| Gait | Bricks | 3 m: ARIEL floor / linoleum / carpet / bumpy | Held-out: body < 2 cm | Held-out: closest legs | Held-out: median 3 m (lino / carpet / bumpy) |
|---|---|---|---|---|---|
| `fast-steer` | 16 | 11.7 / 10.9 / 11.8 / 12.4 s | 18 of 36 | −0.5 cm (touch) | 11.0 / 12.1 / 13.2 s |
| `fast-steer-robust` | 16 | 12.6 / 11.3 / 12.8 / 13.1 s | 7 of 36 | −0.2 cm (touch) | 12.1 / 13.2 / 13.7 s |
| `fast-l` | 24 | 10.5 / 9.5 / 10.2 / 10.7 s | 18 of 36 | −0.4 cm (touch) | 10.1 / 10.7 / 11.1 s |
| **`fast-l-robust`** | **24** | **11.3 / 10.2 / 10.8 / 11.5 s** | **3 of 36** | **1.2 cm (never touch)** | **10.6 / 11.2 / 12.1 s** |
| `fast-xl` (rejected) | 32 | 9.2 / 8.3 / 9.2 / 9.3 s | 4 of 36 (2 did not finish) | −0.5 cm (touch) | 8.5 / 9.7 / 9.9 s |

`fast-l-robust` keeps its legs at least 2 cm apart and its body at least 2.6 cm up under normal conditions, never lets the legs touch in 36 unseen conditions, and sweeps 1.24–1.27 m of the lane. It costs about 0.8 s against `fast-l` on ARIEL's floor, which is worth it for a real robot.

### 9.12 CPG or neural network? (13–14 October)

The professor's remark that CPGs are "outdated" prompted a test of a non-CPG controller. It ran in five rounds; round 1 is the original race, rounds 2 to 5 ask why the network lost and what it needs.

**The network** (`--controller neural`): a small neural network (one hidden layer of 16 neurons) that maps the robot's sensors to the 12 joint targets every 20 ms. It only reads sensors we could count on for the real robot (we assume hobby servos do not report their angle; this board may be able to read them, section 9.19):
- the IMU: body tilt (accelerometer), turning rate (gyroscope) and heading change since the start (integrated gyroscope);
- its own previous commands (which makes it recurrent);
- for `neural`, a clock signal (sine and cosine of an evolved frequency); `neural-noclock` has no clock.

Its 541 (or 508) numbers (the weights and biases, plus the clock's frequency) are evolved with the same CMA-ES settings, starting from a network that just stands still. One automatic difference: from 300 numbers up, pycma adjusts its step size with a different rule (TPA instead of CSA), which usually makes faster progress in a short run, so if anything it helps the big networks. An independent review found the sensors were first scaled about 50 times too small (the network was effectively blind); they were rescaled to their walking range before the race below, and the first attempt was discarded.

**Round 1, the race:** same body (`fast-steer`'s), same three floors, same rules, same budget (300 generations, population 24):

| Controller | Numbers evolved | Seeds | Fitness at gen 100 / 200 / 300 | 3 m: ARIEL floor / linoleum / carpet / bumpy (best seed) |
|---|---|---|---|---|
| CPG (ours) | 19 | 2 | 3.48–3.61 / 3.64–3.82 / **3.66–3.86** | **12.1 / 10.6 / 11.8 / 12.5 s** |
| Network with clock | 541 | 3 | 0.42–2.17 / 2.06–2.84 / 2.27–2.96 | 16.6 / 13.3 / 15.9 / 16.7 s |
| Network without clock | 508 | 2 | 0.21–0.28 / 0.27–0.33 / 0.28–0.34 | did not reach 3 m in 30 s |

- **On the same budget the CPG clearly wins**, by about 4 s over 3 m against the best network.
- **The network learns to walk**, from standing still, and was still improving at generation 300; it needs far more generations because it has about 28 times as many numbers to tune.
- **Without a clock the network did not find a walking rhythm** in 300 generations (it shuffles about 30 to 35 cm in 15 s). Random networks near the start do not oscillate at all. The evolved ones do, but at 8 to 21 Hz (86 to 96% of their command power is above 5 Hz, against 0 to 4% for the clocked controllers in this race), far faster than the motors can follow, so the legs barely move. Such a network has no slow internal state to build a step-sized rhythm from; round 4 tests one that has.
- **Caveats:** the CPG starts from a walking tripod gait and the network from standing; at about 500 numbers, CMA-ES learns almost none of the shape of its search cloud in 300 generations (the 19-number CPG learns it fully), so this compares "controller + default CMA-ES on an equal budget". Some runs break the rules late in the 30 s race (past the 15 s training window); the comparison is about speed.

**Round 2: was it the start or the search?** The network had two handicaps: it started from standing still (the CPG from a walking tripod), and with 541 numbers the default ("full") CMA-ES learns almost nothing about the shape of its search cloud. Both were tested as a 2 × 2, two seeds each:
- a **tripod start** (`--start tripod`): two pairs of hidden neurons copy the clock and the output weights are fitted so that the starting network walks like the CPG's starting tripod gait;
- **diagonal CMA-ES** (`--cma-diagonal`, "sep-CMA-ES"): learns one step size per number instead of the full cloud shape, which is meant for searches with hundreds of numbers.

| Start | CMA-ES | Fitness at gen 300 | 3 m on ARIEL's floor (best seed) |
|---|---|---|---|
| standing (round 1) | full | 2.27 / 2.32 / 2.96 | 16.6 s |
| standing | diagonal | 2.26 / 2.94 | 17.5 s |
| walking tripod | full | 2.72 / 2.88 | 18.6 s |
| walking tripod | diagonal | 2.02 / 2.29 | 26.6 s |

- **Neither handicap explains the gap:** every combination stays at 2.0–3.0, against 3.66–3.86 for the CPG. With 541 numbers the search is simply too big for 300 generations. Even from the walking tripod start, the first generation of randomly changed copies scored −2.3 to −3.9 (small random changes to 541 numbers break the walk). The best copy was back above zero within 2 to 8 generations, but it took 32 to 75 generations to pass +0.5, a score the CPG's first generation already had (+0.4 to +0.5).

**Round 3: one small network for all six legs** (`--controller neural-legs`, 179 numbers). Instead of one big network for the whole robot, every leg runs a copy of the same small network (8 hidden neurons, 2 outputs: hip and knee). Each leg sees the IMU mirrored to its side, its own previous command, the previous commands of the leg in front, the leg behind and the opposite leg, which row it is in, and the clock **shifted to the leg's tripod phase**. It starts walking like the CPG's tripod. Two seeds each:

| CMA-ES | Fitness at gen 100 / 200 / 300 | 3 m: ARIEL floor / linoleum / carpet / bumpy |
|---|---|---|
| full | 2.95–3.24 / 3.24–3.34 / **3.36–3.37** | 14.2 / 11.6–11.7 / 13.5–13.6 / 14.4–14.6 s |
| diagonal | 3.11–3.23 / 3.31–3.46 / **3.48–3.51** | 13.2–13.5 / 11.5–11.9 / 13.1–13.2 / 13.6–14.0 s |
| CPG (round 1) | 3.48–3.61 / 3.64–3.82 / 3.66–3.86 | 12.1–13.0 / 10.6–11.5 / 11.8–12.5 / 12.5–13.0 s |

- **Sharing one small network closes most of the gap:** 3.5 against the CPG's 3.7–3.9, and 13.2 s on ARIEL's floor against 12.1–13.0 s. Diagonal CMA-ES is a little better here.
- **The network was still learning** at generation 300 (its step size was still 0.12–0.15, against 0.005–0.008 for the CPG, which had settled).
- **But it is half a CPG:** the tripod timing is built in (each leg's clock is shifted by its tripod phase) and it starts from the tripod gait. What evolution adds is the shape of each leg's movement and how it reacts to the sensors. That is why round 4 removes the tripod rules.

**Round 4: taking the tripod rules out, one at a time.** Every network here starts standing still and uses diagonal CMA-ES (the better choice in round 3); 300 generations, two seeds each. Each row removes one more piece of built-in timing:

| Network | Timing built in | Numbers | Fitness at gen 300 | 3 m: ARIEL floor / linoleum |
|---|---|---|---|---|
| Tripod clocks, tripod start (round 3) | each leg's clock at its tripod phase | 179 | 3.48 / 3.51 | 13.2–13.5 / 11.5–11.9 s |
| **Tripod clocks, standing start** | the same, but it starts standing | 179 | **3.54 / 3.51** | **13.3–13.4 / 11.2–11.7 s** |
| Left/right half cycle (`neural-legs-alternate`) | only what the CPG has built in: the two sides half a cycle apart; the rows must find their own timing | 179 | 2.07 / 3.03 | 16.0–24.3 / 12.8–18.8 s |
| One clock for all legs (`neural-legs-sync`) | none (a side input lets it treat the sides differently) | 187 | 1.82 / 1.69 | 28.0 s or not reached / 20.6–22.8 s |
| No clock (`neural-legs-noclock`) | none | 170 | 0.33 / 0.32 | not reached in 30 s |
| No clock, slow commands (`neural-legs-leaky`) | none; each command moves towards the network's output with an evolved time constant | 171 | 0.35 / 0.32 | not reached in 30 s |
| No clock, foot switches (`neural-legs-contact`) | none; it feels which feet are on the floor | 202 | 0.69 / 2.13 | 21.1 / 18.1 s (one seed) |
| CPG (round 1, for reference) | tripod start, sides half a cycle apart, mirror symmetry | 19 | 3.66 / 3.86 | 12.1–13.0 / 10.6–11.5 s |

- **The tripod start does not matter.** Starting from standing still, the network is as good as when it starts from the tripod gait (3.54 / 3.51 against 3.48 / 3.51). That rule can go.
- **The timing between the legs is what matters.** Keep only the left/right half cycle and let the rows find their timing: 2.1 and 3.0, and the two seeds differ a lot. Take away the left/right timing too: 1.7–1.8. The network can find leg timing on its own, but slowly and unreliably in 300 generations; given to it, it is the single most useful piece of knowledge.
- **Without a clock, no rhythm appears from standing still.** The plain and the slow-command ("leaky") networks end up standing almost still: their hip commands swing only about 0.04–0.09 rad (a walking gait swings about 1 rad), and they shuffle 20 to 60 cm in 15 s. The leaky network did not use its slowness: evolution shortened its time constant from 0.1 s to 0.04–0.05 s. Unlike the big round-1 networks, these do not flicker (1 to 18% of command power above 5 Hz); they simply do not step.
- **Foot switches are the only clockless sense that produced walking.** One of the two seeds evolved a slow ripple gait by itself (0.46 steps per second; on each side the legs step one after another, about 90° apart going by the foot switches (the hip commands are about 60° apart), and the two sides run half a cycle apart): fitness 2.13, 3 m in 21 s. The other seed did not (0.69). So feeling the ground can replace the clock in principle, but in 300 generations it is slow and unreliable.
- **Caveats:** the simulated switch is ideal (any touch counts, no threshold, noise or delay; it reads "down" until the robot has first landed, as the real robot starts on the floor). With the 45° knee the foot lands on the corner where its end face meets its lower edge, so a real switch would have to sit over that corner (the last ~2.5 cm), not be a button in the middle of the end face. The one-clock and clockless networks also got a ±1 "which side am I on" input, which lets them walk lopsided; the half-cycle network has none. The CPG keeps all its built-in timing, so the fair comparisons are between the rows of the network ladder.

**Round 5: a longer search (800 generations).** Copies of finished runs were continued to 800 generations (the 300-generation results above stay as they were): both CPG seeds, the four tripod-clock networks, and the best rungs without tripod clocks (half cycle and foot switches), two seeds each.

| Controller | Fitness at gen 300 → 800 | Gain in the last 100 generations | 3 m at gen 800: ARIEL floor / linoleum / carpet / bumpy |
|---|---|---|---|
| CPG | 3.66 → 3.67, 3.86 → 3.87 | 0.000–0.002 (settled: step size 0.001–0.002) | 11.9–12.9 / 10.7–11.4 / 11.8–12.5 / 12.4–12.9 s |
| Network, tripod clocks (4 runs) | 3.48–3.54 → **3.71–3.82** | 0.003–0.057 | 12.5–12.9 / 10.3–10.9 / 12.1–12.4 / 13.0–13.3 s |
| Network, left/right half cycle only | 2.07 → 3.59, 3.03 → 3.69 | 0.07–0.09 | 12.9–13.2 / 11.1 / 12.6–13.0 / 13.3–13.7 s |
| Network, no clock, foot switches | 0.69 → 3.20, 2.13 → 3.43 | 0.00–0.25 | 13.3–15.3 / 11.9–12.1 / 13.2–14.6 / 13.4–15.7 s |

- **The CPG has stopped improving; the networks are still searching.** 500 more generations gave the CPG +0.01 and every network +0.19 to +2.51. Most networks were still gaining at the end, but not all: one foot-switch seed did not improve in its last 115 generations, and one tripod-clock seed gained only 0.003 in its last 100, about as little as the CPG. Their step sizes (0.055–0.08, against the CPG's 0.001–0.002) show they are all still searching.
- **With enough search, the network matches the CPG.** The tripod-clock networks reach 3.71–3.82 against the CPG's 3.67–3.87, and walk 3 m on ARIEL's floor in 12.5–12.9 s against 11.9–12.9 s. The best CPG seed is still a little ahead (3.87 against 3.82).
- **The missing timing can be learned.** Given only the left/right half cycle, the network climbed from 2.1–3.0 to 3.6–3.7.
- **Feeling the ground can replace the clock.** With no clock and no tripod rule at all, only foot switches, both seeds learned to walk: 3.20 and 3.43, and the better one covers 3 m on ARIEL's floor in 13.3 s, about the other group's 13 s. The seed that could not walk at generation 300 found a gait at about generation 360 (2.07 by generation 400) and passed 3.0 at about generation 610.
- **Cost:** 800 generations took 21–27 minutes per run here; the CPG had essentially settled after about 300 (about 8 minutes). So the network needs roughly three times the compute to catch up.
- **Caveats:** two seeds per row. The rules are checked over the 15 s training walk on the three training floors; in the 30 s race most gaits, CPG and networks alike, break them now and then (legs closer than 1 cm, body under 2 cm), either after 15 s or on ARIEL's floor, which they were not trained on (4 of the 10 do so there within the first 15 s). None of these networks was hardened or tested in unseen conditions like `fast-l-robust`, and they use `fast-steer`'s 16-brick body, not the chosen 24-brick one. The foot switches are ideal (see round 4).

**What to tell the professor:** we tested whether a neural network can replace the CPG, using only sensors the robot has (the IMU and its own previous commands; foot switches as a what-if). Its weights are evolved with the same CMA-ES, so it is still evolutionary computing. With enough evolution (800 generations), one small network shared by all six legs matches the CPG's speed, and a network with no rhythm signal at all, only foot switches, learns to walk by itself. On a fixed, small budget the CPG wins clearly and needs about a third of the compute, and it is simpler to put on the robot, so on 14 October it stayed our controller for the race, with the network as a real alternative and the foot-switch result as an argument for adding contact sensors. That choice is now open: on the datasheet servo a network is the best gait, on a weaker servo a CPG is the safer one (section 9.20).

### 9.13 Which gait to take forward (13–14 October; for today see section 9.20)

- In mid-October the choice was **`fast-l-robust`** (45° knee + 2 thigh bricks + 2 spine bricks, 24 bricks, 12 servos, steering on): 11.3 s on ARIEL's default floor, legs at least 2 cm apart, and it fits the 1.5 m lane with about 12 cm per side. It is no longer the choice. On the `lab` course it takes 16.1 s and misses 4 of 12 (section 9.15). Today's candidates are in section 9.20: `race-clean-legs-forever` if the servo matches the datasheet model with no gearbox losses, `weak-cpg-short-forever-b2` if it is weaker or loses power in its gearbox. Nothing is chosen until the real servo is measured.
- **`fast-steer`** (16 bricks) was the fallback in case bricks ran short, which they did not (section 4.6): 11.7 s, about 22 cm per side (its hardened version `fast-steer-robust` is 12.6 s and more robust, but its legs still touch now and then in unseen conditions).
- **The gait itself** is tuned to ARIEL's soft motor. Once the real servo is measured, evolve a new gait for the chosen body under the measured motor, then refine and harden it the same way.

### 9.14 The course model, zero-shot (29 October)

Until the lab session of 28 October the real course was known only as one 3 m run over three ~1 m sections of unknown friction, possibly with one ramp (section 9.11, PLAN.md item 0). The lab then gave the real surfaces and the 10° ramp (section 4.6), which `lab` and `race` model (sections 9.15, 9.16). The `course` below is the earlier generic placeholder. The simulator then got this **course model** (`--terrains course`; design in `experiments/course_design.md`): 1 m sections of linoleum (friction 0.4), carpet (0.9) and ARIEL's floor (1.0), repeated, with an optional two-sided ramp. `experiments/heldout.py course` tests champions on it **zero-shot**, i.e. without any training on a course: the nominal course plus 12 random courses from their own fixed seed (2027), each with the section order shuffled, every surface's sliding friction drawn from 0.3–1.2 and its torsional friction from 0.005–0.05, and in exactly 6 of them a ramp of 5–15°, 0.3–0.5 m per side, with its foot 1–2 m from the start; nothing else is perturbed; 30 s each. "Lane" is the narrowest lane, centred on the start line, that held every corner of the robot over the whole walk (the real lane is 1.5 m).

**Results (13 rollouts per champion; the ramp and no-ramp courses separately):**

| Gait | 3 m: nominal course | 3 m median: all 12 / no ramp / ramp | DNF (of 12) | Body < 2 cm | Lowest body: ramp / no ramp | Closest legs: ramp / no ramp | Widest lane (nominal) |
|---|---|---|---|---|---|---|---|
| `fast-l-robust` (CPG, hardened, 24 bricks) | 10.6 s | 11.2 / 10.7 / 14.9 s | 2 | 5 of 12, all with a ramp | −0.1 / 2.3 cm | −0.4 / 2.0 cm | 1.30 m (1.24 m) |
| `race24-cpg` (CPG, same body, not hardened) | 10.1 s | 10.2 / 10.2 / 15.7 s | 5 | 6 of 12, all with a ramp | −0.2 / 2.1 cm | −0.5 / −0.2 cm | 1.34 m (1.23 m) |
| `race24-legs-forever` (per-leg network, same body) | 8.6 s | 9.0 / 8.7 / 15.1 s | 2 | 7 of 12, 6 with a ramp | −0.1 / 2.0 cm | −0.6 / −0.1 cm | 2.58 m (1.25 m) |

- **Without a ramp the gaits transfer as they are.** Shuffled sections and frictions down to 0.3 cost nothing: `fast-l-robust` does 3 m in 10.4–11.2 s on the six no-ramp courses (11.3 / 10.2 / 10.8 s on the single floors) and keeps both rules every time (body ≥ 2.3 cm, legs ≥ 2.0 cm); `race24-cpg` 10.0–10.8 s (its legs touch on one of the six, −0.2 cm); the network 8.5–9.0 s (its legs touch on two of the six, −0.1 cm; in the 30 s race on the four single floors they only come under the 1 cm rule, 0.24–1.18 cm, without touching; and its body goes under 2 cm once, 1.99 cm). All three need a 1.24–1.30 m lane.
- **The ramp is the problem.** Every DNF is on a ramp course, and for `fast-l-robust` so is every rule break; the two unhardened `race24` gaits also touch their legs on one (`race24-cpg`, −0.2 cm) / two (the network, −0.1 cm) of the six no-ramp courses, and the network's body goes under 2 cm once (1.99 cm). No rollout failed (none flipped or left the course): the gaits stall on the hump (4.6–10.6 cm high over 0.7–1.0 m, under a body 0.80 m long, 0.84 m with the legs) with the body pressed onto it (under 2 cm for 60–90 % of the walk in every DNF). `fast-l-robust` clears the 6.3°, 9.0°, 9.6° and 10.7° ramps in 13.1 / 14.7 / 15.0 / 16.5 s and stalls on 12.3° and 14.9°; `race24-cpg` clears only the 9.0° one (15.7 s); the network clears the same four as `fast-l-robust` (10.1 / 17.0 / 14.9 / 15.3 s) but drifts sideways on ramps (up to 0.45 m; lane 1.4–2.6 m, over the 1.5 m lane on 5 of 6).
- So the training that came next was needed for the ramp, not for the frictions. The lab later gave the real ramp: 10°, expected as 0.5 m up and 0.5 m down, in the grass section (section 4.6); the heldout block reports the ramp and no-ramp rows separately so that the two keep being told apart.
- **What followed.** Once the incline was certain, `course-fl` and `course-legs` were run the same day with the ramp always on at 8–12° (section 4.6). The CPG branch reached 2.07 and stalls on the steeper ramps. The network branch reached 3.42 and climbs them. The plan before that, 5–10° with a ramp in a quarter of the rollouts, was not the one used.

### 9.15 The real course model, zero-shot (30 October)

The real course of section 4.6 is now a preset of its own, `lab` (design and verification in `experiments/surface_design.md`; the generic `course` of section 9.14 is untouched): cardboard (sliding friction 0.35, 4 mm high, no torsional friction), fake grass (0.40, 8 mm) carrying the 10° ramp (0.5 m up, 0.5 m down, crest 8.8 cm, its foot at the start of the grass section), and the bumpy mat (0.70; the exact bump geometry: 5–6 cm strips with stepped rounded pyramids of 0.5–0.9 cm, as two 1 × 1.5 m patches under the mat's first two slots, repositioned per rollout), 1 m each in the nominal order cardboard > grass > mat, repeated. **The frictions are literature values until the tilt tests** (`LAB_CHECKLIST.md` 7.3); the robot's start on the mat (section 4.6, 30 October) is not applied on `lab` (the order is shuffled; `race`, section 9.16, applies it). `experiments/heldout.py lab` tests the five champions **zero-shot** (none has trained on these surfaces): the nominal lab course plus 12 random lab courses from their own fixed seed (2028): section order shuffled (the grass first, so the ramp's foot on the start line, in 4 of them; at 1 m in 4; at 2 m in 4), cardboard 0.25–0.50, grass 0.25–0.60, mat 0.45–1.00, torsional 0.005–0.03 (acting on the grass and the mat only), an 8–12° ramp in the grass in **every** course (8.0–11.0° drawn, 0.45–0.55 m per side), the mat shifted and flipped and its bumps 0–1.5 mm soft on the calibrated scale of section 4.6; nothing else perturbed; 30 s each. Over the mat the clearance rule (section 6.3) is measured to the plane through the bump tops (12 mm above the floor; design 4.5), so a body 2.5 cm above the strips reads 1.6 cm there.

**Results (13 rollouts of 30 s per champion; every random course has a ramp, so there is no "no ramp" row):**

| Gait | 3 m: nominal lab course | 3 m median: 12 random | DNF (of 12) | Body < 2 cm (of 12) | Lowest body | Closest legs | Widest lane (nominal) | Ramps cleared |
|---|---|---|---|---|---|---|---|---|
| `fast-l-robust` (CPG, hardened on four floors) | 20.7 s | 16.1 s | 4 | 12 | −0.9 cm | −0.5 cm | 1.46 m (1.26 m) | 8 of 12 (8.0–11.0°, 13.2–24.1 s); stalls on 9.5°, 10.1°, 10.5°, 10.9° |
| `race24-cpg` (CPG, not hardened) | DNF (0.9 m) | 14.0 s (2 finishers) | 10 | 12 | −0.9 cm | −0.5 cm | 1.35 m (1.25 m) | 8.0° and 8.3° only (13.8 / 14.3 s) |
| `race24-legs-forever` (per-leg network, not hardened) | 25.0 s | 19.5 s | 7 | 12 | −0.9 cm | −0.5 cm | 4.61 m (3.05 m) | 6 of 12 (8.0–10.6°); 5 of them finish (8.0–10.1°, 12.4–28.4 s), over the 10.6° ramp at the start line after 17 s but only 2.68 m in 30 s |
| `course-fl` (CPG, branch of `fast-l-robust` on the generic course, section 4.6) | 24.6 s | 18.0 s | 4 | 5 | −0.9 cm | −0.2 cm | 1.31 m (1.30 m) | 8 of 12 (8.0–11.0°, 15.2–20.8 s); stalls on 9.5°, 10.1°, 10.5°, 10.9° |
| `course-legs` (network, branch of `race24-legs-forever` on the generic course) | 11.8 s | 11.6 s | 1 | 11 | −0.0 cm | −0.6 cm | 2.08 m (1.38 m) | 11 of 12 (8.0–11.0°, 10.5–12.1 s); stalls on 10.9° |

The random-course columns use the calibrated softness table (`experiments/results/s12_softness/heldout_lab_after_s12.log`, reproduced exactly by `experiments/heldout.py lab` on the final code; per-course rows in `heldout_lab_rows.log`, where each DNF ends in `dnf_positions.log`). They were first measured with a provisional softness mapping. The calibration moved every median by at most 0.1 s and turned three slow finishes into stalls, all on ramps of 10° or more: `fast-l-robust` on 10.1° (was 18.6 s), `course-fl` on 10.5° (was 24.2 s), `course-legs` on 10.9° (was 18.0 s). These gaits are close to their limit on such ramps, so a single stall means little; the nominal rows have no softness and did not change.

- **Race table on every floor** (`report --race`, 30 s, nominal conditions; `*` body under 2 cm, `!` legs under 1 cm): `fast-l-robust` 11.3 / 10.2 / 10.8 / 11.5 / 10.6 / **20.7\*!** s on flat / linoleum / carpet / rugged carpet / `course` / `lab`; `race24-cpg` 10.5 / 9.6 / 10.5 / 11.1\* / 10.1 / **DNF\*!**; `race24-legs-forever` 9.0! / 8.2 / 9.0 / 9.0\*! / 8.6 / **25.0\*!**; `course-fl` 14.2 / 11.5 / 14.4 / 14.9 / 13.3 / **24.6**; `course-legs` 9.6! / 8.6! / 9.6! / 9.5! / 9.1! / **11.8!**. On the three real surfaces as plain floors (`cardboard` / `turf` / `bumpmat`, the mat as friction only, no bumps): `fast-l-robust` 10.1 / 10.6 / 10.6 s, `race24-cpg` 9.5 / 10.3 / 10.1, `race24-legs-forever` 8.1\*! / 8.9! / 8.6, `course-fl` 11.3 / 13.5 / 12.7, `course-legs` 8.4! / 9.0! / 9.2!: the surfaces alone cost nothing.
- **Where the time goes and the rules break (nominal course, time of the first crossing of 1 / 2 / 3 m):** `fast-l-robust` 5.3 / 17.3 / 20.7 s: 12.0 s in the grass section with the 10° ramp, where its body is under 2 cm in 65 % of the steps (down to −0.02 cm) and its legs touch in 19 %, then 3.4 s over the mat with both rules kept (body ≥ 2.6 cm, legs never closer than 5.9 cm). `race24-cpg` never reaches 1 m (0.89 m in 30 s): it stalls at the ramp's foot, its body under 2 cm in 88 % of the steps. `race24-legs-forever` 3.7 / 18.8 / 25.0 s: 15.1 s on the ramp (body down to 0.0 cm), 6.2 s over the mat; its legs touch on the ramp (18 % of the steps), on the mat (17 %) and on the cardboard after it (14 %), and it drifts sideways (1.37 m on one course; lane over 1.5 m in 9 of 13). `course-fl` 7.5 / 20.4 / 24.6 s: 13.0 s on the ramp, 4.2 s over the mat, both rules kept on the whole nominal walk (body ≥ 2.4 cm, legs ≥ 1.06 cm) but 4 stalls and 5 body breaks on the random ramps. `course-legs` 4.3 / 8.8 / 11.8 s: 4.5 s up and over the ramp, 3.0 s over the mat, body ≥ 2.1 cm throughout, legs touching on the first cardboard metre (8 % of the steps), on the ramp (1 %) and on the mat (8 %), and a lane over 1.5 m in 8 of 12.
- **For these soft-motor gaits, the ramp decides the race, not the surfaces.** (Gaits later trained on `race` under a stiff servo model finish nearly every course in about 4 s: section 9.18.) Every DNF but one is a stall on the 8–12° ramp, with the core on it or up to 0.28 m short of its foot (on the compiled race body at the start the spine's front face is 0.50 m and the front feet 0.52 m ahead of the core, so the body reaches about 0.5 m ahead of the core and is on the ramp in every one of them; core positions in `experiments/results/s12_softness/dnf_positions.log`). The exception is `race24-legs-forever` on the 10.6° ramp at the start line: its core is past the ramp's end (0.93 m) after 17 s, it drifts (lane 2.80 m) and it reaches only 2.68 m in 30 s, too slow rather than stopped. The mat metre costs `fast-l-robust` 3.4 s and `course-fl` 4.2 s against 3 m times of 11.3 and 14.2 s on flat ground (3.8 and 4.7 s per metre), and on the nominal course the four champions that reach it keep the body rule on it. The ramp is met after walking in 8 courses and under the robot at t = 0 in 4 (design 3.3: the robot drops onto the slope); `fast-l-robust` and `course-fl` clear all four of the latter and stall on four of the eight ramps met at 1–2 m (9.5–10.9°). The network hardened on the generic course (`course-legs`) comes closest to finishing every lab course: 11 of 12 in 10.5–12.1 s, stalling only on a 10.9° ramp met at 2 m. But its legs touch on all of them, its body under 2 cm on 11 of 12, and it needs a lane wider than the walls on 8. On 9 of those 11 the body rule breaks only over the mat, for 3–46 of the 1,450 steps of the 30 s walk (lowest 1.4–1.9 cm), where the rule reads to the plane through the bump tops; at those steps the body is at least 2.2 cm above the mat's slab, and whether it clears the bumps themselves was not measured. The other 2 are on the ramp: the stall (63 % of the steps, down to 0.0 cm) and the 10.5° ramp met at 2 m (59 steps, down to 0.9 cm, plus 20 steps over the mat; `experiments/results/s12_softness/body_rule_positions.log`).
- **Training on `lab` started on 30 October at 14:57** (`experiments/lab_runs.sh`; four runs of 4 workers each, 4 random courses per gait, 12 validation courses, the bands of section 9.3, 300 generations and then on until stopped through `experiments/train_forever.py`). `lab-fl` branches `course-fl` (CPG), `lab-legs` branches `course-legs` (network with tripod clocks), `lab-contact` branches `race24-contact-seeded-forever` (network with foot switches, still ideal ones, and clockless, which also gets the full `--randomize` it never had), and `lab-cpg` is a fresh CPG search on the race body with a large step size (sigma 0.3), because the `course-fl` branch converged early (section 4.6). They ran until 30 October, 21:57, and were not resumed. Their validated scores, from the `champion` column of `runs/lab-*/history.csv` (metres in 15 s with the penalties, the mean over the run's fixed 13 scenarios, nominal plus 12 random lab courses):

| Run | Generation 0 | Generation 299 | Final lineage best |
|---|---|---|---|
| `lab-fl` | +1.53 | +1.79 | +1.91 (generation 80 of the restart `lab-fl-forever-b2`, on its own validation courses; `lab-fl-forever` itself +1.79) |
| `lab-legs` | +0.64 | +2.64 | +3.21 (generation 781 of `lab-legs-forever`, stopped at 1209) |
| `lab-contact` | −1.52 | +0.88 | +1.14 (generation 1077 of `lab-contact-forever`, stopped at 1138) |
| `lab-cpg` | −1.03 | +1.07 | +1.33 (generation 960 of `lab-cpg-forever`, stopped at 1252) |

  Generation 0 is not the parent's own score: it is the gait that came top in that generation's training rollouts, a sample around the parent (sigma 0.1; `lab-cpg` sigma 0.3), checked on the validation set. A negative score means that penalties and failed rollouts outweigh the distance. The seeds differ (`lab-fl` 1, `lab-legs` and `lab-contact` 42, `lab-cpg` 7), and so do the validation sets, except between `lab-legs` and `lab-contact`, so only a run's own column compares exactly. None of these compares with a `course` score. On the 12 random `lab` courses (seed 2028, `-forever` champions as of 20:29 that day, `experiments/results/race_zero_shot/forever_block.txt`), `lab-legs-forever` takes 11.7 s nominal and 11.8 s median with 0 DNF, `lab-fl-forever` 21.5 / 21.0 s with 1 DNF, `lab-cpg-forever` does not finish nominal (28.0 s median, 8 DNF) and `lab-contact-forever` finishes none. They trained on the shuffled order and on the unmeasured frictions and heights. `lab-legs-forever` was branched onto `race` (`race-legs`, section 9.16); the other three were not.
- **The race preset** (`race`, section 9.16) is this model with the robot standing on the mat. Nothing above was measured on it.
- **The mat needs geometry, not just a friction value** (the check the design review asked for, done on 29 October before this preset existed: `experiments/surface_design.md` section 0, probe `fix/mat_friction_probe`; no new rollouts here): on the exact mat at its nominal 0.70 / 0.01 the 3 m time of `fast-l-robust` / `race24-cpg` / `race24-legs-forever` is +0.64 to +1.16 s above a plane of the same friction (along and across the strips), and at 0.45 / 0.01 still +0.72 to +1.42 s, while the planes alone get *faster* as friction drops (−0.5 to −0.9 s from 1.0 to 0.45): the bumps' effect does not vanish below the friction where a corner would slide off a flank (tan 31° = 0.6). A heightfield mat was rejected before that (design section 0: MuJoCo collides one prism per cell, which tilts a third of the floor-contact normals of a walking robot by more than 45°).
- **Cost** (`test_benchmark_lab_rollout_overhead`, T61, 15 s tripod rollout of the race body, best of three, nothing else of ours running, load average 2.8 from the desktop alone): plane 110 ms, nominal lab course 247 ms (2.24×), the mat under the robot from the start 299 ms (2.71×), building the lab world 35 ms (the generic course in the same run: 126 ms, 1.13×, 18 ms); a repeat with a neighbour's test run on one core: 113 / 258 / 315 ms (2.28× / 2.78×). The bound in the test is 5× the plane; the design's estimate was 2.4–3.2×.

### 9.16 The race preset (30 October)

`race` is the real course as the user described it on 30 October (section 4.6): the robot stands on the mat, and cardboard and grass with the ramp follow, 1 m each. It is a preset of its own because four runs were training on `lab` at the time, whose worlds and draws must stay as they are (design: `experiments/surface_design.md` S14). The first runs on it were `race-ds-legs` (started the evening of 30 October at the user's request, `experiments/race_datasheet_run.sh`; a fresh `neural-legs` search under the assumed datasheet servo, `experiments/datasheet_servo.json`) and `race-legs` (a branch of `lab-legs-forever`). Later runs on it are in sections 9.18 and 9.20. Nothing is training now. The decisions, and why:

- **Mat first, the other two in both orders.** The mat first is what the user said. Which of cardboard and grass comes second is unknown, so `race` does not guess: the shuffle keeps the mat in the first slot and draws both orders, exactly 6 and 6 of the 12 validation courses and 2 and 2 of every 4 training courses, from the same random numbers as the plain shuffle. So the ramp's foot is 0.6 m or 1.6 m from the start line and never under the robot. On `lab` a third of the rollouts start on the slope, which the real robot never does; on `race` such a course is refused.
- **The whole robot on the mat.** The start line lies 0.40 m into the mat (`Terrain.start_offset`). The race body at spawn reaches 0.337 m behind and 0.537 m ahead of the core (compiled model, bounding spheres), so any offset from 0.337 to 0.463 m fits, and 0.40 leaves 0.063 m at each end of the mat (where on the mat the real robot is placed is still a lab question). On `lab` a mat in the first slot leaves the robot's rear on a smooth pad, because the bumps begin at the start line. The sections, the pad, the bump patches, the ramp, floor height, spawn, runway edge and the cap of 32.57 s all follow the offset, and at offset 0 the code computes the old numbers exactly (a test compares 14 arrays of the compiled model). The mat is 1.6 m wide here, because the per-walk shift would otherwise leave a flat stripe up to 5 cm wide along one wall.
- **A height band for the grass, from the probe.** The S6a probe (section 4.6, `experiments/results/s6a_turf_probe/probe_summary.md`) found that the firm height of the grass, not its softness, decides whether the gaits get up the ramp. In the order with the ramp at 1 m, a top 2 mm higher takes `course-fl` from 5 of 7 finishes to 0 of 7 and 3 mm higher takes `race24-legs-forever` from 6 of 7 to 0 of 7. With the mat first they tolerate more (under the runs' solver, on `lab`'s geometry: `race24-legs-forever` 7 of 7 through +6 mm; `course-fl` 6, 4, 2 and 0 of 7 at +2, +3, +4 and +6 mm), `fast-l-robust` holds to +6 mm and `course-legs` loses at most 0.6 s. Nearly all the stops lie within 0.25 m of the ramp's foot, and with the ramp removed every rollout finishes up to +20 mm, so the stall needs the step and the slope together. The real height is unmeasured: the user measured 14 mm unloaded, and the 8 mm of the presets is our assumption. So that a gait is not tuned to one unmeasured number, `race` draws the firm top at 6–14 mm per rollout, around the nominal 8 mm. The width is an assumption: it is the span of the probe's sweep, the probe left it to the user, and no answer from the user is on record (the band went in on the default noted that day, "unless the user says otherwise"). It is drawn after every other draw, so it changes no other number. A nominal height stays capped at 1 cm; only the band may reach 1.6 cm. A 14 mm top is a 10 mm step up from the cardboard, a real trip for a foot, on purpose. The `lab` runs stayed on 8 mm. Measuring the height comes straight after the bridge steps on the next lab day (`LAB_CHECKLIST.md` 7.6).
- **No soft pile.** The probe's rule would literally adopt a raised, soft pile, but the firing is the raise: softness alone only ever helped (`fast-l-robust` from 3 of 7 to 6 of 7), a soft layer over a firm 8 mm backing changed no result past the probe's threshold, and under the runs' solver settings a soft surface creeps sideways, an artefact. Adding the pile would model the wrong variable, so the grass stays a rigid sheet (`Terrain.pile` is checked and saved, and nothing reads it). A pile may be looked at again once the height is known.
- **The race clock stays the core's 3 m along the start heading.** With this start the 3 m of course end at y = 2.6 m, so the clock is conservative: when the core has done 3 m the robot's rear is about 2.66 m along, past the end. If the finish is judged at the robot's front, it is about 2.06 m of core travel. The rule is still unknown (FILL-Q8), so nothing was changed. Fitness and penalties gain no term.
- **Bands by surface name.** `evolve.RACE_COURSE_BLOCK` is `lab`'s bands re-indexed by surface, plus the mat kept first and the height band. A branch of a `lab` run reorders its stored bands by name; `report`, `replay --random-course` and `experiments/heldout.py race` (seed 2029) use the block, and a random course's bands follow the surface names on a run with another order, so a course seed is the same physical course on every run of a table. Two reviews of the code found the same class of bug twice, bands landing on the wrong surface with exit 0: a stored scenario's section order and bands are indices, so `replay --scenario` now refuses one on a course with other sections or another order, and random courses are moved by name.
- **First numbers on `race`, zero-shot (30 October; `experiments/results/race_zero_shot/`).** The nominal course and 12 random courses (seed 2029, all with the ramp, 6 in each order after the mat, grass 6.0-13.2 mm), 30 s, champions as of 20:29, all trained on `lab` or the generic course and never on `race`:

  | Champion | Nominal 3 m | Median of 12 | Did not finish | Body under 2 cm | Closest legs | Widest lane |
  |---|---|---|---|---|---|---|
  | `lab-legs-forever` | 12.4 s | 12.4 s | 0 | 8 | -0.5 cm | 1.69 m |
  | `course-legs` | 11.4 s | 12.0 s | 2 | 12 | -0.6 cm | 2.57 m |
  | `lab-fl-forever` | 22.3 s | 22.6 s | 2 | 4 | -0.2 cm | 1.45 m |
  | `lab-cpg-forever` | DNF | 28.6 s | 11 | 6 | -0.1 cm | 1.34 m |
  | `lab-contact-forever` | DNF | none | 12 | 7 | -0.3 cm | 1.66 m |

  No champion keeps the rules on all 12. `lab-legs-forever` needs 1.54 m of lane on the nominal course, against 1.5 m walls. Part of the body count is the apex-plane reference on the mat. Both `lab-fl-forever` and `course-legs` fail on the two steepest ramps (11.5 and 11.2 deg), which points at the ramp rather than the grass height (assumption, 12 courses only). `race-legs` (branch of `lab-legs-forever`) and `race-ds-legs` (fresh search under the datasheet servo) were started on `race` that evening and have since stopped. The soft-servo times do not carry over to the real motor.
- **State when training was paused (30 October, 21:57).** On the same 12 courses, `race-legs` after 121 generations: 12.5 s median, 0 did not finish, body under 2 cm on 5, legs under 1 cm on 6, lane over 1.5 m on 8. `race-ds-legs` after 442 generations, on the datasheet servo: 11.5 s on the nominal course with both rules kept and a 1.48 m lane, but 16.2 s median, 0 did not finish, body under 2 cm on 3, legs under 1 cm on 5, lane over 1.5 m on 11 (up to 3.31 m), and 23.7 s on flat. It is well behind the roughly 3.4 s that an earlier CPG gait reached under this kind of motor on flat floors, and its sideways drift was the first thing to fix. (It went on to 3.20 s, and its clean-score branch to 3.63 s with a median lane of 1.33 m: section 9.18.)

### 9.17 The default motor without our speed limit (31 October)

Another team reported 3 m in 5.8 s in an ARIEL simulation on the default motor, on linoleum as the user recalls. Our best was 8.2 s there and 9.0 s on flat, and more training had stalled. A read-only hunt (`experiments/results/default_motor_hunt/`, `plan.md` and `skeptic.md`) found the cause: `SimConfig.max_joint_speed`, a 5.82 rad/s limit we had added to the rate of the commanded angle to imitate a real servo. Plain ARIEL has no such limit. So every earlier "default motor" number in this document has it on.

With the limit off and the motor unchanged (kp = kv = 1), the same training reached the times below in 155 generations, about 3 minutes. The gait moved from long strides at 0.75 Hz to short strides at 1.8 Hz, which also opened the leg gap. A second seed reached the same time, and the gait replays exactly in plain ARIEL.

| Gait, `neural-legs`, race body | flat | linoleum | carpet | `course` | `lab` | `race` |
|---|---|---|---|---|---|---|
| `race24-legs-forever`, limit on | 9.0 s | 8.2 s | 9.0 s | 8.6 s | 25.0 s | did not finish |
| `legs-noslew-2`, limit off | 5.7 s | 5.3 s | 6.1 s | 5.6 s | did not finish | did not finish |

On linoleum `legs-noslew-2` keeps the rules at the normal start: body 2.2 cm, legs 3.2 cm, lane 1.43 m. Three limits apply. It has not trained on the ramp or the mat. It is sensitive to the start phase (on flat, rules kept in 28 of 40 perturbed runs with a random phase). Its hip torque peaks at 3.2 N m against the real servo's 1.32 N m, so it is not a robot gait; capped at 1.32 N m it takes 6.16 s on flat and breaks the leg and lane rules. If the other team uses ARIEL's stock `Controller`, which filters commands at 10 Hz, the comparison is open: this gait takes 25.5 s under that filter untrained, and a short search there reached 9.66 s with rules broken. Bigger bodies did not help: 7.3-7.7 s, and they broke the rules.

**Final no-limit runs (31 October, `experiments/results/default_motor_hunt/phase_check.py`, 24 start phases per floor (the normal start and 23 random ones), 15 s).** `hard-noslew`, hardened on flat, linoleum and carpet: linoleum 5.36 s median, flat 5.78 s, carpet 5.82 s, 0 did not finish, all three rules kept on 24 of 24 on each floor, widest lane 1.41 m. `sprint-noslew`, flat only: 5.4 s on flat at the normal start, but 5 of 24 did not finish, it breaks the rules on half or more of the phases, and it falls to about 10.5 s on linoleum. `fresh-noslew`, from scratch: 13.2 s on flat after 1500 generations, so the fast gait was not found from zero.

**Would it work on the real servo? (31 October, `experiments/results/default_motor_hunt/real_fit.py`, `real_replay.py`.)** Not as it is. This is `legs-noslew-2`. It commands +-90 degrees and relies on the soft motor to execute only a small part of that (hip about +-0.19 rad). A real servo would follow the command: on the datasheet and geared servo models the same gait covers 1-2 m in 15 s, its legs overlap and it needs a 3-6 m lane. Its joint speeds fit the servo (peaks 1.85 and 2.49 rad/s against 5.82). Its torque is over the limit at times: the hip peak is 3.2 N m (above), and on linoleum, sampled at the control rate after the first second, the knee is above 1.32 N m for 14 % of the time, peak 1.88 N m. A first test of a workaround: sending the joint path the soft motor actually made, as position commands on the stiff models, open loop, gives 3 m in 6.3-6.7 s on linoleum and 7.1-8.2 s on flat at 1.32 N m, 7.0 and 9.7 s at 1.0 N m, and no finish at 0.8 N m (one rollout per case; lane 1.30-1.58 m; simulation only, not robust, no ramp or mat). The stiff-servo CPGs trained for those models do 3.06 s on linoleum.

### 9.18 Judging the rules on the race, not on the whole rollout (31 October)

**The problem.** The rule fractions divide by the whole rollout. The race takes about 3 s of the 15 s, so a body too low on 17.9 % of the race counts as 3.8 % (`experiments/results/improvement_review_2026-10-31.json`). The three stiff-servo runs kept getting faster while knocking their legs 3 to 6 times before 3 m. The user approved judging the leg and body rules on the race. Walls and the lane stay out of the score.

**The rule (`--rules-until M`, `--rules-penalty X`; off by default).** Both rules are judged from their start up to and including the first step the core is M metres ahead along the t = 0 heading, the race clock's projection, or over the whole rollout if it never gets there. Fractions are of that window. Each breach costs X times the old flat and fraction costs. Rollouts still last 15 s and distance still pays over all of them, so a gait may still break the rules after the line without cost. The whole-rollout numbers stay as they were, next to new window numbers.

**A fall must not pay.** With the window on, a failed rollout scores −1 − 11 X, where 11 m is the most the two rules can cost at x1 (`WORST_RULES_COST`). The first version kept the fixed −1 while the penalty can reach 11 X, so a walking gait could rank below a robot that fell over. Measured around the parent (24 candidates at step size 0.1 on the 12 held-out courses, 288 rollouts, `failure_order.py`, `failure_order.log`): walking rollouts below −1: 50 at x2, 128 at x4, 235 at x8; candidates whose mean is below an always-failing robot: 3, 10 and 21 of 24. With the new score: 0 in all of these, also around the x4 and x8 champions, and at step size 0.5, where the median gait walks 0.3 m. A walker can still lose to a fall if its distance term alone is under −1 (it walks backwards or spins), the same limit as without the window: 1 of 288 rollouts at step size 0.1, 10 of 288 at 0.5, and those stayed above the failure score too because they do not breach on every step. No rollout failed in any of these samples, and the search was not exploiting the old ordering: re-run after the fix, the x4 and x8 branches of the probe below reproduce every column of `history.csv` number for number (`history_same.py`), so none of their training or validation rollouts failed.

**When the body rule starts: first judged state at 0.26 s** (`RULES_BODY_FROM_SECONDS`; `experiments/results/rules_window/settle.log`, `dip.py`, `settle_rand.py`). Control step k reads the state after advancing, at (k + 1) × 0.02 s, so this is step 12. ARIEL spawns the robot slightly above the floor, so it drops. At 0.02 s the clearance is 2.9 cm everywhere.

On the 13 race courses of `experiments/heldout.py`, which vary the course and nothing else:

| On `race` | Body under 2 cm |
|---|---|
| Fast gaits, stiff servo: `race-ds-legs-forever` | first dip 0.06 to 0.14 s; none on 3 of 13 courses |
| `race-cpg-24-forever` | first dip 0.06 to 0.22 s |
| `race-cpg-short-forever` | no dip |
| Standing with knees at -0.2 or lower, stiff servo | never (lowest 2.3 cm) |
| Soft-servo gaits: `race-legs`, `lab-legs`, `fast-l-robust` | first dip ends at 0.38 to 1.06 s |
| All joints at zero, stiff servo | always: 1.05 cm above the bump tops on `race`, 1.95 cm on `flat` |
| Every pose tried on the soft servo on `race` (knees 0 to -0.6) | always: 0.4 to 1.3 cm |

The score, though, trains and validates under servo, payload, delay and start-phase randomisation, so the same was measured on each run's own 13 validation scenarios (`settle_rand.py`, `settle_rand.json`):

| Under the run's own randomisation | Last low state of the first dip |
|---|---|
| `race-cpg-24-forever` | up to 0.38 s (payload +0.13 kg, delay 0.027 s, phase 0.63), then 0.30, 0.28 and 0.24 s on three more courses |
| `race-ds-legs-forever` | at most 0.22 s |
| `race-cpg-short-forever` | at most 0.14 s |
| Standing with knees -0.2, -0.4, -0.6, all three runs | 0 of 117 rollouts flagged, lowest 2.4 cm |

**The decision: keep 0.26 s.** It is two steps past the last dip on the held-out courses (0.22 s; the state at 0.24 s is not judged), but not past the first dip under randomisation, where one fast CPG gait is still low until 0.38 s. Those three rollouts (dip past 0.26 s) all have later breaches anyway, so the flat cost is not caused by the dip alone. The dip only adds to the fraction: at most 7 judged steps of 174, about 0.8 m at x4 on that one course of 13. Starting at 0.40 s would remove this and would leave another 0.14 s unjudged in every race, about 4 % of it. This is a judgement call, not a measurement result. `race-ds-legs-forever` has one unjudged state left as a margin.

A robot standing on its legs under the stiff servo is not flagged. Two kinds of standing robot are still flagged, and no start time can change that: the all-zero pose, because it really sits under 2 cm, and the poses tried on the soft servo, which does not lift the body that far. The soft servo is therefore a poor match for this setting: its gaits would pay for up to a second of rising.

**Old and new score on the 12 held-out race courses** (`heldout.race_scenarios()`, 15 s, `experiments/results/rules_window/baseline_score.json`). Knocks are entries into a gap of 0 or less before 3 m. Lane is the median of the 12 courses.

| Champion | old | x1 | x2 | x4 | x8 | 3 m median | knocks from t = 0 | judged knocks | closest legs | lowest body | legs < 1 cm | body < 2 cm | courses low | lane |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `race-ds-legs-forever` (gen 1032) | 16.17 | 15.76 | 14.19 | 11.05 | 4.76 | 3.20 s | 5.8 | 5.8 | -1.9 cm | 0.4 cm | 13.0 % | 4.2 % | 5 | 1.80 m |
| `race-cpg-24` | 13.22 | 12.43 | 10.29 | 5.99 | -2.59 | 3.71 s | 3.4 | 3.3 | -1.7 cm | -0.1 cm | 7.7 % | 15.2 % | 12 | 1.63 m |
| `race-cpg-short` | 13.20 | 12.66 | 10.90 | 7.39 | 0.37 | 3.67 s | 4.3 | 2.3 | -1.2 cm | 0.3 cm | 7.5 % | 8.5 % | 11 | 1.00 m |

All three have leg contact before 3 m on all 12 courses.

**These rows mix windows for the two CPG runs.** `race-cpg-24` and `race-cpg-short` have `leg_gap_from_start` false, so the window leaves their legs unjudged for the first second, about a quarter of their race. Knocks from t = 0 count all of it. Judged knocks, closest legs, legs < 1 cm and every window score count from 1 s. `race-cpg-short` has contact in the first second on 12 of 12 courses, 2.0 of its 4.3 knocks, none of them priced; its legs < 1 cm is 7.5 % judged against 9.0 % from t = 0. `race-cpg-24` has contact there on 2 of 12 (0.17 knocks; 7.7 % judged against 6.1 % from t = 0, because its first second is cleaner than the rest). `race-ds-legs-forever` is judged from t = 0, so it has no such gap (`legs_first_second.py`, `.log`). A branch inherits the setting: **pass `--legs-from-start` when branching these two with the window on.** The CLI prints a note if it is missing.

**Probe of the strength.** Short branches of `race-ds-legs-forever` (its champion of generation 1032) on `race`, with the flags of `experiments/race_datasheet_run.sh`, `--validation-samples 12`, 80 generations, 4 workers. x4 and x8 have two seeds, x2 one. The table scores each run's final champion on the same 12 held-out courses (`reprobe_score.json`, `.log`; seed 42 was run before the failure-score fix and again after it, with identical results; the seed 43 runs are after it).

| Strength, seed | Flat cost | Validated score | 3 m median | DNF | Knocks | Courses with contact | Closest legs | Lowest body | Legs < 1 cm | Body < 2 cm | Courses low | Mean held-out score at x4 | Lane (courses > 1.5 m) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| parent | | | 3.20 s | 0 | 5.8 | 12 | -1.9 cm | 0.4 cm | 13.0 % | 4.2 % | 5 | 11.05 | 1.80 m (12) |
| x2, 42 | 1 m | +13.67 | 3.46 s | 0 | 5.9 | 12 | -2.6 cm | 0.6 cm | 14.0 % | 4.1 % | 6 | 10.07 | 1.57 m (8) |
| x4, 42 | 2 m | +11.19 | 4.05 s | 0 | 3.6 | 12 | -1.8 cm | 0.2 cm | 6.4 % | 2.6 % | 6 | 9.82 | 1.95 m (12) |
| x4, 43 | 2 m | +10.50 | 3.68 s | 0 | 6.5 | 12 | -2.0 cm | -0.0 cm | 12.7 % | 3.2 % | 4 | 9.57 | 2.04 m (12) |
| x8, 42 | 4 m | +7.37 | 3.90 s | 0 | 2.6 | 12 | -1.7 cm | 0.3 cm | 5.1 % | 1.6 % | 5 | 10.35 | 1.73 m (12) |
| x8, 43 | 4 m | +6.00 | 4.04 s | 1 | 8.1 | 12 | -1.8 cm | -0.2 cm | 11.1 % | 7.8 % | 2 | 7.31 | 1.73 m (10) |

**No strength clears the rules in 80 generations.** Every final champion still has leg contact on all 12 courses and a body breach on 2 to 6. None beats the parent on the held-out courses at x4 strength either (9.57 to 10.35 against 11.05), though each beat its generation 0 on its own validation courses.

**How fast the breaks fall: not reliably.** Legs under 1 cm, held-out, each new champion. x2, seed 42: 18.7 % at generation 0, then 9.8, 19.7, 14.0 (generation 25, no new champion after it). x4, seed 42: 18.7, 9.8 (3), 5.7 (37), 12.4 (64), 6.4 (66). x8, seed 42: 12.0, 9.4 (2), 10.4 (3), 8.8 (15), 7.4 (42), 3.2 (43), 4.5 (70), 6.0 (73), 5.1 (final). x4, seed 43: 6.0, 7.0 (1), 7.4 (4), 12.8 (12), 8.9 (26), 7.7 (75), 12.7 (final). x8, seed 43: 6.0, 7.3 (1), 4.9 (4), 7.3 (20), 7.9 (56), 9.0 (75), 11.1 (final). On seed 42 the rate about halved within 40 generations. On seed 43 it did not: the first champion, picked from a sample around the parent, already had 6.0 %, and the rate then rose, perhaps as the search won back distance (assumption). Between champions it swings by as much as the strengths differ. The best single champions are x8 seed 42 at generation 43 (contact on 8 of 12 courses, 1.9 knocks, 3.2 %, 4.13 s) and x8 seed 43 at generation 75 (body under 2 cm on 1 course, 0.9 %, but legs 9.0 %, 4.11 s). The champions are picked on the 12 validation courses, so these swings are at least partly over-fitting (assumption). Whether a longer run reaches zero is unknown.

**Default: x4, and it is a judgement call** (`DEFAULT_RULES_PENALTY`). The numbers do not separate x4 from x8. On seed 42, x8's final champion beats x4's on every column above, and also under x4's own score (10.35 against 9.82), so that seed alone favours x8. On seed 43 it goes the other way on time, DNF, knocks, body under 2 cm and the x4 score (7.31 against 9.57, with one DNF), and x8 is ahead only on legs under 1 cm (11.1 % against 12.7 %), closest legs, courses low and the lane. Over the two seeds neither is shown to be better. x4 is kept because x8 has no measured advantage over the two seeds and has the one DNF. x8 on seed 42 is the best single result, so a real run at x8 would be just as defensible. The fact that x8's candidate mean is negative for most generations is not an argument against it: CMA-ES uses ranks only, so a shift of the mean changes nothing, and x8's generation best still rose from 0.79 to 6.49. x2 has one seed and its breaks did not fall (14.0 % against the parent's 13.0 %); one knock costs 1 m there, about 6 % of the fastest run's 17 m. At x4 one knock costs 2 m, so it loses to a clean gait up to about 12 % slower, which is what the task asked for. The fraction term moves a score by 0.13 m per control step at x4, so the flat cost plus the fraction is kept. The price so far is real: 3.20 s becomes 3.5 to 4.1 s. The lane is not in the score and did not improve: most courses still need more than 1.5 m.

**The real runs (`experiments/race_clean_runs.sh`, started 31 October at 18:09).** Three branches on `race` with `--rules-until 3 --rules-penalty 4 --legs-from-start`, 300 generations, then until stopped: `race-clean-legs` (of `race-ds-legs-forever`, 8 workers), `race-clean-cpg-24` (of `race-cpg-24-forever`, 5) and `race-clean-cpg-short` (of `race-cpg-short-forever`, 5). The two CPG parents leave the legs unjudged for the first second, so the flag changes what they are judged on; the network's parent already judges from t = 0. A one-generation scratch branch with these flags ran for each of the three (`logs/dry_*.log`), all exit 0. Each one changes only the window, the run length and the workers, plus the step size on the network (0.25 to 0.1) and the legs' start on the CPGs. Champion after that generation, on its 13 validation scenarios at x4: +12.69, +6.94 and +7.22; scores from one generation say nothing about where these runs end up. The network starts from its parent's current champion (generation 2120 at the dry check), not the generation 1032 the probe branched from, and that later champion's rule numbers have not been measured. Their results follow.

**The clean-score runs at 300 generations (31 October, `experiments/results/rules_window/times_300.py`, 12 race courses, rules and lane up to the 3 m line, stiff servo model).** `race-clean-legs`: 3.78 s median, 0 did not finish, both rules kept on 2 of 12, about 1 overlap per run, lane 1.39 m median, over 1.5 m on 3. `race-clean-cpg-short`: 4.20 s, 0 did not finish, clean on 7 of 12, typically no overlap, worst 0.3 cm, lane at most 1.21 m. `race-clean-cpg-24`: 4.32 s, 1 did not finish, clean on 9 of 12, typically no overlap, worst 0.4 cm, lowest body -0.3 cm, over 1.5 m on 2. For comparison `race-ds-legs` on the old score: 3.15 s, clean on 0 of 12, 6 overlaps per run, over 1.5 m on 5. So over longer runs the race-window score does reduce the knocks, which the 80-generation probes could not show, at a cost of about 0.6 s on the network.

**At the stop of 31 October, 22:28 (`experiments/results/rules_window/times_final.py`, same courses and rules).** `race-clean-legs-forever` after 1453 generations: 3.63 s median, slowest 5.06 s, 0 did not finish, both rules kept on 9 of 12, lane 1.33 m median, over 1.5 m on 1, deepest overlap 1.9 cm on its worst course. `race-clean-cpg-short-forever`: 4.17 s, 0 did not finish, clean on 7, lane at most 1.18 m. `race-clean-cpg-24-forever`: 4.32 s, 1 did not finish, clean on 9. All on the assumed stiff servo model, not the real robot. The network run was continued afterwards, to generation 1643 and then six restarts (`-b1` to `-b6`), until 1 November 12:16. It found no new champion: `best.json` still holds generation 1139, so these numbers stand (re-measured 2 November, `experiments/results/weak_servo/own_servo.json`). Restart scores are on other validation courses (section 9.20).

### 9.19 The bridge to the real robot (31 October)

**Why.** Until now no gait could reach the robot: there was no program for its Raspberry Pi. The review of 31 October (`experiments/results/improvement_review_2026-10-31.json`, "real-robot path") called this the biggest risk, because the lab hours may run out before a simulated gait has moved a real leg. So we wrote the path now, without having the robot.

**Everything below ran on the Mac, against fake chips and the simulator. Nothing here has run on the Pi or moved a servo.** A fake chip is a small program written from the chip's datasheet and from the lab library's source code. A test against it shows that the code does what we understood the datasheet to say. It cannot show that we understood it correctly, or that the robot is wired as we think.

**What was built** (`bridge/`, about 5,300 lines; the lab guide is `bridge/README.md`):

| Part | What it does | Where it runs |
|---|---|---|
| Exporter | Writes a stored champion to a small file in `gaits/`: exact numbers, a checksum, where it came from, loud warnings | Mac |
| Gait runtime | Turns time and sensor readings into 12 joint targets, with the same arithmetic as training, without the simulator | Pi |
| Control loop | 50 times a second: read the IMU, run the gait, limit the speed, send the pulses, log a line. The same code runs on the robot, on fake chips and in the dry run | Pi |
| Wiring file | `robot.json`: which servo plug is which joint, its direction, its centre and its limits, and whether a person has checked it. The robot will not walk on an unchecked joint | Pi |
| Chip drivers | The servo chip (PCA9685), the IMU chip (LSM6DS33), the battery reading, the servo potentiometers if they are wired | Pi |
| Stop path | One way to stop, from every exit: signal lines low, one pulse period, chip asleep. If the stop itself fails it says `CUT THE POWER`. A second process stops the chips if a walk is killed or hangs | Pi |
| Lab tools | One per lab step: `check`, `identify`, `imu`, `scale`, `sine`, `stand`, `run`, `stop`, each with a fake-chip mode to practise with | Pi |
| Dry run | Runs a gait file in the simulator at three levels: `exact`, `raw` (through the real sensor arithmetic), `loop` (also through the real loop and the fake chips) | Mac |

**We do not use the lab library's servo path.** We read its source on GitHub (the robot may hold another version: its lid says "FLASHED V.1.2.3"). Each servo update there sends 576 bytes, which takes 13 to 52 ms of a 20 ms tick; ours sends one burst of 50 bytes. Its timed mode stopped every gait the review tried. It reads the IMU as unsigned numbers, so a small negative value looks huge. Its power manager shuts the Pi down below 11.24 V, while every pack photographed so far is 2, 4 or 1 cell. Our driver keeps its pulse settings and never starts that manager. The price is that nothing shuts down on a low battery unless a limit is set.

**What was tested, and how.**

- **The runtime against training.** `exact` runs the training rollout twice: once alone, once with the Pi's runtime beside the training controller. It requires a difference of exactly 0.0 rad over the 1500 control steps of a 30 s rollout, identical motor commands and identical results. The first four gait files pass on `race` and `flat` (below). The two exported later (end of this section) have a saved result in `exact` only. The test can fail: changing one bit of one weight is caught.
- **The sensor path.** `raw` feeds the runtime what the real sensor arithmetic makes of the simulated body's motion (raw counts, mount, tilt filter, heading). `loop` also goes through the control loop and the fake chips. The table below shows nominal `race` plus 6 random courses, 30 s. Nothing failed to finish, and every run agreed by the dry run's own test. A gyroscope axis with the wrong sign makes `loop` fail on those four gaits. An accelerometer x or y with the wrong sign alone does not, because its tilt error stays inside a healthy run's: only the lab tool `imu` checks those two.
- **Fake chips.** 525 tests over `tests/test_bridge*.py` (section 10.1): pulse arithmetic, the stop sequence, the signed IMU decode, missed ticks, a chip that stops answering, a frozen IMU, a real second process taking over when a walk is killed, typing mistakes at each prompt.
- **Can the tests fail?** We broke the code on purpose, one line at a time, in a scratch copy: 28 safety lines, then 43 and 39 more mutations in the two rounds of fixes below. All but one were caught at the end; that one, a removed run cap, shows as a test that hangs. A mutation that no test caught got a new test.
- **Runs on the Pi's Python?** A test imports the Pi's files in a separate process with mujoco, ARIEL, torch and the `hexapod` code blocked, and parses them as Python 3.11. No real 3.11 interpreter was run.
- **Independent reviews.** Two rounds found 25 and 10 problems, none refuted, all fixed (section 10.2). Examples: `lab stop` reported success with no answer from the chip, and depended on a readable wiring file; `imu` checked signs only, so a chip mounted 70° off passed; the stop command did not work from a fresh login.

| Gait file (nominal `race`, 30 s, `exact`) | 3 m | Body gap | Leg gap | Lane | `raw`: time to 3 m against `exact`, median / largest (7 courses) | `loop`: the same |
|---|---|---|---|---|---|---|
| `speed-geared-steer2.json` | 4.14 s | 0.2 cm | −1.8 cm | 2.91 m | −0.02 / 0.38 s | −0.02 / 0.22 s |
| `race-cpg-24.json` | 3.50 s | 0.7 cm | −0.5 cm | 1.35 m | +0.02 / 0.10 s | −0.02 / 0.38 s |
| `race-ds-legs.json` | 3.06 s | 2.5 cm | −1.6 cm | 1.65 m | +0.06 / 0.20 s | +0.06 / 0.12 s |
| `race-legs-soft.json` | 11.70 s | 2.6 cm | −0.4 cm | 1.36 m | +0.18 / 0.48 s | +0.02 / 0.40 s |

Body gap, leg gap and lane here cover the whole 30 s, about 30 m of travel on the three fast gaits, not the 3 m. **No file in `gaits/` is cleared to race:** the four files in this table break the leg rule here. `speed-geared-steer2` is the bring-up gait the review chose, a stiff CPG, and was never trained with steering 2. `race-legs-soft` was trained on the soft motor and is not a candidate. Two more files were exported at 22:53 that evening, after the clean-score runs (section 9.18) were stopped. `race-clean-legs.json` gives 3.48 s with body 3.4 cm, legs +1.8 cm and lane 1.45 m on nominal `race`, no rule flag there. `race-clean-cpg-short.json` gives 4.04 s, body 2.4 cm, legs -0.4 cm, lane 1.28 m. Both are `exact` only, on the assumed stiff motor. No `raw` or `loop` result is saved for them. The weak-servo gaits of section 9.20 are not in `gaits/`.

**Timing, on the Mac only.** One step of the runtime takes 18 to 28 microseconds under training load. By arithmetic, a 12-channel burst takes 4.50 ms at 100 kHz and 1.12 ms at 400 kHz, and an IMU read 1.35 and 0.34 ms. On fake chips that spend this time, the loop stayed inside its 20 ms budget with a few late ticks per run at 100 kHz and none at 400 kHz. The Pi's speed and the real I2C clock are not measured.

**What is untested on hardware.** All of it, and especially:

- Whether a servo goes limp when its signal line is held low and the chip sleeps. The stop relies on it.
- Whether the pulses have the polarity and scale we assume, and whether the servos have power without the lab library's start-up.
- The IMU's mount, range and failure behaviour; whether the potentiometers are wired; the battery reading; the bus clock.
- Whether the Pi really runs Bookworm with Python 3.11 and how its numpy behaves. The USB-stick route was tried only as far as unpacking the archive on the Mac and running the fake-chip tools from it; the two wheels for a Pi without internet are downloaded (`experiments/lab_usb/wheels/`, checksums match PyPI) but untried on a Pi.
- A dead Pi cannot be stopped by software: the chip keeps its last pulses, so a person keeps a hand on a physical power cut.

The full list of 17 items, in order of risk, is section 9 of `bridge/README.md`; the steps for the next lab day are at the top of `LAB_CHECKLIST.md` 7.6. The bridge steps now come before the two height measurements that used to open the day, as the review suggests: they are what most reduces the risk, and the two heights take 5 minutes straight after.

**The conflict about joint angles stays open.** The project's rule that "hobby servos report no joint angle" may not hold on this board, whose chips can read the servo potentiometers. Nobody has seen a reading, so the rule stands until `check` shows one.

### 9.20 A hedge against a weak servo (1-2 November)

**Why.** Our best gaits were trained on the datasheet servo. Replayed untrained on a weaker one (1.0 N m with a gearbox's inertia and friction, `experiments/weak_geared_servo.json`, a guess and not a measurement), they fell apart: 0 and 1 clean courses of 12. Nobody has measured the real servo yet, so we used 12 unattended hours before the Monday lab visit to train for that case.

**What ran.** `experiments/weak_servo_overnight.sh`, 1 Nov 12:16 to 2 Nov 00:17: `weak-cpg-short` for 2 hours, then `weak-legs` for 10, branches of two of the clean-score runs, `race-clean-cpg-short-forever` and `race-clean-legs-forever` (section 9.18), 16 workers. It finished on its own clock; no heat warning, no loss of mains power, no crash.

**Results.** The 12 held-out race courses (seed 2029), 15 s, rules judged up to the 3 m line, on the 1.0 N m + gearbox model (`experiments/results/weak_servo/`). The two parents reproduce the earlier servo test number for number.

| Gait | Median 3 m | Worst | Not finished | Clean | Widest lane |
|---|---|---|---|---|---|
| `race-clean-legs-forever` (parent, not retrained) | 6.22 s | 10.04 s | 2 | 0 | 1.76 m |
| `race-clean-cpg-short-forever` (parent, not retrained) | 5.91 s | 7.36 s | 0 | 1 | 1.27 m |
| `weak-cpg-short-forever` | 5.47 s | 6.28 s | 0 | 9 | 1.13 m |
| `weak-cpg-short-forever-b2` | 5.48 s | 6.42 s | 0 | 10 | 1.05 m |
| `weak-legs-forever-b1` | 5.31 s | 6.36 s | 0 | 6 | 1.52 m |

So training for the weak servo took the clean count from 1 to 9-10 of 12 on the CPG and from 0 to 6 on the network, and made both faster: 5.91 to about 5.5 s, and 6.22 to 5.31 s with no course left unfinished. The CPG is the safer hedge and the network the faster one by about 0.2 s, with fewer clean courses.

**The same gaits on other servo guesses (not retrained).** Median 3 m and clean courses of 12:

| Servo model | `weak-cpg-short-forever-b2` | `weak-legs-forever-b1` | `race-clean-legs-forever` |
|---|---|---|---|
| Datasheet 1.32 N m, no gearbox | 4.76 s, 2 | 3.60 s, 0 | 3.63 s, 9 |
| Gearbox, 1.32 N m | 5.06 s, 12 | 4.09 s, 2 | 4.44 s (1 not finished), 9 |
| Gearbox, 1.2 N m | 5.21 s, 12 | 4.49 s, 1 | 4.76 s (2), 6 |
| Gearbox, 1.0 N m | 5.48 s, 10 | 5.31 s, 6 | 6.22 s (2), 0 |
| Gearbox, 0.8 N m | 6.53 s, 6 | 8.37 s (2), 1 | 11.96 s (5), 0 |
| Gearbox, 1.0 N m, top speed 4.5 rad/s | 6.86 s, 10 | 6.72 s (2), 8 | 10.87 s (4), 0 |
| Gearbox, 1.0 N m, top speed 3.5 rad/s | 9.70 s (2), 9 | 10.39 s (6), 2 | 14.46 s (11), 0 |

What this says:

- **The CPG hedge is the most forgiving gait we have.** It stays clean on 10-12 of 12 from 1.0 to 1.32 N m with a gearbox, and it finishes every course down to 0.8 N m. Without the gearbox its legs come under the 1 cm rule on 10 of 12 courses (2 of 12 clean, closest gap 0.05 cm), so even it is not servo-proof.
- **If the real servo matches the datasheet model with no gearbox losses, `race-clean-legs-forever` stays the best gait:** 3.63 s, clean on 9. At the same 1.32 N m with gearbox losses it takes 4.44 s, misses 1 course and is clean on 9, while the CPG hedge takes 5.06 s and is clean on 12.
- **Top speed matters about as much as torque, and nothing has trained on it.** Randomisation varies torque and gains by 15 % but not top speed; 3.5 rad/s costs every gait seconds. The lab's measurement of speed under load decides which gait is relevant.
- **All of this rests on guessed servo models.** The gearbox's inertia and friction and the 1.0 N m are assumptions. The final gait still has to be trained on the fitted servo after the lab's sine test.

**The restarts confirm the known flaw in `train_forever.py`.** Only the first network restart, `b1`, produced a better gait (1656 generations). The seven after it (just over 6 of the 10 hours) gave nothing better on the 12 courses: `b3` is faster (4.75 s) but clean on none and its worst course takes 10.36 s, and three of them saved a gait that finishes none of the 12 (`b4`, `b7`, `b8`, scores +1.2 to +1.4). Scores across restarts are on different validation courses and cannot pick a winner, so lineages are judged on the held-out courses until the code is fixed (next on the list after the lab visit).

---

## 10. How we made sure the code is right

### 10.1 Automated tests (1318)

An automated test is a small program that runs part of the code and checks the result.

The last complete run, on 2 November, gave 1318 passed, 0 failed and 0 skipped in one `pytest` process (14 min 46 s) with nothing training. The six `test_bridge*` files run against fake chips and the simulator, never against the robot. The run before it, without the bridge, gave 793 passed and 0 failed (21 min 34 s) with three training runs using 14 of the 18 cores. The timing test `test_benchmark_course_rollout_overhead`, which requires the course to cost at most 1.25 times the plane, passed this time; on 30 October it failed under a heavier load (721 passed, 1 failed), and it also failed there on the code from before the race course (3 of 8 tries against 4 of 8), so it reads as load noise, not a regression (`experiments/results/race_zero_shot/bench.txt`). The suite has not been timed on an idle machine.

| Test file | Tests | What it checks (examples) |
|---|---|---|
| `test_evolve.py` | 75 | Evolution beats the starting gait without scraping. Every walk is ≥ 15 s. Same seed gives the same result. Parallel equals serial. Bad settings are refused before any file is written. Stop and resume. Replay and report tools |
| `test_simulation.py` | 110 | The 15 s minimum, determinism, motor directions, 50 Hz control, speed limit, friction, bumpy floor, penalties, failure cases, clearance measurement; the floor outranks the robot on every preset, the course included; the realistic foot switches (ideal by default, bit for bit; delay, threshold, gap, flips, debounce) |
| `test_robot_options.py` | 53 | Motor model, torque–speed limit, gearbox inertia and friction, delay, payload, soft start, steering, measure-from, race clock, tripod encoding, calibration files |
| `test_branching.py` | 37 | Random draws stay in range and repeat with the same seed. Fixed validation set. Shared draws per generation. Branch start, lineage, inherited settings. Refusing to overwrite the parent. The champion check split over the workers returns bit for bit what one worker would |
| `test_controller.py` | 20 | Genome sizes, the tripod start gait, gene decoding, stance/swing timing, NaCPG behaviour |
| `test_morphology.py` | 18 | 12 hinges, 2 per leg, 3 legs per side, mirror symmetry, hinge axis directions, tripod groups, leg lengths |
| `test_stopping.py` | 16 | Stops at awkward moments, then resume reproduces the uninterrupted run (also in a new process, also on the randomised course). Real Ctrl-C and kill exit cleanly; after a hard kill the workers shut themselves down |
| `test_leg_gap.py` | 16 | The leg gap equals a brute-force distance check; the penalty; checking from t = 0; a wider spine keeps legs apart; measuring changes no physics; defaults for new and old runs; replay shows the gap; unflagged blow-ups count as failures |
| `test_neural.py` | 43 | The neural controllers: genome sizes, standing prior, sensor scaling, IMU input changes the output, determinism, start phase, CLI, branching, evolution improves it; the tripod start walks like the CPG prior; a large network resumes exactly in a new process; the shared per-leg network is mirror-symmetric and keeps its old gene layout; the variants without tripod rules (one clock, left/right clock, no clock, leaky commands, foot switches) have no tripod start, give both sides the same timing without the side input, and read their foot switches without touching the physics |
| `test_neat.py` | 35 | NEAT: same inputs as the CMA-ES networks; a minimal network starts standing; the compiled network matches ARIEL's; mutation and crossover keep it feed-forward and take the structure from the fitter parent; no global randomness; species distance, offspring shares, stagnation, target number of species; stop at awkward moments and exact resume (also in a new process); serial equals parallel; settings checked before anything is written; other runs never overwritten |
| `test_ppo.py` | 45 | PPO: per-step rewards add up exactly to the fitness (also with held commands and a fall mid-decision), the default settings reproduce the original PPO number for number, old runs resume unchanged and the original code can still resume them, the tuned settings (held commands, the critic's extra simulator inputs read without moving the robot, separate clipping, KL stop), stop and exact resume, races |
| `test_course.py` | 66 | The course model (sections 4.5 and 4.6): the preset and its checks, saving and loading, the exact floor profile against MuJoCo's own ray cast at 2000 points, 53 floor boxes with the right friction and priority, spawn height and the runway edge, a foot across a border gets both boxes' friction, the carpet step and the ramp are real contact surfaces where the profile says, clearance on the slope, foot switches on every box, the simulation cost (at most 1.25 × the plane), the lane, a scenario's course is written and restored bit for bit, a shuffled order moves the step and the spawn, course fields are ignored on plain floors, foot pads reach every section, the race clock is horizontal on the ramp. The real course: the presets, the ramp tied to the grass under every order, a flat top, the bump geometry and the one mat body (moved, restored bit for bit, friction folded in), the floor profile against MuJoCo's ray cast, clearance to the plane through the bump tops, foot switches on the bumps, the softness table against the probe, the simulation cost (at most 5 × the plane). The race preset: the start line inside the mat with the whole robot on it, the mat under every shift, nothing moved at offset 0 (14 arrays of the compiled model against the code before the change), the section heights against MuJoCo's ray cast, no course starting on the ramp |
| `test_course_evolve.py` | 178 | Course randomisation: the course draws follow the old ones and only when switched on, the ramps are placed systematically, settings are checked and round-trip through `config.json`, the validation set size, a course run repeats exactly and survives a stop, the result keys on course and flat, settings refused before anything is written (every bad flag), the course is recorded in `config.json`, a branch inherits it, calibration reaches the sections, replay and report accept a scenario (replay prints the lane, report keeps its table), the recipe's validation set holds 3 ramps, the fixed random course, one held-out course job, a champion outside `RUNS` is refused. The real course: per-surface bands draw the same numbers as one band, the mat's and the tied ramp's draws, every new flag refused when wrong, the settings recorded in `config.json` and `best.json`, branches inheriting them, the held-out `lab` block, replay and report rows on `lab`, the switch draws. The race preset: older draws unchanged to the byte, the mat kept first with exactly 6 and 6 orders of 12, the height band drawn last, bands following their surface by name on a branch and on a random course, stored scenarios refused on another course, the held-out `race` block. The documents: the README, sections 9.15 and 9.16 (the lab runs' generation 0 against `history.csv`), `experiments/lab_runs.sh`, the checklist (the two heights first) and the calibration note agree with the code and the logs |
| `test_rules_window.py` | 71 | The rules window (section 9.18): with the setting off stored champions replay bit for bit and records keep their keys; window arithmetic on a scripted rollout (a breach before the line counts, one after does not, never reaching the line uses the whole rollout, the first judged body state is at the stated time); the leg rule follows its setting; a robot that keeps walking beats one that falls at every strength and breach; exact resume, also in a new process; a branch inherits, sets, changes or drops it, and a window without `--legs-from-start` says so; bad settings refused before any file is written; replay, report and both held-out tables say which window they show |
| `test_bridge.py` | 82 | The bridge (section 9.19), the gait file: local tables equal the training code, one changed number is caught, bad files refused, the export, the exact dry run at 0.0 rad, raw and loop judged; the Pi's files import without the simulator and parse as Python 3.11 |
| `test_bridge_hw.py` | 124 | Fake chips: the pulse formula, the wiring file and every refusal in it, the one-burst write, the stop sequence and what it reports when a board does not answer, the signed IMU decode and its read-back registers, potentiometers, the expander left unwritten by default |
| `test_bridge_imu.py` | 64 | Every input the gaits read has the simulator's sign and size on simulated poses, turned mounts, the rest average, the tilt filter and heading, the specific force at +1 g up, a flipped gyro z seen in simulation |
| `test_bridge_lab.py` | 138 | The lab tools under scripted answers: each prompt and typing mistake, what refuses to move, `imu` failing on each wrong sign and a bad mount, the sine table, exit codes, `stop.py` from another folder |
| `test_bridge_loop.py` | 91 | The control loop on a fake clock: ticks without drift, late and missed ticks, the run cap, hold and go, tilt stop, dead bus, frozen or half-failing IMU, the guard as a real second process, the CSV log |
| `test_bridge_plant.py` | 26 | The loop and fake chips driven by the simulator: the bring-up CPG walks the race close to the dry run, any consistent signs, trims and mount give the same walk, wrong ones show, the filter against the true values |
| `test_compat_guards.py` | 10 | Old runs are untouched: the random draws of `fast-l-robust`'s validation set and a 50-draw fixture captured before the change are reproduced number for number, old `config.json` files load unchanged and save back the same keys, the stored champions of `fast-l-robust` and `fast-k45t1s1` replay bit for bit, a scenario saved before the course fields still loads, the held-out rows of seed 2026 are unchanged, the validation records of `course-fl` and `course-legs` replay bit for bit, the generic `course` preset is still the literal it was |

### 10.2 Independent reviews

After each major step, separate AI reviewer agents read the code and had to **reproduce** a suspected problem before it counted; verifier agents then confirmed or rejected each finding. (Round details are from the session records.)

| Round | Date | Scope | Outcome |
|---|---|---|---|
| R1 | 30 Sep | Physics, evolution, controller, requirements | 22 findings, 20 confirmed (2 major), all fixed |
| R2 | 30 Sep | Check of the R1 fixes | 18 of 20 fully fixed, 2 partly; 7 new issues (1 major), fixed |
| R3 | 30 Sep | Check of the R2 fixes | 9 minor issues, all fixed |
| R4 | 30 Sep | Forever mode, restarts, resume | 16 confirmed findings (13 distinct problems), fixed |
| Analysis | 1 Oct | Results (5 analysts + skeptics) | Nothing refuted (section 8.6) |
| R5 | 1 Oct | Calibration, randomisation, branching, steering, tripod, race clock | 23 findings, 21 confirmed (3 major), all fixed with new tests |
| R6 | 13 Oct | Leg rule, replay/report, experiment scripts | Geometry verified on 2,100 random poses; 11 minor issues confirmed (reporting, script robustness, wording), all fixed |
| Check | 13 Oct | Is the fast gait genuine, and comparable with stock ARIEL? (3 investigators + judge) | Genuine; fair comparison is ARIEL's default floor; rule gaps found and fixed (section 9.10) |
| R7 | 13 Oct | Neural controller and the CPG-vs-network race | 7 issues confirmed; the sensors were scaled about 50× too small (fixed before the race, first attempt discarded); start phase, script robustness and caveats fixed or documented |
| Diagnosis | 13 Oct | Are the ~1 m/s stiff-motor gaits real? (4 investigators + judge) | Real for the model, not a simulator trick; about 25% from a missing gearbox, which was then added (section 9.9) |
| R8 | 14 Oct | The networks without tripod rules, the foot switches, the experiment script (4 reviewers, a skeptic per finding) | No code bug; 12 minor issues confirmed and acted on: a half-cycle rung and a slow-command rung added so each step removes one rule, a sim-only "landing" signal hidden from the foot switches, a flicker measure, longer runs for the rungs too, safer copying and stopping in the script, caveats written down |
| R9 | 15 Oct | Tuned PPO (`--tuned`): PPO maths, old-run compatibility, match with the diagnosis probe, simulation integrity (4 reviewers, skeptics per finding) | No bug in the algorithm or the physics; the old PPO runs resume bit for bit as before (checked on copies). 2 minor issues confirmed and fixed: the original code could not resume a run the new code had continued, and the docstring presented a one-seed probe result as established |
| Bridge | 31 Oct | The bridge to the real robot: exactness, sensors, drivers, stop path, lab tools (section 9.19; two rounds, fakes and simulator only) | 25, then 10 findings, none refuted, all fixed with new tests |

**The most important bugs found and fixed:**
- **Motor directions were wrong for tilted hips**: the knee "lift" pushed the foot down.
- **Left and right legs were not true mirror images** at angled hinges: with `knee45`, every step had a built-in turn. That run was redone.
- **Floor friction had no effect** (fixed with floor priority); grippy feet also silently removed the carpet's resistance to twisting.
- **Simulation blow-ups looked like normal walks**: now detected from MuJoCo's warnings and scored as failures.
- **The bumpy floor was too small**: robots walked off the edge and the fall counted as distance. It is now 40 m, with a walk-length cap.
- **Resume was not exact in a new process** (pycma's internal filing). Fixed, with a test that fails if the fix is removed.
- **Stopping problems:** a double Ctrl-C hung the run; a stop at the wrong moment left a checkpoint that could not be resumed; worker processes were left running after a kill.
- **Calibrated motors turned 5 times too fast**: fixed with the torque–speed motor model.
- **Measure-from fought steering**, because it re-aimed the course: now only the start point moves.
- **Delays were rounded to 20 ms**: now accurate to 2 ms.
- **Branching from a generation picked the luckiest score**: it now re-checks the top 8 on the validation set.
- **Legs could hit each other with no penalty**: the old champions' legs touched in up to a third of control ticks. Now penalised (section 6.4).
- **A fast robot that walked off the 40 m bumpy floor after finishing lost its 3 m time**: now kept.

### 10.3 Reproducibility evidence

- **Same seed, same result:** `my-run` and `flat-short` produced bit-for-bit the same champion, and `marathon`'s first 100 generations are identical to `multi-short`.
- **Saved champions re-score exactly:** re-simulating them gives the numbers stored in `best.json` (for example `marathon` 2.785 / 2.379 / 2.429 m). The one exception is `marathon-robust`, which re-scores 2.345 instead of 2.343 after the delay-timing fix.
- **Every random choice comes from the seed:** CMA-ES, the training draws, the restart start points and the validation draws.
- **Stop and resume** reproduce an uninterrupted run (tested).
- **The held-out test** (`experiments/heldout.py`) gave exactly the same numbers on 1, 7 and 13 October.
- **Three seeds** confirm the new body's advantage (section 9.9).

### 10.4 Who did what

The code, the measurements and the reviews were produced in working sessions with an AI coding assistant (Claude Code), with separate AI agents as reviewers and analysts. Worth saying openly whenever the work is presented.

| Who | What |
|---|---|
| The project owner ("the user" elsewhere in this document) | The requirements (ARIEL, evolutionary computing, 15 s tests, "the head must not scrape", "run until I stop it", "legs must not stumble", "beat 13 s"); ran `my-run`; started, resumed and paused `marathon`; supplied the team's slides and brainstorming document |
| Luca | The body idea and the tripod-gait plan |
| Emre (brainstorming document) | A highly realistic simulation (starting from ARIEL's Olympic Arena), training with small random variations (citing Peng et al.), the concern that randomisation keeps weak offspring alive, and using it only in later stages |
| Brainstorming document, "Human Assisted Evolution" | Checkpoints and branching from them |
| Team slides | The measure → simulate → evolve & branch → build & tune plan, steering, the 5 to 8 parameter goal |
| AI assistant | All code; the choices of the 2 cm margin, the 1 cm leg gap, the friction guesses, the stiff and geared motor values and steering gain 2; the switch from NA-CPG to our oscillator; all other runs, the analyses and the reviews |

---

## 11. What we learned, and limitations

### 11.1 Key findings

1. **Evolution works well here.** CMA-ES turned a gait that walks 0.26 m in 15 s into one that walks about 2.3 m, within 100 generations and about half a minute of compute.
2. **The simulated motor dominates everything.** Gaits exploit the soft, laggy ARIEL servo by commanding huge swings. Under a stiff, torque-limited servo, `marathon` almost stops (18.6 → 1.1 cm/s).
3. **One brick after the knee is the minimum leg.** Long lower legs are clearly bad. A longer upper leg *might* help on flat floors, but this is not established (4-seed check, p ≈ 0.14).
4. **Symmetry and a simple brain win on a small budget.** The 19-gene symmetric oscillator beat both 37 free genes and ARIEL's NaCPG within 100 generations (one seed each; NaCPG only 60 generations).
5. **Training on the race floors helps on the bump layout it trained on** (3.5 s faster there), but not on new bump layouts.
6. **Long searches gave the CPG little extra.** In `marathon` (1 October), 68 times the evaluations gave +3.4% fitness, and nothing improved after the first hour. Networks differ: `race-clean-legs` went from clean on 2 of 12 courses at 300 generations to 9 of 12 at 1453 (section 9.18).
7. **Evolution sits exactly on the rules.** The body hovers just above 2 cm, so almost any change in conditions makes it scrape.
8. **Drift comes from the stand-up, and steering fixes it** (about 32 to 36 cm → 1 to 2 cm over 30 s on the flat floors, for 0.04 to 0.16 s; on rugged carpet 11 → 7 cm for 0.6 s).
9. **Random training buys some robustness at a small speed cost.** `marathon-robust` scrapes in fewer unseen conditions (23 vs 32 of 36) for about 1 s more over 3 m. The tilted-knee body did even better on clearance (13 of 36), which is worth following up.
10. **In simulation, slippery is fast.** Linoleum gives the best times, and the grippy-feet gait was slower.
11. **Legs knocking together was hidden, not absent.** The old champions' legs touched in up to a third of control ticks; a 1 cm leg rule fixes it at little cost (about 6% for the default body).
12. **The body matters a lot, once the legs have room.** 45° knee + longer thigh + one extra spine brick is about 30% better than any other body, in all three seeds, and it wins with every motor model.
13. **The motor model decides the absolute speed.** On ARIEL's soft motor with our own 5.82 rad/s command limit the best gait does about 0.37 m/s; with that limit off about 0.57 m/s (section 9.17). With a stiff datasheet-like motor it does about 1 m/s. Both are real for their model; the real robot's speed depends on its servo's speed under load.
14. **Gaits do not transfer between motor models; bodies do.** Evolve the final gait under the measured motor.
15. **The 45° knee is the key to speed**, and longer thighs and more spine bricks add more; the 1.5 m lane caps the body at 2 thigh bricks (24 bricks in total).
16. **Hardening with random conditions pays off on the right body.** `fast-l-robust` keeps its legs apart in every unseen condition and scrapes in only 3 of 36, for about 0.8 s.
17. **Check claims before making them.** The fair comparison with a stock-ARIEL group is ARIEL's default floor (on 13 October, 11.3 s against their 13 s; since then 9.0 s on flat with our command limit on and 5.78 s with it off; another team's reported 5.8 s was on linoleum as the user recalls, where ours is 5.36 s, section 9.17), not our faster linoleum time, and the timing method can change the result by seconds.
18. **On a small budget the CPG beat a neural network; with a bigger one they were equal on ARIEL's floor (14 October).** At 300 generations the best network was clearly slower; one small network shared by all six legs, given 800 generations, matched the CPG (12.5–12.9 s against 11.9–12.9 s over 3 m on ARIEL's floor), at about three times the compute. The CPG had stopped improving; the networks had not. On the real course model, on the assumed datasheet servo, the network is now ahead on `race`: 3.63 s against 4.17 s for `race-clean-cpg-short-forever` (section 9.18). With a gearbox, `race-clean-cpg-24-forever`, the only one of the three trained on it, takes 4.32 s, the network 4.44 s and `race-clean-cpg-short-forever` 4.97 s (sections 9.18, 9.20). The CPG is still the safer gait on the weak servo guess (section 9.20).
19. **Built-in leg timing is the network's most useful prior knowledge; starting from a walking gait is not needed.** Without the timing the network walks much worse at 300 generations. Given only the left/right half cycle, it learns the rest of the timing in 800 generations (2.1–3.0 → 3.6–3.7); with no timing built in, only foot switches did that (finding 20). The networks with no timing and no foot switches were not run beyond 300 generations.
20. **Feeling the ground can replace a clock.** Without a clock, no rhythm appeared from standing still, even with slow commands; with simulated foot switches, a network learned a ripple gait and then a 13.3 s gait by itself.
21. **Our own speed limit was hiding the fast gaits.** The 33 cm/s wall was the 5.82 rad/s command limit we added. Without it the same motor does 3 m in 5.36 s on linoleum, but those gaits do not transfer to a real servo (section 9.17).
22. **Judging the rules up to 3 m works over long runs.** An 80-generation probe showed nothing clear; after 1453 generations `race-clean-legs-forever` is clean on 9 of 12 at 3.63 s (section 9.18).
23. **Which gait is best depends on the servo.** Training for a weak guess took the clean count from 0-1 to 6-10 of 12. Top speed matters about as much as torque, and no run has trained on it (section 9.20).

### 11.2 Limitations

| Limitation | What it means |
|---|---|
| **Simulation only** | No result has been tested on a real robot |
| **Assumed servo models** | All speeds depend on the servo model, and none is measured. Most older runs use ARIEL's soft servo (kp = kv = 1) with our own 5.82 rad/s command limit (section 9.17). The best current gaits use the datasheet servo or a weak geared guess (sections 9.18, 9.20). This is the biggest sim-to-real gap |
| **Guessed friction** (`cardboard` 0.35, `turf` 0.40, `bumpmat` 0.70 from the literature; linoleum 0.4, carpet 0.9) | Not measured on the lab floors; the tilt tests come next |
| **Masses from ARIEL** | The hinge mass may be counted twice; the real robot has not been weighed |
| **Few seeds per setting** | Most settings ran one seed. The body grid has three (section 9.9), and the rule-strength probe two at x4 and x8 (section 9.18). Small differences may be luck |
| **One bump layout in most training** | Runs without randomisation trained on a single bumpy floor |
| **Perfect gyroscope** | Real sensors have noise and bias, which would add drift |
| **Thin clearance margin** | Most gaits trained before 31 October dip under 2 cm in many unseen conditions. The clean-score and weak-servo gaits keep both rules up to the 3 m line on 6 to 10 of the 12 held-out race courses, on their own servo model (sections 9.18, 9.20). After 3 m the rules are not judged |
| **±90° command clip** | Evolved gaits push against it. The bridge clips the same way (`bridge/gait.py`). Soft-motor gaits rely on the motor doing only part of the command; a real servo would follow all of it (section 9.17) |
| **Start pose** | The real robot starts standing on the mat (user, 30 October), and the pose is ours to choose. The simulated robot starts with all joints at zero, belly just above the floor, and rises in its first second. A real standing pose is not modelled |
| **Rugged floor** | Smooth 3 cm bumps. The real course has no such floor: its only bumps are the mat's, at most 1.2 cm above the floor, and they are modelled separately. So this floor only serves old runs and the comparison tables |
| **Course geometry partly guessed** | Known: three 1 m sections, the surfaces, the 10° ramp in the grass, the bump sizes. Assumed in `lab` and `race` until measured: the heights of grass and cardboard, the ramp's runs, place and foot edge, the bump spacing and grooves. On `lab` the section order is shuffled and the standing start on the mat is not modelled; `race` models that start (section 9.16) and still draws the order after the mat. The lane walls are not modelled either (the lane the robot needs is reported instead) |
| **Grass is a rigid sheet** | An 8 mm rigid plane (assumption) with no pile drag or sink. Softness alone stalled nothing in the probe, but a firm top 2–6 mm higher stalls some gaits (section 4.6) |
| **Mat softness is a band on a probe's scale** | Not a measured squeeze, and a step's real load differs from the probe's |
| **Some analysis files not kept** | The 4-seed check, the stiff-servo re-evolution and some early numbers came from temporary files; only their reported results remain |
| **Robot-side code never run on a robot** | The bridge exists (`bridge/`, section 9.19). It has only run on the Mac, against fake chips and the simulator. Nothing has run on the Pi or moved a servo |
| **"CPGs are outdated" remark** | No race controller is chosen yet. On the assumed datasheet servo the network `race-clean-legs-forever` is the best gait (3.63 s median, clean on 9 of 12 held-out race courses, section 9.18). On the weak servo guess the CPG `weak-cpg-short-forever-b2` is the safer gait (section 9.20). The measured servo decides |
| **Ideal foot switches** | The foot-switch result assumes a perfect switch (any touch counts, no noise or delay) at the foot brick's lower front corner, where the foot lands; the robot has no foot switches yet, and one must be fixed mechanically, since nothing can be glued to a foot (section 4.6). The realistic switch exists in the code (`Scenario.switch_*`, `Randomization.switches`) with no bands until the sensor is chosen |
| **Servo speed under load unknown** | Sets the real robot's speed; the stiff and geared motor values are assumptions |
| **Bumpy floor only 40 m** | The fastest stiff-motor gaits walk off its end in 30 s races (after finishing 3 m) |
| **45° knee mount** | Exists (user, 29 October); that the right legs' −45° is built as simulated is still to be seen on an assembled leg |

---

## 12. Next steps

1. **Run the on-robot controller on the robot:** the code exists (`bridge/`, section 9.19) but has only run against fake chips. The steps are at the top of `LAB_CHECKLIST.md` 7.6, the guide is `bridge/README.md`. Start with a stiff CPG; a network follows once a CPG has walked.
2. **Check the bodies as built:** the network gaits use 2 thigh and 2 spine bricks, and the short CPG gaits use no thigh brick and 1 spine brick. Choosing the gait also chooses the body. the 45° knee mount, the bricks and the IMU are confirmed (section 4.6). What is left is to see on an assembled leg that the right legs' −45° (or 135°) is built as simulated, and to ask how many servos a robot carries (12 assumed). Re-check the design is physically sound (slides' next steps).
3. **Measure the real servo** next. The bridge's `sine` step gives gain and lag on one leg, and test D of `LAB_CHECKLIST.md` gives its **speed under load** (0.49 N m, then 0.98 N m if the servo manages, on the race battery), plus stall torque, step response (for the gearbox inertia) and back-drive friction. Then floor friction (tilt a floor sample under a block of module plastic; friction = tan(angle)), masses and payload, and delay. Fill in the calibration file.
4. **Fix `train_forever.py`:** it compares scores across restarts that use different validation courses, so `best.json` can replace a cleaner gait. Until then judge a lineage on the held-out race courses (section 9.20).
5. **Choose the race gait once the servo is measured:** `race-clean-legs-forever` if it matches the datasheet model with no gearbox losses, a `weak-*` gait if it is weaker or loses power in its gearbox. No weak gait is in `gaits/` yet.
6. **Evolve the final gait under the measured motor.** Training so far used guessed servos: `race-clean-legs` and `race-clean-cpg-short` on the datasheet servo, `race-clean-cpg-24` on the datasheet servo plus a gearbox, `weak-*` on 1.0 N m plus a gearbox (sections 9.18, 9.20). Once the sine test gives a fitted servo, branch the nearest of these onto it on `race` (`--calibration`, `--rules-until 3 --rules-penalty 4 --legs-from-start`). Then judge it on the held-out race courses, with the lane it needs.
7. **Train with varied top speed:** no run randomises it, and it costs every gait seconds (section 9.20).
8. **Raise the safety margins** if the real robot needs it, for example `--min-clearance 0.03` and `--min-leg-gap 0.02`.
9. **Ask the other teams how they timed their results:** the 13 s and, since 31 October, the 5.8 s, on linoleum as the user recalls (section 9.17). Ask whether they use ARIEL's stock `Controller`, which filters commands at 10 Hz, and also: which floor (ARIEL's default?), from when (standing still or after a warm-up), what point (centre or whole robot), how often (ARIEL's once-a-second tracker?), and which time step. Better still, swap champions and run both in one shared script.
10. **Optionally put the 1.5 m lane into the simulation as a rule**, so future runs are penalised for leaving it.
11. **Not built yet** from the slides: the spine hinge and gripping feet.
12. **Tell the supervisor about the CPG-versus-network test** (section 9.12) and its later result on the race course (section 9.18), since the "CPGs are outdated" remark applies to us.
13. **Build, test on the three surfaces, re-calibrate and fine-tune** (slides step 04). The 7-gene tripod encoding is meant for hand-tuning, but it has not been tried in a run yet.
14. **Foot switches** are the sensor that let a clockless network walk, and the user intends to build them (section 4.6). One must be fixed mechanically at the lower front corner of each foot brick, where the foot lands; nothing can be glued to a foot. Before relying on them, harden that network on the 24-brick body with a realistic switch (`Scenario.switch_*`, `Randomization.switches`: force threshold, debounce, delay; bands once the sensor is chosen): `lab-contact` was trained with ideal switches and is stopped; zero-shot on `race` on 30 October it finished none of 12 (section 9.16). Longer runs have been done (`cvn-contact-diag-seed1-forever`, 4450 generations), so more generations alone is not the next step.

Nothing is training (2 November). Every run is stopped and saved; the last, `weak-legs`, ended on 2 November at 00:17. `runs/marathon` is an old stored reference from 1 October, and there is no reason to resume it.

---

## 13. Glossary

| Term | Meaning |
|---|---|
| **ARIEL** | The modular-robot framework we use: robot parts, simulated worlds, and an evolution engine with a database |
| **MuJoCo** | The physics simulator that computes how the robot moves |
| **Module** | One ARIEL part: core, brick or hinge |
| **Core** | The central 20 cm block of the robot |
| **Spine** | The two bricks in front of and behind the core that carry the front and rear legs |
| **Hinge / servo** | A motorised joint that turns to a commanded angle |
| **kp, kv** | Servo settings: how hard it pulls to the target (kp) and how much it resists speed (kv) |
| **Torque** | Turning force (N·m) |
| **Radian (rad)** | Angle unit: 1 rad ≈ 57°, π rad = 180° |
| **Hz** | Per second; for the gait, step cycles per second |
| **Physics tick / control tick** | The 2 ms simulation step / the 20 ms controller update |
| **Friction (μ)** | How much surfaces resist sliding; low = slippery |
| **Height map (heightfield)** | A floor described by a grid of heights, used for the bumpy floor |
| **Perlin noise** | A method to make smooth, natural-looking random bumps |
| **Rollout** | One simulated walk of one gait on one floor |
| **Gait** | A walking pattern |
| **Step cycle, stance, swing** | One full repeat of a leg's movement / foot on the ground pushing / foot in the air moving forward |
| **Duty factor** | Fraction of each step cycle a foot is meant to be on the ground |
| **Tripod gait** | Legs move in two groups of three; one group stands while the other swings |
| **Staggered tripod** | A tripod gait where the legs of a group touch down one after another |
| **CPG / oscillator** | Central pattern generator: a rhythm generator; here, one clock per leg that drives the hip and knee |
| **Open loop** | The controller ignores sensors (except optional steering) |
| **NaCPG** | ARIEL's network-of-oscillators controller; an option in our code |
| **Genome / gene** | The list of numbers describing one gait / one number in that list |
| **Encoding** | How the genes map to the legs (bilateral 19, none 37, tripod 7) |
| **Prior** | The hand-made tripod gait that evolution starts from |
| **Fitness** | The score: forward distance minus penalties for drift, turning, a low body and legs too close |
| **Lateral drift / yaw** | Ending up to the side of the straight line / ending turned away from the start direction |
| **Clearance** | Gap between the body and the floor; should be at least 2 cm |
| **Population / generation** | Gaits tested together / one round of testing and updating |
| **Evaluation** | Scoring one genome (may involve several rollouts) |
| **Worker** | One simulation process on one processor core |
| **CMA-ES** | Covariance Matrix Adaptation Evolution Strategy: a "cloud" of candidates that moves, stretches and resizes towards better gaits |
| **Sigma (step size)** | The size of the CMA-ES cloud |
| **Converged** | The cloud has shrunk so much that new samples barely differ |
| **Local optimum** | A good solution that is not the best one, where a search can get stuck |
| **IPOP restart** | Start the search again from a random point with a doubled population when progress stalls |
| **Seed** | Number that fixes all random choices so a run can be repeated exactly |
| **Checkpoint / resume** | Saved state after each generation / continuing exactly from it |
| **Champion** | The gait a run hands back as its best |
| **Validation set** | A fixed list of test conditions used to judge champions fairly |
| **Held-out test** | Testing in conditions never used in training or validation |
| **Domain randomisation** | Training under randomly varied conditions for robustness |
| **Common random numbers** | All gaits in one generation face the same random conditions |
| **Branch** | A new run that starts from an existing run's best gait |
| **Calibration** | Measured real-robot values that replace the simulator's guesses |
| **Sim-to-real gap** | Differences between simulation and reality that can break a gait |
| **Overfitting** | Being tuned so closely to one setting that it fails in others |
| **± (spread)** | The standard deviation: how much results vary between seeds |
| **p-value** | The chance of seeing a difference this big by luck alone; under 0.05 is the usual bar for "significant" |
| **Rank correlation** | How well two measures put things in the same order (1 = exactly the same order) |
| **DNF** | Did not finish: the robot did not reach 3 m within the rollout (30 s in most race tables, 15 s in sections 9.17, 9.18 and 9.20) |
| **Leg gap** | The smallest distance between two legs on the same side; should be at least 1 cm |
| **Gearbox inertia (armature) / gear friction** | What a real servo's gearbox adds to a joint: the motor's spinning inertia multiplied by the gear ratio squared, and friction in the gears. ARIEL's hinge has neither |
| **Lever** | Here, the horizontal distance from the hip axis to the foot; body speed ≈ hip speed × lever |
| **IMU** | Inertial measurement unit: accelerometer (tilt) and gyroscope (turning rate) in one sensor |
| **Neural network controller** | A controller whose joint targets come from a small network of weighted sums and squashing functions reading sensors; its weights are the genes |
| **Shared per-leg network** | One small network that every leg runs a copy of, each from its own view (its row, its neighbours, the IMU mirrored to its side): far fewer numbers to evolve than one network for the whole robot |
| **Tripod rules** | Knowledge built into a controller: the clocks shifted so the legs move as two tripods, and a start from the tripod gait. The CPG has them by construction |
| **Diagonal CMA-ES (sep-CMA-ES)** | A CMA-ES variant that learns one step size per number instead of the full shape of the search cloud; meant for searches with hundreds of numbers |
| **Foot switch** | A sensor that reports whether a foot touches the floor; simulated here as a what-if, the robot has none yet |
| **Bridge** | The code in `bridge/` that takes a stored gait to the robot's Raspberry Pi and drives its servos (section 9.19) |
| **Fake chip** | A small program that behaves like a hardware chip as its datasheet describes it, so code can be tested with no robot. A pass says the code matches our reading of the datasheet, not that it works on the robot |
| **Hardening** | A short branch trained under random conditions (`--randomize`) so a gait keeps its rules when conditions change |

---

## 14. Appendix: how to reproduce

Run these from the project folder (`Research Robotics`). Python 3.12 and `uv` are needed. The project is not installed as a package, so always use `python -m hexapod.<tool>`.

**Warning:** re-using an existing run name requires `--overwrite`, which **deletes** that run's results. Every `hexapod.evolve` command below that starts a run uses a new name, so the stored runs stay safe. The experiment scripts skip or continue their finished runs instead of replacing them.

```bash
# Run all automated tests (1318; last run 1318 passed, about 15 minutes in one process with nothing training)
uv run pytest -q

# The bridge (section 9.19; simulator and fake chips only, no robot needed)
uv run python -m bridge.export runs/<run> -o gaits/<name>.json
uv run python -m bridge.dryrun gaits/race-cpg-24.json --terrain race flat
uv run python -m bridge.lab run gaits/race-cpg-24.json --fake --cap 3   # it asks you to type MOVE, then GO

# Baseline: default body, flat floor, 100 generations
uv run python -m hexapod.evolve --name flat-short-repeat --terrains flat

# Body variants (example: longer upper leg)
uv run python -m hexapod.evolve --name long-thigh-repeat --terrains flat --morphology long_thigh

# No symmetry / NaCPG brain / grippy feet
uv run python -m hexapod.evolve --name free-repeat --terrains flat --symmetry none
uv run python -m hexapod.evolve --name nacpg-repeat --terrains flat --controller nacpg --generations 60
uv run python -m hexapod.evolve --name grippy-repeat --terrains linoleum --foot-friction-scale 2

# The three early floors (guesses from before the real course was known; the race has no rugged carpet)
uv run python -m hexapod.evolve --name multi-repeat --terrains linoleum carpet rugged_carpet

# Random friction only (--terrains with nothing after it = no fixed floors)
uv run python -m hexapod.evolve --name randfric-repeat --terrains --randomize-friction 0.3 1.2

# Open-ended run with restarts (stop with Ctrl-C), and resume it later
uv run python -m hexapod.evolve --name marathon-repeat --terrains linoleum carpet rugged_carpet --forever
uv run python -m hexapod.evolve --resume runs/marathon-repeat

# Robust branch: random conditions + gyroscope steering, 80 generations, no restarts
uv run python -m hexapod.evolve --branch-from runs/marathon --name robust-repeat --randomize --steering --stall-generations 0 --generations 80

# Race replay (30 s, time to 3 m) of a champion on the six default floors (the four old floors, `course`, `lab`; `--terrains race` for the race course)
uv run python -m hexapod.replay runs/marathon --race

# Comparison tables of all runs (distance in 15 s, and race times)
uv run python -m hexapod.report
uv run python -m hexapod.report --race

# Held-out robustness test of the main champions (a few minutes)
uv run python experiments/heldout.py
# The course model, zero-shot (section 9.14; under a minute)
uv run python experiments/heldout.py course

# Harden on the generic course of 29 October (a placeholder, not the real course; sections 4.5, 9.14), then time every run on every floor
uv run python -m hexapod.evolve --name course-fl-repeat --branch-from runs/fast-l-robust --terrains course --randomize-course --randomize-samples 4 --validation-samples 12 --ramp-angle 8 12 --ramp-probability 1 --generations 1000 --workers 8
uv run python -m hexapod.report --race --terrains flat linoleum carpet rugged_carpet course
# One of its validation courses, and the same fixed random course for every champion
uv run python -m hexapod.replay runs/course-fl --terrains course --scenario 3 --race
uv run python -m hexapod.report --race --terrains flat course --random-course 3

# The real course model (section 9.15: the five champions zero-shot; since 30 October also the four lab runs)
uv run python experiments/heldout.py lab
uv run python experiments/heldout.py race   # the race course: the robot starts on the mat (seed 2029); tests the LAB_RUNS champions only
uv run python -m hexapod.report runs/fast-l-robust runs/race24-cpg runs/race24-legs-forever runs/course-fl runs/course-legs --race --terrains flat linoleum carpet rugged_carpet course lab
uv run python -m hexapod.report runs/fast-l-robust runs/race24-cpg runs/race24-legs-forever runs/course-fl runs/course-legs --race --terrains cardboard turf bumpmat
uv run pytest -q tests/test_course.py -k "benchmark or T61" -s   # rollout cost of the course and of the real course

# Train on the real course (section 9.15; four runs, 4 workers each; stopped and saved, and running this continues them; running it while they run starts duplicates)
bash experiments/lab_runs.sh
pkill -TERM -f experiments/train_forever.py   # stop them; each saves first; run the script again to continue

# Branch a lab run onto the race preset (section 9.16; this made `race-legs` on 30 October; a new name repeats it)
uv run python -m hexapod.evolve --name race-legs-repeat --branch-from runs/lab-legs-forever --terrains race --course-keep-first --section-height-of turf 0.006 0.014 --generations 300 --workers 4

# Stiff-servo and clean-score runs on race (section 9.18; stopped and saved; running a script continues its runs, and running it while they run starts duplicates)
bash experiments/race_datasheet_run.sh
bash experiments/race_stiff_cpg_runs.sh
bash experiments/race_clean_runs.sh
uv run python experiments/results/rules_window/times_final.py

# Weak-servo hedge (section 9.20; 12 h unattended, stops itself; the first line continues the stored weak-* runs and can change their best.json; the second line times the gaits in about a minute and overwrites its result files)
bash experiments/weak_servo_overnight.sh
uv run python experiments/results/weak_servo/times.py

# Without our speed limit (section 9.17): experiments/noslew_runs.sh records how sprint-, hard- and fresh-noslew were made. legs-noslew-2, the parent of sprint- and hard-noslew, is in experiments/results/default_motor_hunt/plan.md. The script refuses while those runs exist, and the refusals go only to experiments/results/*-noslew.log

# Leg spacing x motor model grid (13 October; about 2 hours for all of it)
uv run python experiments/spacing_speed.py
uv run python experiments/spacing_speed.py --seeds 42 1 2 --servos ariel --bodies knee45-spine1 thigh1-spine1 knee45-thigh1-spine1
uv run python experiments/spacing_speed.py --summary --seeds 42 1 2   # tables only

# The fast champion: refine the best seed, then race it with steering
uv run python -m hexapod.evolve --branch-from runs/speed-ariel-knee45-thigh1-spine1-seed1 --name fast-repeat --generations 150
uv run python -m hexapod.replay runs/fast-k45t1s1 --race --terrains linoleum carpet rugged_carpet

# Bigger bodies (13 October evening) and the chosen champion fast-l-robust
uv run python experiments/spacing_speed.py --seeds 42 1 --servos ariel --bodies knee45-thigh2-spine2 knee45-thigh3-spine3
uv run python -m hexapod.evolve --branch-from runs/speed-ariel-knee45-thigh2-spine2-seed1 --name fast-l-repeat --steering --legs-from-start --terrains linoleum carpet rugged_carpet flat --generations 150
uv run python -m hexapod.evolve --branch-from runs/fast-l-repeat --name fast-l-robust-repeat --randomize --generations 80
uv run python -m hexapod.replay runs/fast-l-robust --race --terrains flat linoleum carpet rugged_carpet
uv run python experiments/heldout.py fast-l fast-l-robust

# CPG against the neural networks, rounds 1 to 5 (about 6 hours; restart it to continue after a stop)
uv run python experiments/cpg_vs_neural.py
```

**Notes:**
- New runs have kept the legs 1 cm apart by default since 13 October, so the plain commands above do not repeat the older runs. Add `--min-leg-gap off` to repeat `flat-short`, `marathon` and the other early runs (assumption, from reading the code; not re-run). With seed 42 and the same settings, the deterministic runs should repeat exactly (shown by `my-run` = `flat-short` and the reproducibility tests; not re-run for this document).
- A repeat of `marathon-robust` will not be identical: it was run with the earlier delay timing, and every training rollout uses random delays.
- `replay --video` writes `.mp4` files into the run folder; `replay --viewer` opens an interactive 3D view (on macOS this needs `mjpython`).
- Importing ARIEL creates a `__data__` folder in the working directory.

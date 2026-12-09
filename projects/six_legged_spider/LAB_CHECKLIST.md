# Lab visit checklist (one hour, one student)

Section 2 sets the order at minute 5; each item names the `calibration.json` key it
feeds (section 5, a separate page: the at-home work). **Next to every servo number:
battery voltage and "bare servo" / "assembled hinge".** Photograph everything. Best
outcome: take home **a hinge module with its servo, two bricks and its supply** (or
the exact servo model): the slow measurements then happen at home. Print 1-4. **Next lab day: start with the bridge steps at the top of 7.6, at most 40 minutes, then the first two rows of 7.6**
(the turf's height under a weighted brick, the edge at the ramp's foot), before section 2's order. If the bridge cannot drive a servo, fall back to section 2's order after those two rows.

## 1. Bring

- Phone (slow motion set at home to its highest rate, 240 fps if possible; note it), angle app, **phone stand** (or tape it to a box; filming is hands-free)
- Kitchen scale (g), luggage scale (kg, hook), full 1 l and 0.5 l bottles (1.0 / 0.5 kg), coins
- Lever: best a brick on the hinge module the normal way, tape marks at 5 / 10 / 20 cm from the axis (rigid, includes horn play); bare-servo fallback: 20 cm ruler or metal strip lashed to the horn with zip ties, a small hose clamp or M2 / M2.5 / M3 screws, not tape
- 5-6 V supply rated >= 3 A (4-5 x AA holder or a USB-C PD trigger; a stalled servo draws 1-3 A, more than a USB port or Arduino pin gives), multimeter, servo tester with manual / neutral switch (PWM only; a serial-bus servo needs the lab's software), spare servo leads
- String (<= 5 cm pieces), tape measure, strong tape, a clamp, printed degree sheet (0 / 30 / 60 / 90, centre marked)
- Bricks are the lab's: ask for one on arrival, and to take one home. This sheet, a pen

## 2. First 5 minutes: identify, photograph, borrow, decide

| Photograph, then write down | |
|---|---|
| Servo: label, model number, datasheet / box | model ______ rated ______ V |
| Wiring: 3 wires (PWM, one channel each) or 4 daisy-chained (serial bus) | PWM / serial, bus ______ |
| Servo power path: battery direct, or regulator / BEC and its rated current | direct ______ V / regulator ______ V ______ A |
| Board (Raspberry Pi? model), servo driver, channels; IMU chip label (board or breakout) | ______ / ______ / ______ ; ______ / none seen |
| Battery: type, printed V, measured V (multimeter) | ______ V printed, ______ V measured |
| Module sizes: brick edge, hinge length and axis offset from its mounting face, core edge | ______ mm, ______ / ______ mm, ______ mm |
| Servos in the kit, free channels, bricks | ______ / ______ / ______ |

Borrowing is not possible (confirmed 28 Oct), so get the **exact servo model name and
where it was bought** (to buy one for measuring at home) and the supply voltage and
regulator type; in the lab follow the NOT BORROWED order below. Then:

- **BORROWED** (servo tests at home, at race voltage): F on the real floors, E, G, H, I, section 4; then A and B as a quick check on the robot's own supply, then C. Skip D, J.
- **NOT BORROWED**: clamp 1, axis vertical: A, B, C (~16 min); re-clamp, axis horizontal: D (~8); then E, F short, G, H, I, section 4 (~22); J only with the robot's own board. Nothing can drive the servo: skip A, D; B if it can be powered and told to hold; C always (no electronics).
- **Running late, drop in this order**: J, D's second load, I and section 4 (e-mail them), H. Never drop A, B, C, E, F bare, G.
- **Only 20 minutes**: this section, A (big step only), B (one direction), E, F (bare, the three surfaces), section 4 questions 1, 6.

## 3. Measurements, A-J in the NOT-BORROWED order

Conversions: 60 deg = 1.047 rad, 30 deg = 0.524 rad, deg x 0.01745 = rad; **torque (N m) = kg x 9.81 x lever (m)**; kg cm x 0.0981 = N m. **Friction = tan(angle) from the angle app**, or h / sqrt(L^2 - h^2) (L board length, h height lifted; h / L is sin: 18-36% low at friction 0.7-1.2); drag test: pull kg / weight kg. Video: time = frames / **recorded** fps (exports play at 30 fps). Safety: clamp before loading; stalls <= 3 s; **never stall a servo on the Pi's / board's 5 V rail** (resets it); clamp, phone stand and fingers outside the lever's 40 cm circle. Branch rule (PLAN phase 2): the three conditions in A and B all met: the final gait branches from the geared anchor; else it is evolved from scratch.

### A. No-load speed and step shape (5 min; clamp 1, axis vertical, degree sheet centred on the axis, phone straight above)

Step >= 90 deg (60 if that is the limit), 3x each way; small step of 3-5 deg (about half B's give-way angle), 3x; if possible a 0.8 Hz sine of +-29 deg (0.5 rad), 10 s. Note which way the arm turns for a rising command. Times are counted at home (section 5).

| Run | Step (deg) | fps | t30 (s) | t63 / t90 (s) | tv (s) | small: deg, t63s (s) | Battery (V) |
|---|---|---|---|---|---|---|---|
| left 1 / 2 / 3 | | | / / | / / | / / | | |
| right 1 / 2 / 3 | | | / / | / / | / / | | |

Feeds: `max_joint_speed` = 0.524 / t30, the middle 30 deg (datasheet 5.82 rad/s = t30 0.09 s, expect 0.05-0.15; >= 5.2 is a branch condition); `servo_kv`, `servo_armature` and the model-shape check from the same video.

### B. Stall torque, give-way angle, free play (8 min, same clamp)

Servo powered, holding the middle. **First wiggle the lever and note the free play (deg).** String at the 10 cm mark (20 cm if the reading is small), luggage scale on it, phone filming **lever and scale display in one frame**. Pull at right angles, slowly harder, until the arm gives way and the reading stops rising. Twice each way; peak and give-way angle are read from the frames at home. Give-way angle = pushed back minus free play. Multimeter on the battery while pulling; with 6+ servos powered, hold 6 arms stalled 2 s and read again. Hands-free alternative (one direction): lever tip on the tared kitchen scale at 10 cm, command 5 / 10 / 15 / 20 deg into it; g x 0.00981 x 0.10 = N m per step: slope = kp, plateau = stall (5 kg = 4.9 N m).

| Pull | Lever (m) | Peak (kg) 1 / 2 | Torque (N m) | Pushed back (deg) | Free play (deg) | Battery pulling / 6 stalled (V) |
|---|---|---|---|---|---|---|
| clockwise | | / | | | | / |
| anticlockwise | | / | | | | / |

Feeds: `servo_torque_limit` = lower direction (datasheet 1.32 N m = 1.35 kg at 10 cm; expect 0.5-3; >= 1.2 is a branch condition). `servo_kp` = torque / give-way angle in rad (1.32 N m at 6 deg = 0.105 rad: 12.6 N m/rad; 3 deg of play left in the band would give 8.4); band <= 15 deg (kp >= 5 N m/rad) is the third branch condition.

### C. Back-drive torque, unpowered (3 min, same clamp, no electronics)

Power off. Hang masses at the 20 cm mark (coins, part-filled bottle) until the arm turns; weigh them on the kitchen scale (a luggage scale shows nothing under ~100 g). Clockwise ______ / ______ g, anticlockwise ______ / ______ g; torque (N m) = g x 0.00981 x 0.20. Feeds: `servo_frictionloss` (upper bound). Expect 0.02-0.3 N m = 10-150 g; cannot be turned by hand: "locked".

### D. Speed under load (8 min; re-clamp, axis horizontal at the table edge, whole sweep past the edge)

Load on <= 5 cm of string under the lever: 0.5 kg at 10 cm or 1 kg at 5 cm (0.49 N m); then 1 kg at 10 cm or 0.5 kg at 20 cm (0.98 N m) if the servo manages. Command 30 deg **below** horizontal to 30 deg **above**: the servo lifts the load (downward it only brakes; film it too). Slow motion, 3x; times at home (the middle 30 deg, where the load pulls 0.47-0.49 N m, gives the speed).

| Load | Torque (N m) | t30 mid (s) 1 / 2 / 3 | t60 / t63 / t90 (s) | Speed = 0.524 / t30 | Battery (V) |
|---|---|---|---|---|---|
| 0.5 kg at 10 cm (1 kg at 5 cm) | 0.49 | / / | / / | | |
| 1 kg at 10 cm (0.5 kg at 20 cm) | 0.98 | / / | / / | | |

Feeds: the check of the simulator's torque-speed line (datasheet numbers predict t60 about 0.29 / 0.70 s; section 5); off the line, `servo_torque_limit` and `max_joint_speed` are refitted through these points. **The number that matters most for the real 3 m time.**

### E. Masses (3 min, kitchen scale)

Hinge module with servo ______ kg (0.06 ARIEL nominal; 0.12 in the simulation, counted twice, METHODOLOGY 2) | bare servo if one is loose ______ | brick ______ (0.055) | core with battery, board and cables as it will race ______ (1.00 empty; not assembled: weigh each, add) | whole robot if assembled ______ with ______ bricks / ______ servos. Feeds: `payload_mass` = core-with-everything minus 1.0 kg, if positive. **Write it down even if negative**: a core under 1.0 kg, a hinge far from 0.12 or a brick far from 0.055 have no key; they change the body model at home (PLAN item 2; mass is first-order, up to +1.8 s).

### F. Floor friction (8 min: bare brick 3x on cardboard, turf and the mat; the full method and rows are 7.3, offcuts at home 7.5: ask for them)

Loose sample: brick **flat face down** (a cube on an edge tips), lift one end until it slides (static); lower until a nudged brick keeps sliding steadily (sliding: what the simulator uses); record both, use the lower. Fixed surface: **drag test**, brick plus the 0.5 kg bottle (weigh the pair) pulled horizontally with the luggage scale; reading at the start (static), steady while sliding; friction = pull / weight. Turf note: corner-down (brick on a 30-45 deg wedge, or an assembled leg at its walking angle), does the edge dig into the pile?

| Surface | bare: static / sliding | tilt or drag |
|---|---|---|
| cardboard | / | |
| turf | / | |
| mat (along / across the strips: 7.3) | / | |

Thickness: cardboard ______ mm, turf ______ mm, mat base ______ mm; joints: taped / bevelled / bare step ______ mm; surfaces fixed to the floor? ______ Feeds: `terrain_friction` `cardboard`, `turf`, `bumpmat` (7.3 row 4) = bare-plastic **sliding** value; `foot_friction_scale` stays 1 (pads are out, 7.6). Expect, from the literature bands the training uses until this is measured (assumption): cardboard 0.25-0.50 (14-27 deg), turf 0.25-0.60 (14-31 deg), mat 0.45-1.00 (24-45 deg).

### G. Course, ramp, walls (5 min; tape measure, angle app, photos from the side and above)

Built yet? If not: where will the race run, what materials, can you get samples? ______

| What | Measure |
|---|---|
| Total length, each section, surface order | ______ m: ______ / ______ / ______ m; 1 ______ 2 ______ 3 ______ |
| Walls: distance apart, height, material; start / finish lines: how marked, where; step at each section border | ______ m, ______ m, ______ ; ______ ; ______ / ______ mm |
| Ramp (present or shown): angle up / down, height, up / flat / down lengths, from the start line, surface | ______ / ______ deg, ______ m, ______ / ______ / ______ m, at ______ m, ______ |

### H. Can a hinge be mounted turned by 45 degrees? (2 min)

Hinge-to-brick attachment: 90 deg steps only, or 45 deg (holes, slots, printable adapter)? Photograph the face. 90 only / 45 possible / adapter ______. Feeds: body choice (45 deg knees planned, 0 deg fallback).

### I. Power path, bus, IMU, our own program (4 min, ask whoever runs the kit)

- Servo rail: battery direct or regulated (______ V)? stall current per servo, supply limit (______ A); 6 servos stalled at once? ______
- PWM: driver (PCA9685?), update rate ______ Hz (the simulator assumes 50). Serial bus: name, baud, built-in speed / acceleration limit? ______ (set to maximum, or A measures it, not the motor)
- IMU: tilt ready-made or raw gyro / accel? compass? rate? ______ Loggable: 60 s at rest, copy the file (gyro drift)
- Our own 50 Hz loop on the board? ______ If it runs today: log the loop period for 30 s (jitter)

Feeds: `control_hz` only if the bus cannot do 50 Hz; the rest decides steering and the on-robot program.

### J. Command-to-motion delay (5 min; only from the robot's own board with a visible marker: an LED toggled in the same loop iteration, or the key press in frame)

Otherwise leave J for the first on-robot session (a lab laptop is the wrong chain; a screen refresh scatters +-17 ms). Film marker and arm in one slow-motion frame; frames to first motion ______ / ______ / ______ at ______ fps; delay = frames / fps, mean ______ s (a PWM servo scatters 0-20 ms, its pulse period). Feeds: `control_delay`; expect 0.005-0.05 s, rounded to 0.002 s.

## 4. Questions for the organisers (ask whenever one is nearby)

1. Timing point: front, centre or whole robot over the finish line? ______
2. Clock start: "go", first movement, or the start line? ______
3. Time cap; not finishing or flipping: restart allowed? ______
4. May we place the robot standing, in our pose, by hand before "go"? ______
5. The surfaces after the mat (cardboard, turf): which is second; order fixed? ______
6. Ramp: 10 deg up and down, confirmed? where does it start in the grass section; a lip at its foot? ______
7. Printed foot cover (slipped on, not glued, 7.6) allowed? any material banned? ______
8. Wall contact penalised? attempts? tether or external laptop allowed? ______
9. Course built yet? where is the race run? ______

## 5. At home: the videos and `calibration.json` (separate page, not for the lab)

**Frame counting** (at the recorded rate, not the 30 fps playback). A, big step:
`t30` = time over the **middle** 30 deg (e.g. 30 -> 60 deg; the whole step includes
the slow approach inside the band), `t63` / `t90` = time to 63% / 90% of the whole
step, `tv` = first motion until the arm moves at its steady speed. A, small step:
`t63s` = time to 63% of it. D: `t30` over the middle 30 deg of the upward travel (speed = 0.524 / t30; the load there is 0.47-0.49 N m), `t60`, `t63` / `t90` as in A.
**Fits**: `servo_kv` = `servo_kp` x t63s (the big step is saturated by the torque
and speed limits and cannot give it); `servo_armature` = tv x `servo_torque_limit`
/ `max_joint_speed` minus the lever's own inertia (mass x distance^2 for a hung
mass; a 20 g, 20 cm ruler is about 0.0003), kept within 0-0.1. **Checks** (PLAN
item 1, agree within 20%): the big step's t63 / t90 and the sine's gain against the
simulated servo; D against the torque-speed line (stall at standstill, zero at
`max_joint_speed`): datasheet numbers predict 3.7 rad/s (t30 0.14 s, t60 about
0.29 s) at 0.49 N m and 1.5 rad/s (t30 0.35 s, t60 about 0.70 s) at 0.98 N m; off the line, refit
`servo_torque_limit` and `max_joint_speed` through D's points.

This is PLAN phase 2's `calibration.json`. Keys and units exactly as
`hexapod/calibration.py` accepts them (ranges from `hexapod/simulation.py`):
`servo_kp` N m/rad, > 0 | `servo_kv` N m s/rad, 0-100 | `servo_torque_limit` N m,
> 0 or `null` for unlimited | `servo_armature` kg m^2, 0-0.1 | `servo_frictionloss`
N m, 0-5 | `max_joint_speed` rad/s, > 0 or `null` | `control_delay` s, 0-1 |
`control_hz` commands per second, > 0 (the simulator uses 500 / n: prefer 25, 50, 100,
125 or 250; other values are rounded, 60 -> 62.5) | `payload_mass` kg, 0-5 |
`foot_friction_scale` ratio, > 0 | `terrain_friction` object, the race course's surfaces by
name (a course has no key of its own: it is calibrated through its sections)
`cardboard`, `turf`, `bumpmat`, and the older floors `flat`, `linoleum`, `carpet`,
`rugged_carpet`, each > 0. Keys starting with `_` are notes
and are ignored, also inside `terrain_friction`.

Replace every `"FILL"` with a number and **delete any key you did not measure** (a
present key overrides the run's own value); the file refuses to load while a
`"FILL"` remains. `flat` (ARIEL's reference floor for the 13 s comparison) and
`rugged_carpet` (not on the course) stay out. `foot_friction_scale` stays 1; pads are
out (7.6), so the key stays out of the file (a present key overrides the run's 1.0). A
printed foot cover gets its own calibration file with its own surface values (7.6).
`servo_kv` and `servo_armature` stay out until fitted.

Check: `.venv/bin/python -m hexapod.report runs/fast-l-robust runs/race24-cpg --race
--terrains lab --calibration calibration.json`. Much faster times and
LEGS TOUCH under a stiff servo are expected (PLAN 1.1), not a sign the file is
wrong; the file is wrong only if the command prints `error:`.

```json
{
  "_source": "lab visit YYYY-MM-DD, servo MODEL, bare servo / assembled hinge, battery V.V V measured",
  "servo_kp": "FILL",
  "servo_kv": "FILL",
  "servo_torque_limit": "FILL",
  "servo_armature": "FILL",
  "servo_frictionloss": "FILL",
  "max_joint_speed": "FILL",
  "control_delay": "FILL",
  "payload_mass": "FILL",
  "terrain_friction": {
    "cardboard": "FILL",
    "turf": "FILL",
    "bumpmat": "FILL"
  }
}
```

Where each number comes from: `max_joint_speed` A (t30) | `servo_torque_limit`,
`servo_kp` B | `servo_frictionloss` C | line check D | `payload_mass` E |
`terrain_friction` F, 7.3 row 4 | `foot_friction_scale` stays out (7.6) | `control_hz` I (only if not 50) |
`control_delay` J | `servo_kv`, `servo_armature` fitted from A's video (t63s, tv).

## 6. Added 28 Oct: foot switches, servo feedback, rules, logistics

- **Foot switches** (the user will build them): nothing can be glued to a foot (7.6),
  so what mechanical fixing is acceptable (the ring of screw holes around each brick
  opening, a clip, a zip tie), may a hole be drilled, may a wire be routed up the leg
  past the hinges? Photograph the foot's floor contact at the 45 deg knee angle (the
  switch has to sit at the lower front corner, where the foot lands). Spare GPIO pins or an ADC on the board for six
  inputs, 3.3 V / 5 V logic; microswitches or pressure pads in the lab's parts
  bin? Target: binary signal, updated >= 50 Hz, < 20 ms from touch to the
  program, debounce <= 2 samples.
- **Servo feedback:** do the servos report their position, load or
  temperature (serial-bus servos often do)? That would give joint-angle
  feedback the simulator currently assumes is unavailable.
- **Rules:** are added sensors allowed? tether or external laptop allowed?
  attempts, restarts after a fall, time cap; may the robot start standing in
  our pose.
- **Body:** horn play; cable routing through 12 hinges; does a 4-brick
  cantilever with two legs sag (26-brick body); assembly time; is the robot
  shared with other groups.
- **Logistics:** sessions left before the race and their length; practice
  runs on the real course; charging and spare batteries; does the lab have a
  scale and a multimeter.

## 7. Surfaces, ramp and foot switches (facts of 28 Oct, recorded 29 Oct)

**New since the Google Sheets import of 28 Oct (sections 1-6): copy these rows over by hand.** The dated record, our reading of the photos and the open questions: `experiments/real_course.md`; photos `experiments/real_course_photos/mat_01.jpg` to `mat_18.jpg` (`mat_09`-`mat_12` side-on close-ups of the bumps, `mat_13`-`mat_18` top views beside the turf). Priority: **1** never drop, **2** if time, **3** e-mail or at home. Every photo with a ruler or the tape measure in frame, phone level; note what is in it.

### 7.1 Known (28 Oct lab session, reported 29 Oct; nothing here needs re-measuring)

- **Three surfaces, one per ~1 m section:** (a) **cardboard**, friction unmeasured, "less than fake grass" (user, 30 Oct; 29 Oct said "around the same"); (b) **fake grass** (artificial turf; about 1.4 cm thick in all, 30 Oct); (c) a **bumpy rubber mat**.
- **The incline is 10 degrees and it is in the fake grass section.** The turf covers it (30 Oct). Unknown: horizontal run of each side, flat top or not, where in the section it starts.
- **Foot switch sensors can be obtained** (the user assumes plain touch sensors) and the user intends to engineer them; type, mounting and read-out undecided. Borrowing a servo is not possible (28 Oct).
- **The mat (user's measurements, 29 Oct):** three bump sizes, all stepped pyramids with terraces of about 1 mm: large 0.9 cm high x 3 cm wide; medium 0.7 cm high x 2.5 cm wide; small 0.5 cm high x 2 cm wide. The material is not very soft, but under weight the bumps squeeze slightly (like foot-relief yoga mats).
- From the photos, **(assumption) until the user confirms**: black rubber-like tiles with parallel grooves dividing them into strips about 5-6 cm wide (fold hinges); the bumps are rounded-triangular (Reuleaux) stepped pyramids, one at a time across a strip in a loose zigzag, sizes mixed, roughly 4-6 cm centre to centre along a strip, covering a fifth to a quarter of the area with the flat base exposed between them (a brick corner can stand on the base and push against a bump flank). All tiles share one pattern (user, 29 Oct: the denser look of the far tiles is perspective). Tiles two abreast (~1.5 m, the lane width), taped together across the seams, some corners lift; one tile has a smooth recessed rectangle without bumps. The robot walks ACROSS the grooves (user, 29 Oct).
- Still open (user to answer, `real_course.md` section 3): the order of the two sections after the mat (the mat is first, 30 Oct), cardboard fixation (taped or loose), thickness step at each joint, the timing point; photos of the other surfaces will follow.
- **Feet:** ARIEL bricks, 3D-printed hard plastic cubes (simulation: 0.10 m edge, half-extent 0.05 m, 0.055 kg, verified on the compiled model 29 Oct; real edge: section 2; PLA (assumption)), on a knee hinge mounted at 45 deg on the race bodies, so a foot usually touches the floor with a 10 cm edge or a corner, not a flat face.
- **Where it goes in the simulator (implemented 30 Oct):** `TERRAINS["lab"]` (`hexapod/terrain.py`, design `experiments/surface_design.md`) is `cardboard` (friction 0.35, 4 mm), `turf` (0.40, 8 mm, the 10 deg ramp tied to it) and `bumpmat` (0.70, base 3 mm, exact bumps and grooves), 1 m each. The friction values and the 4 and 8 mm are placeholders until the rows below. A calibration file takes the frictions directly under the three names, `terrain_friction`: `cardboard`, `turf`, `bumpmat`. **This replaces the interim mapping to the old `carpet` / `linoleum` slots**: a number recorded that way moves to its own name. Foot pads are out (7.6), so `foot_friction_scale` stays 1. Walls, a sliding sheet, a lip at the ramp's foot and a step above 1 cm are not in the model (`lane m` reports the lane; the others go to `real_course.md` until a task models them). The generic `TERRAINS["course"]` stays for the runs made on it: do not calibrate it for the race.

### 7.2 Photos still to take (ruler or tape in every frame)

| Priority | Item | Record | Feeds |
|---|---|---|---|
| 1 | Cardboard: top view straight down and a low side view at floor level (flutes or grain direction, printed or coated side up, joints between sheets) | ______ sheets, ______ x ______ m, flutes along / across the course | `cardboard` preset |
| 1 | Turf: top view and a low side view with the tape standing in the pile; an edge showing the backing | pile ______ mm, backing ______ mm | `turf` preset; thickness step |
| 1 | A foot brick standing on each of the three surfaces as it stands at the 45 deg knee: edge down, then corner down; low side view of how the edge sits (sinks into the pile? on a bump flank, on the base, in a groove?) | words per surface ______ | how far the model's rigid surfaces can be trusted; foot-switch position (section 6) |
| 1 | Ramp from the side with the tape laid along the slope and the phone inclinometer reading in frame (both slopes); a second shot from the start line along the course | see 7.3 | `--ramp-in turf 10 RUN OFFSET` |
| 1 | Joint between every pair of sections, side view at floor level, ruler standing on the lower surface (thickness step; edge taped / bevelled / bare) | step ______ / ______ mm; taped / bevelled / bare | `Terrain.height` (per section, <= 1 cm), `--section-height NAME M` |
| 1 | The whole course from the start line with both walls in frame, and from the finish back | | lane check (`RolloutResult.lane` against the wall distance) |
| 2 | How the cardboard is fixed (taped to the floor, to the turf, loose) and how the mat tiles are (taped to each other only, or to the floor; lifted corners) | taped to floor / to each other / loose | a sheet that moves under the robot is not modelled: if one does, say so (`real_course.md`) |
| 2 | Mat: top view straight down of one whole tile with the tape across it (strip width, bump spacing; all tiles share one pattern, user 29 Oct); the underside or any label (brand, product name) | | `BumpPattern` constants (`hexapod/terrain.py`); buying a sample (7.5) |
| 2 | Start and finish lines as marked, and whatever the organisers time with (stopwatch, light gate, camera) | | race clock (`RolloutResult.time_to_3m`) |
| 3 | The ramp support (what holds the 10 deg up, where its edges are) | | ramp foot and edges (7.3 row 3) |

### 7.3 Measurements

**Tilt test** (friction, loose sample): the sample on a stiff board, the real foot brick on it weighted to about one leg's load (the 1 l bottle taped on top = 1.0 kg; simulation race body 3.8 kg over three stance legs = 1.25 kg (assumption, section E masses)); lift one end slowly until the brick starts to slide; angle from the angle app on the board; **friction = tan(angle)** (or h / sqrt(L^2 - h^2), section 3); **three repeats** per condition; **bare brick only** (foot pads are out, 7.6; the printed cover has its own row in 7.6); **edge down and face down**: the walking contact is an edge or a corner, and because the real brick is hollow **a face-down value is the ring around the round opening**, not a solid face, so use the edge value where they differ; on the mat **along and across the strips**, noting where the brick started (on bumps, on the base). **Drag test** (fixed surface, the ramp, anything taped down): brick + bottle pulled horizontally with the luggage scale, reading at the start (static) and steady while sliding (sliding: what the simulator uses); friction = pull / weight (weigh the pair). Weigh the brick (section E). On the turf note whether the edge digs into the pile.

| Priority | Item (method) | Record | Feeds |
|---|---|---|---|
| 1 | Section lengths and order: tape from the start line to each joint and to the finish; which of cardboard and grass is second (the mat is first and the robot starts standing on it, 30 Oct): where on it | start ______ m into the mat; 1 ______ ______ m, 2 ______ ______ m, 3 ______ ______ m; total ______ m | `Terrain.start_offset` of `TERRAINS["race"]` (now 0.40 m assumed); nominal order (`--course-order`, which switches the shuffle off); all sections 1 m (30 Oct): only a tape reading more than ~10 cm off reopens that |
| 1 | Thickness of each surface (ruler standing beside it or calipers at an edge: cardboard; turf pile + backing; mat base, and base + largest bump) and the step at every joint in both directions | cardboard ______ mm; turf ______ + ______ mm; mat base ______ mm, with bump ______ mm; steps ______ / ______ mm | `Terrain.height` per section (`--section-height NAME M`, <= 1 cm = `MAX_STEP_M`; above it: `surface_design.md` 2.4); the mat's base (strip top) is the section height (`--section-height bumpmat M`); groove depth and bump heights are `BumpPattern` numbers |
| 1 | Ramp: angle (phone inclinometer on each slope, 3 readings), horizontal run of the up and of the down side (tape on the floor, foot to crest), flat top length (0 if none), crest height (ruler), distance from the start of the grass section to the foot of the up slope, **the foot edge height (ruler standing on the floor at the foot of the up slope) and whether it is bevelled**, surface on it (the grass covers it, 30 Oct: confirm), material and how it is held down | up ______ deg / ______ m, flat ______ m, down ______ deg / ______ m, height ______ m, foot ______ m into the section, foot edge ______ mm, bevelled y/n, surface ______, material ______ | `--ramp-in turf 10 RUN OFFSET` (slope 0-30, run per side 0.05-5 m, OFFSET from the start of the section), `--ramp-top M`; training bands `--ramp-angle`, `--ramp-run`, `--ramp-offset`, `--ramp-top-band`; a foot edge above 1 cm needs a small model addition (`surface_design.md` task S13) |
| 1 | Friction of each surface: tilt test (loose) or drag test (fixed), 3 repeats, edge down and face down (face down = the ring around the brick's opening, not a solid face); mat along and across the strips; cardboard both sides if they differ | cardboard edge ______ / ______ / ______, face ______ / ______ / ______; turf edge ______ / ______ / ______, face ______ / ______ / ______; mat along ______ / ______ / ______, across ______ / ______ / ______; drag static / sliding ______ / ______ | bare brick only, **sliding** value: `terrain_friction` `cardboard`, `turf`, `bumpmat` (now 0.35 / 0.40 / 0.70 assumed); the training bands `--course-friction-of NAME LOW HIGH` (now 0.25-0.50 / 0.25-0.60 / 0.45-1.00) narrowed around the spread of each surface's readings |
| 1 | Walls: height and material; one tape check of the distance (1.5 m, confirmed 30 Oct); is the mat the full lane width | ______ m; ______ m; ______ | `RolloutResult.lane` (`replay` / `report` `lane m` column) must stay under it; walls are not modelled |
| 1 | Where the clock stops (front of the robot, core centre, or the whole robot over the line) and starts ("go", first movement, or the start line); who times, with what | stop ______; start ______; ______ | `RolloutResult.time_to_3m` counts the core centre 3 m ahead of its start along the t = 0 heading (`RACE_DISTANCE`); a front-of-robot rule shortens the real distance by the core-to-front offset: note it when reading the comparison tables |
| 2 | Mat geometry: strip width (groove to groove), groove width and depth, bump spacing along a strip (10 bumps / 10), share of the three sizes, tile size (one pattern, walked across the grooves: user, 29 Oct) | strip ______ mm; groove ______ x ______ mm; spacing ______ mm; L / M / S ______ %; tile ______ x ______ m | `BumpPattern` (`hexapod/terrain.py`: now pitch 50 mm, strip pitch 55 mm, groove 3 x 2 mm, sizes cycling L / M / S, assumed); the 2 cm body-clearance rule is measured to the plane through the bump tops |
| 1 | Mat compliance: brick + bottle on one large bump, **corner down and edge down**, squeeze in mm (calipers or ruler at the bump beside it); does the brick edge rest on the top, on a terrace, or slide onto the base | corner ______ mm, edge ______ mm; rests on ______ | the training band `--bump-softness` (now 0-1.5 on the probe's scale): **a measured mm is not a softness**, convert through `experiments/results/s12_softness/probe_a0.log` section 3 (this brick + bottle reads ~0.1 x the scale; beyond ~0.3 mm the table ends and the probe must be re-run) |
| 2 | Does the cardboard sheet or a mat tile slide on the lab floor: push by hand; if it moves, drag test of the sheet alone (luggage scale; weigh the sheet) | moves / fixed; sheet ______ kg, pull ______ kg | not modelled (a sliding sheet needs taping, agreed with the organisers, or a model) |
| 2 | Twist on each surface: brick face down under the bottle, twist by hand: turns freely (smooth) or resists (pile, bumps)? words | cardboard ______; turf ______; mat ______ | `torsional` / `condim` of the preset (`cardboard` is condim 3 today, sliding only, so the twist band does nothing on it: if it resists, it needs condim 4; no calibration key; set in `TERRAINS`, `hexapod/terrain.py`; bands `--course-torsional`, `--course-torsional-of`) |
| 3 | Turf pile direction (brushed one way?) and whether the brick slides differently with and against it | with ______, against ______ | `turf` preset (direction-dependent friction is not modelled: take the lower value) |

### 7.4 Foot switch questions (ask whoever supplies the sensors; extends section 6)

| Priority | Item | Record | Feeds |
|---|---|---|---|
| 1 | Sensor type and part number (lever microswitch, tactile button, force-sensing resistor / pressure pad, other); actuation force and travel from its datasheet; how many we can have (6, one per foot, or more per foot) | ______; ______ N, ______ mm; ______ pieces | the sim's foot switch is ideal contact of the foot geom with the floor (`HexapodSim.foot_contacts`, `neural-legs-contact`); a real threshold is `Scenario.switch_threshold` (`switch_gap` for a switch proud of the edge) |
| 1 | Where on the foot it would sit: the lower front corner at the 45 deg knee (section 6) or a plate under the brick; does it still trigger on an edge contact, in the turf pile, between two bumps of the mat (photo 7.2 row 3) | position ______; triggers on edge / corner / turf / mat base ______ | `foot_geom_name` of each leg; the sim counts a foot on a bump, a strip or the base as down |
| 1 | How the Raspberry Pi reads it: GPIO digital inputs with pull-ups (3.3 V logic; a 5 V sensor needs a divider), an ADC for FSRs, or an I2C expander; free pins; wire route up the leg through two hinges; our loop polls at >= 50 Hz | GPIO / ADC / I2C; pins free ______; route ______ | on-robot program; `control_hz` |
| 2 | Expected latency and bounce: from the datasheet (bounce time; a few ms for a microswitch (assumption, typical datasheet value)) or measured at home (7.5): contact to stable reading, bounces; debounce plan (<= 2 samples at 50 Hz = 40 ms) | latency ______ ms; bounce ______ ms; debounce ______ samples | `Scenario.switch_delay_steps`, `switch_flip`, `switch_debounce`, and the bands of `Randomization.switches`, for hardening the foot-switch network (`real_course.md` section 4) |
| 2 | Rules: added sensors allowed (section 6); may the foot brick be modified (drilled hole, clip, routed wire; nothing glued, 7.6) | allowed / not; modify yes / no | whether the foot-switch network is a race candidate at all |

### 7.5 At home, if a sample of each surface can be taken (ask for offcuts; the mat's brand lets us buy a tile)

- **Cardboard** (easy: any shipping box; better the same board, ask for a sheet): tilt tests with the real brick (or a printed cube of the same plastic) exactly as 7.3, three repeats, edge and face down, each side of the board; record the brick's weight and the added bottle; repeat after walking the robot or a hand over the sheet a few times (does it polish or dent); drag test with the sheet taped to a table for the fixed-surface value.
- **Turf** (priority 1): a hardware-store offcut of similar thickness (the lab's is about 1.4 cm in all, 30 Oct), or the lab's: the same tilt tests; **the sink of a brick edge and of a corner under 1 kg** (ruler beside it, mm), with and against the pile direction; pile length and backing (latex, mesh), and whether the lab's turf matches (photo 7.2 row 2 next to the sample). Together with the loaded height (7.6, added 30 Oct) this decides the turf's firm height, which the probe of 30 Oct found to matter more than its softness (`experiments/results/s6a_turf_probe/probe_summary.md`).
- **Mat** (a foot-reflexology / acupressure mat with stepped pyramids, or a lab tile; photograph any brand mark underneath first): tilt tests along and across the strips, brick starting on the base and on a bump; compliance (brick + 1 kg on a large bump, mm); spacing and strip width over a whole tile with a ruler (7.3 row 7); an edge-down brick pushed slowly across a strip: does it catch on a flank or in a groove (words, video).
- **Foot switch bench test** once a sensor is in hand: wire it to a Pi (or any board) polling at 1 kHz, press it with the brick edge 20 times and log the signal: first contact to stable reading (latency), bounce count and length, lightest press that triggers (grams on the kitchen scale), release time. Feeds the `Scenario` fields of 7.4 and the debounce.
- Every number goes into `experiments/real_course.md` (dated); the friction values into `calibration.json` `terrain_friction` under the names `cardboard`, `turf`, `bumpmat`.

### 7.6 Next lab day (added 29 Oct, afternoon, from the user's answers)

**The bridge steps come first (added 31 Oct).** Without them no simulated gait ever reaches the robot, so they go ahead of everything that only measures. Commands, what each result means and what to do when one fails are in `bridge/README.md`, in this order. None of this code has run on the Pi yet: expect the first day to find mistakes, and write them down. Before you leave home: fill the USB stick and practise with `--fake` (guide section 3). Safety first: guide section 1, a hand on the power cut whenever the servos have power. Minutes are the improvement review's estimates (lever 8); `scale` is not in them.

1. **On the Pi** (10 min, with step 2). HDMI and keyboard, log in as `robo`, write down `hostname -I`; ask whether a team program may use the bus and which pack is on the robot. Unpack the stick to `~/bridge_run`, then `python3 -m bridge.lab check --fake --seconds 2`. **From a fresh login, `python3 ~/bridge_run/bridge/stop.py`.** Result: exit code ______; Pi model, Python ______ / ______.
2. **`check`** (no motion). `python3 -m bridge.lab check`. I2C bus 1 ______, bus 5 ______, clock ______ kHz; `loop_ms_p99` ______; overruns ______; battery ______ V.
3. **By hand** (10 min). Rail voltage, pack, masses, photo of which socket is which servo: rows below ("Servo rail voltage", "Battery", "Bring the kitchen scale", "Photograph the servo connectors"). Mechanical limits of one hip and one knee by hand.
4. **`identify`** (5 min by the estimate, more for all 12 (assumption); only L2 if short of time). `python3 -m bridge.lab identify`. **After the first joint, feel it: limp, holding or jumping?** ______. If nothing moves: `"expander_init": true` (guide, section 9 item 3). `"pots": true` works? y / n (the "potentiometers" row below).
5. **`imu`** (5 min, replaces the "IMU check at rest" row below). `python3 -m bridge.lab imu`. Registers ______; |a| at rest ______ g; passes y / n; `body_from_chip` ______.
6. **`scale`** (L2_knee, protractor). `python3 -m bridge.lab scale`. ______ real degrees per commanded degree.
7. **`sine`** (10 min). `python3 -m bridge.lab sine`, or film at 240 fps without potentiometers. Gain / lag: hip 0.8 Hz ______, hip 2 Hz ______; knee step t63 / t90 ______.
8. **`stand`** (second visit in the review's plan). `python3 -m bridge.lab stand`. Gap under the body on six legs ______ cm, on tripod ______ cm; rail voltage under load ______ V.
9. **`run`** (second visit; after `stand` holds a tripod). `python3 -m bridge.lab run gaits/speed-geared-steer2.json --cap 5` on the box, `--cap 2` on the floor, then 3 m. Time for 3 m ______ s, lane ______ m.
10. **Copy `lab_logs/` and `robot.json` to the stick** (guide section 7), every visit.

**Do these two straight after the bridge's steps of the day, and by minute 40 at the latest (added 30 Oct evening; moved behind the bridge 31 Oct, review lever 8).** They take 5 minutes and must not be dropped. Both set the height of the step where the ramp begins, and that is where the gaits stop. In the turf probe of 30 Oct a firm top only 2-3 mm higher than the model's 8 mm stalls unhardened gaits: with the ramp at 1 m, `course-fl` goes from 5 of 7 finishes to 0 of 7 at +2 mm and `race24-legs-forever` from 6 of 7 to 0 of 7 at +3 mm. With the mat first they tolerate more (`course-fl` 6, 4, 2, 0 of 7 at +2, +3, +4, +6 mm); `course-legs` barely notices. Nearly all the stops are within 0.25 m of the ramp's foot, and with the ramp removed every walk finishes (`experiments/results/s6a_turf_probe/probe_summary.md` 3.3, 3.4). The real height is unknown: 14 mm unloaded (user), 8 mm is our assumption, and `race` trains on a 6-14 mm band only because of that. A foot edge of the ramp's own would be a further step that the model does not have.

| Priority | Item | Record | Feeds |
|---|---|---|---|
| 1 | **Turf height under a weighted brick.** Foot brick on the grass with the 1 l bottle taped on top (about 1 kg), edge down and face down, three places away from a seam. Ruler standing on the lab floor beside it: read the top of the brick and subtract the brick's height (its underside is hidden in the pile). Note the unloaded height beside it (1.4 cm, 30 Oct) | edge ______ / ______ / ______ mm; face ______ / ______ / ______ mm; unloaded ______ mm | FILL-Q3: `turf` `height` (`--section-height turf M`; now 8 mm assumed, cap 1 cm, `surface_design.md` 2.4 above it) and the band `--section-height-of turf LOW HIGH` (now 6-14 mm assumed, cap 1.6 cm) |
| 1 | **The edge at the ramp's foot.** Ruler standing on the surface just before the up slope: how high is the first thing a foot meets; square or bevelled; does the grass run over the edge or stop at it; how far into the grass section is the foot. Low side photo at floor level with the ruler in frame | edge ______ mm above the surface before it; square / bevelled; grass over it y/n; foot ______ m into the section | FILL-Q6: today the model's step is only the grass above the section before it (4.4 mm over the cardboard at 8 mm); above 1 cm it needs task S13 (`ramp_lip`, `surface_design.md` 3.1); `--ramp-in turf 10 RUN OFFSET` |

Then the rest:

Facts settled on 29 Oct: the +-45 deg knee mount **exists** (the race bodies are buildable as simulated); there are plenty of bricks; **nothing can be glued to a foot, now or probably ever**, so foot pads are out: organiser question 7 now asks only about the printed cover (30 Oct, below), `foot_friction_scale` stays 1, and the bare-plastic sliding values are the ones that count. A foot switch must therefore be fixed mechanically (the ring of screw holes around each brick opening, a clip, a zip tie), not glued: ask what fixing is acceptable.

| Priority | Item | Record | Feeds |
|---|---|---|---|
| 1 | **Bring the kitchen scale.** Weigh one brick, the core, one hinge module with its servo (sim: brick 0.055 kg, core 1.0 kg) | ______ / ______ / ______ g | masses E, `payload_mass`, the servo load |
| ~~1~~ | ~~Photo of the servo box label~~ DONE 29 Oct: **DFRobot SER0019 (DSS-M15)**, 4.8-7.2 V, 1.32 N m / 5.82 rad/s at 6 V, 1.47 N m / 6.54 rad/s at 7.2 V, stall 1.8-2 A (datasheet). Buy one for the home bench (search "SER0019", about 15-20 EUR at DFRobot resellers) plus a 6 V / 3 A supply. Still to ask: the voltage the robot feeds its servos (6 V regulator or 2S battery?), the driver board (PCA9685 or Pi PWM) and its update rate, servos per robot | voltage ______ V; board ______; ______ Hz; ______ servos | sections A-D, `servo_torque_limit`, `max_joint_speed`, `control_delay` |
| 1 | Brick edge length, diameter of the round opening, wall thickness; core edge; hinge module length | ______ / ______ / ______ mm; ______ mm; ______ mm | `HexapodConfig` sizes (sim brick 0.10 m) |
| 2 | Material of the bricks (PLA / PETG / other; ask whoever prints them) and surface finish | ______ | friction assumptions (literature values are per material) |
| 2 | Photo of one complete leg as it will be built (hinge, brick, knee hinge at 45 deg, foot brick) standing on the floor: which edge or corner of the foot touches | photo + note | foot contact model, switch placement |
| 2 | How a foot switch may be fixed to a brick without glue (screws through the existing holes? clip? zip tie?) | ______ | switch mounting (section 6, 7.4) |

**Added 30 Oct (head unit = CI Group RoboHat, verified from github.com/ci-group/robohat; see `experiments/real_course.md` section 4):**

| Priority | Item | Record | Feeds |
|---|---|---|---|
| 1 | Servo rail voltage: the DC/DC output on the servo assembly boards (multimeter on a servo connector's power pins with the robot on) | ______ V | DSS-M15 torque/speed point (6 V: 1.32 N m / 5.8 rad/s; 7.2 V: 1.47 / 6.5) |
| 1 | Does the robot read the servo potentiometers? Turn a powered-off servo's horn by hand and watch `get_servo_multiple_angles()` (or the `servo` test); look for a 4th wire on the servo cable | yes / no; wiring ______ | joint-angle feedback: servo tracking can then be logged on the robot (replaces much of A, D, J) |
| 1 | Photograph the servo connectors: which plug (P3 / P4) and channel each hinge is on | photo + table | the controller's joint-to-channel map (canonical order L1_hip ... R3_knee) |
| 1 | IMU check at rest: `get_imu_acceleration()` with the head unit level and on its side; the library returns raw x 0.1, so note the numbers for +-1 g; `get_imu_gyro()` at rest and during a slow 90 deg turn | at rest ______ / on side ______; gyro ______ | the conversion to g and rad/s (`TILT_SCALE` 0.05, `GYRO_SCALE` 0.5), and which range the chip is really in (+-2 g or +-16 g) |
| 2 | Login (user `robo`), password, the IP address and the Wi-Fi; what "FLASHED V.1.2.3" is; may a team program use the RoboHat library on its own, or must it go through the lab's software? | ______ | running our controller on the Pi |
| 1 | Battery: the lab's packs photographed 30 Oct are 2-cell 7.4 V LiPos (1500 mAh 25C with a Deans plug; Gens Ace 2200 mAh 60C hard case with XT60, ~0.11 kg), a 4-cell 750 mAh and a 1-cell 18650 pack, but the RoboHat library shuts the Pi down below 11.24 V (written for a 3-cell pack). Ask which pack the robot runs on, what connector the head unit has, whether the flashed software accepts a 2S pack, and how long one charge lasts walking; weigh the pack | pack ______, ______ cells, connector ______, accepted y/n, ______ g, ______ min | `payload_mass` (0.1-0.15 kg), race-day logistics, the servo rail (DC/DC input) |

**Added 30 Oct, after the first tilt tests (iPhone glass used as the slider: glass on turf 10 deg, glass on bricks 2.3-2.5 deg, glass on a sock-covered brick 2.5-2.8 deg):** friction is a property of the PAIR, so those numbers are glass-vs-surface; the simulation needs brick-vs-surface. Redo with the brick as the slider:

| Priority | Item | Record | Feeds |
|---|---|---|---|
| 1 | Turf: lay the turf sample on a stiff board, put one foot brick on it (weight it with a bottle or a second brick, about 1 kg), tilt the board slowly, read the angle on the phone's level app at the moment the brick starts to slide; three repeats; face down and edge down (tilt the brick on a wedge); with and against the pile direction | ______ / ______ / ______ deg, face; ______ edge | `turf` preset friction = tan(angle) (now 0.40 assumed) |
| 1 | Cardboard: the same, on the actual cardboard, and once with the cardboard loose on the lab floor to see whether the sheet slides instead of the brick | ______ deg; sheet moves y/n | `cardboard` preset (now 0.35 assumed) |
| 1 | Mat: put a mat tile on the board, brick corner down (on a wedge) and edge down, across and along the grooves, start on the base between bumps; tilt until it slides or catches; note whether it catches on a bump flank (then the angle is a hold, not friction) | ______ deg across / ______ along; catches y/n | `bumpmat` preset (now 0.70 assumed) and the bump-flank interlock already in the geometry |
| 1 | The "sock" (a 3D-printed tread cover slipped over a foot brick, 30 Oct): is it allowed in the race? Repeat the three tilt tests (turf, cardboard, mat) with the cover on the brick, face and edge down; weigh one cover | allowed y/n; ______ / ______ / ______ deg; ______ g | a second calibration file (per-surface friction with the cover), `payload_mass` |
| 1 | Start and finish: the robot starts standing on the mat (30 Oct). Which part of the robot has to cross the end of the third section: front, centre or last part? Is there a time cap? | ______ | the race clock convention (about 1.5 s between front and last part), `measure_from` |
| 1 | The rest of the heights and the order (the turf's height is the first row of this section): cardboard 4-5 mm; is the cardboard taped down? Which of cardboard and grass is the second section? | cardboard ______ mm; taped y/n; order mat > ______ > ______ | `cardboard` `height` (`--section-height NAME M`, 1 cm cap) and the fixed order (`--course-order`; until then `race` trains both orders after the mat) |

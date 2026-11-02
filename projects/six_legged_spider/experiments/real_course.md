# The real race course: facts from the lab

Running record of everything the user has told us about the physical course
and robot, with the date it was said. Facts here override the assumptions in
`hexapod/terrain.py` (`TERRAINS`) and `experiments/course_design.md`. Items
marked **(assumption)** are our reading of the photos, not the user's words;
**OPEN** items are questions still to be answered. Photos:
`experiments/real_course_photos/mat_01.jpg` to `mat_18.jpg` (29 Oct 2026,
downscaled copies of the user's photos).

## 1. Facts stated by the user

### 17 Oct 2026 (before any lab visit)
- One 3 m run over three sections of about 1 m, each a different, then
  unknown floor; carpet was expected to be one of them.
- Physical walls 1.5 m apart along the course; touching one is not penalised
  but disturbs the gait.
- No bumpy ground expected; possibly one uniform ramp up and down of at most
  15 degrees, undecided.
- Start pose is ours; the clock probably starts on "go"; the timing point and
  a time cap are unknown; foot pads are allowed in principle.
- Board believed to be a Raspberry Pi; own controller code on it probably
  allowed. No weight limit; the lane width (1.5 m) is the only body limit;
  spare bricks exist.

### 28 Oct 2026 lab session, reported 29 Oct
- **Three surfaces, one per section:** (a) **cardboard** (friction unknown,
  "around the same as fake grass"); (b) **fake grass** (artificial turf);
  (c) a **bumpy rubber mat** ("bumpy foot yoga kind of thing").
- **The incline is 10 degrees and it is in the fake grass section.**
- **Foot switch sensors can be obtained** (the user assumes plain touch
  sensors); the user intends to engineer the switches.
- Borrowing a servo is not possible (28 Oct).

### 29 Oct 2026, the bumpy mat (user's measurements, from the photos)
- Three bump sizes, all stepped pyramids with terraces of about 1 mm:
  - large: 0.9 cm high, 3 cm wide;
  - medium: 0.7 cm high, 2.5 cm wide;
  - small: 0.5 cm high, 2 cm wide.
- The material is not very soft, but under weight (pressing by hand) the
  bumps squeeze slightly, like foot-relief yoga mats.
- More photos and explanations of the other surfaces will follow.

### 30 Oct 2026, course facts (user, afternoon)
- **"The sock" is a 3D-printed foot cover with tread ("tracks") to hold
  better on the surfaces.** It is slipped over a foot brick, not glued,
  so a foot cover IS possible; its friction on each surface must be
  measured with the cover on (tilt test, brick as slider).
- **The robot starts on the bumpy mat** and goes forward across the
  course: the mat is the FIRST section. The order of the other two is
  not stated (OPEN); the grass section holds the ramp.
- **Walls 1.5 m apart** along the whole course ("bowling alley" walls),
  confirmed; hitting one is very problematic.
- **The grass covers the ramp.**
- **Grass thickness about 1.4 cm; cardboard 4-5 mm** (so the step from
  the cardboard up onto the grass is ~1 cm unloaded; the mat's base is
  0.3 cm with bumps to 1.2 cm).
- **All three sections are exactly 1 m.**
- **The yellow lab floor is very smooth, nearly identical to linoleum,
  but the course does not use it** (the robot starts on the mat).
- Consequences for the simulation (ours): (1) the course must START the
  robot inside the first section, whole body on the mat (today the core
  spawns on the start line with half the body behind it on the back pad:
  design task S10 becomes "spawn inside section 1", not a lab-floor pad);
  (2) the turf's unloaded height 1.4 cm exceeds the 1 cm step cap: use
  the loaded height (pile compressed under a foot, to be measured, design
  2.4) or raise the cap by the design's procedure; (3) section lengths
  stay 1 m: design task S11 is not needed; (4) the section order is
  partly fixed (mat first): a `--course-order` with the mat in slot 0 and
  the other two shuffled; (5) a printed foot cover is a second
  calibration (per-surface friction with the cover on), not a glued pad.

### 30 Oct 2026, first friction measurements (user; tilt test with an iPhone 18 Pro as the SLIDER, its front glass down)
- glass on **fake grass**: starts sliding at **10 deg** (tan = 0.18);
- glass on **the robot bricks** (three bricks side by side, full contact):
  **2.3-2.5 deg** (tan = 0.040-0.044);
- glass on **one brick covered with a sock** (half the phone's area in
  contact): **2.5-2.8 deg** (tan = 0.044-0.049);
- cardboard not yet measured, "less than fake grass"; the bumpy mat not
  measured ("we do not know how to test").
- **Caveat (ours):** friction belongs to a PAIR of materials, so these
  numbers are glass-against-turf and glass-against-brick; they do not
  give brick-against-turf, the value the simulation needs (`turf`
  preset 0.40, assumption). The brick must be the slider: brick on the
  turf sample, tilt the sample. The glass-on-brick result (0.04) shows
  the printed faces are very smooth. **OPEN (Q12):** what "the sock" is
  (a sock pulled over a foot brick?) and whether a cover like that is
  allowed on the feet, since gluing is not: it would change the foot's
  friction on turf and cardboard a lot.

### 29 Oct 2026, answers to our questions (user, afternoon)
- **Bump spacing: "around 2-3 cm"**, which we read as the gap between the
  edges of neighbouring bumps (assumption: the bumps are 2-3 cm wide, so a
  2-3 cm centre-to-centre distance is impossible); centre to centre that is
  about 4.5-6 cm, matching the photo estimate.
- **Mat base thickness: 0.3 cm.** So the top of the largest bumps is 1.2 cm
  above the floor and the base between bumps 0.3 cm.
- **The mat tiles will be taped to each other and to the floor** (fixed; no
  sliding of the section; taped edges).
- **The ramp will be a climb and a decline: 0.5 m up and 0.5 m down, both at
  10 degrees** (the user's assumption of the organisers' build). That is
  exactly our two-slope model with `ramp_run` = 0.5 m per side and no flat
  top; the crest is 0.5 x tan(10 deg) = 8.8 cm high. Since the fake grass
  section is about 1 m long and the ramp is 1 m long, the ramp probably IS
  the fake grass section, with the turf laid over it (assumption, to
  confirm).
- "The dense tile pattern" (our question 1) was not understood: most likely
  there is only one kind of tile and the denser look of the far tiles in
  `mat_01.jpg` / `mat_05.jpg`-`mat_08.jpg` is perspective on tiles turned
  90 degrees (assumption; working assumption: one pattern).
- "Strips" (our question 2) was not understood: see the open question
  below, reworded.
- **Later the same afternoon:** (1) all tiles are the same pattern; the
  denser look of the far tiles is perspective ("they are dense indeed":
  the user calls the bump field dense). (2) **The robot will walk ACROSS
  the lines (grooves) of the mat**: the bands run across the course, so a
  foot meets a groove roughly every 5-6 cm of travel and a dragged corner
  can catch a groove edge.

## 2. What the photos show (assumption unless the user confirms)

- The mat consists of black rubber-like tiles with parallel grooves that
  divide each tile into strips about 5 to 6 cm wide (fold hinges,
  (assumption)); the strips run along the long side of the tile.
- The bumps are rounded-triangular (Reuleaux-triangle) stepped pyramids,
  one bump at a time across a strip, laid in a loose zigzag with the three
  sizes mixed. Centre-to-centre spacing along a strip is roughly 4 to 6 cm,
  estimated against the 3 cm bump width (`mat_15.jpg`, `mat_16.jpg`). The
  bumps cover roughly a fifth to a quarter of the area; the flat base between
  them is exposed, so a brick corner can stand on the base and push against
  the flank of a bump.
- **Two tile patterns are visible:** the near tiles with the sparse large
  bumps above, and tiles further away (`mat_01.jpg` top, `mat_05.jpg` to
  `mat_08.jpg` top, the skyline in `mat_09.jpg` to `mat_12.jpg`) with a
  denser field of smaller pyramids, three to four across a strip. **OPEN:**
  whether both patterns are in the course and in what proportion.
- The tiles are laid two abreast (about 1.5 m wide in total, the lane width)
  and joined with black fabric tape across the seams; at least 2 m of mat is
  visible. Some tile corners and edges lift a little (`mat_01.jpg` top
  right shows a tile held up or curled). One tile (`mat_01.jpg`,
  `mat_05.jpg`, right) has a smooth recessed rectangle without bumps.
- The grooves between strips are a few millimetres wide and deep
  (assumption).
- The turf lies alongside the mat in these photos (left side), not in front
  of it; the floor under everything is yellow (the lab floor, vinyl or
  rubber, (assumption)). The photographed layout may be a storage layout,
  not the course order (assumption).
- The turf pile looks 2 to 3 cm long with a dark backing (assumption, from
  `mat_14.jpg` to `mat_18.jpg`).

## 3. Open questions for the user (29 Oct; answered items struck through)

1. ~~Tile patterns: answered, all tiles are the same (perspective).~~
2. ~~Walking direction: answered, the robot walks ACROSS the grooves.~~
3. ~~Mat base 0.3 cm; turf about 1.4 cm; cardboard 4-5 mm (answered 30
   Oct).~~ Still open: the turf's height under a loaded foot (the pile
   compresses; ruler beside a weighted brick).
4. ~~Bump spacing (answered: 2-3 cm gap).~~ Still open: the width of the
   bands between the lines (our estimate 5-6 cm).
5. ~~Mat taped to each other and to the floor (answered).~~ Still open: is
   the cardboard taped down or loose; is the turf fixed?
6. ~~Ramp 0.5 m up, 0.5 m down, 10 deg both (user's assumption); the
   grass covers the ramp (answered 30 Oct).~~ Still open: does the ramp
   start at the section's edge, and does its foot have a lip?
7. ~~All sections 1 m; the mat is first (answered 30 Oct).~~ Still open:
   which of cardboard and grass comes second.
8. ~~The robot starts standing on the mat (answered 30 Oct).~~ Still open:
   where the 3 m finish is judged: when the front of the robot, its
   centre, or its last part crosses the end of the third section (about
   0.8 m of travel, roughly 1.5 s at our speeds, PLAN.md 1.2).
9. Which touch sensor (lever microswitch, pressure pad, other), how it would be
   mounted on the foot brick and read by the Raspberry Pi.
10. Friction: a tilt test of a real foot brick, weighted to about one leg's
    load, on each surface (angle at which it starts to slide; tan(angle) is
    the friction coefficient), three repeats, edge down and face down. See
    `LAB_CHECKLIST.md` section 7.
11. ~~The yellow floor: very smooth, like linoleum, and NOT part of the
    course; the robot starts on the mat (answered 30 Oct).~~
12. "The sock": a printed tread cover for the foot (answered 30 Oct).
    Still open: is it allowed in the race, and its friction on each
    surface (tilt test with the cover on).

## 4. The robot's parts (photos of 29 Oct, `experiments/real_robot_photos/brick_01.jpg` to `brick_12.jpg`)

What the photos show (assumption unless the user confirms):
- The bricks are red 3D-printed hollow cubes, every face carrying a large
  circular opening (roughly 60 % of the face width) ringed by small screw
  holes; the shell walls look a few millimetres thick; edges sharp with a
  small chamfer. A brick standing on a face rests on the ring around the
  opening; an edge or corner is solid. The simulation's brick is a solid
  10 cm cube of 55 g (`body_mass` on the compiled model), so edge and
  corner contacts are represented, a face contact only approximately, and a
  mat bump under the opening would touch nothing on the real foot.
- `brick_01.jpg`: a shelf with at least 12 spare bricks. `brick_07.jpg` to
  `brick_09.jpg`: two units screwed together through the ring of holes.
  `brick_10.jpg` to `brick_12.jpg`: looking into a brick, a cylindrical
  insert with screws is visible (a hinge barrel or a servo mount,
  (assumption)). `brick_02.jpg` to `brick_04.jpg`, right: a box of red
  U-shaped frames and orange arms (hinge module halves, (assumption)).
  `brick_10.jpg` to `brick_12.jpg`, top left: boxes labelled "SERVOS".
- Still to measure or read (feeds the sim): brick edge length and mass
  (sim: 0.10 m, 0.055 kg), core edge length and mass (sim: 0.20 m, 1 kg),
  hinge module length and mass with its servo, wall thickness, the hole
  diameter, the material (PLA / PETG), the servo model printed on the
  "SERVOS" boxes.

**The servo (photos `experiments/real_robot_photos/servo_01.jpg` to
`servo_07.jpg`, 29 Oct): DFRobot SER0019, "DF Metal Geared 15 kg 180°
Standard Servo (DSS-M15)".** It is the servo the code already assumed
(`calibration.example.json`, `experiments/datasheet_servo.json`).
Datasheet values (retailer listings of the DFRobot sheet, 29 Oct; not
measured): operating voltage 4.8-7.2 V; stall torque 13.5 kg cm = 1.32 N m
at 6 V, 15 kg cm = 1.47 N m at 7.2 V; no-load speed 0.18 s per 60 deg =
5.82 rad/s at 6 V, 0.16 s per 60 deg = 6.54 rad/s at 7.2 V; stall current
1.8 A at 6 V, 2 A at 7.2 V; about 180 deg of travel, pulse 500-2500 us,
neutral 1500 us; metal gears; 54.5 x 20 x 47.5 mm; weight not listed
(weigh it). **OPEN:** the voltage the robot runs the servos at (6 V from a
regulator, or a 2S battery at 7.4-8.4 V, above the rated 7.2 V?), the
driver board and its update rate, and how many servos a robot carries.

**The head unit (core), photos `experiments/real_robot_photos/head_01.jpg`
and `head_02.jpg`, 30 Oct.** A blue printed cube (the 20 cm core) with
ventilation slots, rows of threaded inserts, a slotted lid labelled
"FLASHED V.1.2.3", and a small module with a lens in a mount on one side
(a Raspberry Pi camera, (assumption)). Through the lid: a Raspberry Pi
with two stacked boards and ribbon cables. In `head_01.jpg` a red hinge
module with a DSS-M15 servo is bolted to the core's side. The professor's
description, as relayed by the user: there is space for a battery; the Pi
cannot be accessed directly, an HDMI cable is needed; two HATs make it easy
to connect the servos, which plug into their sockets; photograph the
connectors to know which connector drives which servo; do not lose the IP
address; "Lily" can help with this. **The head unit HAS AN IMU (user, 30 Oct).**

**The board stack is the CI Group's own "RoboHat"** (verified 30 Oct from
the library source at https://github.com/ci-group/robohat, project
2022-2823-01 "RaspberryRoboHat_2", `robohatlib` v0.6.x; the repository's
`datasheet/` folder holds `DSS-M15.pdf`, our servo). Facts read from the
code, with the file they come from:
- Up to **two servo assembly boards** on plugs `PWMPLUG_P3` / `P4`
  (`Test.py`, `ServoAssembly.py`), each with a **PCA9685** 16-channel PWM
  chip at I2C 0x40 (`ServoAssembly.py`), so **32 servo channels**
  (`set_servo_multiple_angles` takes 32 angles). PWM **50 Hz**
  (`RobohatConfig.SERVO_DEFAULT_PWM_FREQ = 50`); pulse 500-2500 us over
  180 deg by default, angle 0-180 deg, commands outside the range are
  rejected, not clamped (`ServoData.py`, `ServoBoard.py`); the driver
  rewrites all 16 channels in one call every 1 ms by default
  (`DEFAULT_DELAY_BETWEEN_ACTION = 0.001`).
- **Each assembly board carries a MAX11137 SPI ADC that reads the servo's
  potentiometer voltage per channel and converts it to an angle** with a
  per-servo fitted formula (`ServoBoard.py`: "voltage of the potentiometer
  of the connected servo in volt", `do_servo_fit_formula_readout_vs_angle`).
  If the servos are wired for it, the robot HAS joint-angle feedback,
  which hobby servos normally lack. **OPEN: verify on the hardware** (a
  fourth wire from each servo? readout changes when the horn is turned by
  hand?).
- Servo power: DC/DC converters on the assembly boards with "power good"
  and short protection (1000 ms / 500 ms windows, `RobohatConfig.py`). The
  **servo rail voltage is not in the code: lab question** (6 V or 7.2 V
  decides the DSS-M15's torque and speed by 10 %).
- **Battery: a 3-cell lithium pack** (inference: percentage table 9.6 V =
  0 % to 12.6 V = 100 %, low threshold 11.24 V shuts the Pi down, high
  13.0 V; `RobohatConfig.py`), measured on top-board ADC channel 3,
  1 s interval, 5-sample median (`PowerManagement.py`).
- **IMU: Pololu MinIMU-9 v5** on the top board (`IMU.py` docstring):
  LSM6DS33 accelerometer + gyro (I2C bus 5, 0x6b) and LIS3MDL magnetometer
  (0x1e). Driver settings (`LSM6DS33.py`): 1.66 kHz output rate, no
  filter; the register values select +-16 g and +-1000 dps although the
  comments say +-2 g / 245 dps (verify at rest: gravity must read 1 g);
  `get_imu_acceleration()` / `get_imu_gyro()` return (x, y, z) as **raw
  counts x 0.1, not physical units** (a copy-paste from the magnetometer
  driver), so on the robot: g = value x 10 x 0.488 mg/LSB at +-16 g, dps =
  value x 10 x 35 mdps/LSB at +-1000 dps (to be verified). Our controllers
  need tilt in g and rate in rad/s (`TILT_SCALE`, `GYRO_SCALE`).
- Also on the top board: an ADC (0x34), an MCP23008 IO expander (0x20),
  buzzer, multicolour LED, EEPROM, a camera API (v0.6.0), a shutdown pin.
  Login user `robo` on Pi OS Bookworm; I2C and SPI enabled by the lab's
  `config.txt`; the `servo` and `robo` commands test the robot.
- **OPEN:** the servo rail voltage; whether the pot readout is wired;
  which plug (P3 / P4) and channel each of our 12 servos goes to
  (photograph the connectors, as the professor said); the password and
  the IP; what "flashed v1.2.3" is (robohatlib? the Pi image?); whether a
  team program may run alongside the lab's (`Robohat` must be the only
  user of the I2C bus).

**Batteries in the lab (photos `experiments/real_robot_photos/battery_01.jpg`
to `battery_07.jpg`, 30 Oct; a LiPo safety bag full of mixed packs):**
- a generic **LiPo 7.4 V (2S) 1500 mAh 25C** with a Deans T-plug and a
  3-pin balance lead (Dutch safety label; two of them visible);
- **Gens Ace 2200 mAh 7.4 V 60C 2S1P hard case, 16.28 Wh, XT60**
  (GEA22002S60X6, boxed): about 107-116 g by retailer listings (not the
  exact SKU; weigh it);
- **Tattu R-Line 750 mAh 95C "Version 1.0", 4 cells 14.8 V**, XT30 (a
  drone pack);
- **Ansmann Li-Ion 18650 1S3P 3.7 V 7800 mAh 28.8 Wh** (max 4.2 V, dated
  March 2015).
- **Conflict to resolve:** the RoboHat library's battery thresholds
  (shutdown below 11.24 V, full at 12.6 V, `RobohatConfig.py`) fit a
  3-cell pack, but every pack photographed is 2-cell (7.4-8.4 V), 4-cell
  or 1-cell. Either the robot's own pack is a 3S one not in the photos,
  the lab's flashed version uses other thresholds, or the 2S pack is read
  as "too low" and the Pi would shut down. **OPEN: which pack the robot
  actually runs on, its connector (XT60 / Deans / XT30) and whether the
  Pi accepts it.** For the simulation the pack is 0.1-0.15 kg of payload
  (`payload_mass`; the randomisation already draws 0-0.2 kg), and a 2S
  2200 mAh pack feeds 12 DSS-M15 for roughly 15-25 min of walking
  (assumption: 5-8 A average).

**User's answers, 29 Oct afternoon:** (1) a scale will be brought next
lab day; (2) the servo box label: answered above; (3) the two
units in `brick_07.jpg`-`brick_09.jpg` are both bricks, which can be
mounted to hinges, and **the +-45 degree knee mount exists**; (4) brick
dimensions and material will be measured next lab day (added to
`LAB_CHECKLIST.md` 7.6); (5) **there are plenty of bricks, and nothing can
be glued to a foot, now or probably ever**: foot pads are out
(`foot_friction_scale` stays 1, bare-plastic friction is what counts), and
a foot switch must be fixed mechanically (screw holes, clip, zip tie), not
glued.

## 5. Where these facts go in the code and the write-up

- Surface presets and the course default: `hexapod/terrain.py` (`TERRAINS`,
  `TERRAINS["course"]`), designed in `experiments/surface_design.md`.
- Ramp: `--ramp 10 RUN AT` and the training bands in `CourseRandomization`
  (`hexapod/evolve.py`).
- Foot switch realism: later `Scenario` fields (latency, bounce, threshold).
- Narrative and numbers: `METHODOLOGY.md` (course model section and 9.14,
  to be re-run on the real surfaces); status in `CLAUDE.md`.

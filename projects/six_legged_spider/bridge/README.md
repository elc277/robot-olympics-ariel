# The bridge to the real robot: lab guide

**Nothing here has ever touched the robot.** There is no hardware on the Mac. Every driver is
tested against fake chips written from the datasheets and from robohatlib's main branch
(commit 5203a65, read 31 Oct 2026). "Tested against a fake chip" is not "works on the robot".
No program here has yet run on the Pi, so expect the first day to find mistakes.

You do not need to read the code. Follow the sections in order, type the commands exactly, and
write down what the screen says. Read sections 1 and 2 before you go to the lab.

| section | what |
|---|---|
| 1 | Physical safety rules |
| 2 | What must be verified first |
| 3 | At home: the USB stick, a practice run |
| 4 | Getting it onto the Pi |
| 5 | The tools, in visit order, and what each result means |
| 6 | How to stop |
| 7 | Taking the results home |
| 8 | When something fails |
| 9 | Everything the lab must verify |
| 10 | Which gait |
| 11 | The files |

## 1. Physical safety rules

1. **A hand on the power cut whenever the servos have power.** That means the battery plug or an
   inline switch. Software cannot stop a robot whose Pi has died: the PWM chip keeps sending its
   last pulses by itself. The power board's button is not an emergency stop (`hardware.dox`: a
   press, three blinks and a release in a window). Two people is better: one at the plug, one at
   the robot.
2. **Robot on a box, every foot free, until `stand`.** The robot has no idea where its joints are
   before the first pulse, so each servo jumps to its position at full speed.
3. **Fingers out of the joints.** The datasheet servo gives 1.32 N m at 6 V.
4. **A stop makes the robot go limp, so it drops** (assumption until the first stop is seen). In
   `stand` and `run` keep your hands under the core and the floor clear of cables and bottles.
5. **Do not hold a load for long.** In the simulation a tripod stance holds the knees at stall.
   A stalled servo draws 1.8-2 A (datasheet). Between tests, feel the servos: hot means power off.
6. **Watch the battery yourself.** These tools do not shut anything down on low voltage unless
   `battery_min_volts` is set, and it starts as `null` because the pack is unknown. Check with the
   multimeter between runs and ask the lab what the lowest safe voltage is for that pack.
7. **Everything off in this order:** the stop command, `sudo shutdown -h now`, wait for the Pi to
   go quiet, then unplug. In an emergency just pull the plug.
8. **It is the lab's Pi.** Ask before changing `/boot/firmware/config.txt`, upgrading packages,
   adding a user to a group or stopping a program you did not start.
9. **Three flags switch a protection off:** `--allow-unverified`, `--ignore-bus-users`,
   `--no-guard`. Use one only if you can say what it gives up.

## 2. What must be verified first

Before the first pulse:

- The lab allows our own program on the Pi (`LAB_CHECKLIST.md` 7.6).
- You know where the power cut is, and you have tried it with the robot idle.
- `stop.py` works from a fresh login (section 4.5).
- `check` passes, no other program is on the buses, and you know which pack is plugged in.
- You have moved each hip and knee by hand and know its mechanical limits. The simulated hinge has
  no limit, and hips of a stiff gait reach -84 deg.

After the first pulse, on the first joint:

- **After the stop, feel the joint: limp, holding or jumping?** The whole stop rests on "limp".
  Holding or jumping: cut the power, do not go on, report it.

Before the first walk:

- The body matches the gait file: five of the six files are the 45 deg knee, 2 thigh bricks, 1 lower leg
  brick, 2 spine spacers; `race-clean-cpg-short.json` is the short body: 0 thigh bricks, 1 lower leg
  brick, 1 spine spacer. No software can check this.
  `python3 -c "import json; print(json.load(open('gaits/race-cpg-24.json'))['morphology'])"`
- All 12 joints `verified`, the IMU `verified`, `stand` holds a tripod.

The full list of what is only assumed is in section 9.

## 3. At home, before the visit (on the Mac)

The commands here run in the project folder: `cd "$HOME/Desktop/Research Robotics"`.

**A new gait file**, only if you need one (`gaits/` already holds six, section 10):

```bash
uv run python -m bridge.export runs/<run> -o gaits/<name>.json
uv run python -m bridge.export runs/<run> -o gaits/<name>.json --steering-gain 2   # CPG only
```

**Check it in the simulator.** `exact` means the Pi's code gives the same commands as training, to
the last bit; `raw` and `loop` also go through the real sensor arithmetic and the real loop.

```bash
uv run python -m bridge.dryrun gaits/race-cpg-24.json --terrain race flat
uv run python -m bridge.dryrun gaits/race-cpg-24.json --terrain race --mode raw
uv run python -m bridge.dryrun gaits/race-cpg-24.json --terrain race --mode loop
```

Good: exit code 0, `EXACT` or `AGREES` in the output. Bad: `DOES NOT AGREE` and exit code 1, so do
not take that file to the lab. The dry run says nothing about the real robot.

**Fill the USB stick** (FAT or exFAT; put its name in the first line). The `COPYFILE_DISABLE=1` keeps
macOS's extra files out of the archive. The archive holds `bridge/` and `gaits/` and never
`robot.json`, so unpacking it on a later visit keeps what `identify` wrote.

```bash
STICK=/Volumes/NAME_OF_THE_STICK
COPYFILE_DISABLE=1 tar --exclude __pycache__ --exclude bridge/dryrun.py --exclude bridge/export.py -czf "$STICK/bridge_run.tar.gz" bridge gaits
mkdir -p "$STICK/wheels"
python3 -m pip download smbus2 --no-deps -d "$STICK/wheels"
python3 -m pip download numpy==1.26.4 --no-deps --only-binary=:all: --platform manylinux_2_17_aarch64 --python-version 3.11 -d "$STICK/wheels"
```

The two wheels are for a Pi without internet. The wheel commands have not been run yet, and the numpy
one assumes a 64-bit Pi OS with Python 3.11 (assumption). `dryrun.py` and `export.py` stay on the
Mac: they need the simulator.

**Practise every tool on fake chips.** Nothing moves, and `--fake` needs no robot:

```bash
uv run python -m bridge.lab check --fake --seconds 2
uv run python -m bridge.lab identify --fake --channels 3
uv run python -m bridge.lab imu --fake
uv run python -m bridge.lab scale --fake
uv run python -m bridge.lab sine --fake --fake-pots --segment-seconds 3
uv run python -m bridge.lab stand --fake --hold-seconds 1
uv run python -m bridge.lab run gaits/race-cpg-24.json --fake --cap 3
```

To see `imu` fail on purpose: `--fake-flip gyro_z`.

**Look at the zero pose.** `identify` asks you to set it: all hinges at zero, as in the simulator.
Look at the model on the Mac (`uv run python -m hexapod.replay runs/<run> --video` writes an mp4 into
the run's folder) and bring a picture.

**Bring:** the stick, a keyboard and an HDMI cable with the right plug for the Pi (the model is
unknown), a multimeter, a protractor, a ruler, a kitchen scale, a box for the core, tape, a phone
that films at 240 fps, and `LAB_CHECKLIST.md`.

## 4. Getting it onto the Pi

### 4.1 Log in by HDMI

Plug in the screen and the keyboard. The user is `robo`; the password is the lab's ("Lily" helps).
Then write down the address, and do not lose it:

```bash
hostname -I
```

### 4.2 Copy by USB stick

```bash
lsblk                                   # find the stick: usually sda1
sudo mkdir -p /mnt/stick
sudo mount -o uid=$(id -u),gid=$(id -g) /dev/sda1 /mnt/stick
mkdir -p ~/bridge_run
tar -xzf /mnt/stick/bridge_run.tar.gz -C ~/bridge_run
cd ~/bridge_run
cp -n bridge/robot.example.json robot.json
```

If the desktop has opened the stick by itself it is under `/media/robo/`, and you use that path in
place of `/mnt/stick`. `cp -n` never overwrites: `robot.json` holds your results from then on.

### 4.3 Or copy by network

Once the Pi and the Mac can see each other, on the Mac (PI is the address from 4.1):

```bash
rsync -a --exclude __pycache__ --exclude dryrun.py --exclude export.py bridge gaits robo@PI:~/bridge_run/
ssh robo@PI
cd ~/bridge_run && cp -n bridge/robot.example.json robot.json
```

### 4.4 Check Python, numpy and smbus2

```bash
cd ~/bridge_run
python3 --version; uname -m
python3 -c "import numpy, smbus2; print('ok', numpy.__version__)"
```

If it prints `ok`, go to the next step. If it names a missing module, unpack its wheel beside `bridge/`,
one module at a time. The tools find it there, without `pip`, which Bookworm refuses outside a virtual
environment (assumption):

```bash
python3 -m zipfile -e /mnt/stick/wheels/smbus2-*.whl .
python3 -m zipfile -e /mnt/stick/wheels/numpy-*.whl .
```

Copied by network instead of a stick: the two wheels are in `experiments/lab_usb/wheels` on the Mac (downloaded 1 Nov, checksums match PyPI, untried on a Pi). From the project folder on the Mac, `rsync -a experiments/lab_usb/wheels robo@PI:~/bridge_run/`, then on the Pi use `wheels/` in place of `/mnt/stick/wheels/` above.

The numpy wheel only fits `aarch64` and Python 3.11. Otherwise, with internet: `sudo apt install
python3-numpy`, after asking. Neither way has been tried on a Pi. `spidev` is needed only for the
potentiometers, and without it their log columns stay blank.

Then the first real test of the code on this Python. This touches no chip:

```bash
python3 -m bridge.lab check --fake --seconds 2
```

Any `SyntaxError` or `AttributeError` here means the Pi's Python or numpy differs from what was
assumed: copy the output home and stop. Nothing has been lost.

### 4.5 A second terminal, and practise the stop

You need a second terminal you can type in at once. By HDMI: a second window on the desktop, or
Ctrl-Alt-F2 and log in again (Ctrl-Alt-F1 goes back). By network: a second `ssh robo@PI`. From that
fresh login, in the home folder, with everything idle:

```bash
python3 ~/bridge_run/bridge/stop.py
echo $?
```

Good: it names the boards that answered, and `0`. Exit code `3` and `CUT THE POWER`: read section 6.
If this does not work, nothing moves today.

## 5. The tools, in visit order

Always start in `cd ~/bridge_run`. Logs go to `lab_logs/`.

| step | tool | moves? | what you get |
|---|---|---|---|
| 1 | `check` | no, chips asleep | versions, I2C map and clock, chip registers, loop timing for 30 s, battery |
| 2 | by hand | no | rail voltage, which pack, masses, which socket is which servo |
| 3 | `identify` | +-5 deg, per channel | writes `robot.json`: joint, sign, trim, limits, `verified` |
| 4 | `imu` | you move it | rest values, 1 g, every sign and how far off its axis each motion lands; suggests a right-angle mount |
| 5 | `scale` | one joint, +-30 deg | real degrees per commanded degree, by protractor (nothing else can see it) |
| 6 | `sine` | one leg | measured gain and lag beside the predictions per servo model (review lever 3) |
| 7 | `stand` | all 12, slowly | does the body stand, on six legs and on a tripod (lever 4) |
| 8 | `run gaits/x.json` | walks | CSV, summary |

The review's lever 8 puts `sine` before `imu` for the first hour; they do not depend on each other.
It plans steps 1-6 for the first visit (about 40 minutes by its estimates) and `stand` and `run` for
the second, about a week later (assumption). Twelve joints with trims and limits will probably take
longer than its 5 minutes for the map (assumption). Short of time: `identify` only the two L2 joints,
because `sine` needs no more.

Every motion asks you to type `MOVE`. Anything else stops with nothing moved. Add `-h` to any tool
for its options; `echo $?` after a tool gives its exit code (section 8).

### Step 1: `check` (nothing moves)

Robot supported: the chips are put to sleep, so anything a lab program was holding goes limp.

```bash
python3 -m bridge.lab check
```

| line on the screen | good | otherwise |
|---|---|---|
| `other programs on the robot's buses` | `none found` | section 8 |
| `I2C bus 1` | `0x40` and `0x20` (P3), and `0x41`, `0x21` if P4 is fitted (assumption: the library's defaults) | addresses differ: set them in `boards`, section 8 |
| `I2C bus 5` | `0x6b` (IMU), `0x34` (battery ADC) | no IMU means no walking: every gait here reads it |
| `device tree clock` | write it down, 100 or 400 kHz | |
| `DC/DC power good bits` | proves nothing by itself, see section 9 item 3 | |
| `WHO_AM_I` | `0x69` | not the chip the code assumes: stop, photograph it |
| `battery` | close to your multimeter | a wrong scale is a finding: write down both |
| `loop_ms_p99`, `overruns` | well under 20 ms, overruns 0 | see below |

A burst takes 4.5 ms at 100 kHz, by arithmetic. If `overruns` is not 0 or `loop_ms_p50` nears 20 ms,
bring the numbers home: the loop stops itself after 25 late ticks in a row. The review found 25 Hz
still walks in the simulator and 10 Hz does not, for the network.

### Step 2: by hand

Multimeter on a servo connector (the rail voltage, idle and later with six knees loaded). Which pack,
how many cells. Weigh the core with battery and boards, one hinge with its servo, one brick.
Photograph which socket drives which servo. Mark the robot's nose with tape: **front** and **left**
below always mean as seen from behind, looking at the nose. Legs are numbered 1 (front) to 3 (rear).

### Step 3: `identify` (one servo at a time, +-5 deg)

Core on the box, every foot free.

```bash
python3 -m bridge.lab identify                 # all 16 channels of board P3
python3 -m bridge.lab identify --channels 3 7  # only these
python3 -m bridge.lab identify --board P4      # the other board
```

For each channel: type `MOVE` (or `skip`, or `quit`) and the servo wiggles. Then:

1. Which joint moved? Type its name, such as `L2_hip`, or `none`.
2. Did the foot go forward (hip) or up (knee)? `y` or `n`. This sets the sign.
3. Type small changes, at most 5 deg at a time, until the joint is in its zero pose, then Enter.
4. The servo goes limp. Move the joint by hand to both ends, and type the lowest and highest safe
   angle (the zero pose counts as 90 + trim). Enter without a number leaves it **unverified**, and
   `run` will refuse it.

It saves after every joint, so a stop loses nothing. What you answer replaces the guess from the
example file on that channel; only an entry already `verified` is kept against you: take that out of
`robot.json` by hand if it is wrong. Nothing moves on the whole board: section 9 item 3.

**After the first joint, go through section 2 again.** Then feel the joint.

### Step 4: `imu` (no servo moves; you move the core)

Every gait file here reads the IMU, and a wrong sign can lose the race: in the review's simulated test
on `race-ds-legs`, a flipped gyro sign gave 7 of 7 did-not-finish.

```bash
python3 -m bridge.lab imu
```

Stand the core level on the mat, nose forward. It asks for three motions: lift the front about 20 deg
with the rear edge on the mat, lift the left side with the right edge on the mat, then turn left about
90 deg flat on the mat. Tilting a board with the core on it is probably cleaner than by hand (assumption).

| result | meaning | do |
|---|---|---|
| `ALL SIGNS AND AXES PASS`, exit 0 | mount, signs and 1 g agree with the simulator | answer `y` to mark it verified |
| `FAIL` and a suggested `body_from_chip` | the mount in the file is wrong | `y` writes it, still unverified: run `imu` again |
| `NOT ABOUT 1 g` | wrong range, or a different chip | stop and write down the registers it printed |
| suggestion refused, or `redo the lifts more cleanly` | the motion was not clean: a sideways lift also fails | redo, square to the nose |

Each motion must land within 15 deg of its axis and the rest reading within 10 deg of z (both
(assumption), the numbers are printed). The suggestion is the nearest mount at multiples of 90 deg; a
board sitting otherwise needs its matrix written by hand, and is judged the same way. **This is the only
check of the accelerometer's x and y signs**: the dry run cannot see them.

### Step 5: `scale` (one joint, +-30 deg)

Leg free, protractor on the joint.

```bash
python3 -m bridge.lab scale                    # L2_knee; --joint L1_hip for another
```

It moves to +30 and to -30 deg, and asks what the protractor reads each time. Only the difference
counts, so the protractor's zero may be anywhere. `PASS` is within 3 % of one real degree per
commanded degree (assumption: how well a hand can read). `OFF`, exit 1: every swing of every gait is off
by that much. Nothing corrects it yet: bring the number home. Section 9 item 5 says why it matters.

### Step 6: `sine` (one leg, 60 s)

Core on the box, leg L2 free. For measured numbers set `"pots": true` in `robot.json` first, if `check`
then shows potentiometer values that change when you turn a horn by hand. Otherwise film the leg at
240 fps from the side.

```bash
python3 -m bridge.lab sine
```

It prints the simulator's prediction per servo model beside what it measured:

| | soft (ARIEL) | datasheet | geared | weak |
|---|---|---|---|---|
| hip, 0.8 Hz: gain / lag | 0.21 / 273 ms | 1.03 / 8 ms | 1.04 / 12 ms | 1.04 / 12 ms |
| hip, 2 Hz: gain / lag | 0.08 / 125 ms | 0.83 / 138 ms | 0.68 / 154 ms | 0.58 / 153 ms |
| knee step: t63 / t90 | 1.08 / 2.4 s | 0.14 / 0.18 s | 0.16 / 0.20 s | 0.20 / 0.28 s |

These are simulator predictions, not measurements. Gain near 0.2 at 0.8 Hz would mean the soft servo;
near 1 means a stiff one, then the 2 Hz row and the step separate the stiff models. Gain above 1 at 0.8 Hz
is partly how the prediction was computed. Bring the log home: gaits do not transfer between servo
models, so this decides which training is worth running. A stop part way prints `not reached` or `cut
short`, and the log is still saved.

### Step 7: `stand` (all 12 servos, slowly)

**Second visit, in the plan.** All feet on the floor, hands under the core, someone at the plug.

```bash
python3 -m bridge.lab stand
```

It goes from zero to knee -0.45, to -0.9, lifts tripod B (R1, L2, R3), and back. Read the gap under the
body with a ruler at each hold, and the rail voltage on the multimeter.

Predicted by the simulator at its 3.76 kg, on the tripod at knee -0.9: gap 3.55 cm at a stall torque of
1.32 N m, 1.78 cm at 1.0, 0.67 cm at 0.8. A gap well under 2 cm, or a robot that does not lift or does not
hold the tripod, means do not walk: the body or the stance has to change first. Bring the numbers home.

### Step 8: `run` (the walk)

No gait is cleared to race (section 10). In this order, with a person beside the robot:

```bash
python3 -m bridge.lab run gaits/speed-geared-steer2.json --cap 5     # on the box, feet free: see the rhythm
python3 -m bridge.lab run gaits/speed-geared-steer2.json --cap 2     # on the floor, about 1 m straight
python3 -m bridge.lab run gaits/speed-geared-steer2.json --cap 6     # 3 m, then the course
```

Type `MOVE`: each servo jumps to zero, one every 0.1 s, and it holds. Place the robot still on the
start line (at most 120 s, then it stops by itself). Type `GO` and Enter: anything typed before the hold
began is thrown away. It walks until the cap (default 30 s) and **does not stop at the finish line**: the
simulator's time is about 4 s for 3 m, so catch it, or keep the cap short. Over 60 deg of tilt also stops
it.

`stopped: run_cap` and exit 0 is a normal end. Read the next lines: `overruns` and `failed IMU reads`
should be 0, and `ticks with a clipped joint` tells how often a joint hit its limit. A gait that turns or
walks backwards most likely has a wrong sign: go back to `identify` for that leg. Gates (lever 5): stand,
1 m straight, 3 m on the real course. Then a network; one that has not walked 3 m on the real course by the
last visit does not race, and the CPG does.

## 6. How to stop

In the terminal of the tool: **Ctrl-C.** Ctrl-\\ and Ctrl-Z stop it too, and so does a dropped SSH
connection. From any other terminal:

```bash
python3 ~/bridge_run/bridge/stop.py
```

This is the same as `cd ~/bridge_run && python3 -m bridge.lab stop`, which only works with the `cd`:
without it a fresh login gets `No module named bridge`, no chip is touched and nothing says so loudly,
because the project is not installed. (`~` assumes the same user that copied the files.) Motion tools
print the exact line for this Pi. It asks nothing, and needs neither a good `robot.json` (it falls back to
the default addresses, P3 0x40 and P4 0x41, and says so) nor the IMU's bus.

**`CUT THE POWER` on the screen, or exit code 3: cut the power now.** A stop could not be written.

What ends in the one stop path: Ctrl-C, Ctrl-\\, Ctrl-Z, SIGTERM, a dropped SSH connection, any exception,
the overrun limit, the hold limit, the run cap and an IMU a gait or the tilt stop depends on going bad
(failed, frozen, reset, or over 20 % of the last 50 reads). The stop sets the signal lines low, waits one
PWM period and puts the chip to sleep.

What it cannot do:

- **A dead Pi.** The PCA9685 keeps sending its last pulses. Use the power cut. The Pi's hardware
  watchdog is not used: a reset leaves the chip pulsing through the boot (assumption: a Pi reboot does not
  reset it), and takes the machine away for a minute.
- **Know the line really went low.** "Acknowledged" is all software can know: only your eyes or a scope
  say so. It names the boards that acknowledged and those that did not. If none did, or a board the map
  uses did not, it prints `CUT THE POWER` and exits 3. A board outside the map that answers nothing cannot be
  told from no board at all: it is named, and the exit code stays 0.
- **A killed tool without a guard.** `run` starts a second process, the guard: from the first pulse of the
  hold on, if the walking process is killed or hangs for 1 s, the guard stops the chips and tells the
  terminal; if its stop fails it says `CUT THE POWER` and exits 3. How long a write blocks on a stuck bus is a
  lab question: the guard's first line goes out before its first write for that reason. It is tested with
  a real second process on fake chips. `stand`, `sine`, `scale` and `identify` have no guard: a `kill -9` of
  one leaves its last pulses running.
- **A second program.** If another program is still running, it can wake the chips again. Kill it too.

## 7. Taking the results home

Copy `lab_logs/` and `robot.json` at the end of **every** visit:

```bash
cd ~/bridge_run
mkdir -p /mnt/stick/visit1
cp -r lab_logs robot.json /mnt/stick/visit1/
sync
sudo umount /mnt/stick
```

Or from the Mac, in the project folder: `mkdir -p experiments/results/lab_visit1`, then `scp -r
robo@PI:~/bridge_run/lab_logs robo@PI:~/bridge_run/robot.json experiments/results/lab_visit1/`. Leave
`robot.json` on the Pi as well: the next visit starts from it. The CSV of a walk has one row per
tick: time, command and servo angle of each joint, raw and converted IMU, potentiometers, battery. The
tilt filter can be re-run from it at home. Then put the numbers in `experiments/real_course.md` with the
date, and `calibration.json` from `sine`.

## 8. When something fails

Exit code (`echo $?`):

| code | meaning | do |
|---|---|---|
| 0 | it finished and passed | next step |
| 1 | a check failed, or a run stopped early | read the last lines |
| 2 | refused before anything moved | read the `error:` line, below |
| 3 | **a stop could not be written** | **cut the power**, then report it |

| on the screen | meaning | do |
|---|---|---|
| `No module named bridge` | wrong folder | `cd ~/bridge_run` |
| `No module named numpy`, `smbus2 is not installed` | not on this Pi | section 4.4 |
| `another program is on the robot's buses` | two programs would fight over the PWM chip | ask the lab, stop it, try again. `--ignore-bus-users` only if you know it is harmless. The tools see another user's process only by its name (`robohat`, `SerTest`) |
| `Permission denied` on `/dev/i2c-1` | this user may not use the bus | `ls -l /dev/i2c-*`; ask the lab about the `i2c` group |
| `No such file` on `/dev/i2c-5`, or `IMU: not available` | that bus is not switched on | ask the lab: `config.txt` is theirs |
| `the map uses board P4, but no PCA9685 answers there` | that board is not there, or not at that address | "Editing `robot.json`" below |
| `Nothing moved on this board` | servo power may not be on | set `"expander_init": true` in `robot.json`, section 9 item 3 |
| `not confirmed: nothing moved` | you typed something other than `MOVE` | run it again |
| `refusing to walk: N of 12 joints are unverified` | `identify` is not finished, or limits were left empty | `identify --channels ...` for those joints |
| `refusing to walk: ... reads the IMU and its mount is unverified` | `imu` has not passed | step 4 |
| `error: unverified` in `scale`, `sine`, `stand` | same | `identify` first |
| `outside ... limits` in `scale` | the test goes past what you typed | `--degrees 15` |
| `stopped: hold_limit` | nobody gave go in 120 s, or the IMU never held still; the line after says which | place it faster, or see the reason |
| `stopped: large_tilt` | over 60 deg of tilt | look at the robot; check `imu` |
| `stopped: overrun_limit` | 25 late ticks in a row | bring the log home; close other programs |
| `stopped: imu_failed`, `imu_reset` | the IMU failed, froze or was reset during the run | check its cable; bring `imu_failures` and `imu_register_glitches` home |
| `stopped: battery_low` | under `battery_min_volts` | change the pack |
| a servo still holds after a stop | the assumption about the stop is wrong | cut the power and report it |

### Editing `robot.json`

`nano robot.json`; Ctrl-O saves, Ctrl-X leaves. Every tool says which entry it dislikes. If the file is
past saving, `cp bridge/robot.example.json robot.json` starts over, and you lose what `identify` wrote.

The boards' addresses are the library's defaults, P3 0x40 and P4 0x41, (assumption) until `check`'s
I2C map and the DIP switches say otherwise. Under `boards` an entry holds only what differs, and `null`
takes a board out (JSON has no hex; 0x41 is 65). One board, at 0x41: `"boards": {"P3": {"pwm_address":
65}, "P4": null}`. Two boards swapped: `{"P3": {"pwm_address": 65}, "P4": {"pwm_address": 64}}`. A board
taken out is not stopped by anything, so never take out one that is plugged in.

## 9. Everything the lab must verify

Each of these is an assumption or inference in the code, in rough order of risk:

1. **What the servo does when the signal line is held low and the chip sleeps.** The stop relies on
   it going limp. After any `identify` or `sine`, feel the joint. With INVRT set a "full OFF" would
   leave the line HIGH (datasheet), so the stop first asserts MODE2 and then writes full ON, which by
   the datasheet is pin LOW. Worth one look with a scope if there is one: that the line is LOW after
   a stop, including one that lands during a pulse (the stop waits one PWM period before sleeping
   because the datasheet does not say what a sleep mid-pulse does).
2. **Pulse polarity.** The driver keeps the library's INVRT, OUTDRV, ON = 0, OFF = 4095 - ticks. That
   only makes a 500-2500 us pulse if the board passes the pin to the servo uninverted (inference).
3. **Servo power without the library.** robohatlib never switches the rail by name: expander pins 0-3
   are inputs read as power good, so the rail should be on when the power board is on (inference).
   The hole in that: its init also turns GP4-GP7 into outputs driven low, GP7's function is unknown,
   so nothing has shown that servos move without that init. **If `identify` moves nothing, set
   `"expander_init": true`, whatever `check`'s power-good bits read**: without the library's pull-ups
   those bits may float, so `1111` or anything else proves nothing. It repeats the library's expander
   writes and no more. The library itself is never started, because its `PowerManagement` runs `sudo
   shutdown -h now` under 11.24 V, and every pack photographed is 2S, 4S or 1S.
4. **The first pulse.** With no feedback, each servo jumps to zero at full speed when pulses start.
   `run` and `stand` stagger them 0.1 s apart. Legs near zero first, robot supported.
5. **The scale of every joint swing.** It rests on the PCA9685's clock (25 MHz nominal; a spread of
   23-27 MHz is from memory, not found in the Rev. 4 text) and on the servo really moving 180 deg over
   500-2500 us. Trim fixes the centre, not this scale, and `sine` cannot see it: its potentiometer line
   is a fit to the same commands, so a scale error disappears into the fit, and a sine gain off by a
   few percent would be read as a servo-model effect. Nominal 2500 us is 2498.6 us at 25 MHz, 2715.8 us
   at 23 MHz; nominal 500 us is 465.4 us at 27 MHz. `scale` measures real degrees per commanded degree
   by protractor; a scope on the line at 1500 us says how much of it is the clock. Simulated cost
   (nominal race, 15 s): 7 % either way changes the time little and the lane more (race-ds-legs 1.72 m
   to 2.74 m at 0.93; speed-geared-steer2 3.53 m to 2.16 m at 1.07); the review saw 2 of 7 DNF on
   race-ds-legs at -4 % clock. Nothing corrects it yet: bring the number back to the Mac.
6. **The mount of the IMU** (`imu` finds it; a right-angle mount is (assumption), and its two limits
   are too) and whether the chip really is on bus 5 at 0x6b, range as the registers say (`imu` prints
   them; 1 g at rest settles it).
7. **How the IMU fails.** The loop treats the same 12 bytes on 4 reads in a row, an all-zero burst and
   range registers wrong on two reads running as a dead chip. That no live chip repeats its 12 bytes at
   1.66 kHz is (assumption), like the 20 % share of failed reads, and how noisy the bus is under servo
   current: read `imu_failures` and `imu_register_glitches` (wrong once, right when read again) in the
   summary. A start needs `--rest-seconds` of unbroken good reads after go: with reads failing it says
   so while it waits, and stops at the hold limit.
8. **Current.** `hardware.dox` limits each of the four DC/DC groups to 5 A, and its groups (channel % 4)
   disagree with `PowerMonitorTimer` (channel // 4). The review estimated up to 7 A in a group. The
   example wiring keeps 3 servos and at most 2 knees (one of each tripod) in a group under both.
9. **Bus clock and timing**: `check` reads the device tree's clock (`config.txt` 400 kHz, the code's
   def 100 kHz; bus 5's overlay may run at 100 kHz, assumption) and times the real loop.
10. **The flashed version.** The lid says "FLASHED V.1.2.3". Everything here follows GitHub's main.
11. **Another program on the bus.** The tools look in `/proc` for any process with `/dev/i2c-1` or
    `-5` open, and refuse. They can only see another user's process by its name (`robohat`,
    `SerTest`); run them under the same user as the lab's programs. Two programs writing the PWM chip fight.
12. **Potentiometers.** Whether the fourth wire exists, how long a read takes (`check` with
    `"pots": true`), and each servo's voltage line (`pot_per_volt`, `pot_offset`; the library's default
    is one fit). `sine`'s lag pairs each command with the next tick's read, as the predictions do; a
    film needs the same care, or it reads one tick off.
13. **Battery scale** (the library's formula; `battery_min_volts` is null until the pack is known).
14. **The tilt filter's time constant** was picked on simulated motion. Real vibration may want
    another one; the CSV has the raw counts to re-run it offline.
15. **Pi OS Bookworm, Python 3.11** (assumption), and the Pi's numpy. The code parses as 3.11; no 3.11
    interpreter was run, and it has only ever run on the Mac's numpy. The first command of section 4.4 is
    its first test.
16. **Where the IMU sits relative to the core's centre.** The simulated specific force is at the core
    body's inertial position, the middle of its box, which is 0.1 m forward of the body's origin
    (walking, the origin reads 0.12, 0.01, 0.18 g rms differently on x, y, z).
17. **Low battery.** Without the library there is no software shutdown; the power board's own cut-off
    (2 % by `hardware.dox`) stays, and pressing its switch no longer shuts the OS down cleanly.

## 10. Which gait

**No gait is cleared to race**: none has run on a robot, and the four gaits in this table break the leg rule on `race`. Numbers are the
simulator's, nominal `race`, 30 s (`bridge.dryrun`, mode exact). The last three columns cover the whole
30 s, about 30 m of travel on the three fast gaits, not the 3 m.

| file | what | 3 m | body | legs | lane |
|---|---|---|---|---|---|
| `speed-geared-steer2.json` | stiff CPG, **the bring-up gait** (lever 5); never trained with steering 2 | 4.14 s | 0.2 cm | -1.8 cm | 2.91 m |
| `race-cpg-24.json` | stiff CPG trained on `race` | 3.5 s | 0.7 cm | -0.5 cm | 1.35 m |
| `race-ds-legs.json` | network, datasheet servo; do not run before `imu` passes | 3.06 s | 2.5 cm | -1.6 cm | 1.65 m |
| `race-legs-soft.json` | network on ARIEL's soft servo; **not a candidate**, its file says so too | 11.7 s | 2.6 cm | -0.4 cm | 1.36 m |

Gaits do not transfer between servo models (lever 3): `sine` says which model is true before any of
this means much.

**Also in `gaits/`: `race-clean-legs.json` and `race-clean-cpg-short.json`**, exported on 31 Oct. Their runs have
stopped. Neither champion has changed since the export, but `race-clean-legs-forever` was continued after it, so its `best.json` differs and a dry run of `race-clean-legs.json` says stale (best.json HAS CHANGED). Export that one again to clear this. Dry-run them (section 3) before a walking visit. Export again whenever a run is continued, for example `uv run python -m
bridge.export runs/race-clean-legs-forever -o gaits/race-clean-legs.json`. An export of that run gave
3.48 s, body 3.4 cm, legs +1.8 cm, lane 1.45 m, with no rule flag, on the same nominal `race`, and
`race-clean-cpg-short-forever` gave 4.04 s, body 2.4 cm, legs -0.4 cm, lane 1.28 m. Both are simulator numbers
on an assumed stiff servo (`METHODOLOGY.md` 9.18 has the 12 random courses). The first real walk stays a CPG
(lever 5).

`bridge.dryrun --mode raw` and `--mode loop` exit 1 when a run does not agree with the training rollout
(a lost race, a time or forward distance far off, or large sensor errors against the true values in the
same rollout; the lane is printed but not judged, it swings by metres between runs that agree). In `loop`, a
gyro axis with the wrong sign fails on every gait tested. An accelerometer x or y with the wrong sign alone does not: its
tilt error stays inside a healthy run's, so `imu` is the only check of those two. Simulator only.

## 11. The files

| file | where | what |
|---|---|---|
| `export.py` | Mac | `best.json` to a gait file in `gaits/` |
| `dryrun.py` | Mac | a gait file in the simulator: `--mode exact`, `raw`, `loop` |
| `gait.py` | Pi | the gait runtime and `CommandShaper` (clip, slew, steering) |
| `mapping.py`, `robot.example.json` | Pi | wiring: board, channel, sign, trim, limits, `verified` |
| `imu.py` | Pi | LSM6DS33 decode, mount, tilt filter, heading |
| `hardware.py` | Pi | PCA9685, LSM6DS33, battery ADC, potentiometers, expander (read-only) |
| `safety.py` | Pi | the one stop path, the guard process |
| `loop.py` | Pi | `ControlLoop`, the CSV log; the same code in the dry run |
| `fake_hw.py` | both | fake bus and chips; `--fake` |
| `lab.py` | Pi | one tool per lab step |
| `stop.py` | Pi | the stop, from any folder |

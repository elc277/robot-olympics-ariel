# Course model: final design specification (PLAN.md item 0)

Date: 17 Oct 2026. Base: Design 1 (judges' preference), with the grafts both
judges asked for (runway sizing, foot-pad fold-in, seam/ray/step contact
tests, stored-champion guards over the perturbed scenarios, the `qpos0`
shift for a raised start surface, systematic ramp sampling + rotated
permutations, D3's draw ordering, a lane column, the parallel champion check
as its own task) and every flaw they named resolved against the code and
against probes run on this machine (MuJoCo 3.14.0, ARIEL `fdf454c`).

## 0. Facts verified for this design (17 Oct, scratchpad/phase1/final/)

| fact | how | result |
|---|---|---|
| Forward axis at t = 0 | `HexapodSim._heading()` on `short` and the `fast-l` body | forward = world **+y**, left = **-x**; the core starts at (0, 0) |
| Race body at spawn (fast-l: 2 thigh bricks, knee 45, 2 spacers) | corners of every robot box | x in [-0.600, 0.600], **y in [-0.321, 0.521]**, lowest corner z = 0.010 (ARIEL's 1 cm spawn margin), core z 0.1307; bounding spheres y in [-0.337, 0.537] |
| Belly points per clearance call | `_body_points` | 974 (7 belly geoms) on the race body, 582 on `short` |
| One box geom per static child body: move | `probe_mut.py` A1/A2 | `geom_pos` writes (4 mm, 30 cm, park at -5 m -> surface) are honoured with **no bookkeeping** |
| rotate | A3 | needs `geom_sameframe[g] = 0` (compiled value 3; with 3 the rotation is ignored); then `mj_ray` hits the slope exactly (0.25 tan 15 deg = 0.066987) and a ball rolls down |
| resize | A4 | needs `geom_aabb[g] = (0,0,0,*size)` and `geom_rbound[g] = |size|`; **`bvh_aabb` is never read** for a one-geom body ("bvh only" fails, "aabb+rbound" works). Judge 1 was right: Design 1's `bvh_aabb` writes are dropped |
| `mj_setConst` after a resize | `probe_setconst2.py` | keeps the rewritten rbound/aabb; contacts still right (it is called by `set_payload` after every scenario) |
| Static-static pairs | `probe_seam.py` | overlapping boxes of two static bodies produce **no** contacts (the ramp may overlap the section boxes freely) |
| Seam | `probe_seam.py` | a brick astride two boxes gets contacts from each, carrying **that box's** friction and condim, normals vertical to 1e-4 |
| Cost (15 s fast-l-robust rollout, best of 3) | `probe_cost.py` | plane 116 ms; back pad + 20 x 1 m boxes + 2 ramp 122 ms (+5 %); 40 boxes 129 ms (+11 %); 65 boxes 136.5 ms (+17.5 %); 20 x 2 m 121 ms. Build 19-20 ms in every case. Forward distance identical to 4 decimals on boxes and plane |
| Free joint | `probe_setconst2.py` | joint 0, body `robot1_world`, `qposadr` 0; `qpos0[2] += 0.004` moves the core by 4 mm after `mj_resetData` |
| ARIEL spawn | `_base_world._check_and_correct_spawn` | lowest robot corner placed `0.01 + spawn z` (the floor is assumed at the spawn z) |
| Plane -> box conversion of ARIEL's `floor` geom | `probe_cost.py` | compiles and runs (2 textures, 1 material survive) |
| fast-l-robust validation draws | `Randomization().draw(default_rng([1, 2]), 3)` | equal (`==`) to `best.json["validation_scenarios"][1:]` (literals in test T1) |
| `uniform(0, 0)` / `integers(1)` | numpy | consumes a draw / consumes nothing |
| heldout seed 2026 first draw | `default_rng(2026)` | 0.8394674068377181, 1.0419739497145464, 0.018690736045739405, 0.09262513177701201, 0.3549173343096512, 26 |
| Stored champions replay | `champion_results` / `rollout(scenario=...)` | fast-l-robust `#0` and `#1`, `#3` on flat/carpet, fast-k45t1s1 on its three floors: fitness, forward, min_clearance, min_leg_gap all `==` |
| checkpoint.pkl contents | byte scan of 4 runs | no `Scenario`, no `Terrain` instances (RunState only) |
| Old-pickle shape | dataclass probe | an instance lacking a new plain-default field reads the class default and compares equal |
| Test spies | tests/test_branching.py:110-137, test_stopping.py:103 | monkeypatch `EvaluationPool.evaluate` on the class and count calls; the public signature must stay |

## 1. Overview

A `course` is a `Terrain` whose `sections` field holds the surfaces (three
`Terrain` values: name, friction, torsional, rolling, condim, plus a `height`
for the carpet-edge step), so `--terrains course`, `EvalSpec.terrain()`,
calibration, result keys (`course#i`) and the replay/report tables work
unchanged. `build_world` turns ARIEL's plane into a 50 m back pad (one box)
and lays, along world +y, one static body with one box geom per 1 m section
over 50 m with the surface pattern repeated periodically, plus two parked
ramp boxes; every floor geom is priority 1 with its own friction triple and
condim, like today's floors. `HexapodSim` keeps a list of floor geoms (length
1 on old floors), an exact planar floor-height function for the course, a
course-specific edge rule and cap (32.8 s at a 1.5 m/s speed bound), and a
`_apply_course(scenario)` that writes per-slot friction/condim/height, the
ramp pose and a `qpos0` shift into the model arrays (no recompile, ~0.2 ms)
and restores them bit-exactly in `rollout`'s `finally`. `Scenario` gains six
plain-default course fields; `Randomization` gains a nested
`CourseRandomization | None` block and `validation_samples`; course draws are
appended after all existing draws and only made when the block is set, so
every old run's validation set and exact resume are bit-identical (guarded by
tests with literals and stored-champion replays). Fitness and the race clock
are unchanged; `flat` stays a preset and in every race table.

## 2. Geometry

### 2.1 Axes and constants

Forward is world +y, lateral is x (left = -x), z up. The core starts at
(0, 0): the start line is y = 0. Everything below is a function of y only;
x enters only through the lane width.

`hexapod/terrain.py` constants:

```
COURSE_SLAB_M        = 0.10   # thickness of every floor box (half 0.05)
COURSE_WIDTH_M       = 40.0   # = RUGGED_SIZE_M; boxes span x in [-20, 20]
COURSE_AHEAD_M       = 50.0   # section boxes from y = 0 to 50 m
COURSE_BEHIND_M      = 50.0   # the back pad, one box, y in [-50, 0]
COURSE_MAX_SPEED     = 1.5    # m/s, forward speed bound for the cap (stiff gaits do 1.1-1.2)
RAMP_SLAB_M          = 0.10   # thickness of the two ramp boxes
RAMP_PARK_Z          = -5.0   # z of a ramp box that is "off"
COURSE_START_CLEAR_M = 1.0    # the ramp foot is at least this far ahead of the start
```

`max_rollout_seconds(course) = (min(COURSE_BEHIND_M, COURSE_AHEAD_M) -
TERRAIN_EDGE_MARGIN) / COURSE_MAX_SPEED = 49.25 / 1.5 = 32.83 s`, so
`--race` (30 s) passes `check_duration` and `--duration 40` is refused with
"at most". This replaces Design 1's 20 m / 0.5 m/s cap (judges: dishonest
for geared gaits that cover 16-17 m in 15 s). Sideways or backwards motion
at 1.5 m/s is a broken gait and fails honestly (`off_terrain`), as on the
rugged floor today.

### 2.2 World (`build_world`, course branch)

Start from `SimpleFlatWorld` as today, then:

1. **Back pad**: the plane geom `floor` (body `floor`) becomes a box:
   `type = BOX`, `size = (W/2, COURSE_BEHIND_M/2, SLAB/2)`,
   `pos = (0, -COURSE_BEHIND_M/2, h0 - SLAB/2)`, covering y in [-50, 0] with
   the surface of slot 0 (so the whole robot, y in [-0.32, 0.52], starts on
   one surface: slot 0 = back pad + box 0).
2. **Section boxes**: K = ceil(COURSE_AHEAD_M / L) static bodies `floor_k`
   (k = 0..K-1, L = `section_length`, K = 50 at 1 m), each with one box
   geom `floor_k`, `size = (W/2, L/2, SLAB/2)`,
   `pos = (0, (k + 0.5) L, h_slot - SLAB/2)`, slot k carries surface
   `k mod n` (n = number of sections): the friction pattern is **periodic
   with period n L** over the 50 m.
3. **Ramp**: two static bodies `ramp_up`, `ramp_down`, one box each, parked
   at `(0, 0, RAMP_PARK_Z)` with the nominal size when the terrain has no
   ramp, otherwise placed as in 2.3.

Every floor geom: `friction = (f, torsional, rolling)`, `condim`,
`priority = 1`; robot geoms stay priority 0, so the floor's values win every
robot/floor contact as today. One geom per static body is deliberate: that
is the configuration whose runtime mutation was verified (section 0).
Total floor geoms: 1 + 50 + 2 = 53. Expected per-rollout cost about +13 %
(between the measured +11 % at 43 and +17.5 % at 67 geoms); the benchmark
test asserts <= 1.25 x the plane. `max_rollout_seconds` for a course does
not depend on the box count.

### 2.3 Ramp (two sloped boxes)

Parameters: angle a (deg, 0 = no ramp), horizontal run r per side,
foot position `at` (m from the start line), base height b = the height of
the surface in the slot that contains `at` (the ramp rests on that
surface). W = COURSE_WIDTH_M, T = RAMP_SLAB_M.

```
up:   size = (W/2, r / (2 cos a), T/2)
      top-face centre c_u = (0, at + r/2, b + (r/2) tan a)
      outward normal   n_u = (0, -sin a, cos a)
      geom_pos = c_u - n_u T/2;  geom_quat = (cos a/2, +sin a/2, 0, 0)   # about +x by +a
down: size = (W/2, r / (2 cos a), T/2)
      c_d = (0, at + 3r/2, b + (r/2) tan a);  n_d = (0, +sin a, cos a)
      geom_pos = c_d - n_d T/2;  geom_quat = (cos a/2, -sin a/2, 0, 0)   # about +x by -a
off (a = 0): geom_pos = (0, 0, RAMP_PARK_Z), identity quat, size = (W/2, 0.25, T/2)
after any size change: geom_rbound = |size|, geom_aabb = (0, 0, 0, *size)
once at build: geom_sameframe[ramp geoms] = 0
```

Crest height H = r tan a (15 deg, r = 0.4 -> 0.107 m; r = 0.5 -> 0.134 m).
The two top faces meet on the ridge y = at + r, z = b + H. Each box's end
faces are perpendicular to its slope: at the foot the up box's end face runs
from the foot point down and *forward* (its lower corner is at
(at + T sin a, b - T cos a)), so the box occupies y >= at only and nothing of
it is above the section surface behind the foot; at the crest the up box's
end face lies below the down slope whenever cos a >= sin^2 a / cos a, i.e.
a <= 45 deg. Only the two top faces are reachable from above; the overlaps
with the section boxes are free because static-static pairs never collide.
The ramp boxes carry the friction triple and condim of the slot that
contains `at`. "Length" (run) is the parameter, not height, because the 1 m
section bounds it. A heightfield is not simpler: one friction, approximate
interpolation, 0.2 GB per worker; boxes are exact planes.

### 2.4 Floor-height function (exact, vectorised, `course_floor_height(layout, xy)`)

With L = section length, n sections, `order` the slot -> surface map
(scenario permutation or identity), h_i the surface heights, (a, r, at) the
effective ramp, b = h[order[slot(at)]]:

```
slot(y) = 0                      if y < 0
        = floor(y / L) mod n     otherwise            (periodic; y >= K L is never reached)
z_s(y)  = h[order[slot(y)]]
u       = y - at
z_r(y)  = b + u tan a            0 <= u <= r
        = b + (2r - u) tan a     r <  u <= 2r
        = -inf                   otherwise, or whenever a = 0
z(x, y) = max(z_s(y), z_r(y))    independent of x for |x| <= W/2
```

This is exactly the upper envelope of the box top faces (2.3), including
the concave foot corner (the section surface covers the slope until the
slope rises above it) and the convex crest. A test checks it against
`mujoco.mj_ray` cast straight down at 2000 points under an applied scenario
(expected agreement 1e-9).

**Clearance** (`HexapodSim.body_clearance`) is unchanged: the vertical gap
`z - z(x, y)` over the belly points, minimum over points. On a slope it
overstates the perpendicular gap by 1/cos a (<= 3.5 % at 15 deg, 0.7 mm at
the 2 cm rule) and is an upper bound everywhere; this keeps CLAUDE.md's
definition ("vertical gap to the local floor") and the old floors' code
path verbatim. `leg_gap` is untouched (geom-to-geom between legs).
`HexapodSim.floor_height(xy)` is public for PLAN item 15's settle code.

### 2.5 Spawn, edge, lane, step

- **Spawn**: `spawn_height(world, radius=1.0, *, terrain=None)`; for a
  course it is the max of the nominal profile over |y| <= radius
  (= max of the slot 0 and slot 1 heights; the ramp foot is >= 1 m ahead).
  ARIEL then puts the lowest corner 1 cm above it. Per scenario,
  `_apply_course` writes `model.qpos0[2] = nominal_qpos0_z +
  (h[order[0]] - h_nominal[0])` so a permutation that raises slot 0 moves
  the spawn with the surface (`mj_resetData` honours `qpos0`); restored with
  the layout. R8: the ramp foot is at least `COURSE_START_CLEAR_M` ahead of
  the start (validated), 0.48 m ahead of the race body's front; the
  standing start will place the feet with `floor_height`.
- **Edge** (`_left_the_terrain`): `self._finite = model.nhfield > 0 or
  terrain.is_course`; on a course fail when core y < -(COURSE_BEHIND_M -
  TERRAIN_EDGE_MARGIN), y > COURSE_AHEAD_M - TERRAIN_EDGE_MARGIN or
  |x| > W/2 - TERRAIN_EDGE_MARGIN; heightfield rule unchanged; planes never.
- **Lane**: no walls (the user: touching is not penalised but would disturb
  the gait). `RolloutResult.lane: float | None = None` = the narrowest lane,
  centred on the start line and aligned with the t = 0 heading, that held
  every corner of every robot box (`geom_aabb` corners, exact for boxes)
  over the whole rollout, in metres; computed only when
  `rollout(measure_lane=True)` (replay, report, heldout), so training
  rollouts do no extra work. Limit 1.5 m; the race body stands at 1.20 m.
- **Step** (R3): per-section `height` (0-0.01 m; default 0). `--course-step
  M` sets the height of the section named `carpet`. The step is the height
  difference at every border and moves with its surface under the
  permutation (through `geom_pos[g, 2]`; no bookkeeping needed).

### 2.6 Beyond 3 m: periodic, ramp once (recommended)

Fitness is distance in 15 s and gaits do 4-5 m today (10-17 m under stiff
servos). With "extend the last section" the objective would be dominated by
whichever surface the permutation put last and a fast gait would see at
most two transitions; periodic repetition keeps the three surfaces equally
weighted and a friction change every metre at every speed, so the 15 s
score stays comparable across speeds. The ramp appears once: the real course
has at most one and a ramp every 3 m would over-weight slopes. The 3 m race
clock sees exactly the real course (two transitions, at most one ramp).
Switching to "extend" is one line (`slot = min(k, n-1)` instead of
`k mod n`).

## 3. Data model

### 3.1 `Terrain` (hexapod/terrain.py, frozen; 8 existing fields untouched)

```
sections:        tuple[Terrain, ...] = ()   # () = a single surface (today); non-empty = a course, slot order
section_length:  float = 1.0                # m per section (course only)
height:          float = 0.0                # m, top of this surface above z = 0 (sections only: the carpet step)
ramp_angle_deg:  float = 0.0                # 0 = no ramp (course only)
ramp_run:        float = 0.4                # m, horizontal run of each side (course only)
ramp_at:         float = 1.0                # m from the start line to the foot of the up-slope (course only)
```

- `is_course` property = `bool(self.sections)`.
- `__post_init__` (new): sections given as dicts (JSON) are converted to
  `Terrain` via `object.__setattr__` (so `Terrain(**d)` keeps working at
  evolve.py:137 and neat.py:352, which stays untouched). Validation
  (`ValueError` naming the field) of the **new** fields only, so no existing
  construction can start failing: `0 <= height <= 0.01`,
  `0 <= ramp_angle_deg <= 30` (the box geometry is exact below 45; the CLI
  band stays within 15), `0.05 <= ramp_run <= 5`,
  `ramp_at >= COURSE_START_CLEAR_M` and
  `ramp_at + 2 ramp_run <= COURSE_AHEAD_M - TERRAIN_EDGE_MARGIN`,
  `0.25 <= section_length <= 10`. For a course: `relief == 0`; every section
  has `relief == 0`, `sections == ()`; names distinct; and the course's own
  `friction, torsional, rolling, condim` equal `sections[0]`'s (they describe
  slot 0's nominal surface, which is what the back pad and
  `test_floor_friction_overrides_the_robot_geoms` see; config.json never
  lies). `Terrain.as_course(name, sections, **course_kwargs)` builds one with
  those fields copied; `Calibration.apply_to_terrain` uses it.
- `to_dict`: the 8 old keys always, plus each new key **only when it differs
  from its default** (`sections` as nested `to_dict`s). Plain floors
  therefore serialise to exactly today's 8 keys (old-floor config.json /
  best.json byte-identical, branch lineage `_changes` empty), a 3 mm carpet
  section adds `height`, a course adds `sections` and its ramp keys.
- `Terrain.from_dict(d) = Terrain(**d)` (missing keys default, unknown keys
  `TypeError` as before). `EvalSpec.from_dict` uses it.
- `TERRAINS["course"] = Terrain.as_course("course", (TERRAINS["linoleum"],
  TERRAINS["carpet"], TERRAINS["flat"]))`: carpet in the middle slot (the
  ramp band 1-2 m is "probably in the carpet section"), the two unknown
  surfaces take the existing placeholders (mu 0.4 / 1.0) until the user
  asks the organisers; under `--randomize-course` the names only label
  which surface carries condim 4 and the step.
- `max_rollout_seconds`: course rule (2.1) before the relief rule.
- New helpers: `floor_geom_ids(model) -> np.ndarray` (geoms named `floor`,
  `floor_*`, `ramp_up`, `ramp_down`; length 1 on old worlds;
  `floor_geom_id` stays and equals the first), `CourseLayout` (frozen,
  internal, not persisted: `order`, per-surface `(friction, torsional,
  rolling, condim, height)`, `section_length`, `ramp: (a, r, at) | None`,
  `base_height`), `course_layout(terrain, scenario, *, friction_override=None,
  foot_scale=1.0) -> CourseLayout` (pure: validates `course_order` is a
  permutation of n and band tuples have length n; resolves `None` ramp
  fields to the terrain's), `ramp_boxes(a, r, at, b) -> ((pos, quat, size),
  (pos, quat, size))` (parked pose when a = 0), `course_floor_height(layout,
  xy)`, `course_spawn_height(terrain, radius)`.

### 3.2 `Scenario` (hexapod/simulation.py, frozen; plain defaults only)

```
course_order:     tuple[int, ...]   = ()    # slot k holds surface course_order[k]; () = as built
course_friction:  tuple[float, ...] = ()    # absolute sliding friction per SURFACE index (before the permutation); () = nominal
course_torsional: tuple[float, ...] = ()    # likewise
ramp_angle_deg:   float | None = None       # None = the terrain's ramp; 0.0 = no ramp
ramp_run:         float | None = None
ramp_at:          float | None = None
```

Never `default_factory`: an instance unpickled from the older definition
reads the class attributes and still compares equal (`Scenario() == NOMINAL`
holds; `NOMINAL` unchanged). `to_dict` stays `asdict` (tuples -> JSON lists);
new `Scenario.from_dict(d)` (lists -> tuples, unknown keys -> `ValueError`)
for replay `--scenario`. On non-course sims the six fields are ignored, so
`--terrains course flat` shares one draw. Semantics on a course: sliding of
surface i = `(course_friction[i] if given else nominal_i * friction_scale)
* foot_friction_scale` (an absolute band **replaces** the scale, the scale
still applies to `flat`; after the lab the band is switched off and the
+-20 % applies to the measured values), torsional from `course_torsional`
or nominal, condim/rolling/height from the section, ramp from the fields or
the terrain.

### 3.3 `RolloutResult`

`lane: float | None = None` (2.5). `to_dict` adds `lane` to every new record;
old records lack it and tests building `RolloutResult(**base)` still work.

### 3.4 `CourseRandomization` and `Randomization` (hexapod/evolve.py, frozen)

```
@dataclass(frozen=True)
class CourseRandomization:
    sections:         int = 3                                  # must equal the course terrain's section count (preflight)
    shuffle:          bool = True                              # permute the section order
    friction:         tuple[float, float] | None = (0.3, 1.2)  # band for per-surface sliding friction; None = nominal x friction_scale
    torsional:        tuple[float, float] | None = (0.005, 0.05)
    ramp_probability: float = 0.5                              # share of scenarios with a ramp; 0 = never (no draws)
    ramp_angle:       tuple[float, float] = (5.0, 15.0)        # deg
    ramp_run:         tuple[float, float] = (0.3, 0.5)         # m per side
    ramp_at:          tuple[float, float] = (1.0, 2.0)         # m from the start line (foot)
```

`__post_init__`: lists from JSON -> tuples; `sections` int >= 1 (not bool);
`shuffle` bool; friction `0 < lo <= hi <= 3`; torsional `0 <= lo <= hi <= 1`;
`0 <= ramp_probability <= 1`; angle `0 <= lo <= hi <= 30`; run
`0.05 <= lo <= hi <= 5`; at `lo >= 1.0`, `at_hi + 2 run_hi <= 49.25`;
messages start with "randomization course". `to_dict` explicit,
`from_dict`. Rolling friction is not randomised (only acts with condim 6,
unused) and the step is nominal (R4 does not list it).

`Randomization` gains, after `bump_seeds`:

```
course:             CourseRandomization | None = None   # None = no course draws (every old config)
validation_samples: int | None = None                   # size of the fixed validation set; None = samples (today)
```

`__post_init__` converts a dict `course` to the dataclass and checks
`validation_samples` is None or an int in [1, 50]; `to_dict` lists both keys
explicitly (otherwise config.json would drop them); `EvolutionConfig.from_dict`
is unchanged (`Randomization(**dict)` with the nested dict). `random_course(seed)`
and heldout build a course-only `Randomization` (every old band zero) from it.

Unchanged: `EvalSpec` (no new field), `SimConfig` (item 15 adds
`start_pose` later), `EvolutionConfig`, `RunState` (nothing the search
depends on lives outside `friction_rng`, so exact resume needs no new
state), result keys `course#i`.

### 3.5 config.json / best.json

`spec.terrains` entry for a course (nominal course with a 3 mm carpet step
and a 10 deg ramp; a plain floor keeps exactly the 8 old keys):

```json
{"name": "course", "friction": 0.4, "torsional": 0.005, "rolling": 0.0001, "condim": 3,
 "relief": 0.0, "feature_size": 0.4, "seed": 0,
 "sections": [
   {"name": "linoleum", "friction": 0.4, "torsional": 0.005, "rolling": 0.0001, "condim": 3, "relief": 0.0, "feature_size": 0.4, "seed": 0},
   {"name": "carpet",   "friction": 0.9, "torsional": 0.02,  "rolling": 0.0001, "condim": 4, "relief": 0.0, "feature_size": 0.4, "seed": 0, "height": 0.003},
   {"name": "flat",     "friction": 1.0, "torsional": 0.005, "rolling": 0.0001, "condim": 3, "relief": 0.0, "feature_size": 0.4, "seed": 0}],
 "ramp_angle_deg": 10.0, "ramp_run": 0.4, "ramp_at": 1.2}
```

`evolution.randomization`:

```json
{"samples": 4, "friction": 0.2, "servo_strength": 0.15, "delay": 0.03, "payload": 0.2,
 "start_phase": true, "bump_seeds": 3, "validation_samples": 12,
 "course": {"sections": 3, "shuffle": true, "friction": [0.3, 1.2], "torsional": [0.005, 0.05],
            "ramp_probability": 0.5, "ramp_angle": [5.0, 15.0], "ramp_run": [0.3, 0.5], "ramp_at": [1.0, 2.0]}}
```

best.json `validation_scenarios[i]` gain `course_order: [2, 0, 1]`,
`course_friction: [...]`, `course_torsional: [...]`, `ramp_angle_deg: 11.2 |
0.0`, `ramp_run`, `ramp_at` (lists for tuples); `terrains` keys stay
`course#i`, `flat#i`; every per-floor record gains `lane: null` (training)
or a number (replay). Old runs: 8-key terrain dicts and a randomization
block without the two keys load through defaults; a resumed old run's
re-serialised `evolution` block gains `"validation_samples": null,
"course": null` (lenient both ways; `spec` is not rewritten on resume);
`_changes` compares re-serialised parent dicts so a branch of an old run
lists no spurious change.

### 3.6 Calibration (hexapod/calibration.py)

`apply_to_terrain(course)` = `Terrain.as_course(name, tuple(apply(s) for s in
sections), <course fields>)`, so a measured `"carpet": 0.7` reaches the
course's carpet section; `from_dict` accepts keys that are TERRAINS names
other than `course` or section names of course presets (today the same
set) and rejects `"course"` ("calibrate its sections by name").
`calibration.example.json` gets a `_course` note. Stored calibrations load
unchanged (lenient `.get`).

## 4. Randomisation

### 4.1 Draw order (`Randomization.draw(rng, count)`)

Step A is today's code verbatim and never made conditional; step B is
appended and consumes the stream only when `course` is set, so with
`course = None` the stream is bit-identical to today (tests T1-T3). Drawing
all K old-style scenarios first (Design 3's order) is the most literal R4
and keeps the servo/delay/payload/phase draws of a generation independent
of every course setting.

```
A. for i in 0..K-1 (interleaved per scenario, exactly today's loop):
   1. friction_scale = 1 + uniform(-friction, friction)        (uniform(0, 0) still consumes a draw)
   2. servo_scale    = 1 + uniform(-servo_strength, servo_strength)
   3. extra_delay    = uniform(0, delay)
   4. extra_payload  = uniform(0, payload)
   5. phase          = uniform(0, 1) only if start_phase, else 0.0 without a draw
   6. bump_seed      = integers(bump_seeds)                      (consumes nothing when bump_seeds == 1)
B. only if self.course is not None (c = self.course, n = c.sections):
   7. if c.ramp_probability > 0: u_ramp = uniform()              (one draw per call: systematic sampling phase)
   for i in 0..K-1:
   8. if c.shuffle and i % n == 0: base = permutation(n)        (one draw block every n scenarios)
      order_i = tuple(int(base[(k + i % n) % n]) for k in range(n))   (rotation: every surface sits in every slot once per n scenarios; no draw)
   9. if c.friction  is not None: course_friction_i  = tuple(uniform(lo, hi, n))   (one vectorised call)
  10. if c.torsional is not None: course_torsional_i = tuple(uniform(lo, hi, n))
  11. if c.ramp_probability > 0: angle = uniform(*c.ramp_angle); run = uniform(*c.ramp_run); at = uniform(*c.ramp_at)   (always all three)
      on = ((u_ramp + i / K) mod 1) < c.ramp_probability          -> exactly floor(K p) or ceil(K p) ramps per call
      ramp_angle_deg_i = angle if on else 0.0; ramp_run_i = run; ramp_at_i = at
  12. scenarios[i] = replace(scenarios[i], ...)
```

The draw count depends only on the configuration (bands on/off, shuffle,
ramp_probability > 0), never on outcomes, so changing a band's edges or `p`
keeps every other draw in place.

### 4.2 Common random numbers, validation set, helpers

Unchanged: `draw_scenarios()` draws once per generation from
`RunState.friction_rng` after `draw_frictions()`, every genome, every
terrain (course and flat alike) and every random-friction floor see the
same scenarios, and the checkpoint is pickled after the draws, so exact
resume holds (tests T30, T31).

`validation_scenarios(config) = (NOMINAL, *randomization.draw(default_rng([seed, 2]),
randomization.validation_samples or randomization.samples))`: old configs
have `None` -> `samples` -> identical draws. With `--validation-samples 12`
and the defaults: nominal (no ramp, nominal order and frictions) + 12
courses = 4 base permutations x 3 rotations, exactly 6 with a ramp, 36
sliding draws. Champions (`update_champion`, every generation when
`_randomised`), `_select_champion`, the IPOP stall trigger and
`branch_origin` use it unchanged.

`random_course(seed) -> Scenario` (evolve.py; used by replay, report):
`Randomization(friction=0, servo_strength=0, delay=0, payload=0,
start_phase=False, bump_seeds=1, course=CourseRandomization()).draw(default_rng([seed, 3]), 1)[0]`
with `bump_seed` replaced by `None` (zero-width uniforms give exactly 1.0 /
0.0). `experiments/heldout.py::course_scenarios()` = the same with
`samples=12`, `draw(default_rng(2027), 12)` (its own generator: the
seed-2026 rows are untouched).

### 4.3 Applying and restoring a scenario (in-place mutation, no rebuild)

`HexapodSim.rollout`:

```
nominal_friction = float(self.model.geom_friction[self._floor, 0])   # unchanged line
if scenario != NOMINAL:
    if self._course is None: self.set_friction(nominal_friction * scenario.friction_scale)   # today's statement
    else:                    self._apply_course(scenario)
    self.set_servo_strength(scenario.servo_scale); self.set_payload(scenario.extra_payload)
try: return self._rollout(...)
finally:
    (torque-speed line undo, unchanged)
    if scenario != NOMINAL:
        if self._course is None: self.set_friction(nominal_friction)
        else:                    self._apply_course(NOMINAL)
        self.set_servo_strength(1.0); self.set_payload(0.0)
```

On old floors the executed statements are exactly today's. `__init__` calls
`self._apply_course(NOMINAL)` for a course instead of
`set_friction(self.terrain.friction)`; `set_friction(f)` on a course stores
a uniform override (replay `--friction`) and re-applies the nominal layout;
`foot_friction_scale` is folded into every written sliding friction and the
feet stay priority 0 (priority-2 feet would impose one condim and friction
on every section; difference from single floors: non-foot contacts with the
floor get the pad value too, only when the body or a leg brick scrapes,
which the rules penalise; documented in `SimConfig`).

`_apply_course(scenario)`: `layout = course_layout(self.terrain, scenario,
friction_override=self._course_friction, foot_scale=self.config.foot_friction_scale)`;
then for every floor geom g with slot s (back pad: 0; `floor_k`: k mod n),
surface i = layout.order[s]: `geom_friction[g] = (sliding_i, torsional_i,
rolling_i)`, `geom_condim[g] = condim_i`, `geom_pos[g, 2] = height_i -
SLAB/2`; for `ramp_up`/`ramp_down`: `geom_pos`, `geom_quat`, `geom_size`
from `ramp_boxes(...)` (parked when a = 0), `geom_rbound[g] = |size|`,
`geom_aabb[g] = (0, 0, 0, *size)`, friction/condim of the slot containing
`at`; `qpos0[2] = self._qpos0_z + (height[order[0]] - height_nominal[0])`;
`self._course_layout = layout` (read by the floor-height function and the
edge rule). `geom_sameframe[ramp geoms] = 0` is set once in `__init__`.
`geom_priority` is never touched (1 from the build). No `bvh_aabb` writes.
Restore = `_apply_course(NOMINAL)`: the same arithmetic on the same floats,
so every array is bit-exactly back (test T20 compares nine arrays).

Cost: 53 geoms x a few array writes + two ramp poses, about 0.1-0.3 ms per
rollout against ~130 ms for a 15 s rollout; no compile (a build costs 20 ms,
so a per-layout rebuild cache would cost ~10 % of a generation and
discretise the ramp parameters; rejected per R5). `Evaluator._sim_for` is
unchanged (a course has relief 0 and always uses the base sim).

## 5. CLI and validation

### 5.1 `hexapod.evolve` flags

Every check raises `ValueError` in a dataclass or in `preflight`, so `main`
/ `resume` print `error: ...` and exit 2 before `run_dir` exists (the
existing pattern at evolve.py:1584-1587).

| flag | effect |
|---|---|
| `--terrains course [flat ...]` | existing flag; `course` appears in `choices=sorted(TERRAINS)`; default run name joins the names |
| `--ramp DEG RUN AT` | nominal ramp on every course terrain of the spec (`replace`); Terrain validation covers the ranges; without a course terrain: "a ramp needs --terrains course" |
| `--course-step M` | height of the section named `carpet` on every course terrain (0-0.01 m); error without a course or a carpet section |
| `--randomize-course` / `--no-randomize-course` (`BooleanOptionalAction`) | implies `--randomize`; sets `randomization.course = CourseRandomization()` (or keeps a branch's inherited block); the `--no-` form drops an inherited block so a branch of a course run can go back to plain floors |
| `--course-shuffle / --no-course-shuffle`, `--course-friction LO HI \| off`, `--course-torsional LO HI \| off`, `--ramp-probability P`, `--ramp-angle LO HI`, `--ramp-run LO HI`, `--ramp-at LO HI` | `replace` on the course block; any of them implies `--randomize-course`; ranges checked in `CourseRandomization.__post_init__` |
| `--validation-samples K` | `Randomization.validation_samples` (1-50); needs `--randomize` or an inherited randomization |
| `--randomize-samples K` | existing; recommended 4 for course runs |

`preflight` additions: (a) `randomization.course` set requires a course
terrain in `spec.terrains` and `course.sections == len(terrain.sections)`
for every course terrain ("--randomize-course needs --terrains course with 3
sections"); (b) `HexapodSim(spec.morphology, t, spec.sim)` is built for every
course terrain of the spec (20 ms each) so a bad course fails before
config.json exists and again on resume. `EvalSpec.__post_init__`'s
`check_duration` already refuses durations above 32.83 s on a course. The
"rollouts per genome" line adds the validation count.

**Branches**: `_spec_from_args` copies the parent's terrains (a course with
its ramp/step) unless `--terrains` is given (`base.terrain("course")` = the
parent's own course if it had one, else the preset under the parent's
calibration); `_config_from_args` copies the parent's `Randomization`
including the course block and `validation_samples` (cannot be dropped,
like `--randomize` today) and `--randomize-course`/band flags `replace` on
top; `--ramp` / `--course-step` override the inherited course; lineage
`changes` lists `spec.terrains` and `evolution.randomization.course.*`
automatically. **Resume**: config.json round-trips the new keys; preflight
re-runs.

Recipe for the first hardening run (documented in README):
`python -m hexapod.evolve --name course-fl --branch-from runs/fast-l-robust
--terrains course --randomize-course --randomize-samples 4
--validation-samples 12 --ramp-angle 5 10 --ramp-probability 0.25 --workers 16`
(~96 + 13 rollouts per generation; the narrower ramp band until the real
ramp is known, see risk 2), then `report --race --terrains flat linoleum
carpet rugged_carpet course`.

### 5.2 `hexapod.replay` / `hexapod.report`

- `--terrains course` works through `TERRAINS`; the default list (every
  preset) gains a `course` row / column (one extra 15 s rollout per run).
- replay `--scenario N`: index into the run's best.json
  `validation_scenarios` (0 = nominal; error exit 2 if the run has none or N
  is out of range; built with `Scenario.from_dict`); `--random-course SEED`:
  `random_course(seed)`; mutually exclusive; passed to `sim.rollout(...,
  scenario=...)` (also `record_video` / `watch`, which gain a `scenario`
  kwarg) on every chosen terrain (non-course terrains apply only its old
  fields); `--ramp DEG RUN AT` sets the nominal ramp of the course terrain;
  `--friction` on a course sets every section. The header names the
  scenario; the table gains a `lane m` column at the end (the fitness column
  index used by `test_replay_reports_every_terrain` is unchanged).
- report: `--random-course SEED`, `--ramp DEG RUN AT`;
  `champion_results(run_dir, terrains, duration, calibration=None, *,
  scenario=NOMINAL, ramp=None)` keeps its positional signature
  (`spacing_speed.py:139`, `cpg_vs_neural.py:293`, tests call it
  positionally); `--race` output unchanged (one 16-char column per terrain,
  `DNF` / `x.x s`, `*` `!` marks).

### 5.3 `experiments/heldout.py`

- `course_scenarios()` (4.2); `COURSE_RUNS = ("fast-l-robust", "race24-cpg",
  "race24-legs-forever")` added to `RUNS` (both race24 runs are CMA-ES
  records on four floors without randomisation; `load_champion` handles the
  `neural-legs` controller as `report` does for the `cvn-*` runs); jobs
  `(label, run, changes, "course", scenario)` for `[Scenario(),
  *course_scenarios()]` appended after the existing jobs; `evaluate` passes
  `measure_lane=True` and appends `lane` to its tuple (existing indices
  unchanged); a second table per champion: `3 m nominal`, `3 m median`,
  `DNF`, `too low`, `lowest cm`, `|lateral|`, `legs cm`, `lane m` (max),
  `ramps` (scenarios with a ramp inside the first 3 m); the existing
  seed-2026 rows and the `i % 13` TOTAL stride operate on the old rows only
  (filtered by terrain name) and keep METHODOLOGY's numbers. Positional
  selector `course` runs the course block only. NEAT/PPO untouched
  (CLAUDE.md: not resumed; `ppo.py:651`'s floor one-hot would be all zeros
  on a course, noted in its docstring).

## 6. Fitness and race

Unchanged: `RolloutResult.fitness` = forward distance in the >= 15 s rollout
along the t = 0 heading minus the lateral, yaw, low-body and leg-gap
penalties; `FAILURE_FITNESS` for flipped / diverged / off-course; the course
adds no term. `forward` and the race clock are horizontal projections
(`(core_xy - race_start) @ forward >= RACE_DISTANCE` at 20 ms resolution,
from t = 0, kept when the robot leaves the finite floor after finishing), so
3 m on a ramp is 3 m of course, what the real tape measures. `flat` stays a
preset, in replay/report defaults and in race tables for the other group's
13 s comparison. `--terrains course flat` works with the existing
aggregate: keys `course#i`, `flat#i`, mean (or min) over all of them; the
validation set does the same with NOMINAL first. Clearance and leg rules
apply on the course as on any floor. Course scores are not comparable with
four-floor scores (no rugged floor, wider friction band): every table says
which objective it reports, and `report --race` on `flat` stays the one
cross-run comparison (PLAN item 0: "report both").

Training recommendation: `--terrains course` alone (ARIEL's flat floor, mu
1.0, lies inside the 0.3-1.2 band; a flat rollout mostly duplicates a course
one at double the compute), K = 4 course draws per genome (4 rollouts
instead of today's 12), flat in `report --race`.

## 7. Tests

Guards first (tests/test_compat_guards.py; capture the fixture **before**
touching `draw()`):

- T1 `test_old_run_validation_scenarios_are_bit_identical`:
  `Randomization().draw(np.random.default_rng([1, 2]), 3)` equals the three
  fast-l-robust literals (friction_scale 0.9793660573329088 /
  0.8371895764149256 / 1.1951681975320951, servo_scale 0.9792645962633013 /
  1.1124764546979475 / 1.1162427528452474, extra_delay 0.012599973881765765 /
  0.019837047851779737 / 0.009980223292851722, extra_payload
  0.055404675338626364 / 0.04119804737950843 / 0.036974230831740916, phase
  0.8219126082983387 / 0.5201158465892175 / 0.16600336797105375, bump_seed
  0 / 0 / 1) with `==`, and `validation_scenarios(EvolutionConfig.from_dict(
  runs/fast-l-robust/config.json["evolution"]))` equals `(NOMINAL, *them)`;
  when runs/fast-l-robust exists also `== best.json["validation_scenarios"]`
  projected on the six old keys (skip otherwise).
- T2 `test_default_draws_match_the_pre_change_fixture`:
  `Randomization(samples=5).draw(default_rng(1), 50)` equals
  tests/fixtures/randomization_draws_seed1.json (50 draws captured by
  `tests/fixtures/capture.py` before the change) and `Randomization(
  course=CourseRandomization()).draw(default_rng(1), 4)` restricted to the
  six old fields equals `Randomization().draw(default_rng(1), 4)`.
- T3 `test_old_config_loads_unchanged`: `EvalSpec.from_dict` /
  `EvolutionConfig.from_dict` of fast-l-robust's config.json succeed (skip
  if absent); every terrain has `sections == ()`, `height == 0`,
  `ramp_angle_deg == 0`; `randomization.course is None`,
  `validation_samples is None`; `to_dict()` of every terrain has exactly the
  8 old keys and the spec round trip is equal; a terrain dict with an
  unknown key still raises `TypeError`.
- T4 `test_stored_champions_replay_bit_identically` (skip without runs/,
  read-only): fast-l-robust, keys `{flat, linoleum, carpet, rugged_carpet} x
  #0..#3` (16 rollouts): `HexapodSim(spec.morphology, spec.terrain(name),
  spec.sim).rollout(controller, 15, scenario=Scenario.from_dict(record[
  "validation_scenarios"][k]))` reproduces `fitness`, `forward`,
  `min_clearance`, `min_leg_gap` with `==`; fast-k45t1s1 on linoleum /
  carpet / rugged_carpet (keys without `#`) likewise.
- T5 `test_scenario_fields_have_plain_defaults_and_survive_old_pickles`:
  every `dataclasses.fields(Scenario)` entry has a plain default (no
  factory); an instance made with `object.__new__` and only the six old
  attributes set compares `==` to `Scenario(...)` of those values,
  pickles/unpickles, and `to_dict()` has every new key at its default;
  `Scenario() == NOMINAL`.
- T6 `test_heldout_seed_2026_rows_are_untouched`:
  `heldout.held_out_scenarios()[0]` equals the literal (0.8394674068377181,
  1.0419739497145464, 0.018690736045739405, 0.09262513177701201,
  0.3549173343096512, 26) and the list has 12 entries.

tests/test_course.py (terrain geometry and simulator):

- T7 `test_course_preset_and_terrain_validation`: `TERRAINS["course"].is_course`,
  3 sections named linoleum/carpet/flat, section_length 1.0, own friction ==
  sections[0].friction; invalid values raise `ValueError` naming the field:
  height 0.02, ramp_angle_deg 31, ramp_at 0.5, ramp_at + 2 run > 49.25,
  duplicate section names, a section with relief, a course with relief, own
  friction != sections[0]'s; every other preset is unchanged.
- T8 `test_terrain_json_round_trip_with_sections`:
  `Terrain.from_dict(json.loads(json.dumps(course.to_dict()))) == course` for
  a course with a ramp and a 3 mm carpet step; the plain preset dicts have
  exactly 8 keys; the carpet section dict has 9 (`height`); the 8-key old
  dict loads to `TERRAINS["linoleum"]`.
- T9 `test_course_floor_height_profile`: `course_floor_height` is periodic
  (`z(y) == z(y + 3L)` for y >= 0 beyond the ramp), equals
  `height[order[slot]]` on flats and the slot-0 height for y < 0, rises with
  `tan a` from `ramp_at` on top of the foot slot's height, peaks at
  `ramp_at + run` with `run tan a`, returns at `ramp_at + 2 run`, equals the
  max of section and ramp where a 3 mm carpet covers the first
  0.003 / tan a of the slope, and is x-independent; `ramp_boxes(0, ...)`
  gives the parked pose.
- T10 `test_course_world_geometry`: `HexapodSim(terrain=TERRAINS["course"])`
  has 53 floor geoms (`floor_geom_ids`), each priority 1, one geom per
  static body, box tops at the section heights, box k carrying surface
  `k mod 3`'s friction triple and condim (carpet condim 4, torsional 0.02),
  the back pad spanning y in [-50, 0] with slot 0's surface, ramp geoms
  parked at z = -5, `geom_sameframe` 0 for them, robot geoms priority 0,
  `nhfield == 0`; `floor_geom_ids` has length 1 and equals `floor_geom_id`
  on every other preset.
- T11 (modified) tests/test_simulation.py::`test_floor_friction_overrides_the_robot_geoms`:
  for every preset, every geom in `floor_geom_ids` has priority 1, the
  `floor` geom has `terrain.friction`, every other geom priority 0.
- T12 `test_floor_height_matches_mujoco_ray`: course sim with a 12 deg ramp
  (run 0.4, at 1.3) and a 4 mm carpet step, after `_apply_course(Scenario(
  course_order=(2, 0, 1), ramp_angle_deg=7, ramp_at=1.6))`: for x in
  (-1.5, 0, 1.7) and 2000 y in [-3, 12], `1.0 - mj_ray` from (x, y, 1)
  downwards equals `sim.floor_height([[x, y]])` within 1e-9 and the hit geom
  is a floor geom; the same under the nominal layout after the restore.
- T13 `test_spawn_and_edge_on_the_course`: `spawn_height(world,
  terrain=course)` == max of the slot 0/1 heights; the nominal course
  spawns with `qpos0` equal to flat's; a course whose first section is 4 mm
  high spawns 4 mm higher (lowest corner 1 cm above it); teleporting the
  core to y = 49.5, y = -49.5 or x = 19.5 and stepping sets `off_terrain` ->
  `failed`, `FAILURE_FITNESS`; `max_rollout_seconds(course) ==
  pytest.approx(49.25 / 1.5)`; `check_duration(30, (course,))` passes and
  `check_duration(40, (course,))` raises "at most"; flat stays `inf`, rugged
  38.5.
- T14 `test_sections_change_the_contact_friction` (seam): a tripod rollout
  on the course collecting `data.contact`: every foot/floor contact reports
  `contact.friction[0]` == that box's sliding friction and `dim` == its
  condim; a foot settled astride the box 0 | box 1 border has contacts from
  both boxes with vertical normals; a course whose three sections all equal
  `flat` gives the same forward distance as the plane within 1e-6.
- T15 `test_step_is_a_real_contact`: a free 5 cm box dropped on box 1
  (carpet, height 0.004) rests 4 mm higher than on box 0 (abs 1e-4); after
  `_apply_course(Scenario(course_order=(1, 0, 2)))` the step has moved to
  box 0; after `_apply_course(NOMINAL)` it is back.
- T16 `test_ramp_boxes_collide_where_the_profile_says`: after
  `_apply_course` with a 15 deg ramp, a free box dropped at three y
  (up-slope, crest, down-slope) settles with centre z - half - z(y) == 0
  within 1e-3 (carpet friction holds it); with the ramp parked the same
  drops land on the section surface; in a 15 s tripod rollout with a 10 deg
  nominal ramp at least one foot contact involves `ramp_up`
  (`foot_contacts` and contact geom ids via `on_step`), with the ramp off
  none involves a `ramp_*` geom.
- T17 `test_body_clearance_on_the_slope`: robot teleported level over the
  mid up-slope with >= 5 cm clearance: `body_clearance()` equals the min
  over belly geoms of `mj_geomDistance` to the nearest floor box divided by
  cos a (abs 1e-6); over a flat section it equals it (1e-9); over 100 random
  poses it is >= it (upper bound); lifting `qpos[2]` by 0.04 raises it by
  0.04; on flat and rugged the old `_floor_height_function` is still used
  (existing clearance tests unchanged).
- T18 `test_foot_contacts_count_the_ramp_and_every_section`:
  `foot_contacts()` is True for a foot resting on box 5 and on `ramp_up`,
  False in the air.
- T19 `test_benchmark_course_rollout_overhead`: a 15 s tripod rollout on the
  course takes <= 1.25 x the plane (best of 3; skipped under `-m "not
  slow"`), and a `HexapodSim` build < 0.2 s.
- T20 `test_scenarios_are_restored_bit_exactly_on_the_course`: copies of
  `geom_friction, geom_condim, geom_pos, geom_quat, geom_size, geom_aabb,
  geom_rbound, geom_priority, qpos0` before a rollout with
  `Scenario(course_order=(2, 0, 1), course_friction=(0.3, 1.2, 0.7),
  course_torsional=(0.05, 0.01, 0.02), ramp_angle_deg=12, ramp_run=0.4,
  ramp_at=1.3, friction_scale=0.8)` equal the arrays afterwards
  (`assert_array_equal`); a nominal rollout afterwards `==` one before; the
  existing `test_scenarios_are_temporary` keeps passing on carpet.
- T21 `test_scenario_permutation_moves_condim_step_and_spawn`: with
  `course_order=(1, 0, 2)` applied, box 0 has carpet's condim 4 / torsional
  0.02 and its top at the carpet height, box 1 has linoleum's, `qpos0[2]`
  rose by the carpet height; `course_friction` applies per surface index
  and replaces `friction_scale` (nominal x scale when the band is absent);
  an order that is not a permutation of 3 or a band of the wrong length
  raises `ValueError`.
- T22 `test_course_fields_are_ignored_on_other_floors`: the same genome on
  flat under `Scenario(friction_scale=0.9, phase=0.3)` and under the same
  plus course fields gives an identical `RolloutResult`.
- T23 `test_foot_friction_scale_folds_into_every_section`: with
  `foot_friction_scale=0.5` every floor box's sliding is 0.5 x its surface
  value, the feet keep priority 0, `set_friction(0.5)` on a course puts
  0.5 x 0.5 on all 53 geoms and keeps condim per section; linoleum keeps the
  priority-2 behaviour (existing `test_foot_material_scales_only_foot_friction`).
- T24 `test_race_clock_is_horizontal_on_the_ramp`: with
  `simulation.RACE_DISTANCE` monkeypatched to 1.5 and a 15 deg ramp from
  1.0 to 1.8 m, `time_to_3m` equals the first control step where the core's
  horizontal `(core_xy - start) @ forward >= 1.5` (not the slope length);
  the existing "walked off after finishing keeps the race time" test is
  mirrored on the course with `COURSE_AHEAD_M` monkeypatched small.
- T25 `test_lane_measures_the_lane_the_robot_needs`: a still race body
  gives `lane == 1.20` (abs 2e-3), `short` 0.80; after `_teleport(x=-0.5)`
  2 x (0.5 + 0.4); `None` when `measure_lane=False`; `data` untouched.

tests/test_course_evolve.py (randomisation, CLI, replay/report, heldout):

- T26 `test_course_draws_follow_the_old_ones_and_only_when_enabled`:
  `Randomization(course=CourseRandomization(ramp_probability=1.0)).draw(rng, 3)`:
  every scenario has a permutation of 3, frictions / torsionals in band,
  angle in [5, 15], run in [0.3, 0.5], at in [1, 2]; across scenarios 0-2
  every surface appears once in every slot; with `ramp_probability=0`,
  bands `None`, `shuffle=False` the corresponding fields stay default; the
  course-less draws of the same seed are identical in the six old fields;
  `uniform(0.3, 1.2, 3)` for seed 3 is pinned by the literal
  (0.3770842504292619, 0.5131294559364897, 1.0211470186857572).
- T27 `test_ramp_sampling_is_systematic`: with p = 0.5, every `draw(rng, 12)`
  has exactly 6 ramps and `draw(rng, 4)` exactly 2; with p = 0.25 and K = 4
  exactly 1; over 400 single draws the on-rate is 0.5 +- 0.1; the draw count
  per call does not depend on which scenarios got a ramp (two seeds with
  different outcomes consume the same number of draws).
- T28 `test_course_randomization_validates_and_round_trips`:
  `CourseRandomization(friction=(1.2, 0.3))`, `(ramp_probability=1.5)`,
  `(ramp_angle=(5, 40))`, `(ramp_at=(0.5, 2))`, `(sections=0)` and
  `Randomization(validation_samples=0)` raise `ValueError` mentioning
  "randomization"; `Randomization.to_dict()` holds both new keys;
  `EvolutionConfig.from_dict(json round trip) == original` (lists coerced
  to tuples, nested dict to the dataclass); a dict without the keys loads
  with `None`.
- T29 `test_validation_set_size`: `validation_scenarios(EvolutionConfig(seed=5,
  randomization=Randomization(samples=2, validation_samples=12, course=
  CourseRandomization())))` has 13 entries, NOMINAL first, fixed across
  calls, 6 with a ramp; with `validation_samples=None` the length is
  `samples + 1`.
- T30 `test_course_run_is_reproducible_and_survives_stop_and_resume`: two
  3-generation popsize-4 runs on `EvalSpec(short, (course,))` with
  `Randomization(samples=2, course=CourseRandomization())` give equal
  history; a run stopped at the 5th `EvaluationPool.evaluate` and resumed
  reproduces the uninterrupted history `best` column (pattern of
  `test_randomised_run_survives_stop_and_resume`).
- T31 tests/test_stopping.py::`test_resume_in_a_new_process_continues_the_same_search`
  parametrised over a course spec (PYTHONHASHSEED 0 and 12345).
- T32 `test_evaluator_keys_on_course_and_flat`:
  `Evaluator(EvalSpec(short, (course, flat))).evaluate(genome, (), scenarios)`
  has keys `course#i` and `flat#i`, fitness == mean, every duration >= 15;
  the flat results equal those of the same scenarios with the course fields
  stripped.
- T33 `test_preflight_builds_every_spec_terrain_and_checks_sections`:
  `preflight(EvalSpec(short, (course,)), EvolutionConfig(randomization=
  Randomization(course=CourseRandomization())))` passes; with
  `course.sections = 4` it raises "sections"; with the block but
  `terrains=(flat,)` it raises "--terrains course"; a course terrain the
  simulator cannot build raises before anything is written.
- T34 `test_cli_validates_the_course_flags_before_writing` (parametrised,
  pattern of `test_cli_rejects_bad_settings_before_writing_anything`): each
  of `--randomize-course` without a course terrain, `--ramp 20 0.4 1.0`,
  `--ramp 10 0.4 0.5`, `--course-step 0.02`, `--course-friction 1.2 0.3`,
  `--ramp-probability 1.5`, `--ramp-at 0.5 2`, `--validation-samples 0`,
  `--validation-samples 4` without `--randomize`, `--terrains course
  --duration 40` exits 2 with stderr starting `error:` and no run directory.
- T35 `test_cli_records_the_course_in_config_json`: `--terrains course flat
  --ramp 10 0.4 1.2 --course-step 0.003 --randomize-course --course-friction
  0.4 1.1 --validation-samples 4 --randomize-samples 2 --generations 1
  --popsize 4` writes `spec.terrains[0].sections` (3), the ramp keys, the
  carpet section `height` 0.003, `randomization.course.friction [0.4, 1.1]`,
  `shuffle true`, `ramp_probability 0.5`, `validation_samples 4`; best.json
  `validation_scenarios` has 5 entries, `[0] == NOMINAL.to_dict()`, the
  others carry `course_order` lists and exactly 2 ramps; `terrains` keys are
  `course#0..4`, `flat#0..4`; the run name contains `course`.
- T36 `test_branch_inherits_the_course_settings`: `--branch-from` a course
  parent with no terrain flags keeps the parent's course (ramp, step), its
  course block and `validation_samples`, with no spurious lineage changes;
  `--ramp 5 0.3 1.5` on the branch changes only the ramp and lineage
  `changes` lists `spec.terrains`; `--terrains flat` alone exits 2 with
  `error:` naming `--terrains course` (the inherited course block has no
  course to act on); `--terrains flat --no-randomize-course` drops the
  block, keeps the old randomisation and lists
  `evolution.randomization.course` in `changes`; a branch of a fast-l-style four-floor run with
  `--terrains course --randomize-course` gets the course under the parent's
  calibration and `changes` include `spec.terrains` and
  `evolution.randomization.course`.
- T37 `test_calibration_reaches_the_course_sections`:
  `Calibration.from_dict({"terrain_friction": {"carpet": 0.7}}).apply_to_terrain(
  TERRAINS["course"]).sections[1].friction == 0.7`, the other sections and
  the own fields consistent; `{"course": 0.5}` is rejected mentioning
  "sections"; `EvalSpec.terrain("course")` on a run with a stored
  calibration applies it; `calibration.example.json` leaves every preset
  equal, the course included.
- T38 `test_replay_and_report_accept_a_scenario`: `replay.main([run,
  "--terrains", "course", "--scenario", "1"])` prints a course row, names the
  scenario and a `lane m` column; `--scenario 9` and a run without
  randomisation exit 2; `--random-course 3` twice gives identical rows;
  `--scenario 1 --random-course 3` exits 2; `--ramp 10 0.4 1.2` on the course
  changes the row; `report.main([..., "--race", "--terrains", "flat",
  "course", "--random-course", "3"])` prints "time to cover 3 m" with a
  course column; `champion_results(run, ["course"], 15.0,
  scenario=random_course(3))` equals the replay row;
  `test_replay_reports_every_terrain` still passes with the course row.
- T39 `test_random_course_is_fixed_and_course_only`: `random_course(7) ==
  random_course(7)`; `friction_scale == 1.0`, `servo_scale == 1.0`,
  `extra_delay == 0.0`, `extra_payload == 0.0`, `phase == 0.0`, `bump_seed is
  None`; `course_order` is a permutation; `heldout.course_scenarios()` has
  12 entries, identical on a second call, 6 with a ramp, every old field
  nominal.
- T40 `test_heldout_course_block_runs_one_job`: `heldout.evaluate` on one
  course job in-process with `DURATION` monkeypatched to 15 returns a lane
  between 1.2 and 2.0 m for the race body and the old tuple indices
  unchanged.
- T41 `test_split_champion_check_is_bit_identical` (task 10):
  `EvaluationPool(spec, workers=3).evaluate([g], (), validation_scenarios)`
  equals `Evaluator(spec).evaluate(g, (), validation_scenarios)` key for key
  (fitness to 0 ulp, `terrains` dict order and values, `command_range`);
  with random frictions or two genomes the old path is used (spy on
  `_evaluate_job` counts jobs); `test_randomised_evolution_gives_the_whole_generation_the_same_draws`
  and `tests/test_stopping.py` still count one `evaluate` call per check.

## 8. Tasks (TDD; each small enough for one agent)

**Task 0. Compatibility guards on today's code.** Files:
tests/test_compat_guards.py, tests/fixtures/capture.py,
tests/fixtures/randomization_draws_seed1.json. Write T1-T6 (T5 against
today's six-field `Scenario`, asserting only the plain-default property and
the old-pickle shape), run `capture.py` to write the 50-draw fixture, run the
guards green. Done when: `uv run pytest tests/test_compat_guards.py` passes
on the untouched code and the fixture is committed. Depends on: none.

**Task 1. Terrain fields, validation, serialisation, preset, pure course
geometry.** Files: hexapod/terrain.py; tests/test_course.py (T7, T8, T9,
`floor_geom_ids` part of T10). Add the six fields, `is_course`,
`__post_init__` (coercion + new-field and course validation),
`as_course`, `to_dict` (8 keys + non-default course keys), `from_dict`,
`TERRAINS["course"]`, the constants of 2.1, `max_rollout_seconds` course
rule, `floor_geom_ids`, `CourseLayout`, `course_layout`, `ramp_boxes`,
`course_floor_height`, `course_spawn_height`. Tests first. Done when: T7-T9
pass, the whole existing suite passes (the `course` preset now enters
parametrised tests over `TERRAINS`; mark `test_floor_friction_overrides_the_robot_geoms`
for the course `xfail(strict=True)` until task 2 or run the suite after
task 2). Depends on: 0.

**Task 2. Course world, spawn height, calibration.** Files:
hexapod/terrain.py (`build_world`, `spawn_height(..., terrain=)`);
hexapod/evolve.py:137 (`Terrain.from_dict`); hexapod/calibration.py
(`apply_to_terrain` recursion, key check); calibration.example.json note;
tests: T10, T11 (modified), T37. Course branch of `build_world` (plane ->
back pad box, 50 section bodies, 2 parked ramp bodies, friction / condim /
priority per slot, `geom_sameframe` left to the sim), `spawn_height`
course branch. Done when: T10, T11, T37 pass and `uv run pytest -q` is
green. Depends on: 1.

**Task 3. HexapodSim: floor list, course floor height, nominal layout
writes, edge rule, contacts, lane, benchmark.** Files:
hexapod/simulation.py (`__init__`, `_apply_course(layout-only form)`,
`floor_height`, `_left_the_terrain`, `foot_contacts`, `_rollout` lane
tracking and `measure_lane`, `RolloutResult.lane`); tests T12, T13, T14,
T15 (nominal step part), T16 (nominal ramp parts), T17, T18, T19, T25.
`self._floors`, `self._floor = self._floors[0]`, `self._finite`, nominal
`CourseLayout`, `geom_sameframe = 0` for the ramp geoms, `_apply_course`
writing every array of 4.3 from a layout (scenario mapping comes in task 4;
here called with the nominal layout from `__init__`), course branch of the
floor-height function reading `self._course_layout`, `floor_height(xy)`,
lane. Keep every old-floor statement identical. Done when: T12-T19, T25
pass, T4 (stored champions) still passes, and the task report quotes the
benchmark numbers (plane vs course, 15 s). Depends on: 2.

**Task 4. Scenario fields, from_dict, apply/restore in rollout, overrides.**
Files: hexapod/simulation.py (`Scenario`, `rollout`, `set_friction` on a
course, `_apply_course(scenario)` via `course_layout`, `qpos0` shift,
foot-scale fold-in, `SimConfig` docstring); tests T5 (extend to the new
fields), T15, T16, T20, T21, T22, T23, T24. Done when: T15-T24 pass, T4
passes, `test_scenarios_are_temporary` and `test_foot_material_scales_only_foot_friction`
pass unchanged. Depends on: 3.

**Task 5. Randomisation: CourseRandomization, draw tail, validation set,
random_course, preflight, Evaluator keys, resume.** Files: hexapod/evolve.py
(`CourseRandomization`, `Randomization.course` / `validation_samples`,
`draw`, `validation_scenarios`, `random_course`, `preflight`,
`EvalSpec.from_dict`); tests T26-T33, T31 in tests/test_stopping.py. Write
T26/T27 first and keep T1/T2 green throughout. Done when: T1-T3 and T26-T33
pass; the existing branching / stopping tests pass unchanged. Depends on: 4.

**Task 6. evolve CLI flags and branch inheritance.** Files:
hexapod/evolve.py (`_parse_args`, `_spec_from_args`, `_config_from_args`,
`main`'s rollouts line); tests T34, T35, T36. Flags of 5.1 with their
implications; every invalid combination exits 2 before any file. Done when:
T34-T36 pass. Depends on: 5.

**Task 7. replay and report: scenario, random course, ramp, lane column.**
Files: hexapod/replay.py, hexapod/report.py; tests T38, T39 (random_course
part). `--scenario N`, `--random-course SEED`, `--ramp DEG RUN AT`,
`--friction` on a course, `scenario` kwarg on `record_video` / `watch`,
`champion_results(..., *, scenario=NOMINAL, ramp=None)`, `lane m` column.
Done when: T38 passes and `test_replay_reports_every_terrain` /
`test_report_*` pass with the course row/column. Depends on: 5.

**Task 8. heldout random-course block and the zero-shot numbers.** Files:
experiments/heldout.py; tests T39 (heldout part), T40; METHODOLOGY.md
numbers. Add `course_scenarios()`, `COURSE_RUNS`, the course jobs after the
existing ones, lane in `evaluate`, the second table, the `course`
selector; keep the seed-2026 rows and the TOTAL stride untouched (T6).
Then run `python experiments/heldout.py course` read-only for fast-l-robust,
race24-cpg and race24-legs-forever (39 rollouts of 30 s, under a minute on
16 workers) = PLAN item 0's zero-shot test, and record the numbers. Done
when: T39/T40 pass and the three champions' course times, rules and lane
are in METHODOLOGY. Depends on: 7.

**Task 9. Parallel champion check inside `EvaluationPool.evaluate`.**
Files: hexapod/evolve.py:291-305; test T41. Split only when `self._executor`
is set, `len(genomes) == 1`, `len(scenarios) > 1` and `random_frictions ==
()`: submit one job `(genome, (), (s_i,))` per scenario, rename each
result's `name#0` keys to `name#i`, rebuild `terrains` terrain-major /
scenario-minor exactly as `Evaluator.evaluate` orders them, fitness =
`np.mean` / `min` over the rebuilt list (bit-identical floats),
`command_range` per joint = `[min(lows), max(highs)]` over the parts whose
range is not `None`, else `None`. Public signature unchanged so the spies
keep counting one call per check. Done when: T41 passes and the existing
branching/stopping tests pass; the task report quotes the per-generation
wall time of a `--validation-samples 12` course run before/after (expected
~2.5 s -> ~1 s). Depends on: 5 (independent of 6-8; do it before the first
hardening run).

**Task 10. Documentation.** Files: README.md (Terrains table: course row,
runway/cap, forward = +y, the 3 m race is horizontal, that fitness/race are
unchanged and flat stays for the 13 s comparison; CLI flags; the recipe;
`lane m`); METHODOLOGY.md 4.4 and 6.7 plus a course-model subsection
(geometry, periodic choice, randomisation and draw order, validation set,
zero-shot numbers); CLAUDE.md (layout row for terrain.py; Conventions:
forward = +y, the course model, the in-place mutation recipe; "ARIEL facts
that are easy to get wrong": one geom per static body, `geom_sameframe` =
0 before rotating, `geom_aabb`/`geom_rbound` after resizing, `bvh_aabb`
never needed for one-geom bodies, static-static pairs never collide, the
plane -> box conversion; test count); PLAN.md item 0 status. Done when: the
docs describe what the code does and `uv run pytest -q` reports the new
count. Depends on: 8, 9.

## 9. Risks

1. **MuJoCo internals** (verified on 3.14.0 as pinned through ARIEL):
   `geom_sameframe` must be 0 before a rotation takes effect, `geom_aabb` and
   `geom_rbound` must follow a resize, world-body geoms and multi-geom
   static bodies are baked (one geom per static body is the whole trick).
   Each rule is pinned by a contact-level test (T15, T16, T12), so a MuJoCo
   upgrade fails loudly.
2. **The crest is physical**: a two-sided 15 deg ramp with 0.4-0.5 m runs
   is an 11-13 cm hump under an 0.84 m body; the 2 cm body rule, and
   probably the robot, may fail on it. Training with p = 0.5 and 5-15 deg
   could spend half the compute on scenarios every gait fails. Mitigation:
   the recipe starts with `--ramp-angle 5 10 --ramp-probability 0.25`, the
   heldout block reports ramp and no-ramp rows separately, and lab question
   7 (ramp length and angle) decides the band.
3. **Cost**: +11-17.5 % per course rollout for 43-67 floor geoms (expected
   ~+13 % at 53), only on the course; a course run with K = 4 is still 3x
   cheaper per genome than today's four floors x 3. If a 1 m box grid proves
   too slow, `COURSE_AHEAD_M` 40 with `COURSE_MAX_SPEED` 1.3 (30.2 s cap)
   saves ~3 %.
4. **Geometry is guessed until the lab**: 1 m sections, the carpet step,
   ramp runs and placement, the surface names; every course number must be
   re-run after calibration (PLAN item 1).
5. **Foot pads fold into every robot/floor contact on a course** (not only
   the feet): runs comparing pad values across course and single floors
   must note it; the alternative (priority-2 feet) is impossible with
   per-section friction and condim.
6. **Ramp placement is absolute** (band 1-2 m) and the ramp may straddle a
   section border carrying the foot slot's surface; intended (the real
   ramp's position relative to the borders is unknown) and reported by the
   heldout block; tying it to the carpet slot is a three-line change in
   `draw` (open decision 4).
7. **Validation set growth**: 13 champion rollouts per generation; without
   task 9 the serial check dominates a 16-worker generation (~1.7 s vs
   ~0.8 s); with it ~0.15 s.
8. **`replay`/`report` defaults gain the course** (one extra 15 s rollout per
   run; a fifth column); experiments parse `champion_results` by name, not
   by column count, so none break.
9. **Absolute band replaces `friction_scale` on the course while the scale
   still applies to `flat`** in a mixed run; documented in `Scenario`.
10. **PPO/NEAT accept `course` silently** (PPO's floor one-hot all zeros);
    out of scope (not resumed), noted in their docstrings.
11. **Guards skip without runs/**: T4 only protects on this machine (runs/
    is iCloud-synced and read-only here; the test never writes).
12. **`Terrain` gains a `__post_init__`**: only the new fields and course
    consistency are validated, so no existing construction can start
    raising; `replace(course, friction=x)` without the sections does raise
    by design (use `as_course`).

## 10. Open decisions (recommendation first)

1. Beyond 3 m: **periodic pattern, ramp once** (2.6) vs extending the last
   section (one-line switch).
2. Runway: **50 m ahead and behind, 1.5 m/s bound, 32.8 s cap, 53 floor
   geoms (~+13 %)** vs 40 m / 1.3 m/s (30.2 s cap, ~+11 %).
3. Nominal preset: **(linoleum, carpet, flat)**, carpet in the middle slot,
   placeholder names and frictions until the user asks the organisers;
   alternative neutral names `surface_a` / `surface_b` (then calibration
   keys change).
4. Ramp position: **absolute band 1.0-2.0 m for the foot, 0.3-0.5 m runs,
   carrying the surface of the slot under its foot** vs tied to the carpet
   slot (first carpet slot starting >= 1 m, which under the nominal order is
   slot 1 anyway).
5. First hardening run: **narrow ramp band (5-10 deg, p 0.25)** until lab
   question 7, vs the full 5-15 deg / 0.5.
6. Course friction band **replaces** `friction_scale` on the course
   (effective band exactly 0.3-1.2; the +-20 % returns after the lab) vs
   both applying (0.24-1.44).
7. Foot pads: **fold `foot_friction_scale` into every section** vs refusing
   it on a course.
8. Clearance on the slope: **vertical gap** (CLAUDE.md's definition, upper
   bound, old code path verbatim) vs perpendicular.
9. Validation set size: **`--validation-samples 12` on hardening runs, default
   `None` (= samples)** vs 12 by default for course runs.
10. Draws: **rotated permutations + systematic ramp sampling** vs plain iid
    (simpler, more per-generation drift).
11. Walls: **not modelled; `lane m` reported** vs two static boxes at
    x = +-0.75 (add later if any gait's lane exceeds 1.5 m).
12. Training mix: **`--terrains course` only, K = 4** vs `course flat`.
13. Parallel champion check: **task 9 now, before the first hardening run**
    vs later.
14. Step: **default 0, `--course-step M` on the carpet section** vs a
    per-section `--section-height NAME M`.

## 11. Effort

About 3 working days for one agent with TDD: task 0 (hours); tasks 1-4
(terrain, world, sim, scenario mutation) ~1.5 days; tasks 5-7
(randomisation, CLI, replay/report) ~1 day; task 8 (heldout block + the
zero-shot runs, under a minute of compute) ~0.5 day; task 9 ~0.25 day; task
10 ~0.25 day. Compute: negligible (box worlds build in 20 ms; the test suite
grows by ~40 tests, the slowest being the course stop/resume and the
new-process resume; T4's 19 rollouts take ~3 s).

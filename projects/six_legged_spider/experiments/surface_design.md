# Real surfaces of the race course: design specification (extends course_design.md)

Date: 29 Oct 2026. Base: `experiments/course_design.md` (the implemented
course model; nothing below contradicts its verified facts or its
compatibility guards T1-T6) plus the lab facts of 28/29 Oct
(`experiments/real_course.md`, the dated record) and the four fact-finding
stages of 29 Oct: literature (friction bands), MuJoCo probes (runtime
geometry), the bump experiment (what the mat does to the champions) and
the foot-switch note. Labels: **verified** (a probe or test on this
machine, MuJoCo 3.14.0, ARIEL `fdf454c`), **literature** (cited),
**(assumption)** (our reading), **FILL** (a lab answer still to come; the
placeholder names the question: `FILL-Q6` = `real_course.md` section 3
question 6, `FILL-7.3-r3` = `LAB_CHECKLIST.md` section 7.3 row 3).

Every timing in this document was taken on a machine loaded by the two
hardening runs `course-fl` / `course-legs` (8 workers each, load average
18-19 on 18 cores): only back-to-back relative numbers mean anything.
Nothing under `runs/` was written; no training run was touched.

**Revised 30 Oct 2026** after the two reviews of 29 Oct (physics, code; fix
probe `scratchpad/surfaces/fix/mat_friction_probe.md`): re-based on the
current `real_course.md` (the user's afternoon answers of 29 Oct are facts
here, not expectations); the bump envelope follows the built patches (4.3,
4.5: the review's one *must* finding); the bump layout (`bump_seed`,
`bump_patches`) is recorded in every lab run; mat compliance is a
randomised band (4.4); the turf gets a compliance probe before the
hardening branch (S6a); foot pads are out (7); the tests the new presets
break are listed (5.3). Both hardening runs finished on 29 Oct
(`course-fl` +2.07 at generation 541, `course-legs` +3.42 at 1000):
nothing is training on the machine now; the timings of section 0 were
taken under their load.

**Decisions in ten lines.**

1. Three plain presets `cardboard` 0.35 / `turf` 0.40 / `bumpmat` 0.70 (literature nominals; bands 0.25-0.50 / 0.25-0.60 / 0.45-1.00, replaced by the tilt tests); `TERRAINS["course"]` is untouched, the real course is `TERRAINS["lab"]`.
2. The mat is exact convex geometry (strips + stepped Reuleaux mesh hulls, 558-567 geoms per 1 x 1.5 m patch) in **one** static body moved per scenario by `body_pos` / `body_quat`; heightfields are rejected; one tile pattern, strips across the course (user facts).
3. Two patches (occurrences s and s + 3 m) cover the 3 m clock; the envelope (`floor_height`, clearance, spawn) adds the 9 mm apex height only inside the built patch windows; everywhere else a mat slot is the flat slab with the mat's friction (rules exact, `fwd 30 s` optimistic past 6 m).
4. The layout seed and patch count are Terrain fields written into every lab config.json / best.json (`bump_seed` 2027, `bump_patches` 2), the pattern numbers pinned by a literal test; per-rollout variation = shift + flip in `Scenario.bump_shift`.
5. The ramp: 10 deg (fact), 0.5 m up / 0.5 m down (the user's assumption of the build), tied to the turf (`ramp_in`), probability 1, 8-12 deg, run 0.45-0.55; a plateau or a foot lip is modelled only if the lab finds one.
6. Bump compliance: rigid nominal plus a randomised band of 0-1.5 mm beyond the rigid build's own penetration under the S12 probe (`bump_softness`, per-scenario solref on the bump geoms; band top = 2.03 mm absolute on the probe, 4.4), because a corner flattens ~1.4 mm of a real TPE apex (assumption; the 0.2-0.45 mm figure is for a flat top); the turf stays an optimistic rigid 8 mm sheet unless the S6a probe (soft pile slab) changes a ramp result.
7. The bump effect (+0.6..+1.4 s on 3 m, the only rule breaker) holds at friction 1.0, 0.70 and 0.45 alike (fix probe), so the mesh mat is needed over the whole band.
8. Foot pads are out (user, 29 Oct); `foot_friction_scale` stays 1; the tilt tests are bare brick, face-down values are the ring's (the real brick is hollow).
9. Guards: T42 replays the course-fl / course-legs records bit for bit; T7's name literal, two tests parametrised over every preset and the default-table test are edited explicitly (5.3); the default replay / report tables gain `lab` only.
10. Order: S0 guards -> S1 presets -> S2 world -> S3 sim -> S4 randomisation / CLI -> S5 replay / report / heldout -> S6 benchmark + zero-shot, S6a turf probe, S12 softness calibration -> S7 branch `lab-fl` / `lab-legs` -> S8 docs; S9 switches after S4; S10 / S11 / S13 blocked on the lab.

## 0. Facts verified for this design

| fact | how | result |
|---|---|---|
| ARIEL foot brick | `scratchpad/surfaces/probe/probe0_sizes.log`, `literature/probe_foot_geometry.py` | a **10 cm cube** (geom half-extent 0.05 m, 0.055 kg); the core is the 20 cm cube (1 kg). The task text's "0.20 m cube" is wrong; `LAB_CHECKLIST.md` 7.1 already reads "0.10 m edge, half-extent 0.05 m" (corrected 29 Oct 15:06: nothing left to fix). The real brick is hollow with a ~60 % round opening in every face (`real_course.md` section 4): edges and corners are solid, a face stands on the ring (risk 9.8) |
| Race body mass, per-foot load | same | 3.76 kg (`fast-l-robust`) / 3.32 kg (`fast-k45t1s1`); tripod stance 12.3 / 10.9 N per foot; pressure 1.2 kPa on a face, 61 kPa on a 2 mm edge strip, 492 kPa on a 5x5 mm corner |
| Foot contact pose on the course | `probe/probe6_pads.log` | brick-frame (+-0.05, -0.049, -0.05), sd 0.008-0.019 along y only: the lower end-face corner/edge, never the face |
| One static body holding many geoms moves by `body_pos` | `probe/probe7_multigeom_body.py` (boxes, ellipsoids); **`design/probe_matbody_mesh.py`** (567 geoms: 27 strip boxes + 540 convex mesh hulls, 3 assets) | `body_pos` writes are live without recompiling: contacts follow (a brick dropped on the moved patch rests on `mat/b` geoms at z 0.0605, on `floor` where the patch was), parking at z = -5 removes every contact, writing the old pose restores it, `mj_setConst` keeps `body_pos` |
| `body_quat` of such a body | `design/probe_matbody_mesh.log` B | a 180 deg flip about z is live: `mj_ray` at (-x, -y) after equals the ray at (x, y) before to 2.2e-16 over 300 points |
| Per-geom friction / condim writes on 567 geoms | same, C | live: the brick's contact reads (0.33, dim 3) after the write and (0.70, dim 4) after the restore |
| Mesh hull of a stepped Reuleaux pyramid | same, D; `bumps/mesh_verify.log` | `mj_ray` at a large bump's centre = 0.0110 = strip top 0.002 + 0.009 (exact apex); 24/24 bump rays as designed; the stepped hull lies 0-1 mm above the smooth profile |
| Cost with the race body (5000 steps, crude tripod gait, best of 2) | same, E | course boxes 29.2 us/step = 1.00; **+ one 1 x 1.5 m mesh patch under the robot 2.40**; strips across 2.48; two patches in one body 3 m apart 3.18; one patch 5 m ahead (robot not on it) 1.57; box bumps instead of hulls 2.26; one dense patch (1647 geoms) 3.69; compile 10-14 ms in every case (course alone 12), `nbuffer` +0.7 MB (6.6 vs 5.9) |
| Heightfield mat | `bumps/ccd_diag_walk.log`, `race_results.md`, `drag_results2.md` | **rejected at every cell size**: MuJoCo collides one convex prism per cell with no normal filtering, so even a nominally flat 5 mm field gives 35 % of the walking robot's floor-contact normals tilted > 45 deg, shifts `race24-cpg` 10.50 -> 11.26 s and makes legs touch that never touch on the plane; refining 10 -> 5 -> 2.5 mm makes it worse (11.40 / 11.58 / 12.36 s) |
| Exact mat geometry vs the champions (30 s, friction 1.0 / torsional 0.02 on the mat: 43 % above the preset's nominal 0.70 / 0.01, the top of its band) | `bumps/race_mats.py`, `race_results.md` | 3 m time +0.58..+1.10 s (`fast-l-robust`), +0.70..+1.12 (`race24-cpg`), +0.58..+1.38 (`race24-legs-forever`) over 3 layouts x 2 orientations, against -0.36/+0.52, -0.06/+0.26, -0.04/+0.20 s for friction 0.7/1.3 alone; rules broken by the bumps only (race24-cpg body 1.40-1.80 cm, legs -0.11..+0.89 cm: along -0.03..+0.89, across -0.11..+0.45); bump height x0.5 +0.16..+0.26 s, x2 +2.4..+7.3 s; dense tile +0.9..+1.5 s; smooth vs stepped hull 0.04-0.32 s; strips alone +0.04..+0.12 s; across vs along ~+0.2 s; layout-to-layout spread 0.1-0.8 s |
| Exact mat at the preset's friction (30 s, layout s1, along and across; the plane at the same friction / torsional as control) | `fix/mat_friction_probe.py`, `fix/mat_friction_probe.md` (29 Oct 15:22) | the bump effect does **not** collapse below mu = tan 31 deg = 0.6: 3 m time, mesh minus plane, at 1.0 / 0.02: +0.72..+1.38 s; at **0.70 / 0.01: +0.64..+1.16 s**; at **0.45 / 0.01: +0.72..+1.42 s** (along 0.70 / across 0.70 / along 0.45 / across 0.45: fast-l-robust +0.96 / +0.64 / +1.18 / +0.86, race24-cpg +1.14 / +1.16 / +1.26 / +1.42, race24-legs-forever +0.66 / +1.08 / +0.80 / +0.72); rule breaks grow as friction drops (race24-cpg legs +0.73 / +1.30 cm at 0.70, -0.03 / -0.14 cm at 0.45 with 4.2 / 3.3 % of steps too close; body 1.5-1.8 cm, 1.4-2.6 % of steps too low at both); the planes alone get faster as friction drops (-0.5..-0.9 s from 1.0 to 0.45) |
| Default arena, `body_quat` after `mj_setConst` (review probe, `build_world(course)` untouched) | `review/probe_review_arena_quat.py`, `.log` | `spec.memory` default -> `narena` 14.0 MiB; arena high-water 0.06 MiB (course boxes), 0.18 MiB with one sparse patch (567 geoms), with two (1134) and with the 1647-geom dense what-if, 5000 steps each; `body_quat (0, 0, 0, 1)` survives `mj_setConst` (rays within 2.2e-16 of the flipped body before it; restore + `mj_setConst` 0.0): **verified**, risk 9.10 closed |
| Drag of a 1.555 kg brick over the exact mat | `bumps/drag_probe2.py` | F/W 1.14-1.40 for an edge sliding along a strip (peaks 2.3-6.1), 1.8-2.6 ploughing across (peaks 4.4-8.1), corner 1.3-2.0, in a groove 1.29; rises 4-11 mm; never locks (travelled 0.77-0.80 of 0.80 m) |
| Static-static pairs, priority mixing, post-compile `solref`/`solimp` | `probe/probe2_overlap.log`, `probe5_alternatives.log` | no contacts between static geoms; the higher-priority geom's friction/condim/solref/solimp are used; a floor `solref` (0.1, 1) written after compile changes a brick's penetration 0.053 -> 0.71 mm, soft `solimp` -> 4.8 mm |
| `geom_gap` on the feet | `foot_switches/probe_contact_forces.py` | with `geom_margin` 0 and `geom_gap` 2/5/10 mm the physics is bit-identical (fitness 4.042731, same final position) while `data.contact` lists the inactive contacts: `foot_contacts()` reads "down" 61.6 / 66.0 / 73.2 % of foot-steps instead of 56.7 %; `margin = gap` instead changes the physics |
| Ideal switch statistics (`fast-l-robust`, 15 s, 50 Hz) | same | stance normal force p1 1.3 N, p5 3.4, p50 10.6, max 18.5 N; a 1 / 2 / 3 N threshold loses 0.2-0.3 / 1.2-1.9 / 3.7-6.0 % of touching foot-steps; a 1 / 2 control-step delay changes 4.0-4.8 / 7.1-8.0 % of readings; 2-sample debounce 3.8-4.2 %; touchdown speed p50 0.17 m/s (1-2 mm of switch travel = 6-15 ms) |
| Generic course runs | `runs/course-fl/config.json`, `runs/course-legs/config.json` (read) | both carry their own `course` terrain (linoleum, carpet, flat; no step, no nominal ramp) and the block `{shuffle, friction [0.3, 1.2], torsional [0.005, 0.05], ramp_probability 1.0, ramp_angle [8, 12], ramp_run [0.3, 0.5], ramp_at [1, 2]}`, samples 4, validation 12; `course-fl` branches `fast-l-robust` (oscillator, steering 2), `course-legs` branches `race24-legs-forever` (`neural-legs`, sep-CMA-ES, seed 42) |

## 1. Facts and assumptions

### 1.1 Stated by the user (verbatim from `experiments/real_course.md`)

28 Oct lab session, reported 29 Oct:

- **Three surfaces, one per section:** (a) **cardboard** (friction unknown,
  "around the same as fake grass"); (b) **fake grass** (artificial turf);
  (c) a **bumpy rubber mat** ("bumpy foot yoga kind of thing").
- **The incline is 10 degrees and it is in the fake grass section.**
- **Foot switch sensors can be obtained** (the user assumes plain touch
  sensors); the user intends to engineer the switches.
- Borrowing a servo is not possible (28 Oct).

29 Oct, the bumpy mat (user's measurements, from the photos):

- Three bump sizes, all stepped pyramids with terraces of about 1 mm:
  large: 0.9 cm high, 3 cm wide; medium: 0.7 cm high, 2.5 cm wide;
  small: 0.5 cm high, 2 cm wide.
- The material is not very soft, but under weight (pressing by hand) the
  bumps squeeze slightly, like foot-relief yoga mats.
- More photos and explanations of the other surfaces will follow.

Earlier (17 Oct): one 3 m run over three ~1 m sections; walls 1.5 m apart
(touching not penalised); start pose ours; clock probably starts on "go";
timing point and time cap unknown; foot pads allowed in principle
(superseded 29 Oct: nothing may be glued to a foot); board believed to be
a Raspberry Pi; no weight limit.

29 Oct, answers to our questions (user, afternoon; `real_course.md`
section 1 carries them as dated facts, which this design uses as such):

- **Bump spacing "around 2-3 cm"** (the gap between bump edges; centre to
  centre about 4.5-6 cm, matching the photo estimate).
- **Mat base 0.3 cm** thick: the tallest apexes are 1.2 cm above the floor,
  the base between bumps 0.3 cm.
- **The mat tiles will be taped to each other and to the floor.**
- **The ramp: 0.5 m up and 0.5 m down, both at 10 deg, no flat top** (the
  user's assumption of the organisers' build; used as the nominal and the
  centre of the run band; whether the turf lies over it and whether it
  starts at the section's edge stay FILL-Q6).
- **All tiles are the same pattern**; the denser look of the far tiles in
  the photos is perspective ("they are dense indeed" is the user's word
  for this one bump field).
- **The robot will walk ACROSS the grooves** of the mat: the strips run
  across the course and a foot meets a groove edge every 5-6 cm of travel.
- **Nothing can be glued to a foot, now or probably ever**: foot pads are
  out (`foot_friction_scale` stays 1; the bare-plastic friction is what
  counts); a foot switch must be fixed mechanically (screw holes, clip,
  zip tie). There are plenty of bricks; the +-45 deg knee mount exists.
- The servo is confirmed as the DFRobot SER0019 / DSS-M15 the code
  assumed; the board is a Raspberry Pi. Neither changes this design.

### 1.2 Our reading of the photos (assumption unless the user confirms)

From `real_course_photos/mat_01..18.jpg` (viewed again for this design:
`mat_10` side-on, `mat_15` top view beside the turf): black rubber-like
tiles with parallel grooves dividing them into strips about 5-6 cm wide
(fold hinges); bumps are rounded-triangular (Reuleaux) stepped pyramids,
one at a time across a strip in a loose zigzag, sizes mixed, roughly
4-6 cm centre to centre along a strip, covering about a fifth to a quarter
of the area with the flat base exposed between them (a brick corner can
stand on the base and push against a bump flank). The tiles further away
(`mat_01`, `mat_05-08`, the skyline of `mat_09-12`, the tile held up in
`mat_10`) look denser (3-4 smaller pyramids across a strip); the user says
they are the same tiles seen in perspective (one pattern: fact, 1.1), so
no second pattern is modelled. Tiles two abreast (~1.5 m = the lane), taped across the seams,
some corners lift, one tile has a smooth recessed rectangle. The grooves
are a few mm wide and deep. The turf lies beside the mat in the photos
(storage layout, not the course order). The turf pile looks 2-3 cm.
The yellow floor under everything shows a jigsaw edge in `mat_10`
(assumption: interlocking EVA foam puzzle tiles, i.e. soft and grippy),
which matters for `FILL-Q11` (does the course start on it).

### 1.3 Literature bands (surfaces/literature stage; every nominal is a literature-anchored assumption until the tilt tests of `LAB_CHECKLIST.md` 7.3 row 4 replace it)

| surface | bare brick nominal (band) | with rubber pads (band; pads are banned since 29 Oct: literature record only) | torsional (band) | condim | loaded thickness m (band) | anchors (literature) |
|---|---|---|---|---|---|---|
| cardboard | 0.35 (0.25-0.50) | 0.75 (0.50-0.90) | 0.005 | 3 | 0.004 (0.002-0.007), C flute assumed | HDPE vs corrugated 0.34 static (US 6,509,084 control); corrugated/corrugated 0.38 / 0.35 kinetic, corrugated vs rubber 0.82 / 0.76 (earticle A370111); rubber on cardboard 0.5-0.8 (Engineering ToolBox); flutes E 1.3-1.6, B 2.6-3.0, C 3.6-4.2, BC 6.1-6.7 mm; a brick corner (490 kPa) exceeds B-flute flat crush 331 kPa (TAPPI T 825) |
| turf | 0.40 (0.25-0.60), +-10-20 % by pile direction | 0.80 (0.60-1.20) | 0.02 (0.01-0.03) | 4 | 0.008 loaded (0.005-0.010); unloaded pile 0.020-0.032, soft | PE/PP monofilament 30 mm landscape turf datasheets (Quest, Lido Plus, TigerTurf Dublin); rubber/skin simulants on unfilled turf 0.97-1.20, filled ~0.57 (Loughborough 2134/22530); robot foot on real grass 0.53 +- 0.10, carpet 0.82 (Brandao 2017, arXiv 1706.08685); harder soles slip more on carpets, friction higher along the tufting (Hirai & Gunji 2001); pile buckles at 0.3-2 kPa (Euler estimate) so a loaded brick reaches the backing |
| bumpy mat | 0.70 (0.45-1.00) | 1.0 (0.80-1.50) | 0.01 (0.005-0.02) | 4 | base 0.003 (user, 29 Oct; literature 0.004-0.008); bump apexes 5/7/9 mm above the base | rubber on cardboard 0.5-0.8, on concrete 0.6-0.85, rubber/rubber 1.16 (Engineering ToolBox); solids on rubber 1.0-4.0 (RoyMech); TPE Shore A 53 kinetic ~1.26 (Avient Versaflex XP 2850); TPV Shore A 60 0.50-0.60 (Sarlink X10060B); EVA foam 0.5-0.7 (US 6,872,756); Gent's Shore-A relation: a 9 mm TPE bump squeezes 0.2-0.45 mm under 12 N spread over a 1 cm2 **flat top** (a corner or edge on the apex flattens ~1.4 mm: 4.4; EVA foam would give 1-3 mm) |
| 3D-printed PLA (the brick) | on steel 0.3-0.4 at 0.93 m/s (Ramadan 2023), 0.08-0.16 at 0.1-1 mm/s and 50-150 N (Braileanu 2023), static-kinetic jump <= 30 % (Stoimenov 2024) | | | | | counterface and speed change these several-fold: hence the wide bands |

Pads are out (nothing can be glued to a foot, user 29 Oct): the pad column
is a literature record only (ratio pad / bare ~2.1 / 2.0 / 1.4), `foot_friction_scale`
stays 1 and the tilt tests are done with the bare brick (section 7).
Face-down tilt values are those of the ring around the brick's opening, not
of a full face (`real_course.md` 4, risk 9.8).

### 1.4 Probe facts the design rests on

Section 0 lists them with their scripts. The four that decide the design:
(i) the bumps are not a friction change (3-4x the time effect of a +-0.3
friction change on the race bodies, the only thing that breaks the
leg and body rules, and the same at 1.0, 0.70 and 0.45 friction); (ii) a heightfield cannot represent them (prism
side-face normals at every cell boundary, non-convergent in the cell
size); (iii) convex geometry does (box/mesh contacts are exact; a brick
never falls through; a frictionless block is blocked by a bump side);
(iv) all bumps as geoms of **one** static body cost 2.4x the course boxes
with the robot on them and move at runtime through `body_pos` /
`body_quat`, while one body per bump costs 4.4x (broadphase) and world-body
geoms cannot move at all (`bumps/mesh_mat.py` put its geoms on the world
body: exact, but a fixed layout).

### 1.5 What the lab still has to fill in

Numbered as `real_course.md` section 3 numbers its questions (Q1, Q2 and
the mat parts of Q3-Q6 are answered: one pattern, across, base 0.3 cm,
gap 2-3 cm, taped, 0.5 m runs).

| placeholder | question | used by |
|---|---|---|
| FILL-Q3 / FILL-7.3-r2 | thickness of the turf (pile + backing, loaded) and of the cardboard; the step at each joint (the mat base is answered: 0.3 cm) | `height` of each section (defaults 0.004 / 0.008; the mat 0.003 fixed), `MAX_STEP_M` |
| FILL-Q4 / FILL-7.3-r7 | width of the bands between the grooves (our estimate 5-6 cm), groove width / depth, the exact bump pitch (user: 2-3 cm gap), share of the three sizes, tile size | `BumpPattern` constants (defaults: pitch 0.050, strip pitch 0.055, groove 0.003 x 0.002, sizes cycling L/M/S) |
| FILL-Q5 / FILL-7.3-r9 | cardboard loose or taped; turf fixed (the mat is answered: taped to each other and to the floor) | nothing in the model (a sliding sheet is not modelled: risk 9.6) |
| FILL-Q6 / FILL-7.3-r3 | ramp: turf over it or bare board; does it start at the section's edge; the foot edge height and whether it is bevelled (0.5 / 0.5 m runs and no top are the user's answer, to be confirmed on the build) | `ramp_surface` (default: the turf), `ramp_offset` (default 0) and its band; `ramp_run` 0.45-0.55; `ramp_top` 0; the lip (task S13) |
| FILL-Q7 / FILL-7.3-r1 | section order and the length of each section | nominal order of `TERRAINS["lab"]`, `--course-order`, `section_length` (per-section lengths: task S11) |
| FILL-Q8 / FILL-7.3-r6 | where the robot stands at "go" (whole body behind the line, or its centre on it) and where 3 m is measured to (front, centre, last part across) | `RACE_DISTANCE` reading (core centre today); whether the start is on the pad (task S10) |
| FILL-Q9 / 7.4 | the touch sensor, its mounting and read-out | section 6 (switch fields) |
| FILL-Q10 / FILL-7.3-r4 | tilt-test friction per surface, edge and face down, bare brick only (face down = the ring around the opening) | `terrain_friction` in the calibration file; the per-surface bands |
| FILL-Q11 / FILL-7.2-r10 | the yellow floor; does the course start on it or on the first section | the back pad surface (`start_pad`, task S10) |
| FILL-7.2-r5 | taped / bevelled / bare section joints | the step is a vertical face in the model; a bevel is not modelled (risk 9.5) |
| FILL-7.3-r5 | wall distance | `COURSE_BUMP_WIDTH_M` (the mat patch width, default 1.5) and the `lane m` limit |
| FILL-7.3-r8 (priority 1, S8) | mat compliance: squeeze of a large bump under brick + bottle, corner down and edge down | the `bump_softness` band (default 0-1.5 mm on the S12 probe's scale, 4.4), narrowed to the measurement converted through `experiments/results/s12_softness/probe_a0.log` section 3 (a measured mm is not a softness) |
| FILL-7.3-r10 / r11 | twist resistance per surface; turf pile direction | torsional / condim of the presets; anisotropy stays unmodelled |
| FILL-7.5 turf sink (priority 1, S8) | sink of a brick edge and of a corner under 1 kg in the turf; pile length and backing | `pile` / `pile_softness` of the turf section if S6a adopts the soft pile |

## 2. The three surface presets

### 2.1 Plain presets (single floors, usable alone and as course sections)

```
TERRAINS["cardboard"] = Terrain("cardboard", friction=0.35, torsional=0.005, condim=3)
TERRAINS["turf"]      = Terrain("turf",      friction=0.40, torsional=0.02,  condim=4)
TERRAINS["bumpmat"]   = Terrain("bumpmat",   friction=0.70, torsional=0.01,  condim=4)
```

Every value is the literature nominal of 1.3 (assumption) until
`calibration.json` `terrain_friction: {"cardboard": .., "turf": .., "bumpmat": ..}`
replaces it (`calibratable_floors()` picks the three names up
automatically; `apply_to_terrain` replaces `friction` only, so torsional
and condim stay the preset's: set them in `TERRAINS` from the twist test,
FILL-7.3-r10). `rolling` stays 0.0001 (unused with condim < 6). The
existing presets `flat`, `linoleum`, `carpet`, `rugged_carpet` and the
generic `course` are untouched. As single floors the three are planes with
the material friction: **`--terrains bumpmat` alone has no bumps** (the
bump geometry needs a course, 2.3 and 4) and under-represents the mat by
0.6-1.1 s; it is the "quick look" preset only, never a race floor. The
three plain presets are therefore not in the default replay / report
tables (`DEFAULT_TABLE_TERRAINS` = the five of today + `lab`, 5.1). Every
bump number of section 0 and 4.1 was taken at friction 1.0 / torsional
0.02 on the mat; the check at the nominal 0.70 / 0.01 and at the band's
floor 0.45 / 0.01 (section 0, `fix/mat_friction_probe.md`) gives the same
+0.6..+1.4 s and *more* rule breaks at 0.45, so the deltas carry over the
whole band and the nominal is not optimistic about the bumps.

### 2.2 The course preset `lab` (the real course; the generic `course` stays, section 5)

```
TERRAINS["lab"] = Terrain.as_course("lab", (
    replace(TERRAINS["cardboard"], height=0.004),                        # FILL-Q3; C flute (assumption)
    replace(TERRAINS["turf"],      height=0.008),                        # FILL-Q3; loaded pile + backing (assumption)
    replace(TERRAINS["bumpmat"],   height=0.003, bumps="sparse"),       # user 29 Oct: base 3 mm, one tile pattern, strips across (bump_strips="across", bump_patches=2, bump_seed=2027 are the defaults; all four written to disk for a mat section, 4.2)
), ramp_angle_deg=10.0, ramp_run=0.5, ramp_in="turf", ramp_offset=0.0)   # user: 10 deg (fact); 0.5 m up / 0.5 m down, no top (the user's assumption of the build); turf over it and the offset: FILL-Q6
```

Nominal order (cardboard, turf, bumpmat) is a placeholder (FILL-Q7): with
the shuffle on, the order is drawn per rollout anyway; `--course-order`
fixes it once known (5.2). Heights are absolute (the lowest surface's top
is not forced to z = 0; z = 0 is the lab floor under everything, FILL-Q11):
steps of 4 mm (cardboard/turf) and 5 mm (turf/mat base) nominal, all
inside `MAX_STEP_M` = 1 cm; the mat's bump apexes reach 3 + 9 = 12 mm
above the floor (a bump is geometry on top of the base, 4.2, not a step).
The turf is a rigid sheet at its loaded height: an optimistic plane (no
pile drag, no sink) until the S6a probe decides whether a soft pile slab
replaces it (2.4, 9.4).

### 2.3 Training bands per surface (bare brick; pads are out, 7)

| surface index | name | sliding (absolute) | torsional | height |
|---|---|---|---|---|
| 0 | cardboard | 0.25-0.50 | 0.005-0.03 | nominal (not randomised) |
| 1 | turf | 0.25-0.60 | 0.005-0.03 | nominal |
| 2 | bumpmat | 0.45-1.00 | 0.005-0.03 | nominal; bump heights nominal (x0.5 / x2 are 4x apart in effect, 1.4: the *measured* sizes are what we train on) |

Mechanism: `CourseRandomization.friction` (today one `(lo, hi)` for every
surface) also accepts **one pair per surface index** `((lo0, hi0), (lo1,
hi1), (lo2, hi2))` (before the permutation, like `Scenario.course_friction`);
the draw becomes `rng.uniform(los, his)` with length-n arrays, which
consumes exactly the n draws of today's `uniform(lo, hi, n)` and gives the
same floats when the three pairs equal the scalar band (assumption, pinned
by test T45). `torsional` likewise. CLI: `--course-friction-of NAME LO HI`
(repeatable; names resolved against the course's sections; any surface
not named keeps the scalar `--course-friction` band). One torsional band
(0.005-0.03) serves all three surfaces on purpose: it spans every
per-surface band of 1.3 (0.005 / 0.01-0.03 / 0.005-0.02), no literature
anchors a cardboard or turf value for PLA, and the twist test
(FILL-7.3-r10) is qualitative; `--course-torsional-of` exists for the day
a surface deserves its own band. Heights are not randomised: the lab
measures them (FILL-Q3) and +-2 mm is below the layout spread of the mat
(assumption); the mechanism (per-slab `geom_pos` z) is there if a band is
ever wanted. The fourth band of the lab block is the mat's compliance,
`CourseRandomization.bump_softness` (mm of apex penetration under the S12
probe, a 12 N brick corner, beyond the rigid build's own 0.533 mm; 0-1.5,
4.4).

### 2.4 The 1 cm step cap: keep it, and how to raise it safely

The loaded turf (5-9 mm, 1.3) and the mat base (3 mm, user fact; literature
up to 8 mm) stay inside `MAX_STEP_M` = 0.01; the unloaded turf pile
(20-32 mm) is soft and must **not** be modelled as a rigid step (a *soft*
slab with its top at the pile height is the S6a what-if); the mat's
apexes are geometry (4). So the cap stays until FILL-Q3 says otherwise. If
a measured base or backing exceeds 1 cm, raise it in this order, each line
a test: (1) `MAX_STEP_M` -> the measured maximum + 2 mm (`Terrain` height
validation, `--course-step` / `--section-height` ranges, the CLI
test literal `--course-step 0.02` -> a value above the new cap); (2)
spawn: `course_spawn_height` and the per-scenario `qpos0` shift (4.5) take
the max of the profile over |y| <= 1 m, so a tall slot 1 lifts the spawn
and the robot drops onto slot 0 at t = 0 (harmless at 1 cm, a stumble at
3 cm): reduce the radius to the body's reach (`COURSE_SPAWN_RADIUS` = 0.6 m,
the race body spans y in [-0.321, 0.521] at spawn, course_design.md 0) and
update the two spawn tests that expect "max of slot 0/1"; (3) body
clearance: unchanged (vertical gap at each belly point's own xy, so a
point past a step sees the higher floor: exact); (4) the ramp base:
unchanged (the ramp rests on its foot slot's surface); (5) the step is a
vertical box face of the full height: a foot landing on the lip is a real
trip (the real joints may be taped or bevelled, FILL-7.2-r5); (6) a slot
higher than its neighbour by more than the foot's 1 cm swing clearance
(`foot_switches/probe_contact_forces.log`: airborne corner p50 13.6 mm)
is a wall to the gait: say so in the run notes.

## 3. The ramp: 10 degrees, in the turf

### 3.1 Nominal and bands

The user's fact: 10 deg, in the fake-grass section. Nominal
`ramp_angle_deg = 10`, `ramp_run = 0.5` and `ramp_top = 0` (the user's
0.5 m up / 0.5 m down with no top, 1.1; `course-fl` trained 0.3-0.5),
tied to the turf (`ramp_in="turf"`, `ramp_offset` = 0.0 m from the start
of the turf slot: FILL-Q6 asks whether it starts at the section's edge),
carrying the turf's contact properties (`ramp_surface` = "" = the section
it is in; "bare board" would be a plain preset name, e.g. `plywood`;
FILL-Q6 asks whether the turf covers it). Crest height r tan 10 deg = 8.8 cm
at r = 0.5 (5.3 cm at 0.3). Bands: angle **8-12 deg** (assumption: +-2 deg
on a stated 10; `course-fl` already uses it), `ramp_probability` **1.0**
(the incline is certain), run **0.45-0.55** (+-10 % on the user's 0.5; the
one band used in 5.3 and 5.4), offset band `(0, L - 2 run)` = (0, 0) at
run 0.5 on a 1 m section (the ramp is the whole section), plateau band
none.

**The ramp foot.** The model's up box starts at zero height
(course_design.md 2.3: its end face runs from the foot point down and
forward, nothing of the box stands above the floor). A real board ramp has
a foot edge of its own thickness unless it is bevelled: 12-18 mm of
plywood (assumption) is a lip above `MAX_STEP_M`, which 2.4 keeps.
FILL-Q6 / 7.3-r3 therefore also asks for the foot edge height and whether
it is bevelled (S8 adds it to the checklist row); if it is above 1 cm,
task S13 models it as one `ramp_lip` step box at the foot (one geom per
static body, movable: verified) or a bevel box. Blocked until measured.

### 3.2 Tying the ramp to a section (new, `ramp_in`)

Today `ramp_at` is absolute (band 1-2 m) and the ramp takes the surface of
whatever slot holds its foot: with the shuffle on, 2 of 3 rollouts put the
ramp on cardboard or on the mat, contradicting the user's fact. New
`Terrain` fields (plain defaults, course only): `ramp_in: str = ""` (a
section name; "" = absolute `ramp_at` as today), `ramp_offset: float = 0.0`
(m from the start of that section's slot to the foot, `0 <= offset <=
section_length`), `ramp_top: float = 0.0` (plateau length, 0-2 m),
`ramp_surface: str = ""` ("" = the slot under the foot as today, else a
section name or a plain `TERRAINS` name). `course_layout` resolves the
effective foot: `at = slot_start(order^-1[index(ramp_in)]) + offset` when
`ramp_in` is set (`ramp_at` and the `ramp_at` band are then drawn as today
and ignored: the drawn value stays in the stored `Scenario`, since the
draw stream is pure, and `main` prints the note next to its
rollouts-per-genome line; `preflight` prints nothing), else `ramp_at`; `base_height` = the height
of the surface named by `ramp_in` (not of the slot: the same thing, since
that slot holds it). `CourseRandomization` gains `ramp_offset: (lo, hi) |
None = None` and `ramp_top: (lo, hi) | None = None`; `Scenario` gains
`ramp_offset: float | None = None`, `ramp_top: float | None = None`.
Validation: `ramp_in` must name a section; `ramp_top` in [0, 2];
`ramp_surface` must resolve; the tied ramp must fit the course from the
**last** slot, `(n - 1) L + ramp_offset + 2 ramp_run + ramp_top <=
COURSE_END_M` (every permutation is drawn with the shuffle on, so a ramp
that fits its nominal slot only would make `course_layout` raise inside a
rollout for some orders: `Terrain.__post_init__` checks the nominal
values, `preflight` the band maxima, S4); `_check_ramp`'s `at >=
COURSE_START_CLEAR_M` keeps applying to the absolute field only.

Every reader of a stored scenario resolves the effective foot through
`course_layout`, never from `Scenario.ramp_at`: `replay.scenario_label(scenario,
course)` prints "ramp 10 deg x 0.5 m in turf, foot at 1.0 m" when
`course.ramp_in` is set, and `heldout.ramp_within_race(scenario, terrain)`
classifies by `course_layout(terrain, scenario).ramp[2]` (with
`terrain=None` it keeps today's reading of `ramp_at`). Serialisation:
`ramp_in`, `ramp_offset`, `ramp_top` and `ramp_surface` are ordinary keys
of `Terrain.to_dict` (written only when non-default); `_RAMP_FIELDS`
stays `("ramp_angle_deg", "ramp_run", "ramp_at")`, the triple `to_dict`
always writes for a ramped course (T8's key tuple) and the triple
`course_layout` reads from a scenario; the two new scenario fields are
read through their own tuple `_TIED_RAMP_FIELDS = ("ramp_offset",
"ramp_top")`. `CourseRandomization.to_dict` writes its new keys
(`ramp_offset`, `ramp_top`, `bump_shift`, `bump_softness`, the per-surface
band form) only when non-default, mirroring `Terrain.to_dict`, so T28's
eight-key literal and the lineage `changes` of stored branches hold;
`from_dict` defaults the missing keys.

### 3.3 The start clearance

`COURSE_START_CLEAR_M` = 1.0 stays the floor of the absolute `ramp_at`
(old validation, unchanged). A tied ramp may start anywhere in its section,
so when the turf is **slot 0** (one shuffled rollout in three while
FILL-Q7 is open, or every rollout if the turf is first) the foot sits at
`offset` m from the start line: with offset 0 and run 0.5 the robot's
front (0.52 m ahead of the core) spawns over the crest. The layout honours
the geometry literally (no clamp: a clamp to 1.0 m would put the whole
ramp on the next section, a worse lie), and the spawn rule handles it: the
per-scenario `qpos0` shift becomes `max_{|y|<=1} z_applied -
max_{|y|<=1} z_nominal` over the profile (the same breakpoint search as
`course_spawn_height`). For every stored course run this is the same
float as today's `height[order[0]] - height_nominal[0]`: their course has
no step (every section height 0) and `ramp_at >= 1.0` gives the base
height at y = 1.0, so both expressions are `0.0 - 0.0` (T42 pins it).
For a course *with* a step the new rule differs from the old one where
the old one over-lifted the spawn by the step (the stepped test fixture:
T21's literal changes, 5.3). ARIEL then puts the
lowest corner 1 cm above the crest and the rear legs hang up to 9 cm in
the air at t = 0: the robot drops onto the slope. That is an honest
limitation (the real start pose is ours, PLAN item 15's standing start
places the feet with `floor_height` and removes it) and it only occurs
for turf-in-slot-0 with a small offset. If the organisers confirm the
turf is first and the ramp starts at its edge, item 15 moves up the plan.
For the 0.8 m body a ramp foot nearer than 0.55 m to the start line is
under the robot; the rollouts-per-genome line printed by `main`
(`preflight` prints nothing) says how many validation scenarios start on
the slope.

### 3.4 A flat top: a third parked box, built only when the ramp has one

Decision: if FILL-Q6 says the ramp has a plateau, add one static body
`ramp_top` with one box geom (the verified one-geom-per-body
configuration): `size = (W/2, top/2, T/2)`, top face at `b + r tan a`
from `y = at + r` to `at + r + top`, identity quaternion, parked at
`RAMP_PARK_Z` when `top = 0`; the down box moves to `at + r + top`.
`course_floor_height` gains the plateau segment (`z_r = b + r tan a` for
`r < u <= r + top`, then the descent over `(r + top, 2r + top]`);
`ramp_boxes(a, r, at, b)` keeps its signature and a new
`ramp_top_box(a, r, at, b, top)` returns the third pose, so T9/T16's
calls are untouched. **The body exists only when the terrain's nominal
`ramp_top > 0`**: the generic `course` and every stored course run keep
exactly 53 floor geoms and their body/geom numbering (T10's literal; the
unverified question whether an extra parked body is bit-neutral never
arises), `RAMP_GEOMS` becomes a function of the model (`floor_geom_ids`
appends `ramp_top` when present). Two index derivations in `HexapodSim`
then break and S3 rewrites them: `_floor_slots` is built from
`len(self._floors) - 3` (simulation.py:577-579) and `_write_course`
writes the slabs as `self._floors[:-2]` (simulation.py:722); with a third
ramp geom the slot list has one entry too few and a ramp box is written
as a slab. S3 derives `_slabs` and `_floor_slots` from the geom names
(`floor`, `floor_k`) and the ramp set from the names `ramp_up`,
`ramp_down`, `ramp_top`; T48's 54-geom case runs `_write_course` (a
rollout) so the mismatch is pinned. `CourseLayout.ramp` stays the
3-tuple `(angle, run, at)` that T9 pins (`nominal.ramp == (10.0, 0.4,
1.3)`) and `_write_course` unpacks; the plateau is a separate trailing
field `CourseLayout.ramp_top: float = 0.0`, so the positional
construction `CourseLayout(order, surfaces, L, ramp, base_height)` in
`course_layout` keeps working. A `ramp_top` band needs a course whose nominal
`ramp_top > 0` (`preflight` error otherwise). Alternatives rejected:
always building the third box (unverified bit-neutrality for the stored
runs, a literal change in T10); a plateau made of the two existing boxes
(they would have to grow: a resize is verified, but then the up box's end
face no longer lies under the down slope and the crest geometry of
course_design.md 2.3 breaks).

## 4. The bumpy mat: convex geometry in one movable static body

### 4.1 Verdict

Geometry is needed (section 0: the bumps cost the race bodies 3-4x what a
+-0.3 friction change costs and are the only thing that breaks the rules;
a friction-only preset of mu ~1.3 reproduces `fast-l-robust`'s time within
~0.2 s but neither the race bodies' time nor any rule effect). It is **not
a heightfield** (rejected at every cell size, section 0). The verified
mechanism: all strips and bumps of the mat section are geoms of **one
static body `bumpmat`**, built once with the world, moved per scenario by
`body_pos` / `body_quat` writes (live, contacts follow, restore bit-exact,
`mj_setConst`-proof: `design/probe_matbody_mesh.log`), its contact
properties rewritten per scenario like the slabs. The bumps stage's own
model used world-body geoms (exact but immovable); the probes stage found
one-geom-per-bump bodies 4.4x (broadphase); the one-body layout is 2.4x.

### 4.2 Geometry of the patch (`BumpPattern`, `hexapod/terrain.py`)

```
@dataclass(frozen=True)
class BumpPattern:                      # BUMP_PATTERNS["sparse"]: the one tile pattern of the course (user, 29 Oct)
    sizes: tuple[tuple[float, float], ...] = ((0.009, 0.030), (0.007, 0.025), (0.005, 0.020))  # (height, width): user 29 Oct
    pitch: float = 0.050                # m centre to centre along a strip (user: 2-3 cm gap = 4.5-6 cm c-to-c; FILL-Q4 for the mean)
    jitter: float = 0.004               # m, +- along the strip (assumption)
    strip_pitch: float = 0.055          # m (assumption, FILL-Q4)
    groove_width: float = 0.003         # m (assumption)
    strip_thickness: float = 0.002      # m = groove depth (assumption)
    terrace: float = 0.001              # m, user: ~1 mm; stepped hulls (smooth is 0.04-0.32 s faster, 0: within the layout spread)
    zigzag: tuple[float, float] = (0.3, 1.0)   # lateral offset as a fraction of the free half-width, alternating sides
COURSE_BUMP_WIDTH_M = 1.5               # m, the mat is two tiles abreast = the lane (FILL-7.3-r5)
# Per-section Terrain fields (plain defaults). A section with `bumps` set writes ALL FOUR to disk
# (`_BUMP_FIELDS`, as a ramped course writes `_RAMP_FIELDS`), so config.json / best.json fix the world:
#   bumps: str = ""              pattern name ("" = flat section; "sparse" = the mat)
#   bump_strips: str = "across"  strips across the course (user fact) or "along" (what-if, 4.7)
#   bump_patches: int = 2        occurrences of the mat slot carrying bumps (slots s and s + n; 1 = the speed option)
#   bump_seed: int = 2027        layout seed of the section (fixed per run; the per-rollout variation is the shift/flip of 4.6)
```

`sparse` = the defaults (16 % of the area is bump on the raster of the
bumps stage; the user's "fifth to a quarter" is slightly higher: FILL-Q4)
and it is the only pattern: the user says all tiles share one pattern,
so `dense` / `mixed` and `per_position` are dropped (the 1647-geom dense
tile of the bumps stage stays a what-if number in section 0, not in
`BUMP_PATTERNS`). The pattern's numbers are pinned by a literal in T44,
so a change of them is a visible event: every stored lab run rebuilds
its world from `bump_seed` + `bump_patches` + `bump_strips` in its
config.json and this literal (the review's objection to a module
constant that a replay could silently change). A patch covers y in [0,
L) and |x| <= 0.75 relative to the body origin: strips (boxes `strip_thickness` thick,
`strip_pitch - groove_width` wide) laid along y (`bump_strips="along"`:
27 strips over 1.5 m) or along x (`across`: 18 strips over 1 m); one bump
per pitch position per strip, sizes cycling L/M/S, lateral zigzag inside
the strip, random triangle orientation (`np.random.default_rng(section.bump_seed)`);
each bump is one `mesh` geom
referencing one of three **mesh assets** (the convex hull of the stepped
Reuleaux pyramid, `bumps/mesh_mat.py::bump_vertices`: 24 points per
terrace, apex exact, hull 0-1 mm above the smooth profile), `pos = (x, y,
strip_thickness)`, `quat` about z. Every mat geom: `priority 1`, the mat's
friction triple and condim, `rgba` dark. Geoms per sparse patch 558-567
(27 strips + 540 bumps along; 18 + 540 across); two patches 1134. Three assets only, so the model grows by ~0.7 MB and the
compile by ~1 ms (section 0). The grooves are the gaps between strips: a
corner in a groove touches the slab 2 mm down (the groove floor) and the
strip walls, exactly the bumps stage's model (`drag`: a corner in a groove
rides at 1.29 W without peaks).

Vertical levels of the mat section (new `Surface` fields): `height` = the
walking base = the strip top (what a brick stands on between bumps; what
the calibration tilt test is done on; the ramp base if a ramp ever lands
there; a surface with `bumps` set must have `height >= strip_thickness`,
else the slab would lie below the lab floor at z = 0: the error names
`height`); `slab_height = height - strip_thickness` (what `_write_course`
writes as the slab top; equals `height` for flat surfaces, so the generic
course writes the same floats as today); `bump_height` = the tallest apex
above `height` (0.009 sparse, 0 for flat surfaces). `Surface` gains
`slab_height` and `bump_height` as trailing fields with defaults
(`slab_height = height`, `bump_height = 0.0`; `course_layout` fills them
after the positional five), so the positional `Surface(sliding,
torsional, rolling, condim, height)` and every test literal keep working.
The body origin sits at `(x_shift, slot_start + y_shift, slab_height)`.

### 4.3 Where the patches go, and the periodic course

The mat surface recurs every n L (slot k carries surface k mod n): patch 0
at the slot s with `order[s] == index(bumpmat)`, patch p at s + p n (all
inside the one body at relative y = p n L, so one `body_pos` write places
them all). With `bump_patches` = 2 the patches cover every occurrence
within 6 m (s <= 2 -> the second occurrence ends at <= 6 m), i.e.
everything the 3 m clock and today's ARIEL-servo 15 s rollouts (4-5 m)
touch. **Bump geometry exists only in those windows, and the envelope
follows it** (4.5): `CourseLayout` gains `bump_windows: tuple[tuple[float,
float], ...] = ()` (the y intervals `[slot_start + y_shift + p n L, ... +
L)` of the applied layout, p < `bump_patches`), `bump_x: tuple[float,
float] = (0.0, 0.0)` (centre and half-width `COURSE_BUMP_WIDTH_M / 2` of
the patch in x, following `x_shift`) and `bump_height: float = 0.0`,
computed by `course_layout` from the section's `bump_patches`, the
permutation and the scenario's `bump_shift`; the flip of 4.6 leaves the
union of the windows unchanged (the patches swap occurrences). Everywhere
else that the layout calls `bumpmat` the physical floor is the flat slab
at `slab_height` with the mat's friction, and `floor_height` says so: the
50 m back pad when the mat is drawn into slot 0 (one rollout in three
with the shuffle on: `_add_course` gives the pad slot 0's surface and
`_write_course` follows it), |x| > 0.75 m, and every occurrence from the
third on (>= 6 m, reached only by 30 s race / heldout rollouts: 3 m in
8.6-10.6 s is 8.5-10.5 m in 30 s). There the belly rule, `min_clearance`
and the spawn see the real slab, not a phantom apex plane (the first
draft's envelope added 9 mm on every mat slot, which would have turned
the 2 cm rule into 3.1 cm over the pad and past 6 m, below the champions'
2.2-2.9 cm, and cost `LOW_BODY_PENALTY` 0.5 m for one low control step:
the review's *must* finding). What stays optimistic: `fwd 30 s` past 6 m
runs on a smooth mat slab (the 3 m clock is exact), and a mat drawn into
slot 0 starts the robot on the smooth pad with the bumps beginning at
y = y_shift (the real robot stands at "go" behind the line or with its
centre on it, FILL-Q8, on the lab floor or the first decimetres of the
first section: S10's `start_pad` is the honest fix once FILL-Q11 is
answered; a patch built behind the start line would overhang the previous
slot at every other placement and is not offered). Cost (section 0):
2.40x the course boxes with one patch under the robot, 3.18x with two
(the second adds ~0.8x for 567 more geoms' kinematics whether or not the
robot is on it); `--bump-patches 1` is the speed option, recorded in
config.json like the seed (4.2); the generic course builds no body at all
because no section has `bumps`.

### 4.4 Contact properties and compliance

Per scenario `_write_course` writes `geom_friction[mat_geoms] =
(sliding, torsional, rolling)` of the mat surface (bands and
`foot_friction_scale` folded in, as for the slabs) and
`geom_condim[mat_geoms]` (fancy-index writes over ~1200 rows, ~10 us).
The mat is rigid at the nominal, **and its softness is a randomised
band**. The 0.2-0.45 mm of 1.3 is Gent's figure for 12 N spread over a
1 cm2 flat top; the modelled apex is a point and the gait lands a corner
or an edge (brick frame (+-0.05, -0.049, -0.05), 492 kPa on 5 x 5 mm), so
the real rubber apex flattens until it carries the load: at E ~ 3.6 MPa
(Shore A 60) and ~20 % strain, 12 N needs ~17 mm2 of bearing area, which
on a 31 deg flank (width 3.3 d at depth d below the apex, area ~8.7 d2)
is reached ~1.4 mm below the apex (assumption, order of magnitude): 3-5x
the flat-top figure and more than one terrace. The bump cost is steep in
height (x0.5: +0.16..+0.26 s against x1: +0.6..+1.1 s, section 0), so
1-2 mm of squeeze is a 20-40 % change of it and cannot be a fixed number.
Mechanism: `CourseRandomization.bump_softness: (lo, hi) | None = None` in
mm of apex penetration under the S12 probe **beyond the rigid build's own**
(`terrain.BUMP_RIGID_PENETRATION_MM` = 0.533 mm: MuJoCo's defaults are not
rigid under this load), band **0-1.5 mm** in the lab block, so the band top
is 2.03 mm absolute on the probe (the ~1.4 mm corner estimate above, an
(assumption) about real rubber, would read ~0.87 on this scale if probe
mm and rubber mm were the same unit; they are not, see below), drawn per
scenario after `bump_shift` ->
`Scenario.bump_softness: float | None = None`; `_write_course` maps it to
`geom_solref[bump geoms] = (timeconst, 1)`, with `geom_solimp[bump geoms]`
at its default, through `terrain.BUMP_SOFTNESS_TABLE`, calibrated once by
the S12 probe (a 0.055 kg brick corner loaded to 12 N on a large bump:
penetration per timeconst; the scale's unit is this probe's, a0 = 218
m/s^2, and MuJoCo's penetration scales with a0, not with the force; the
anchors so far: a floor `solref` (0.1, 1) gave 0.71 mm under 2 N, soft
`solimp` 4.8 mm, probe5; per-geom writes after compile are live and the
higher-priority geom's values are used: section 0), and restores the
rigid values in `finally` (T52). 0 mm = the MuJoCo defaults =
bit-identical to the rigid build. FILL-7.3-r8 (priority 1 in the
checklist, S8) narrows the band to the measured squeeze, converted through
`experiments/results/s12_softness/probe_a0.log` section 3 (the lab's brick
+ bottle has a0 = g and reads ~0.1 x this scale; a squeeze beyond ~0.3 mm
lies past the table: re-run the probe at the lab's a0 or re-base the
scale); it does not gate the mechanism.

### 4.5 How the simulator's rules and helpers treat the bumps

- **`floor_geom_ids`** stays (floor, floor_k..., ramp boxes; 53 on the
  generic course). New `bump_geom_ids(model)` = the geoms of the
  `bumpmat` body (empty on other worlds). `HexapodSim._is_floor` marks
  both sets, so **`foot_contacts()`** counts a foot on a bump or a strip
  as down (the real switch strip spans bumps, flanks and the base: the
  switches stage's recommendation), with no code change in its loop.
- **`floor_height(xy)`** returns the **envelope of what is built**:
  `max(slab top of slot(y), base + bump_height inside a patch window, ramp)`,
  where the slab top is `Surface.slab_height` (`height` on a flat
  surface, `height - strip_thickness` on the mat: `layout.slot_slab_heights`)
  and the base is the mat's `height` (`course_floor_height` takes the apex
  plane `bump_base + bump_height` where y lies in one of
  `layout.bump_windows` and `|x - bump_x[0]| <= bump_x[1]`, 4.3;
  `slot_heights` keeps returning `height`). On every flat slot and the
  ramp this is today's exact profile (T12 holds unchanged on the generic
  course, whose windows are empty); inside a patch it is the plane
  through the apexes, 9 mm above the base; on the back pad, past the last
  patch and outside the lane it is the bare slab the robot really walks
  on, `slab_height` (1 mm on the mat), not the strip top: T46 asserts the
  slab height there, and T50 / T51 assert that the ray and the clearance
  meet it (`_write_course` writes the slabs at `slab_height`, S3).
- **`body_clearance`** is therefore measured to the apex plane over the
  mat: the 2 cm rule becomes "2 cm above the bump tops" there,
  conservative by up to 9 mm over the base between bumps. Chosen because
  the user's rule is "must not scrape the floor" and a bump top is floor;
  the alternative (clearance to the base) would let the belly ride 1.1 cm
  above apexes. The bumps stage measured 1.40-1.80 cm for `race24-cpg`
  *to the base*: under this rule it would read 0.5-0.9 cm, an upper bound
  on what the belly had (an apex lies under the lowest belly point only
  by chance). Documented in `SimConfig.min_body_clearance`.
- **`spawn_height`**: `course_spawn_height` takes the envelope, so a mat
  in slot 0 or 1 spawns the robot 1 cm above the apex plane (feet drop
  <= 1 cm onto bumps or base); the per-scenario `qpos0` shift of 3.3
  follows the applied envelope with its windows (a mat shuffled into slot
  2 lifts nothing within |y| <= 1 m).
- **`leg_gap`**: unchanged (`mj_geomDistance` between leg geoms only;
  bumps never enter the pair list).
- **`_left_the_terrain`**: unchanged (the core vs the 50 m runway and the
  40 m width). The patch is 1.5 m wide: a foot that drifts past |x| =
  0.75 steps 2 mm down onto the flat slab with the mat's friction
  (physically it would have hit the wall); `lane m` reports it, as for
  the walls (course_design.md 2.5, open decision 11). The bumps stage saw
  one network rollout drift 0.28 m (lane 2.06 m): that rollout would
  have its outer feet off the patch in the model, and the real robot in
  the wall.
- **Restore in `finally`**: `_apply_course(NOMINAL)` writes the nominal
  `body_pos` (nominal slot, zero shift), `body_quat (1, 0, 0, 0)`, the
  mat geoms' friction/condim: the same arithmetic on the same floats,
  bit-exact (T20 extended: `body_pos`, `body_quat`, and the mat rows of
  `geom_friction` / `geom_condim` and the bump rows of `geom_solref` /
  `geom_solimp` (4.4) join the nine arrays). `set_payload`'s `mj_setConst`
  keeps `body_pos` and `body_quat` (both verified, section 0; T48 pins
  them).
- **`set_friction(f)`** on the lab course: every section incl. the mat
  geoms (replay `--friction`); unchanged semantics.
- **`Evaluator._sim_for`**: unchanged (one sim per terrain per worker;
  the lab world builds in ~13 ms + the hexapod).

### 4.6 Per-rollout variation of the mat: shift and flip

The layout is baked at build (geoms inside a multi-geom static body cannot
be moved individually: course_design.md 0), and the layout-to-layout
spread is 0.1-0.8 s (section 0), larger than the orientation effect. New
`CourseRandomization.bump_shift: bool = False`; when on, the draw tail
appends, after the ramp draws, `u, v = uniform(0, 1, 2)` and `flip =
integers(2)` per scenario -> `Scenario.bump_shift: tuple[float, ...] = ()`
= `(u, v, flip)` (added to `_SCENARIO_TUPLE_FIELDS`, so `Scenario.from_dict`
of a best.json record gives a tuple, not a list, and `==` / hashing hold:
the case T5 pins for `course_friction`). `_write_course`: `body_pos = (v * strip_pitch (or
pitch, for strips across), slot_start + u * pitch (or strip_pitch),
slab_height)`, `body_quat = (0, 0, 0, 1)` when `flip` (a 180 deg turn
about the body origin: patch p, built at relative y in [p n L, p n L + L),
then lies at [origin - p n L - L, origin - p n L], so the origin is placed
at `slot_start + (P - 1) n L + L` with P = `section.bump_patches`: the
patches swap occurrences and cover exactly the same slots; both writes
verified live). The
shift moves the bump phase under the feet by up to one pitch (5-5.5 cm)
and overhangs the slot border by that much (a 5 % lie about where the mat
starts: the real tiles are not aligned with the section joints either). Rejected: several pre-built layouts in parked bodies (each
parked 567-geom body costs ~0.6x even when far away: section 0, "5 m
ahead" 1.57x). The shift is not applied to the generic course (no body).

### 4.7 One tile pattern, strips across (user facts); `along` as the what-if

The user's answers of 29 Oct close both questions: all tiles share one
pattern (`bumps="sparse"` is the only pattern; `dense` / `mixed` and
`per_position` are dropped from the design, the dense numbers of section
0 remain as the record of a what-if), and the robot walks across the
grooves (`bump_strips="across"`, the slower case by ~0.2 s). `along`
stays a legal value (`--bump-strips along`) for a what-if replay, not for
a planned run; both orientations in one run would need two bodies (one
parked, +0.6x) and are not offered.

### 4.8 Cost and memory

Per 15 s race-body rollout on the course today ~123 ms (METHODOLOGY 4.5);
expected ~300 ms with one patch, ~390 ms with two (2.40x / 3.18x of the
course boxes, section 0; loaded-machine estimates). A `--randomize-samples
4 --validation-samples 12` generation (96 + 13 rollouts, 16 workers,
popsize 24): ~1.05 s today -> ~2.0 / 2.7 s (assumption: the probe's
per-step ratios applied to METHODOLOGY 4.5's rollout time). Memory +0.7 MB per worker. The
default arena (`spec.memory` untouched, `narena` 14.0 MiB) holds the
567-geom patch, two patches (1134) and even the 1749-geom dense what-if
with a high-water mark of 0.18 MiB over 5000 steps (the review probe
`review/probe_review_arena_quat.log`, section 0; the design probe itself
had raised `spec.memory` to 64 MB in every build and proved nothing about
the default); the 3000-static-body overflow of the probes stage does not
apply (one body).

## 5. Section order, lengths, and what changes where

### 5.1 `TERRAINS["course"]` does not change; the real course is `TERRAINS["lab"]`

Decision and reasons: (1) **no silent trap for the branch recipe**:
`_spec_from_args` resolves `--terrains NAME` through `base.terrain(NAME)`,
which returns the parent's *own* terrain of that name first; replacing
the preset `course` would make `--branch-from runs/course-fl --terrains
course` keep the old linoleum/carpet/flat course without a word, whereas
`--terrains lab` is unambiguous; (2) the two finished hardening runs,
their `config.json`, `best.json` and checkpoints, `replay runs/course-fl
--terrains course`, T10's literals (53 geoms, carpet condim),
`STEP_SECTION = "carpet"` and `test_course_step_needs_a_carpet_section`
stay valid; what the new presets *do* break is listed in 5.3 (T7's name
literal, two tests parametrised over every preset, the default-table
test); (3) METHODOLOGY
9.14's seed-2027 rows remain reproducible as the record of the
placeholder course. Costs: four more preset names (`cardboard`, `turf`,
`bumpmat`, `lab`: nine presets) in every `--terrains` choice list; the
default replay / report tables no longer follow `sorted(TERRAINS)` but
`DEFAULT_TABLE_TERRAINS` = today's five + `lab` (one more rollout per
run, at 2.4-3.2x; the three plain presets are "quick look" floors, 2.1,
opted in by name), and `test_replay_reports_every_terrain` loops over
that tuple (5.3); README/CLAUDE.md say "`course` = the generic placeholder
of 17-29 Oct, kept for `course-fl`/`course-legs`; `lab` = the real
course". The alternative (overwrite `course`) is listed in 9.9 with its
costs; it is a rename of one dict key once the generic runs are retired.

### 5.2 Order unknown today: keep the shuffle; `--course-order` for when it is fixed

`--course-order NAME NAME NAME` reorders the course's `sections` tuple
(`Terrain.with_sections`, every name once) = the nominal order, and
implies `--no-course-shuffle` unless `--course-shuffle` is given; the
validation set is then NOMINAL + draws without `course_order`. Until
FILL-Q7 the shuffle stays on (rotated permutations: every surface in every
slot once per 3 rollouts), with the tied ramp following the turf (3.2).
`--section-height NAME M` (repeatable) generalises `--course-step` (which
stays, carpet only) for the measured thicknesses (FILL-Q3). Unequal
section lengths (FILL-Q7): task S11, blocked; the model keeps one
`section_length` until the tape measure says otherwise ("about 1 m").

### 5.3 Effect on tests, fixtures and heldout

- Compat guards T1-T6: untouched in behaviour. T5's literal list of
  `Scenario` fields is extended **in field order** by `ramp_offset`,
  `ramp_top`, `bump_shift`, `bump_softness` (`NEW_SCENARIO_FIELDS`, and
  `(None, None, (), None)` appended to `NEW_SCENARIO_DEFAULTS`), its
  assertions (plain defaults, old-pickle shape, `from_dict`) unchanged.
  T1/T2/T6 draw streams are unchanged because every new draw is gated by
  a config field whose default is `None`/`False`. T3: old terrain dicts
  still have 8 keys (new `Terrain` fields have plain defaults and
  `to_dict` writes them only when non-default, the four bump keys only
  for a section with `bumps`). T4: the single floors are untouched. T28
  (`CourseRandomization.to_dict`'s eight-key literal,
  tests/test_course_evolve.py:440-444) holds because the block's new keys
  are written only when non-default (3.2).
- New guard T42 (`tests/test_compat_guards.py`): `course-fl` and
  `course-legs` validation records replay `==` on `fitness`, `forward`,
  `min_clearance`, `min_leg_gap` (skip without `runs/`; read-only; the
  records are whatever `best.json` holds at test time, written
  atomically): the generic course world must stay geom-for-geom what it
  is (no bump body, no third ramp box), and the generalised `qpos0` shift
  must give the same floats (3.3).
- **Existing tests the presets break, and their edits** (the first draft
  said "nothing to rewrite"; three tests fail the moment the presets and
  the priority-1 mat body exist, a fourth with the default-table change):
  (a) T7, `tests/test_course.py:173` `assert sorted(TERRAINS) ==
  ["carpet", "course", "flat", "linoleum", "rugged_carpet"]` gains
  `bumpmat`, `cardboard`, `lab`, `turf` (S1); (b)
  `test_floor_geom_ids_on_single_floor_presets` (`tests/test_course.py:588`,
  parametrised over every preset but `course`, asserts one floor geom)
  excludes `lab` like `course` (S1: `lab` has 53); (c)
  `tests/test_simulation.py:157-166`
  `test_floor_friction_overrides_the_robot_geoms[lab]` asserts that every
  geom outside `floor_geom_ids` has priority 0, while the 558-567 mat
  geoms are priority 1 and outside `floor_geom_ids`: it deletes
  `bump_geom_ids(model)` as well before the assertion (S2); (d)
  `tests/test_evolve.py:210-216` `test_replay_reports_every_terrain` loops
  `for name in TERRAINS`: it loops over `DEFAULT_TABLE_TERRAINS` (S5).
- `tests/test_course.py` otherwise: the preset tests gain the `lab` rows
  (names, bumps on section 2 with its four bump keys, tied ramp); T10's
  "every other preset keeps one floor geom" loop is (b) above; T21's
  `qpos0` expectation for the stepped fixture changes from "rose by the
  carpet height" to "equal to the nominal spawn" (3.3; the fixture is a
  test course, not a stored run); T13 and
  `test_course_spawn_height_is_the_highest_point_near_the_start` are
  unchanged (the nominal spawn rule is untouched). T12 (profile == ray)
  stays on its generic fixture; the lab course gets its own ray test
  (T50).
- `tests/test_course_evolve.py`: unchanged except the new flags' tests
  (T28's literal stays, above).
- `experiments/heldout.py`: `course_scenarios()` (seed 2027) and the
  `course` selector stay: METHODOLOGY 9.14 keeps reproducing. New
  `lab_scenarios()` from **seed 2028** with the lab block
  `LAB_COURSE_BLOCK` (a constant in `hexapod/evolve.py`: the per-surface
  bands of 2.3, ramp 8-12 deg p = 1 tied to the turf, run 0.45-0.55,
  shift on, softness 0-1.5 mm), selector `lab`, and `LAB_RUNS` as a
  **separate** dict `{the three COURSE_RUNS, "course-fl", "course-legs"}`:
  `jobs_for` builds the lab block from it and the old block from `RUNS`
  only, so the seed-2026 four-floor block does not grow by 78 rollouts of
  30 s (it would if the two runs joined `RUNS`: `heldout.py:123-139`
  iterates `RUNS` for every terrain of `TERRAIN_NAMES`).
  `ramp_within_race(scenario, terrain)` resolves a tied ramp through
  `course_layout` (3.2); on `lab` every scenario has a ramp inside 3 m,
  so the "no ramp" subset is empty and skipped as today. **The zero-shot
  numbers of 9.14 must be re-run on the real course**: that re-run is
  `python experiments/heldout.py lab` (new METHODOLOGY 9.15; 9.14 stays
  as the record of the generic course). The same for the race table:
  `report --race --terrains flat linoleum carpet rugged_carpet course lab`.
- replay / report `--random-course SEED` on `lab`: `random_course(seed,
  block=CourseRandomization())` gains the block argument and both CLIs
  pass `COURSE_BLOCKS.get(terrain.name, CourseRandomization())` with
  `COURSE_BLOCKS = {"lab": LAB_COURSE_BLOCK}` (`hexapod/evolve.py`).
  With the default block (`hexapod/evolve.py:617-626`: p 0.5, 5-15 deg,
  absolute `ramp_at`) half the random lab courses would have no ramp and
  the rest a 5-15 deg one, against the certain 10 deg incline. T60 pins:
  `random_course(3, block=LAB_COURSE_BLOCK)` has a ramp of 8-12 deg, a
  `bump_shift` and a `bump_softness`; `random_course(3)` is unchanged
  (`==` today's floats).

### 5.4 Branching `course-fl` / `course-legs` onto the real course

```
uv run python -m hexapod.evolve --name lab-fl   --branch-from runs/course-fl   --terrains lab --course-friction-of cardboard 0.25 0.50 --course-friction-of turf 0.25 0.60 --course-friction-of bumpmat 0.45 1.00 --course-torsional 0.005 0.03 --ramp-run 0.45 0.55 --bump-shift --bump-softness 0 1.5 --validation-samples 12 --randomize-samples 4 --workers 16
uv run python -m hexapod.evolve --name lab-legs --branch-from runs/course-legs --terrains lab  (same flags; sep-CMA-ES and seed are inherited)
```

What is copied: everything but the run length and workers (course_design.md
5.1): the parent's `Randomization` with its course block (sections 3 ==
lab's 3, so `preflight` passes; `ramp_probability 1.0`, `ramp_angle 8-12`
inherited; the inherited `ramp_at` band is drawn and ignored because the
lab course ties its ramp, printed by `preflight`), `cma_diagonal`, steering,
leg rule, calibration (none). What is replaced: `spec.terrains` (lineage
`changes` lists it), the bands given. CMA-ES starts at the parent's
champion with sigma 0.1, so the ramp-climbing learned on the generic course
(same ramp model, same 8-12 deg band) carries over; the mat and the lower
frictions are new. The parent's `parent_fitness` is its *validated* score
on the generic set; the branch re-validates at generation 0 on the lab set
(not comparable, as any course score vs another course). Both generic
runs finished on 29 Oct (`course-fl` converged at generation 541,
validated +2.07 on the 12 ramp courses; `course-legs` 1000 generations,
+3.42, breaking the leg rule 2-8 % of the time): nothing is training.
When to branch: as soon as S1-S6, S6a and S12 are done (the softness band
needs S12's calibration; drop `--bump-softness` if S12 slips).

## 6. Foot switches in the simulation (later task, its own fields)

Today `foot_contacts()` is ideal (any floor contact of the foot geom = down;
`neural-legs-contact` reads it once per 20 ms control step). Once the
sensor is chosen (FILL-Q9; the switches stage recommends a sprung strip
over the brick's lowest edge pressing a lever microswitch in a pocket,
preload 1-3 N, GPIO pull-up, 2-sample debounce; FSR as the fallback;
capacitive rejected), add `Scenario` fields with the ideal switch as
default so every existing `-contact` run and its validation set are
unchanged:

```
switch_delay_steps: int = 0        # control steps between contact and reading (0-2: 4-8 % of readings change)
switch_threshold:   float = 0.0    # N of summed normal force (mj_contactForce[0] over the foot's floor contacts) for "down"; 0 = any contact
switch_gap:         float = 0.0    # m written into geom_gap of the six feet (margin 0): a switch proud of the edge; physics bit-identical (verified)
switch_flip:        float = 0.0    # per-sample flip probability (bounce/dropout); needs switch_seed
switch_debounce:    int = 1        # samples that must agree
switch_seed:        int | None = None
```

Gated draws (`Randomization.switches: SwitchRandomization | None = None`,
appended after the course tail; bands: delay 0-2 steps, threshold
U[0.5, 3] N, gap U[0, 5] mm, flip 0-2 %, debounce 1-2): no draw unless
the block is set. Implementation: a `FootSwitches` helper in `simulation.py`
holding the ring buffer and the rng, consulted by `PerLegController.observe`
through `sim.foot_switches()` (which falls back to `foot_contacts()` at the
defaults, same booleans); `geom_gap` written in `rollout` and restored in
its `finally`; the threshold reads `data.contact` only (never penetration
depth: p50 1.2-1.9 mm, max 5 mm, a solver artefact). On the mat the real
sensor's ambiguity (base vs bump, 5-9 mm) is what the strip is for; the
sim's switch sees contact with any mat geom. Hardening of the foot-switch
network on `lab` comes after this task (PLAN).

## 7. Foot pads: out

Nothing can be glued to a foot, now or probably ever (user, 29 Oct): foot
pads are out of the plan, `foot_friction_scale` stays 1, the tilt tests of
`LAB_CHECKLIST.md` 7.3 row 4 are done with the bare brick only (the "bare
and padded" wording and the padded bands go in S8), and no
`calibration-pads.json` is planned. For the record, should the organisers
ever reverse the ban: the per-surface ratio pad / bare is ~2.1 / 2.0 / 1.4
(1.3), so one `foot_friction_scale` per run would overstate the mat by
~40 %; the right mechanism would be a second calibration file with the
*padded* tilt values under `terrain_friction` (`cardboard`, `turf`,
`bumpmat`) and `foot_friction_scale` 1.0, bands 0.50-0.90 / 0.60-1.20 /
0.80-1.50: no code change. `foot_friction_scale` itself keeps folding into
every floor geom of a course (slabs, ramp boxes and the mat geoms) with
the feet at priority 0 (course_design.md 4.3, risk 5), and on the single
floors into the six feet (priority 2): unchanged, at 1.0. The interim
mapping of `LAB_CHECKLIST.md` 7.1 and 7.3 row 4 (turf -> `carpet` slot,
cardboard -> `linoleum` slot, mat -> `_mat` note) is superseded by the
three names once S1 lands; the checklist text should say so (S8).

## 8. Tasks (TDD; each small enough for one agent), tests, order

Numbering continues course_design.md (tests T42+, tasks S0+). "Blocked"
= needs a lab answer; everything else can start now with the FILL
defaults, since every placeholder is a number in a preset or a band.

**S0. Guards.** Files: `tests/test_compat_guards.py` (T42 above; T5's
field list), `tests/test_course.py` (a literal copy of today's
`TERRAINS["course"]` dict and of `floor_geom_ids` names on it, T43).
Done when: the guards pass on the untouched code. Can start now.

**S1. Presets, `BumpPattern`, `Terrain` fields, validation, serialisation,
pure geometry.** Files: `hexapod/terrain.py`, plus the two test edits
5.3 (a) and (b); tests T44 (presets: the three plain ones with the 2.1
values; `lab` is a course of them with `bumps="sparse"`,
`bump_strips="across"`, `bump_patches=2`, `bump_seed=2027`, the tied
10 deg ramp; the `BUMP_PATTERNS["sparse"]` numbers as a literal;
`to_dict` of `lab` has the new keys and the mat section all four bump
keys, of `course` exactly today's dict, of the plain presets 8 keys;
`Terrain.from_dict` round trip; validation errors naming `bumps`,
`bump_strips`, `bump_patches`, `bump_seed`, `ramp_in`, `ramp_offset`,
`ramp_top`, `ramp_surface`; a mat section's `height` below the pattern's
`strip_thickness`; a tied ramp that fits its nominal slot but not the
last one), T46 (`course_floor_height`: envelope =
height + 0.009 inside the patch windows of the nominal layout and
`slab_height` (the bare slab, `height - strip_thickness` = 1 mm) on the
pad, past the last patch and at |x| > 0.75; ramp tied to
the turf follows the permutation, plateau segment, `base_height` = the
turf's height; `course_spawn_height` on `lab`), T47
(`bump_patch_geometry(pattern, strips, seed, patches, L, width)` pure:
counts, every bump inside the patch and its strip, sizes cycling, mesh
vertex sets for the three assets with exact apexes; the seed-2027 layout
pinned as literals, first / last bump positions, a quaternion and sums,
so a change of the draw order, the clamp or the centring is a visible
event). Done when: T44, T46,
T47 pass and `uv run pytest tests/test_course.py tests/test_compat_guards.py`
is green **with** edits (a) and (b) applied (T7's name literal gains the
four names; `lab` leaves the one-floor-geom test). Can start now.
Depends on S0.

**S2. World: the `bumpmat` body, the optional `ramp_top` body,
`bump_geom_ids`.** Files: `hexapod/terrain.py` (`_add_course` adds the
body when a section has `bumps`; three mesh assets; `ramp_top` when
nominal `ramp_top > 0`); tests T48 (`HexapodSim(terrain=lab)`: 53 floor
geoms + N mat geoms in one static body named `bumpmat`, priority 1, the
mat's friction/condim, assets 3, `nhfield == 0`; `mj_ray` at a known bump
centre = height + apex; `body_pos` moved by 2 m and `body_quat` flipped ->
rays follow; `mj_setConst` keeps both; `course` still 53 geoms and no
`bumpmat` body; a course with `ramp_top > 0` has 54 floor geoms,
`floor_geom_ids` ends with `ramp_top`, and a rollout on it writes the 51
slabs and the three ramp boxes by name, 3.4). Done when: T48 passes,
T10/T42/T43 pass and
`tests/test_simulation.py::test_floor_friction_overrides_the_robot_geoms[lab]`
passes with edit 5.3 (c) (the mat geoms are priority 1 by design).
Depends on S1.

**S3. `HexapodSim`: envelope, clearance, contacts, scenario writes,
restore, spawn shift.** Files: `hexapod/simulation.py` (`_is_floor` incl.
bump geoms; `_slabs` / `_floor_slots` and the ramp geoms derived from
geom names, 3.4; `_write_course` writes every slab's top at
`Surface.slab_height` (`layout.slot_slab_heights`, the pad included:
already so since S2, so a bare mat slot is physically at 1 mm, where
`floor_height` says, T50), writes `surface = layout.ramp_surface or foot`
into the friction / condim rows of the ramp boxes (and the plateau box),
since the build honours `ramp_surface` but the write-back overwrites it
with the foot slot's surface after `__init__` and after every rollout (a
dead field otherwise), writes `body_pos`/`body_quat`, the mat
rows of friction / condim and the bump rows of solref / solimp (4.4), the
generalised `qpos0` shift of 3.3 from the windowed envelope; `Scenario`
fields `ramp_offset`, `ramp_top`, `bump_shift`, `bump_softness`, with
`bump_shift` in `_SCENARIO_TUPLE_FIELDS`); tests T49 (`foot_contacts` True
on a bump, on a strip, in a groove (slab contact), False in the air), T50
(lab course ray test: for 2000 points, `ray <= floor_height + 1e-9`
everywhere, equality on flat slots and the ramp, and `floor_height -
0.009 - 0.002 - 1e-9 <= ray` inside the patch windows; under a
permutation that moves the mat the same holds and the old mat slot is a
flat slab; on the back pad with the mat in slot 0, at |x| > 0.75 and at
the third occurrence the ray equals `floor_height` = the slab, no phantom
apex plane), T51 (`body_clearance` over the mat equals the gap to the apex
plane; teleported belly 2.5 cm over the base between bumps -> 1.6 cm;
over the pad with the mat in slot 0 the clearance is to the slab), T52
(T20 extended: `body_pos`, `body_quat`, mat rows of `geom_friction` /
`geom_condim`, bump rows of `geom_solref` / `geom_solimp`, `qpos0`
bit-exact after a rollout with `bump_shift=(0.3, 0.7, 1)`,
`bump_softness=1.0`, `ramp_offset`, per-surface frictions; a nominal
rollout after `==` one before; `HexapodSim(terrain=replace(lab,
ramp_surface="cardboard"))`: the ramp geoms read 0.35 / 0.005 / condim 3
after `__init__` and after a rollout, and the foot slot's surface with
`ramp_surface=""`), T53 (permutation: the mat body sits at the slot holding
surface 2, patch 1 at + 3 m, parked nowhere; the turf's ramp foot moved to
its slot; `qpos0` from the envelope max; a ramp within 1 m lifts the
spawn), T54 (`set_friction` on `lab` reaches the mat geoms; `foot_friction_scale`
folds into them). Done when: T49-T54 pass, T4/T42 pass,
`test_scenarios_are_temporary` unchanged. Depends on S2.

**S4. Randomisation and CLI.** Files: `hexapod/evolve.py`
(`CourseRandomization`: per-surface `friction` / `torsional`,
`ramp_offset`, `ramp_top`, `bump_shift`, `bump_softness`, `to_dict`
writing new keys only when non-default, 3.2; `LAB_COURSE_BLOCK` and
`COURSE_BLOCKS`; `_draw_course` tail steps 12-15; `preflight`: a
`ramp_top` band needs a nominal plateau, a `bump_shift` or
`bump_softness` block on a course without bumps is an error, and a tied
ramp must fit the course from the last slot with the band maxima,
`(n - 1) L + ramp_offset hi + 2 ramp_run hi + ramp_top hi <= COURSE_END_M`
(3.2: `Terrain` checks the nominal values, the bands are `preflight`'s);
`main`
prints the ignored-`ramp_at` note; flags `--course-friction-of`,
`--course-torsional-of`, `--ramp-in SECTION DEG RUN OFFSET`, `--ramp-top
M`, `--ramp-offset LO HI`, `--ramp-top-band LO HI`, `--bump-shift`,
`--bump-softness LO HI`, `--course-order`, `--section-height`, `--bumps
sparse|off`, `--bump-strips along|across`, `--bump-patches N`,
`--bump-seed N`; `--ramp DEG RUN AT` clears `ramp_in`); tests T45
(per-surface band of three equal pairs draws `==` the scalar band; the
draw count depends on the configuration only; T26's course-less equality
still holds), T55 (tail draws only when configured; `bump_shift` in [0,
1)^2 x {0, 1}; `bump_softness` in band; `ramp_offset` in band whether or
not the ramp is on), T56 (CLI validation before writing: each bad flag
exits 2 with `error:` and no run directory; `--course-order` with a
missing or duplicate name; `--bumps sparse` on `--terrains course`, which
has no `bumpmat` section: `--bumps sparse|off`, `--bump-strips`,
`--bump-patches` and `--bump-seed` set the course's section named
`bumpmat` and are an error without one; `--bumps dense` is an unknown
pattern; `--bump-shift` / `--bump-softness` on a course without bumps;
`--ramp-top-band` without a nominal plateau; a ramp band (run, top or
offset) whose maxima put a tied ramp past `COURSE_END_M` from the last
slot), T57 (`config.json` records
the lab course with the mat section's four bump keys even at their
defaults, the new block keys only when non-default, the per-surface
bands; `best.json` scenarios carry `bump_shift`, `bump_softness` and
`ramp_offset` as tuples / floats after `from_dict`), T58
(branch: `--branch-from runs/course-fl --terrains lab` yields the lab
course with the inherited block, `changes` lists `spec.terrains`; the
parent's `ramp_at` band kept and ignored). Done when: T45, T55-T58 pass,
T1-T3, T26-T36 pass (T28's literal untouched). Depends on S3.

**S5. replay / report / heldout.** Files: `hexapod/terrain.py`
(`DEFAULT_TABLE_TERRAINS`), `hexapod/replay.py`, `hexapod/report.py`
(default tables from that tuple; `--ramp-in`; `random_course(seed, block)`
with `COURSE_BLOCKS`; `scenario_label` resolves a tied ramp, 3.2),
`experiments/heldout.py` (`lab_scenarios()` seed 2028 from
`LAB_COURSE_BLOCK`, the separate `LAB_RUNS` with `course-fl` /
`course-legs`, selector `lab`, `ramp_within_race(scenario, terrain)`),
plus test edit 5.3 (d); tests T59 (`lab_scenarios()` has 12 entries, 12
ramps all on the turf's slot, fixed across calls; `course_scenarios()`
unchanged; the old block's job count unchanged), T60 (replay `--terrains
lab --random-course 3` prints a row with `lane m` and an 8-12 deg ramp
in the turf; report `--race --terrains flat course lab`;
`random_course(3)` unchanged). Done when: T59/T60 pass and
`test_replay_reports_every_terrain` passes over `DEFAULT_TABLE_TERRAINS`.
Depends on S4.

**S6. Benchmark and the zero-shot numbers.** Files: `tests/test_course.py`
(T61: a 15 s tripod rollout on `lab` <= 5x the plane, best of 3, `slow`
marker; build < 1 s), METHODOLOGY 9.15 numbers: run `python
experiments/heldout.py lab` (5 champions x 13 rollouts of 30 s) and
`report --race --terrains flat linoleum carpet rugged_carpet course lab`
read-only, record 3 m times, rules, lane, DNF per champion. The friction
check the review asked for (the exact mat at 0.70 and 0.45 per champion)
is already done: `fix/mat_friction_probe.md`, section 0; no further
rollouts for it. Done when: T61 passes and the numbers are in
METHODOLOGY. Depends on S5.

**S6a. Turf compliance probe** (read-only, scratch, before S7): the turf
slab's top at the unloaded pile height (`Terrain.pile: float = 0.0` m
above `height`; the geom top = `height + pile`, while `floor_height` and
the spawn keep `height`) with per-geom `solref` / `solimp` (verified
writable after compile, section 0) tuned so 12 N sinks 15-20 mm (the pile
buckles at 0.3-2 kPa, 1.3), against the rigid 8 mm sheet of 2.2, on the
three champions on `lab`: 3 m time, slip and DNF on the 10 deg ramp,
rules, drag of the swing foot (its lowest corner is 13.6 mm (p50) / 19 mm
(p95) above the stance floor, `foot_switches/probe_contact_forces.log`
line 19: inside a 20-32 mm pile on every swing). Decision rule: adopt the
soft pile (a `pile` + `pile_softness` pair on the turf section, S12's
machinery) if it changes any champion's ramp result (DNF, or > 0.5 s) or
a rule; otherwise 2.2 keeps the rigid sheet and says the turf section is
an optimistic plane. Either way the turf sink test of `LAB_CHECKLIST.md`
7.5 becomes priority 1 (S8). Depends on S3.

**S7. Branch the hardening runs** (5.4): start `lab-fl` and `lab-legs`
(the user starts runs, not this workflow), add them to `heldout.RUNS` /
`LAB_RUNS`. Done when: both run and their generation-0 validation is
recorded. Depends on S6.

**S8. Documentation.** README (Terrains table: three rows + `lab`; "The
race course" gains the lab paragraph and the flags; experiment plan item 6;
keep item 5's pinned sentence), METHODOLOGY (4.6 -> what the code does,
9.15), CLAUDE.md (layout row, conventions: the mat body, the envelope
rule, `lab` vs `course`, test count; the PPO/NEAT sentence pinned by
`test_docs_match_the_course_block_and_the_ppo_neat_clis` stays),
`LAB_CHECKLIST.md` (7.1 and 7.3 row 4: the slot mapping superseded by the
three names, "bare and padded" -> bare only, face-down tilt values are
the ring's; 7.3 row 3: + ramp foot edge height / bevelled; 7.3 row 8 mat
compliance and 7.5 turf sink raised to priority 1; the 0.10 m brick line
is already right), `calibration.example.json` (`_lab` note). S6's 9.15
rows were measured under the provisional softness mapping: regenerate the
random-course columns and the sentences built on them from the S12 logs
(`experiments/results/s12_softness/heldout_lab_after_s12.log`,
`heldout_lab_rows.log`). Done when: docs match the code
and `uv run pytest -q` reports the new count. Depends on S6 and S12.

**S9. Foot-switch fields** (section 6): blocked on FILL-Q9 for the bands,
but the fields and the ideal defaults can be implemented now (T62:
defaults reproduce `foot_contacts()` bit for bit on a `-contact` champion;
`geom_gap` leaves the physics `==`; a 1-step delay shifts the readings by
one step). Depends on S4.

**S10. `start_pad`** (FILL-Q11, FILL-Q8): a 4th surface for the back pad (y < 0)
when the course starts on the lab floor: `Terrain.start_pad: str = ""`
(plain preset name; "" = slot 0's surface as today), written by
`_add_course` / `_write_course` into the pad geom, `course_floor_height`
for y < 0, spawn max. Blocked.

**S11. Per-section lengths** (FILL-Q7): `Terrain.section_lengths: tuple
= ()`; cumulative slot borders (`searchsorted` in `CourseLayout.slot`),
per-scenario slab resize (`geom_size` + `geom_aabb` + `geom_rbound`,
verified for one-geom bodies) and the patch length per section. Blocked;
only if the tape measure differs from 1 m by more than ~10 cm.

**S12. Mat softness calibration** (4.4): the probe that maps mm of apex
penetration under a 12 N brick corner to `(solref, solimp)` of the bump
geoms (one table in `terrain.py`), then the `bump_softness` band and its
per-scenario writes (the T52 / T55 / T57 cases). Not blocked: FILL-7.3-r8
only narrows the band. Before S7.

**S13. Ramp foot lip** (FILL-Q6 / 7.3-r3): a `ramp_lip` step box at the
foot, or a bevel box, if the measured edge exceeds 1 cm (3.1). Blocked.

Order: S0 -> S1 -> S2 -> S3 -> S4 -> S5 -> S6 -> S6a, S12 -> S7 -> S8; S9
after S4; S10, S11, S13 when their answers arrive (each independent).
Effort (assumption): S0 0.25 d, S1-S3 1.5 d, S4-S5 1 d, S6 0.5 d
(compute: 65 rollouts of 30 s at ~0.8 s each on 16 workers: minutes),
S6a 0.25 d, S12 0.25 d, S8 0.25 d; S9 0.5 d.

Test list in one place: T42 generic-course replay guard; T43 generic
preset literal; T44 presets and validation; T45 per-surface bands draw
the scalar floats; T46 envelope / tied ramp / plateau profile; T47 patch
geometry; T48 world (bump body, assets, moves, `ramp_top` body); T49
`foot_contacts` on bumps; T50 lab ray test; T51 clearance to the apex
plane; T52 bit-exact restore; T53 permutation moves the body and the
tied ramp, spawn from the envelope; T54 friction fold-in on the mat; T55
tail draws; T56 CLI validation; T57 config/best records; T58 branch
inheritance; T59 heldout lab block; T60 replay/report lab rows; T61
benchmark; T62 switch defaults.

## 9. Risks and open questions

1. **Spawning on the slope** (3.3): turf-in-slot-0 with a small offset
   drops the robot onto the ramp at t = 0; only PLAN item 15 (standing
   start) fixes it. Mitigation: `preflight` reports how many validation
   scenarios start on the slope; `--course-order` once FILL-Q7 is known.
2. **The bump layout is one fixed draw** (`bump_seed` 2027) varied by
   shift and flip only; the real tiles differ tile by tile. The bumps
   stage's 0.1-0.8 s layout spread is the scale of the error. Mitigation:
   `--bump-seed` per run, recorded in config.json so every replay of a
   run rebuilds its own world; a second hardening run on another seed is
   a CLI flag, never a code change.
3. **Cost 2.4-3.2x** per course rollout (section 0; loaded-machine
   relative numbers): a 1000-generation hardening run goes from ~20 min
   to ~45 min of wall time at 16 workers (assumption). `--bump-patches 1`
   is the lever (recorded in the run).
4. **Bump softness estimated, turf rigid**: the mat's squeeze is a band
   (0-1.5 mm beyond rigid on the S12 probe's scale, band top 2.03 mm
   absolute on the probe, 4.4; the real-rubber corner estimate is ~1.4 mm
   (assumption), the flat-top figure 0.2-0.45 mm) until FILL-7.3-r8
   measures it. The
   turf's soft pile is unmodelled: the swing foot's lowest corner is
   13.6 mm (p50) / 19 mm (p95) above the stance floor, inside a 20-32 mm
   pile on every swing (fibre drag, a brushed switch), and the loaded
   height is pose dependent (a corner at 490 kPa reaches the backing, a
   face at 1.2 kPa may ride on the pile), so the rigid 8 mm sheet is an
   optimistic plane, and the 10 deg ramp (slip margin tan 10 deg = 0.176
   against 0.25-0.60) lies on it. S6a decides whether a soft pile slab
   replaces it before the hardening branch; the turf sink test (7.5) is
   priority 1.
5. **Steps are vertical faces** and the turf's cut edge is a hard 2-3 mm
   lip (1.3): a taped or bevelled joint (FILL-7.2-r5) is gentler than the
   model; a loose cardboard sheet or lifted tile corner is harsher and not
   modelled at all. The ramp's foot edge (a board's thickness, 12-18 mm
   unless bevelled, assumption) is a lip the model does not have:
   FILL-Q6 / 7.3-r3, task S13.
6. **Loose cardboard** can creep under one foot (4-8 N push vs 7-14 N
   hold, assumption) and fold at a free edge: not modelled (FILL-Q5).
7. **Friction nominals are literature guesses** (bands 2x wide); hard
   plastic on turf has no published value at all. The tilt tests
   (FILL-Q10) replace them; until then the bands, not the nominals, carry
   the training.
8. **The real foot is hollow**: every face of the printed brick carries a
   round opening of ~60 % of the face width (`real_course.md` 4); the
   sim's foot is a solid 10 cm cube of 55 g. The gait lands corners and
   edges (section 0), which are solid on the real brick, so the mat
   numbers stand; a face landing (rare in the sim) would stand on the
   ring, a bump narrower than the opening under the middle of a face
   would touch nothing, and turf fibres enter the opening. The tilt
   test's face-down values are the ring's (1.3). Not modelled; revisit
   if the standing start (PLAN item 15) puts faces on the floor.
9. **Keeping `course` next to `lab`** (5.1) costs a column in every
   default table and a sentence of explanation; overwriting `course`
   instead would save that but silently mis-resolve `--branch-from
   runs/course-fl --terrains course` to the parent's old course, change
   T7/T10/T37-style literals, `STEP_SECTION`, and the 9.14 record. Revisit
   when `course-fl`/`course-legs` are retired.
10. **`body_quat` after `mj_setConst`**: verified by the review probe
    (section 0), as `body_pos` was; T48 pins both. The fallback (drop the
    flip, keep the shift) is no longer needed.
11. **The envelope rule over the mat** makes the 2 cm clearance stricter
    by up to 9 mm there (4.5); a gait that is legal on the base between
    bumps but 1.5 cm over an apex is penalised, by design. If the user
    prefers "clearance to the base", it is one line (`bump_height` left
    out of the envelope) and a documentation change.
12. **Open questions** are the FILL table of 1.5 plus: whether the
    organisers allow us to tape the cardboard; the start pose and the
    timing point (FILL-Q8: core vs front, a front-of-robot rule shortens
    the 3 m by the core-to-front offset, 0.5 m); the ramp's foot edge
    (S13); the turf's pile model (S6a); and whether the lane walls will
    be modelled after the first `lab` heldout shows lanes above 1.5 m.

## S14 race course follow-up (30 Oct)

What the user said on 30 Oct (`real_course.md`): the robot starts standing on the mat, the mat is the first section, cardboard and grass follow in an order still unknown, all sections 1 m, the grass covers the ramp. `lab` keeps training unchanged; `TERRAINS["race"]` is what the lab runs get branched onto next. Replaces task S10's `start_pad` (no lab floor is used) and the "start inside the mat" follow-up. Tests T63-T74, T88 (`tests/test_course.py`), T75-T87, T89-T91 (`tests/test_course_evolve.py`).

**Decisions.**

- `race` = bumpmat, cardboard, turf (surfaces and heights as in `lab`, ramp tied to the turf as in `lab`), `start_offset` 0.40. The order after the mat is a placeholder (FILL-Q7): both are trained.
- `Terrain.start_offset` s, in [0, L): the start line y = 0 lies s into slot 0, slot k covers y in [kL - s, (k + 1)L - s). Followers: slabs, back pad (ends at y = -s, still 50 m long), tied ramp and mat body / windows (world y), `course_floor_height`, `layout_spawn_height`, the edge rule (y in [-(50 + s), 50 - s] less the margin) and `max_rollout_seconds` (32.57 s at 0.40). At s = 0 all of it computes the old floats (T66: sha256 of 14 model arrays against the pre-S14 code; the stored `lab-fl` record replays `==`, T76).
- An absolute `ramp_at` stays a distance from the start line (its documented meaning, and what `COURSE_START_CLEAR_M` protects); the slot under it and the far limit follow s.
- Whole robot on the mat: compiled race body at spawn, bounding spheres, y -0.337 to +0.537 m, x +-0.637 m, so rear 0.063 m and front 0.937 m into the mat (T68).
- Bump shift and half turn: a forward shift of up to one strip pitch (5.5 cm) moves the window's rear to at most y = -0.345 m, still behind the robot, by 8 mm of a conservative sphere; the half turn keeps the union of the windows (T69 scans it in the model). But the sideways shift of up to one pitch (5 cm) left a flat stripe of up to 5 cm along one wall (x from -0.75 to -0.70), so `race`'s mat is 1.6 m wide (section field `bump_width`, default 1.5, `lab` untouched: 6.5 % more mat geoms on `race` only). The windows now cover |x| <= 0.75 m in every draw.
- Spawn with s > 0: the old rule (profile maximum within 1 m) would clear the ramp ahead, 7.8 cm at y = 1 m with the turf second, so the radius is `COURSE_START_SPAWN_RADIUS_M` = 0.55 m (design 2.4 item 2, body front 0.537 m). Spawn = the mat's apex plane in every drawn scenario. s = 0 keeps 1 m.
- `CourseRandomization.keep_first`: slot 0 stays the nominal first section. The RNG draws are the same in number and order (one `permutation(n)` per n scenarios); only `course_order` differs. A naive "pull 0 to the front" of each rotated order gives 2:1 per permutation, so up to 8:4 of 12. The mapping used: the permutation without 0, rotated over n - 1 scenarios with the latest permutation at each block start, gives exactly 6:6 of 12 and 2:2 of 4 under every seed (T79), and a single draw (`--random-course`) still varies. Preflight refuses a shuffle that can start on a tied ramp when s > 0 without `keep_first`, and `keep_first` holding the ramp's section. `Terrain` refuses a nominal ramp section in slot 0 when s > 0. `lab`'s one rollout in three on the ramp stays allowed: its runs do it.
- `CourseRandomization.section_height`: one `(lo, hi)` or `None` per surface index, `Scenario.section_heights` (absolute walking base per surface index, `None` entries nominal), `--section-height-of NAME LOW HIGH`, drawn after every other draw of the randomisation (switches included), so adding a band changes no other number (T80). Written per slab through the existing `geom_pos` z; ramp base, `floor_height`, clearance follow; restored in `finally`. Race block: turf 0.006-0.014 m (assumption: firm top 6-14 mm; the user measured 14 mm unloaded, 8 mm is our assumption). `Scenario.to_dict` drops the key while `None`, so records are byte-identical.
- Cap: `MAX_STEP_M` stays 1 cm for nominal heights and flags; `MAX_SECTION_HEIGHT_M` = 1.6 cm applies to the drawn band only. No validation test pinned anything else. Items 3-6 of 2.4's list: body clearance and ramp base unchanged; a 14 mm turf is a 10 mm step from the 4 mm cardboard, a real trip by design (item 5-6).
- Per-surface bands attach by section name on a branch (`_followed_band`, now also for `section_height`): `--branch-from runs/lab-fl --terrains race` reorders the stored lab-order friction pairs (T82 reads the stored config). `hexapod.evolve` prints the bands by surface at the start of a run (`Course bands of ...`).
- A stored scenario on another course (review of S14): `course_order` and the per-surface bands are indices, so `replay runs/lab-fl --terrains race --scenario 2` put lab's bands on the wrong surfaces and the robot on the ramp, with exit 0. `replay.check_scenario_surfaces` refuses a scenario that names sections on a course whose section names and order are not the run's own (remapping by name was rejected: a lab order with the turf first still could not be laid on `race`, and a table of lab's orders on `race` is not what the champion was scored on; `--random-course` is the comparison). `course_layout` refuses the ramp's section in slot 0 when s > 0 and the ramp is on, so no scenario, however built, starts on the ramp (T86, T87). The nominal scenario names no surface and still works everywhere.
- A random course on a run's own order (second review of S14): `COURSE_BLOCKS` index their bands by the preset's order and `terrain_for` returns the run's stored course, so on `--terrains race --course-order bumpmat turf cardboard` the race block's bands landed on the wrong surfaces with exit 0 (`lab` likewise). `evolve.on_own_sections` moves a drawn scenario's `course_order`, friction, torsional and heights by section name, in `replay.random_courses`, `report.champion_results` and `heldout.evaluate`: course SEED is the same physical course on every run of a table, and the preset's own order gets the very same scenario. A preset's course with other surfaces is refused when its block is by surface (T89). A tied ramp's ignored `ramp_at` now has `lab`'s limit in `Terrain` and `course_layout`, which is what `preflight` checks; an absolute foot keeps the limit shortened by s (T90). T88 and T91 pin the mat body's z to a section-height band against the rays.
- Slab colours: `_write_course` writes `geom_rgba` per section box from the surface in that slot (no physics, T73 scrambles it mid-rollout; T20 / T52 now compare it). The back pad keeps ARIEL's floor look, on purpose: it is not a section of the real course.
- `heldout.LAB_RUNS` gains `lab-legs`, `lab-fl`, `lab-cpg`, `lab-contact`; `experiments/heldout.py race` (seed 2029, `RACE_RUNS = LAB_RUNS`); the lab and race blocks skip absent runs in `main`, with a word on stderr (`jobs_for` stays pure). Default report tables are unchanged.

**Race clock.** It stays core 3 m along the t = 0 heading. With s = 0.40 the 3 m course ends at y = 2.6 m, so that is conservative: at core y = 3 the rear is at about 2.66 m, roughly the whole robot past the end of section 3. If the finish is judged at the robot's front it is about 2.06 m of core travel (2.6 - 0.537). The finish rule is still unknown to us (open question FILL-Q8).

**Lines the S6a probe superseded** (`experiments/results/s6a_turf_probe/probe_summary.md` section 4; the text above is left as it was written):

- S6a's adopt rule and its pile + `pile_softness` pair: not adopted. The firing is the raise, not the softness.
- 2.3 "Heights are not randomised ... +-2 mm is below the layout spread": refuted for `race24-legs-forever` and `course-fl` nominal, hence the band.
- 2.4 "the unloaded turf pile (20-32 mm)" and "the cap stays until FILL-Q3": the user's measurement is 14 mm in total; the cap stays for nominal heights, the band has its own.
- 1.3's turf row "unloaded pile 0.020-0.032": literature and photo guess, superseded by the same 14 mm; "0.005-0.010 loaded" stays an assumption and is now the band's centre, not its width.
- 9.4 "S6a decides whether a soft pile slab": decided, no pile; the open variable is the firm height (FILL-Q3), which is what the band covers until measured.
- `hexapod/terrain.py`, the comment on `MAX_PILE_M` ("20-32 mm"): annotated. `Terrain.pile` keeps its range and has no consumer.

**Open.** The 6-14 mm band and the rigid sheet are assumptions until the loaded turf height is measured (priority 1, first row of `LAB_CHECKLIST.md` 7.6 / FILL-Q3). A soft pile may be looked at after that. A bump overlapping the next slot under a forward shift pokes up to 4-8 mm through cardboard (the 5 % lie of 4.6, unchanged). The `lab` runs train on a shuffled order and start on the ramp in one rollout of three; `race` is the branch target, not started by this task.

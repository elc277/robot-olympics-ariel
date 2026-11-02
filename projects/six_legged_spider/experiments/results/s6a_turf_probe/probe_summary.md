# S6a turf compliance probe (30 Oct 2026, read-only, scratch; third fix round after review 2)

**Rule outcome: rigid sheet kept for S7 (recommendation); the turf height and the pile are open; awaiting the user.**
The `pile` + `pile_softness` pair is not adopted. The rule's treatment as the design words it (raised and soft) does change ramp results outside the noise, but the same changes appear with the raise alone and no softness at all, and softness without a raise stalls nothing. What moves the results is the height of the firm surface at the turf and ramp foot, which is unmeasured (section 4).

Design: `experiments/surface_design.md` section 8 (S6a), 2.2, 2.3, 2.4, 1.3, 9.4.
Script: `pile_probe.py` (this directory), treatments in `sweep_settings.py`, runner `run_fix3.sh` + `run_arrival.sh`, tables in `sweep_tables.md` (turf friction sweep) and `sweep_tables_arrival.md` (all-surface friction sweep), both printed in the probe log `sweep_analysis.log`; raw rows in `compare.json`, `compare_noramp.json`, `compare_arrival.json`, `compare_noramp_arrival.json`. `runs/` read-only (`replay.load_champion`); nothing in the project tree was touched. The single-rollout tables of the earlier rounds, with the old ramp recipe, are in `../S6a-fix/before/S6a-attempt3/` and are not cited below as evidence.

What changed in this round (review 2): (1) the height and softness axes are separated (2 x 2 factorial, rigid height sweep); (2) every cell is a distribution of 7 rollouts, not one; (3) the what-if is re-based on the user's measured 14 mm turf (`experiments/real_course.md:55`, `LAB_CHECKLIST.md:322`), and the 20 mm pile stays only as an upper what-if labelled superseded; (4) the ramp is lifted straight up instead of offset and grown; (5) this headline states the outcome in the design's terms.

## 0. The friction-row artefact (still the reason for two solvers)

MuJoCo applies a geom's `solref` / `solimp` to every row of its contacts, the friction rows included. There is no `geom_solreffriction` (3.14.0), and under the runs' **pyramidal** cone the friction rows are pyramid edges mixed with the normal row, so a contact `<pair>` with a rigid `solreffriction` changes nothing (`slope_creep_pairs.log`). A per-geom soft surface therefore creeps under a tangential load inside its friction cone. The 12 N brick on the 10 deg slope, 5 s (`slope_creep_real.log`):

| surface | pyramidal / 1 | elliptic / 100 |
|---|---|---|
| rigid | -3.6 mm | -0.1 mm |
| 6 mm pile, tc 0.05 d0 0.2 (the pyramidal S rows) | -165.0 mm | -0.5 mm |
| 6 mm pile, tc 0.05 d0 0.5 (the elliptic S rows) | -80.0 mm | -0.5 mm |

So pyramidal soft and layered rows are contaminated and are not evidence for a size of effect. Elliptic cones with impratio 100 (`-e` rows) harden the friction rows at the price of changing every contact's solver, so they are control-vs-treatment only. **Rigid rows have no creep under either solver, and pyramidal rigid rows are exactly the runs' physics.**

## 1. What was built

`TERRAINS["lab"]` as is (cardboard 4 mm, turf 8 mm + the 10 deg ramp 0.5/0.5 m tied to the turf, bumpmat 3 mm + exact bumps), the champions' own `EvalSpec.sim`, 30 s rollouts, `measure_legs` + `measure_lane`, two orders: *nominal* (cardboard, turf + ramp, mat: ramp foot at 1 m) and *mat-first* (`course_order=(2, 0, 1)`: mat, cardboard, turf: ramp foot at 2 m). The third order the course may have (mat, turf, cardboard) was not run.

Treatment axes, independent in this round (`install_pile`, `Pile`):

- **Raise** (`pile` > 0): every turf slab top at `height + pile` (geom_pos z), both ramp boxes lifted **straight up by `pile / cos a`**. No size is written. The top surface is the one an offset along the normal would give, the two faces still meet on the ridge, and the foot end stays at the slab's face. `floor_height` (rules, clearance) and the spawn keep `height`, as the design says.
- **Soften**: solref / solimp per geom on the turf slab and ramp boxes (priority 1 over the feet, so their values are the contact's), restored on every other slab per layout and asserted before each rollout (`check_softness`).
- **Layered** (`Pile.layered`): slab and ramp untouched (the firm backing), one soft one-geom static box per slab / ramp box above them.
- **Project-code height** (`Pile.turf_height`): the turf's `height` through `Terrain` only, no probe write (6, 7, 9, 10 mm: inside the 1 cm cap). The control of the raise.

Correction to the earlier rounds: the old recipe (offset along the normal + `pile tan a` of growth) did **not** leave the foot end buried in the slab. It pushed the box's foot end past the slab's face, an undercut lip over the cardboard, 6.9 mm at pile 20 mm, which the old rays at -50 mm and +2 mm could not see. A ray at -3 mm now exists. `../S6a-fix/rays.log` (x = 0.72 m), with the vertical lift:

| | -3 mm before the foot | +2 mm past the foot | crest | crest +- 10 mm | step at the foot |
|---|---|---|---|---|---|
| rigid 8 mm | 0.0040 (cardboard) | 0.0084 | 0.0962 | 0.0944 / 0.0944 | 4.4 mm |
| raised 6 mm (top 14 mm) | 0.0040 | 0.0144 | 0.1023 | 0.1005 / 0.1005 | 10.4 mm |
| raised 20 mm (top 28 mm, superseded) | 0.0040 | 0.0287 | 0.1165 | 0.1147 / 0.1147 | 24.7 mm |

Horizontal rays at z = 6-27 mm hit `floor_1` at dy 0.0 up to the slab's top, so nothing overhangs. The stalls do not depend on the recipe (they persist), but the old recipe's numbers do not carry over: review 2 measured `race24-legs-forever` mat-first moving from 23.46 to 28.26 s with the lift alone.

Controls of the recipe (`../S6a-fix/recipe_control.py`): `install_pile` with nothing to install gives the rigid build's result in all 28 paired rollouts (time and forward compared exactly). Pile 0, friction 0.40 reproduces the rigid rows quoted from METHODOLOGY 9.15 (nominal 20.68 / DNF 0.93 m / 25.00 / 24.60 / 11.78 s), and the all-surface sweep's scale 1.0 is the same rollout.

## 2. Calibration, now against the real turf

The real turf is 14 mm thick in total. The sheet stays at the 8 mm loaded height (assumption, FILL-Q3), so the consistent pile is 6 mm above it, top 14 mm, and the foot sinks at most ~6 mm. The design's 20-32 mm pile and 15-20 mm sink were literature values and photo guesses; the user's measurement supersedes them. Walking foot on flat soft turf (`grid_real.md`, `fast-l-robust`, order (1, 0, 2), ramp parked, 15 s), static brick from `brick_sink_real.log`:

| setting | cone / impratio | solref | solimp | static brick face / edge (mm) | walking foot 10-14 N p50 / p5 / p95 (mm) | stance max (mm) | fwd 15 s (m) |
|---|---|---|---|---|---|---|---|
| rigid | pyramidal / 1 | (0.02, 1) | (0.9, 0.95, 0.001, 0.5, 2) | 0.0 / 0.0 | 0.5 / 0.2 / 2.4 | 3.0 | 4.36 |
| rigid raised 6 mm | pyramidal / 1 | same | same | - | 0.5 / 0.1 / 2.1 | 3.5 | 4.36 |
| **S6** | pyramidal / 1 | (0.05, 1) | (0.2, 0.99, 0.006, 0.5, 2) | 1.9 / 2.3 | 4.6 / 3.3 / 6.3 | 10.7 | 4.38 |
| **S6-e** | elliptic / 100 | (0.05, 1) | (0.5, 0.99, 0.006, 0.5, 2) | 2.9 / 3.4 | 5.3 / 4.7 / 6.8 | 12.0 | 4.03 |

In the ramp rows the median loaded sink stays 5.0-5.4 mm (S6-e) and 3.7-4.7 mm (S6), with transients of up to 16.3 mm (S6-e): the single slab has no backing to stop a transient, a limit of the model. The other 6 mm settings tried are in `grid_real.md`. The static brick and the walking foot differ by about 2x, so the lab's reading (a brick, 7.5) is not the same number as the walking sink. The 20 mm settings (`grid2.md`, `grid_elliptic.md`, `brick_sink_chosen.log`: a walking sink of 15-19 mm, more than the whole turf is thick) keep only the upper what-if: S20 = tc 0.1 d0 0.2 pyramidal, S20-e = tc 0.05 d0 0.5 elliptic. Those grids have the ramp parked, so the lift does not touch them.

Treatment names: `R<mm>` rigid raised; `S0p6` soft, no raise, 6 mm depth; `S6` soft, raised 6 mm (the physically consistent row); `S0p20` / `S20` the same at the superseded 20 mm; `L6` / `L20a` / `L20b` layered; `H<mm>` project-code height; `-e` elliptic.

## 3. Results

### 3.1 The noise floor: the 0.5 s threshold is inside it on most champions

Each cell is 7 rollouts with the same friction values in control and treatment, reported as finishes out of 7, median of the finishers and their range. Two sweeps:

- **Turf friction 0.38-0.42** (`sweep_tables.md`), the review's suggestion. It changes nothing before a foot first touches the turf, so every rollout of a cell reaches the ramp foot in the same state: t at 1 m is identical to the digit in the mat-first rows.
- **All-surface friction x 0.95-1.05** (`sweep_tables_arrival.md`), added because of that. It varies the arrival too, and it is the primary table below.

Rigid control spread (`turf sweep` / `all-surface sweep`):

| champion | order | pyramidal | elliptic |
|---|---|---|---|
| fast-l-robust | nominal | 7/7 20.68-22.72 / 7/7 20.54-22.76 | 3/7 23.20-25.88 / 3/7 24.04-26.14 |
| | mat-first | 7/7 20.86-23.64 / 7/7 20.62-23.08 | 4/7 23.04-29.90 / 4/7 24.04-29.88 |
| race24-legs-forever | nominal | 5/7 22.28-27.06 / 6/7 20.22-27.54 | 7/7 22.14-29.34 / 7/7 22.30-27.80 |
| | mat-first | 7/7 17.04-23.58 / 7/7 16.88-20.20 | 7/7 17.46-24.28 / 7/7 17.14-23.50 |
| course-fl | nominal | 7/7 22.18-26.26 / 5/7 20.34-24.84 | 0/7 / 0/7 |
| | mat-first | 7/7 19.76-20.40 / 7/7 19.44-20.10 | 1/7 / 0/7 |
| course-legs | nominal | 7/7 11.78-11.90 / 7/7 11.78-12.40 | 7/7 12.20-12.58 / 7/7 12.18-12.46 |
| | mat-first | 7/7 11.46-11.72 / 7/7 11.32-11.78 | 7/7 11.88-11.96 / 7/7 11.76-12.42 |
| race24-cpg | both | 0/7 at the ramp foot | 0/7 at the ramp foot |

Only `course-legs` is quiet enough for a 0.5 s effect to mean anything. Turf friction 0.40 -> 0.405 alone takes `race24-legs-forever` nominal from 25.00 s to DNF.

How the rule is applied (`sweep_analysis.py`): **dnf** |change in finishes| >= 3 of 7 (assumption: the threshold); **time** both cells at least 4/7, median difference > 0.5 s and the treatment's median outside the control's finisher range; **rule** both cells at least 4/7 and the treatment's median outside the control's range by > 1 point (a stalled gait's rule numbers describe its posture, not the surface).

Even that has a false-alarm rate. A spawn lift with **no course change** at all (`spawn2-e`) takes `race24-legs-forever` mat-first from 7/7 to 0/7 in the turf sweep, while `spawn6-e` leaves it 7/7, because all seven rollouts of a turf-sweep cell share one arrival. That is 1 flip in the 40 spawn-only cell comparisons, so a single firing cell is weak evidence and a pattern across heights or orders is what counts. The elliptic `fast-l-robust` controls are marginal (3/7, 4/7), so a "3/7 -> 0/7" there is weak too.

### 3.2 The 2 x 2 factorial: height, not softness

All-surface sweep, real thickness (top 14 mm); `k/7 median [range]`, or `0/7 (median furthest core position)`. The ramp foot is at 1 m nominal, 2 m mat-first.

**Pyramidal (the runs' solver). Read the R6 column; S0p6 and S6 carry the creep of section 0.**

| champion | order | rigid | R6 | S0p6 | S6 |
|---|---|---|---|---|---|
| fast-l-robust | nominal | 7/7 21.78 [20.54-22.76] | 7/7 23.34 [22.56-26.56] | 0/7 (1.41 m) | 0/7 (0.98 m) |
| fast-l-robust | mat-first | 7/7 21.44 [20.62-23.08] | 7/7 23.94 [22.02-25.86] | 0/7 (2.41 m) | 0/7 (1.94 m) |
| race24-legs-forever | nominal | 6/7 24.97 [20.22-27.54] | 0/7 (1.06 m) | 6/7 26.10 [24.82-29.68] | 7/7 25.66 [24.50-27.80] |
| race24-legs-forever | mat-first | 7/7 18.18 [16.88-20.20] | 7/7 19.54 [17.22-23.80] | 6/7 24.87 [20.22-29.28] | 6/7 25.20 [22.62-29.10] |
| race24-cpg | nominal | 0/7 (0.93 m) | 0/7 (0.89 m) | 0/7 (0.93 m) | 0/7 (0.90 m) |
| race24-cpg | mat-first | 0/7 (1.95 m) | 0/7 (1.92 m) | 0/7 (1.94 m) | 0/7 (1.91 m) |
| course-fl | nominal | 5/7 24.24 [20.34-24.84] | 0/7 (0.92 m) | 0/7 (0.93 m) | 0/7 (0.90 m) |
| course-fl | mat-first | 7/7 19.86 [19.44-20.10] | 0/7 (1.93 m) | 6/7 28.44 [26.18-30.00] | 0/7 (1.93 m) |
| course-legs | nominal | 7/7 11.86 [11.78-12.40] | 7/7 12.42 [12.20-12.66] | 7/7 13.38 [13.18-14.32] | 4/7 15.17 [13.36-16.64] |
| course-legs | mat-first | 7/7 11.68 [11.32-11.78] | 7/7 12.14 [11.68-12.44] | 7/7 13.88 [13.62-14.04] | 7/7 14.82 [13.64-15.68] |

**Elliptic, impratio 100 (hard friction rows, so all four columns are comparable).**

| champion | order | rigid-e | R6-e | S0p6-e | S6-e |
|---|---|---|---|---|---|
| fast-l-robust | nominal | 3/7 24.70 [24.04-26.14] | 0/7 (1.00 m) | 6/7 21.21 [18.72-26.64] | 0/7 (1.00 m) |
| fast-l-robust | mat-first | 4/7 26.00 [24.04-29.88] | 2/7 25.18 [22.98-27.38] | 6/7 19.83 [18.50-24.34] | 4/7 22.41 [20.38-26.68] |
| race24-legs-forever | nominal | 7/7 23.76 [22.30-27.80] | 0/7 (1.11 m) | 7/7 22.50 [20.34-25.26] | 0/7 (1.12 m) |
| race24-legs-forever | mat-first | 7/7 19.62 [17.14-23.50] | 1/7 25.98 [25.98-25.98] | 7/7 17.52 [15.00-18.00] | 4/7 19.48 [16.92-21.70] |
| race24-cpg | nominal | 0/7 (1.07 m) | 0/7 (1.03 m) | 0/7 (1.03 m) | 0/7 (1.03 m) |
| race24-cpg | mat-first | 0/7 (2.05 m) | 0/7 (2.02 m) | 0/7 (2.03 m) | 0/7 (2.03 m) |
| course-fl | nominal | 0/7 (0.92 m) | 0/7 (0.89 m) | 0/7 (0.91 m) | 0/7 (0.89 m) |
| course-fl | mat-first | 0/7 (1.93 m) | 0/7 (1.88 m) | 0/7 (1.90 m) | 0/7 (1.87 m) |
| course-legs | nominal | 7/7 12.28 [12.18-12.46] | 7/7 12.70 [12.54-12.76] | 7/7 12.46 [12.12-12.74] | 7/7 12.80 [12.70-12.94] |
| course-legs | mat-first | 7/7 12.02 [11.76-12.42] | 7/7 12.14 [11.90-12.48] | 7/7 12.50 [12.06-12.64] | 7/7 12.66 [12.44-13.38] |

Superseded upper what-if, 20 mm (top 28 mm):

| champion | order | rigid-e | R20-e | S0p20-e | S20-e |
|---|---|---|---|---|---|
| fast-l-robust | nominal | 3/7 24.70 [24.04-26.14] | 0/7 (0.95 m) | 0/7 (1.30 m) | 0/7 (1.02 m) |
| fast-l-robust | mat-first | 4/7 26.00 [24.04-29.88] | 0/7 (1.94 m) | 0/7 (2.30 m) | 0/7 (2.02 m) |
| race24-legs-forever | nominal | 7/7 23.76 [22.30-27.80] | 0/7 (1.10 m) | 6/7 22.66 [21.42-24.86] | 0/7 (1.06 m) |
| race24-legs-forever | mat-first | 7/7 19.62 [17.14-23.50] | 0/7 (2.05 m) | 6/7 19.44 [16.38-20.94] | 6/7 22.72 [20.68-28.26] |
| race24-cpg | nominal | 0/7 (1.07 m) | 0/7 (0.96 m) | 0/7 (1.05 m) | 0/7 (1.01 m) |
| race24-cpg | mat-first | 0/7 (2.05 m) | 0/7 (1.93 m) | 0/7 (2.04 m) | 0/7 (2.00 m) |
| course-fl | nominal | 0/7 (0.92 m) | 0/7 (0.82 m) | 3/7 28.06 [27.16-29.72] | 0/7 (0.88 m) |
| course-fl | mat-first | 0/7 (1.93 m) | 0/7 (1.86 m) | 7/7 24.68 [23.82-26.00] | 0/7 (1.89 m) |
| course-legs | nominal | 7/7 12.28 [12.18-12.46] | 7/7 14.96 [13.38-15.78] | 7/7 12.46 [12.38-12.64] | 7/7 12.96 [12.92-14.00] |
| course-legs | mat-first | 7/7 12.02 [11.76-12.42] | 7/7 13.10 [12.90-13.42] | 7/7 12.58 [12.16-12.80] | 7/7 13.36 [13.28-13.44] |

Reading the elliptic tables, where softness is a clean axis:

- **Raised, rigid (R6-e): stalls.** `race24-legs-forever` nominal 7/7 -> 0/7 at 1.11 m, mat-first 7/7 -> 1/7; `fast-l-robust` nominal 3/7 -> 0/7. There is no pile and no softness in this row.
- **Soft, not raised (S0p6-e): stalls nothing that finished.** `race24-legs-forever` stays 7/7 in both orders, and its median moves -1.26 / -2.10 s, inside the control's range. `fast-l-robust` improves, 3/7 -> 6/7 nominal and -6.17 s mat-first. `course-legs` +0.18 / +0.48 s, below the threshold. The same holds at the superseded 20 mm depth for `race24-legs-forever` (S0p20-e 6/7 22.66, 6/7 19.44). (assumption: the foot sinks 5 mm below an 8 mm top, so the firm level it meets is lower, which is itself a height effect; the H6 / H7 rows of 3.3 point the same way on the CPGs.)
- **Raised and soft (S6-e): the raise's stall, partly relieved.** `race24-legs-forever` nominal 0/7 as in R6-e; mat-first 4/7 against R6-e's 1/7. The turf sweep agrees (7/7 against 0/7): softening a raised surface helps rather than hurts on that cell.
- **What softness alone costs:** `course-legs`, the only champion that can resolve it: S0p6-e +0.18 / +0.48 s (turf sweep +0.06 / +0.22), S6-e against R6-e +0.10 / +0.52 s (+0.08 / +0.48), L6-e -0.08 / +0.02 s.

### 3.3 Height sweep: the tolerance per champion

All-surface sweep, rigid raise, spawn fixed. Pyramidal is the runs' solver with no pile anywhere:

| champion | order | rigid | R2 | R3 | R4 | R6 | R12 | R20 |
|---|---|---|---|---|---|---|---|---|
| fast-l-robust | nominal | 7/7 21.78 [20.54-22.76] | 7/7 22.46 [21.10-23.76] | 7/7 22.56 [21.50-23.60] | 7/7 23.58 [21.68-24.74] | 7/7 23.34 [22.56-26.56] | 0/7 (0.96 m) | 0/7 (0.86 m) |
| fast-l-robust | mat-first | 7/7 21.44 [20.62-23.08] | 7/7 22.00 [20.84-24.10] | 7/7 21.96 [21.44-25.00] | 7/7 22.52 [21.80-25.34] | 7/7 23.94 [22.02-25.86] | 0/7 (2.01 m) | 0/7 (1.90 m) |
| race24-legs-forever | nominal | 6/7 24.97 [20.22-27.54] | 3/7 22.52 [22.18-27.02] | 0/7 (1.13 m) | 0/7 (1.09 m) | 0/7 (1.06 m) | 0/7 (1.04 m) | 0/7 (1.03 m) |
| race24-legs-forever | mat-first | 7/7 18.18 [16.88-20.20] | 7/7 18.22 [17.00-18.88] | 7/7 18.28 [16.46-21.10] | 7/7 19.54 [17.44-29.54] | 7/7 19.54 [17.22-23.80] | 0/7 (2.05 m) | 0/7 (2.02 m) |
| race24-cpg | nominal | 0/7 (0.93 m) | 0/7 (0.92 m) | 0/7 (0.91 m) | 0/7 (0.91 m) | 0/7 (0.89 m) | 0/7 (0.87 m) | 0/7 (0.82 m) |
| race24-cpg | mat-first | 0/7 (1.95 m) | 0/7 (1.93 m) | 0/7 (1.93 m) | 0/7 (1.93 m) | 0/7 (1.92 m) | 0/7 (1.89 m) | 0/7 (1.83 m) |
| course-fl | nominal | 5/7 24.24 [20.34-24.84] | 0/7 (0.94 m) | 0/7 (0.94 m) | 0/7 (0.93 m) | 0/7 (0.92 m) | 0/7 (0.89 m) | 0/7 (0.85 m) |
| course-fl | mat-first | 7/7 19.86 [19.44-20.10] | 6/7 20.47 [20.36-21.62] | 4/7 22.63 [20.56-23.32] | 2/7 22.22 [22.16-22.28] | 0/7 (1.93 m) | 0/7 (1.90 m) | 0/7 (1.86 m) |
| course-legs | nominal | 7/7 11.86 [11.78-12.40] | 7/7 11.96 [11.88-12.32] | 7/7 12.24 [11.84-12.36] | 7/7 12.36 [11.96-12.54] | 7/7 12.42 [12.20-12.66] | 7/7 12.86 [12.52-13.58] | 6/7 14.52 [13.38-14.98] |
| course-legs | mat-first | 7/7 11.68 [11.32-11.78] | 7/7 11.72 [11.46-11.90] | 7/7 11.78 [11.60-12.00] | 7/7 11.86 [11.58-12.06] | 7/7 12.14 [11.68-12.44] | 7/7 12.46 [12.42-12.76] | 6/7 13.23 [12.84-14.68] |

Elliptic:

| champion | order | rigid-e | R2-e | R3-e | R4-e | R6-e | R12-e | R20-e |
|---|---|---|---|---|---|---|---|---|
| fast-l-robust | nominal | 3/7 24.70 [24.04-26.14] | 4/7 24.70 [20.90-25.96] | 0/7 (1.02 m) | 0/7 (1.01 m) | 0/7 (1.00 m) | 0/7 (1.00 m) | 0/7 (0.95 m) |
| fast-l-robust | mat-first | 4/7 26.00 [24.04-29.88] | 2/7 27.74 [25.78-29.70] | 4/7 27.69 [25.66-29.10] | 1/7 25.72 [25.72-25.72] | 2/7 25.18 [22.98-27.38] | 0/7 (2.00 m) | 0/7 (1.94 m) |
| race24-legs-forever | nominal | 7/7 23.76 [22.30-27.80] | 1/7 22.48 [22.48-22.48] | 0/7 (1.18 m) | 0/7 (1.15 m) | 0/7 (1.11 m) | 0/7 (1.07 m) | 0/7 (1.10 m) |
| race24-legs-forever | mat-first | 7/7 19.62 [17.14-23.50] | 7/7 19.12 [18.34-26.18] | 7/7 20.30 [17.00-22.24] | 5/7 20.08 [17.82-25.96] | 1/7 25.98 [25.98-25.98] | 0/7 (2.07 m) | 0/7 (2.05 m) |
| race24-cpg | nominal | 0/7 (1.07 m) | 0/7 (1.06 m) | 0/7 (1.05 m) | 0/7 (1.04 m) | 0/7 (1.03 m) | 0/7 (1.00 m) | 0/7 (0.96 m) |
| race24-cpg | mat-first | 0/7 (2.05 m) | 0/7 (2.04 m) | 0/7 (2.03 m) | 0/7 (2.03 m) | 0/7 (2.02 m) | 0/7 (1.98 m) | 0/7 (1.93 m) |
| course-fl | nominal | 0/7 (0.92 m) | 0/7 (0.91 m) | 0/7 (0.91 m) | 0/7 (0.90 m) | 0/7 (0.89 m) | 0/7 (0.86 m) | 0/7 (0.82 m) |
| course-fl | mat-first | 0/7 (1.93 m) | 0/7 (1.91 m) | 0/7 (1.90 m) | 0/7 (1.90 m) | 0/7 (1.88 m) | 0/7 (1.86 m) | 0/7 (1.86 m) |
| course-legs | nominal | 7/7 12.28 [12.18-12.46] | 7/7 12.46 [12.42-12.76] | 7/7 12.62 [12.40-12.74] | 7/7 12.62 [12.52-12.76] | 7/7 12.70 [12.54-12.76] | 7/7 12.78 [12.70-14.80] | 7/7 14.96 [13.38-15.78] |
| course-legs | mat-first | 7/7 12.02 [11.76-12.42] | 7/7 12.14 [11.80-12.46] | 7/7 12.12 [11.86-12.54] | 7/7 12.46 [11.86-12.54] | 7/7 12.14 [11.90-12.48] | 7/7 12.60 [12.50-12.68] | 7/7 13.10 [12.90-13.42] |

- `race24-legs-forever` nominal tolerates < 2-3 mm: 6/7 -> 3/7 at +2, 0/7 from +3 (pyramidal); 7/7 -> 1/7 at +2, 0/7 from +3 (elliptic). **Mat-first, the same cardboard-to-turf step and the race's start, it tolerates more:** 7/7 through +6 pyramidal, 0/7 at +12; 7/7 through +3, 5/7 at +4, 1/7 at +6 elliptic. The difference between the orders is the arrival, not the geometry (assumption: the gait is more settled 2 m in).
- `fast-l-robust` (pyramidal): 7/7 through +6 at +1.56 / +2.50 s, 0/7 from +12.
- `course-fl` (pyramidal): nominal 5/7 -> 0/7 at +2, and in the turf sweep at +1 (H9); mat-first 7/7 -> 6/7, 4/7, 2/7, 0/7 at +2, +3, +4, +6.
- `course-legs` is robust: +0.04..+0.56 s through +6, +1.00 / +0.78 s at +12, +2.66 / +1.55 s (6/7) at +20 (pyramidal); never below 6/7.
- `race24-cpg`: 0/7 under every ramp treatment, stopped at the ramp foot.

**Design 2.3's height assumption is refuted for some champions** ("Heights are not randomised ... +-2 mm is below the layout spread"): +2 mm alone fires the rule on `race24-legs-forever` nominal and `course-fl` nominal. It holds for `course-legs` and for the race network mat-first.

Project-code height, the loaded band of 1.3 (turf sweep, pyramidal, `sweep_tables.md`), in order 6 / 7 / 8 / 9 / 10 mm: `course-fl` nominal 19.88 / 20.30 / 24.60 / DNF / DNF; `fast-l-robust` nominal 20.84 / 20.88 / 21.78 / 22.94 / 22.72; `course-legs` nominal 11.90 / 11.88 / 11.88 / 12.08 / 12.24; `race24-legs-forever` nominal 4/7, 5/7, 5/7, 3/7, 6/7. Being 1 mm off flips `course-fl` nominal, and lower is faster on the CPGs.

Why R2 is not H10, though the geometry differs by only 0.03 mm of ramp lift: `layout_spawn_height` takes the profile's maximum over |y| <= 1 m, and the turf's slot starts at y = 1 m in the nominal order, so project-code height moves the spawn 1:1 (`../S6a-fix/spawn_chk.py`: qpos0 z 0.1367 / 0.1387 / 0.1407 m at 6 / 8 / 10 mm). That is why `race24-legs-forever` nominal is R2 3/7 against H10 6/7 in the turf sweep (the review's "19.72 s vs DNF 1.11 m"). Beyond +2 mm the spawn does not rescue it: R6s (raised 6 mm, spawn +6 mm) is still 0/7.

### 3.4 Mechanism: where they stop, per foot

A rigid raise stops the gaits in the same place as a soft one, with no pile to drag or sink into. All-surface sweep (`mechanism_numbers.log`):

| rows | DNF | stop within 0.25 m of the ramp foot | offset from the foot (m) | slip on the ramp in those (m) | belly on turf | feet on turf (mean) |
|---|---|---|---|---|---|---|
| rigid raise, pyramidal (420) | 239 | 237 | -0.19..+0.16 | 1.10-3.35 | 0-1 % | 1.0-2.2 |
| rigid raise, elliptic (420) | 302 | 283 | -0.18..+0.22 | 0.67-3.00 | 0-1 % | 1.2-2.6 |
| S6-e (70) | 48 | 45 | -0.15..+0.18 | 0.84-3.15 | 0 % | 1.2-2.3 |
| S20-e (70) | 50 | 50 | -0.12..+0.08 | 0.95-2.94 | 0-2 % | 1.4-2.3 |

So the earlier reading, "the loaded foot meets a surface that yields 15-19 mm", does not stand: the stalls follow the **height of the turf and ramp foot**. Compliance alone is at most the no-raise / layered effect of 3.2 and 3.5.

The stall needs the step and the slope together. With the ramp parked (all-surface sweep, pyramidal, ramp-parked tables), all 7 rollouts finish in all 30 rigid cells (rigid, R6, R20; 210 rollouts): R6 costs +0.02..+0.26 s on every champion, and R20 +0.24..+3.86 s. The probe measures where the gaits stop, not why (assumption: a front foot meeting a raised edge where the slope begins).

Swing feet: at the real thickness they touch the pile on 10-56 % of their swing steps in S6-e and L6-e rows, so the design's "inside the pile on every swing" does not hold at 14 mm. Swing load 0.4-6.6 N and drag 0.15-2.31 N there are not the stall's cause, since R rows stall without any pile.

### 3.5 Layered pile (firm backing at 8 mm, soft box above)

| champion | order | rigid-e | L6-e | L20a-e | L20b-e |
|---|---|---|---|---|---|
| fast-l-robust | nominal | 3/7 24.70 [24.04-26.14] | 3/7 25.36 [25.16-26.98] | 0/7 (1.07 m) | 4/7 26.62 [24.54-28.56] |
| fast-l-robust | mat-first | 4/7 26.00 [24.04-29.88] | 4/7 27.91 [24.62-29.02] | 7/7 24.58 [22.22-27.36] | 6/7 26.38 [24.04-29.10] |
| race24-legs-forever | nominal | 7/7 23.76 [22.30-27.80] | 6/7 26.01 [22.94-28.68] | 7/7 28.24 [24.68-29.06] | 7/7 26.68 [24.58-28.14] |
| race24-legs-forever | mat-first | 7/7 19.62 [17.14-23.50] | 7/7 21.68 [17.44-23.66] | 7/7 20.28 [17.70-23.02] | 7/7 19.80 [17.60-21.74] |
| race24-cpg | nominal | 0/7 (1.07 m) | 0/7 (1.07 m) | 0/7 (1.07 m) | 0/7 (1.07 m) |
| race24-cpg | mat-first | 0/7 (2.05 m) | 0/7 (2.05 m) | 0/7 (2.05 m) | 0/7 (2.05 m) |
| course-fl | nominal | 0/7 (0.92 m) | 0/7 (0.92 m) | 0/7 (0.92 m) | 0/7 (0.92 m) |
| course-fl | mat-first | 0/7 (1.93 m) | 0/7 (2.60 m) | 0/7 (2.56 m) | 0/7 (2.39 m) |
| course-legs | nominal | 7/7 12.28 [12.18-12.46] | 7/7 12.20 [12.16-12.40] | 7/7 12.36 [12.22-12.64] | 7/7 12.28 [12.16-12.44] |
| course-legs | mat-first | 7/7 12.02 [11.76-12.42] | 7/7 12.04 [11.78-12.24] | 7/7 12.40 [11.96-12.50] | 7/7 12.12 [11.82-12.42] |

**L6-e, the most physically faithful row (fibres over a firm backing at the real thickness; pile share of a loaded foot 0.00; hard friction rows), fires nothing in either sweep.** The landing top is at 14 mm as in R6-e, but what the loaded foot stands on is at 8 mm, and the gaits behave like the rigid 8 mm sheet. That is the cleanest statement of the result: firm height decides.

Superseded 20 mm: L20b-e fires nothing in the all-surface sweep (turf sweep: `fast-l-robust` nominal 3/7 -> 6/7). L20a-e: `fast-l-robust` nominal 3/7 -> 0/7, mat-first 4/7 -> 7/7, `race24-legs-forever` nominal +4.48 s in the all-surface sweep but not in the turf sweep.

Pyramidal layered (`sweep_tables_arrival.md`): L6 `fast-l-robust` 2/7 and 0/7, `race24-legs-forever` mat-first +6.22 s. The same geometry under hard friction rows fires nothing, so these are the pile box's creep (assumption: inferred from comparing the two tables), not evidence about a turf pile.

### 3.6 Which claims of the previous decision paragraph survive the noise

| previous claim | verdict | all-surface sweep (turf sweep) |
|---|---|---|
| `race24-legs-forever` 24.76 s -> DNF nominal "at every softness" | survives as a stall, **but it is the height** | S20-e 0/7, R20-e 0/7, R2-e 1/7, S0p20-e 6/7 |
| `race24-legs-forever` mat-first "23.46 / DNF / 20.18 / 19.48 / DNF" | **removed**: one-rollout noise | S20-e 6/7 22.72 (7/7 24.90), control 7/7 19.62 |
| `course-legs` loses 0.3-1.5 s | survives, small; part is height | S20-e +0.68 / +1.34 (+0.60 / +1.44); at real thickness S6-e +0.52 / +0.64 |
| `fast-l-robust` stalls at the foot instead of on the ramp | survives only as a stall position | nominal 2.59 -> 1.00 m in R6-e and S6-e alike; mat-first S6-e 4/7 is not worse than its control's 4/7 |
| layered: `race24-legs-forever` loses 0.0-3.4 s | **removed** | L6-e none, L20b-e none; L20a-e +4.48 s fires in one sweep only |
| layered: `fast-l-robust` "from a stall to a finish in 3 of 4 rows" | **removed**: the control already finishes 3-4 of 7 | L6-e 3/7, 4/7; L20b-e 4/7, 6/7 |

## 4. Rule outcome (design S6a: adopt the pair if any champion's ramp result changes by a DNF or > 0.5 s, or a rule; otherwise 2.2 keeps the rigid sheet)

**Rigid sheet kept for S7 (recommendation); the turf height and the pile are open; awaiting the user.** Numbers are the all-surface sweep, elliptic, against `rigid-e`, on the deciding champions:

- The design's treatment as worded (raised and soft) fires, also at the real thickness. S6-e: `race24-legs-forever` 7/7 -> 0/7 nominal and 7/7 -> 4/7 mat-first; `fast-l-robust` 3/7 -> 0/7 nominal and -3.59 s mat-first. So a literal reading of the rule would adopt.
- The firing is the raise, not the pile. R6-e without any softness: `race24-legs-forever` 7/7 -> 0/7 and 7/7 -> 1/7; `fast-l-robust` 3/7 -> 0/7. Softness without the raise (S0p6-e) fires only in the improving direction (`fast-l-robust` 3/7 -> 6/7, -6.17 s). A pile over a firm 8 mm backing (L6-e) fires nothing.
- So adding the pair would model the wrong variable. What softening adds to a raised turf is resolved only on `course-legs` (+0.10 / +0.52 s); the other champions' spreads hide anything that small, and on `race24-legs-forever` mat-first it helps (1/7 -> 4/7).
- `race24-cpg` is 0/7 with the ramp on under every treatment and does not decide anything.

**The open question the data point to is the firm height,** and it is unmeasured (8 mm is an assumption, FILL-Q3). If the loaded foot stands near 8 mm, the rigid sheet is a fair model of what stalls the gaits. If it stands 2-6 mm higher, the rigid 8 mm sheet is optimistic for `race24-legs-forever` nominal and `course-fl`, while `course-legs` barely notices.

**Decision for the user before S7** (the rigid sheet is common to all three):

1. **S7 on the rigid 8 mm as designed.** No new code; hardened gaits may be tuned to exactly 8 mm.
2. **S7 with a turf height band (recommended).** A new per-section height draw in the course tail, on the same mechanism design 2.3 already names (per-slab `geom_pos` z), so the gaits are not tuned to one unmeasured number. The band's width is the user's call; firm top 6-14 mm (assumption) spans the sweep. It needs the cap treatment of 2.4 above 10 mm, the compat guards, and a choice about the spawn, which follows the turf whenever its slot starts at y = 1 m (3.3).
3. **Wait for the lab's number**, then S7 at the measured height, with or without a band.

Either way, measure next lab day: the loaded turf height (`LAB_CHECKLIST.md:322`, FILL-Q3) and the sink (7.5) both become priority 1, the first now ahead of the second. Whether a pile is ever added is a secondary question for after that measurement (section 6).

## 5. Scope and counts

This round: 6,580 sweep rollouts (`compare` 2,940 = 42 treatments x 70 cells; `compare_noramp` 840; `compare_arrival` 1,960; `compare_noramp_arrival` 840), `grid_real` 13, recipe control 168. Earlier rounds' tables are superseded (`../S6a-fix/before/`). Isolated brick scenes outside the rollout count: `slope_creep_pairs.log`, `slope_creep_elliptic.log`, `slope_creep_real.log`, `brick_sink.log`, `brick_sink_chosen.log`, `brick_sink_real.log`. Deciding champions (design S6a): `fast-l-robust`, `race24-cpg`, `race24-legs-forever`; `course-fl` / `course-legs` inform. No project file was changed and no run was started.

## 6. Follow-up (not implemented here): for whichever option, and only if a pile is ever wanted

- **Do not** implement `pile_softness` as per-geom `solref` / `solimp` on the slab and ramp boxes under the runs' pyramidal cone: such a turf creeps (section 0), and hardening runs would train against the creep.
- If a pile is wanted after the measurement, the layered model is the candidate: the loaded foot keeps the runs' rigid physics on the backing, and L6-e shows it is close to neutral with hard friction rows. Under the pyramidal cone its own contacts still creep (3.5), and L6's stalls there are unresolved: a solver or contact choice must be found first. A single soft slab (S6-e) needs elliptic cones for every contact (rigid-e alone moves `fast-l-robust` to 3/7, 4/7 and `course-fl` to 0/7, 0/7), and old runs would no longer replay comparably.
- `pile_softness` unit: the **static-brick sink** that 7.5 measures (mm under a 12 N brick, edge-down, with face-down as the second reading), the walking sink being the derived number (about 2x in the single-slab model, section 2).
- **Parameters from the measurement, bounded by the thickness:** with loaded height `h` measured under a brick and the unloaded 14 mm, `height = h`, `pile = 14 mm - h`. A sink cannot exceed the 14 mm turf, and with `h` = 8 mm it is about 6 mm. The old branch "a static sink above ~15 mm selects the layered model" cannot occur and is withdrawn. The choice of model is not decided by the sink's size but by whether the firm height (`h`) already reproduces the behaviour, which is what L6-e says it does.
- `Terrain.pile` exists since S1 (validated 0..`MAX_PILE_M`, unused in the build). Whatever the model: slab tops at `height + pile`, ramp boxes **lifted straight up by `pile / cos a`, with no `geom_size` / `geom_aabb` / `geom_rbound` writes** (a layered box takes the ramp box's size because it is parked at another one). `floor_height` / spawn keep `height` by design, or decide that the body rule reads another level.
- Step at the top of the 14 mm turf: ~10 mm from the cardboard (10.4 mm at the ramp foot, ray), 11 mm from the mat base (3 mm). That is at or just above `MAX_STEP_M`, not "28 mm by construction": the cap of 2.4 must exempt `pile` or be raised by 1-2 mm, and a firm-height band above 10 mm needs 2.4's raising order in any case.
- Tests (TDD) for whichever model: ray-cast geometry at pile 0.006 (foot-3 mm 0.0040, foot+2 mm 0.0144, crest 0.1023, crest +- 10 mm 0.1005; 0.0287 / 0.1165 only as the upper what-if), the cardboard / mat slots unchanged, a horizontal-ray check that nothing overhangs the slab's face, pile 0 == the rigid build bit for bit (like T52), scenario write + NOMINAL restore bit-exact including solref / solimp of every slab under a reordered course, the static-brick sink, a creep guard (a 12 N brick on the terrain's own 10 deg ramp box with the pile applied moves < 5 mm in 5 s), T1-T6 green.

## 7. Caveats (assumption-labelled)

- **7 rollouts is few, and the friction perturbations are not independent seeds.** A single firing cell is weak (3.1); the patterns are what the outcome rests on. The dnf threshold of 3 is a choice (assumption).
- **8 mm loaded height is an assumption**, as is every "firm height" here; the probe does not say where the real foot stands. The 14 mm is the user's rough figure ("about 1.4 cm").
- **Elliptic rows are control-vs-treatment only.** Rigid-e against rigid moves `fast-l-robust` to 3/7, 4/7 and `course-fl` to 0/7, 0/7 by itself, and impratio 100 also hardens the rigid floors' friction rows (assumption: "rigid with stickier friction"). Tolerances differ between solvers (`race24-legs-forever` mat-first holds 7/7 at +6 mm pyramidal, +3 mm elliptic).
- MuJoCo's soft contact is isotropic and acceleration-based; real fibres bend sideways far more easily than they compress (assumption), so the pile models overstate brushing forces.
- Single-slab transients reach 16.3 mm in S6-e ramp rows, beyond the 14 mm turf; the layered rows stop at 8.7-12.7 mm.
- The ramp's foot edge is modelled as a vertical face at `ramp_offset` 0 (FILL-Q6 open). A bevelled or taped foot may change the height tolerance, and given 3.4 that could matter as much as the height itself (assumption).
- The order mat, turf, cardboard was not run. Its step comes from the mat's 3 mm base and its bumps, not from cardboard.
- Stance / swing classification by forward velocity (> 0.05 m/s = swing); the per-foot gating uses each foot's position along the t = 0 heading.
- `bump_contact` (S12) may creep like section 0 under the pyramidal cone (assumption: not measured here; a brick-on-hull creep check belongs to S12).

## 8. Flags for the orchestrator (not edited here; S8 can correct them)

The design carries the superseded pile and a refuted assumption:

- `experiments/surface_design.md` task S6a (around line 1080): "tuned so 12 N sinks 15-20 mm", "inside a 20-32 mm pile on every swing".
- 1.3 turf row (line 147): "unloaded pile 0.020-0.032".
- 2.4 (lines 277-278): "the unloaded turf pile (20-32 mm)".
- 9.4 (around line 1183): "inside a 20-32 mm pile". The real figure is 14 mm total, `real_course.md:55`.
- 2.3: "+-2 mm is below the layout spread": refuted for `race24-legs-forever` and `course-fl` nominal (3.3).
- `hexapod/terrain.py:105` comment "turf's unloaded pile is 20-32 mm (1.3)".
- **Runs already training on the rigid 8 mm turf.** `experiments/train_forever.py` runs `lab-fl`, `lab-legs`, `lab-contact` and `lab-cpg` have been running since 14:57 on 30 Oct, as listed by `ps`. This task did not start them and did not signal them, and it does not know who did. In effect they are option 1 of section 4 unless the user decides otherwise, and they do not have a height band. The last sweep file was written at 14:57:42 and their config files at 14:57:50, so any overlap was seconds at most; load affects only wall time, not the rollouts.
- `hexapod/evolve.py` changed at 14:40 during the first sweep (not by this task). The rollouts are unaffected as far as can be checked: the rows at friction 0.40 and at scale 1.0, from sweeps run at different times, agree exactly (280 of 280).
- The S6a decision rule itself bundled raise and softness. Its outcome above is stated in its own terms, but the rule's "soft pile" should be read as two questions.

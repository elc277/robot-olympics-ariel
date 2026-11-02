"""Compare finished evolution runs side by side.

    uv run python -m hexapod.report                 # every run in runs/
    uv run python -m hexapod.report runs/flat-*     # a selection
    uv run python -m hexapod.report --race --terrains flat course --random-course 3
    uv run python -m hexapod.report --race --terrains flat course lab
    uv run python -m hexapod.report --race --terrains race

Each champion is re-evaluated on the same terrains (at least 15 simulated
seconds each; the default table is ``terrain.DEFAULT_TABLE_TERRAINS``), so
runs evolved on different terrains stay comparable. ``--random-course SEED``
puts every champion on the same fixed random course of each course terrain
(``evolve.random_course`` from the course's own block, ``evolve.COURSE_BLOCKS``;
the plain floors stay nominal), ``--ramp DEG RUN AT`` on the same nominal
ramp and ``--ramp-in SECTION DEG RUN OFFSET`` on the same ramp tied to a
section.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping
from pathlib import Path

from hexapod.calibration import Calibration, load_calibration
from hexapod.controller import encoding_for, make_controller
from hexapod.evolve import on_own_sections
from hexapod.replay import (
    RACE_SECONDS,
    bumped,
    conditions_lines,
    load_champion,
    ramp_in_args,
    random_courses,
    terrain_for,
    with_ramp,
    with_ramp_in,
)
from hexapod.simulation import (
    MIN_EVAL_SECONDS,
    NOMINAL,
    HexapodSim,
    RolloutResult,
    Scenario,
    check_duration,
)
from hexapod.terrain import DEFAULT_TABLE_TERRAINS, TERRAINS


def champion_results(
    run_dir: Path,
    terrains: list[str],
    duration: float,
    calibration: Calibration | None = None,
    *,
    scenario: Scenario = NOMINAL,
    ramp: tuple[float, float, float] | None = None,
    ramp_in: tuple[str, float, float, float] | None = None,
    scenarios: Mapping[str, Scenario] | None = None,
) -> dict[str, RolloutResult]:
    """Roll a run's champion out on each terrain (under ``scenario``, or the
    terrain's own entry of ``scenarios`` when it has one, with ``ramp`` =
    (DEG, RUN, AT) as the nominal ramp of a course among them, or
    ``ramp_in`` = (SECTION, DEG, RUN, OFFSET) as one tied to a section);
    the leg gap and the lane are always measured. The entries of
    ``scenarios`` are drawn on the presets' section order and laid on the
    run's own course by section name (``evolve.on_own_sections``), so every
    run of a table walks the same random course.

    Raises
    ------
    ValueError
        Both ramps at once, a ramp without a course, a section the course
        lacks, a ramp out of range, or an invalid champion record.
    """
    if ramp is not None and ramp_in is not None:
        msg = "--ramp (an absolute foot) and --ramp-in (a foot tied to a section) exclude each other"
        raise ValueError(msg)
    spec, genome = load_champion(run_dir)
    params = encoding_for(spec.controller, spec.symmetry).decode(genome)
    sim_config = spec.sim if calibration is None else calibration.apply_to_sim(spec.sim)
    floors = with_ramp(with_ramp_in(
        {name: terrain_for(spec, name, calibration) for name in terrains}, ramp_in,
    ), ramp)
    results = {}
    for name, terrain in floors.items():
        conditions = scenario
        if scenarios is not None and name in scenarios:
            conditions = on_own_sections(scenarios[name], terrain)
        sim = HexapodSim(spec.morphology, bumped(terrain, conditions), sim_config)
        controller = make_controller(spec.controller, params, sim.control_dt)
        results[name] = sim.rollout(
            controller, duration, scenario=conditions, measure_legs=True, measure_lane=True,
        )
    return results


def _cell(result: RolloutResult, *, race: bool) -> str:
    if result.failed and not (race and result.time_to_3m is not None):
        return f"{'FAILED':>16s}"
    # A run with a rules window is marked for what its score judges.
    legs = result.judged_min_leg_gap
    legs_hit = result.judged_legs_too_close > 0 or (legs is not None and legs <= 0)
    mark = ("*" if result.judged_body_too_low > 0 else "") + ("!" if legs_hit else "")
    mark = f"{mark:<2s}"
    if race:
        value = "DNF" if result.time_to_3m is None else f"{result.time_to_3m:.1f} s"
        return f"{value:>14s}{mark}"
    return f"{result.forward:>+14.3f}{mark}"


def _describe(run_dir: Path, calibration: Calibration | None = None) -> str:
    """The run's setup as it was simulated (with ``calibration`` applied)."""
    spec, _ = load_champion(run_dir)
    body = spec.morphology
    sim = spec.sim if calibration is None else calibration.apply_to_sim(spec.sim)
    return (
        f"legs {body.upper_leg_bricks}+{body.lower_leg_bricks} bricks, "
        f"knee {body.knee_rotation_deg} deg, spine +{body.spine_spacer_bricks}, "
        f"foot x{sim.foot_friction_scale:g}, "
        f"clearance {sim.min_body_clearance * 100:g} cm, "
        + ("" if sim.min_leg_gap is None else f"legs {sim.min_leg_gap * 100:g} cm apart, ")
        + ("" if sim.rules_until_m is None
           else f"rules until {sim.rules_until_m:g} m (x{sim.rules_penalty:g}; * and ! cover that), ")
        + f"{spec.controller}/{spec.symmetry}"
        + ("" if spec.calibration is None else f", calibrated ({spec.calibration.source})")
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Tabulate the champions of several evolution runs.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("run_dirs", nargs="*", type=Path,
                        help="run directories (default: every run in ./runs)")
    parser.add_argument("--terrains", nargs="+", choices=sorted(TERRAINS),
                        default=list(DEFAULT_TABLE_TERRAINS))
    parser.add_argument("--duration", type=float,
                        help=f"simulated seconds (default and minimum {MIN_EVAL_SECONDS:g}; "
                             f"{RACE_SECONDS:g} with --race)")
    parser.add_argument("--race", action="store_true",
                        help="show the time to cover the 3 m course instead of the distance")
    parser.add_argument("--calibration", type=Path, metavar="FILE",
                        help="evaluate every champion with these measured values")
    parser.add_argument("--random-course", type=int, metavar="SEED",
                        help="evaluate every champion on the fixed random course drawn from "
                             "SEED (section order, frictions, maybe a ramp; each course "
                             "terrain draws from its own block: lab's has the 8-12 deg ramp, "
                             "the mat shift and softness); acts on the course terrains only")
    ramps = parser.add_mutually_exclusive_group()
    ramps.add_argument("--ramp", nargs=3, type=float, metavar=("DEG", "RUN", "AT"),
                       help="nominal ramp of the course terrain: slope in degrees (0 = none), "
                            "horizontal run of each side in m, distance from the start line "
                            "to its foot in m (needs --terrains course; unties a ramp tied "
                            "to a section; a scenario's own ramp takes precedence)")
    ramps.add_argument("--ramp-in", nargs=4, metavar=("SECTION", "DEG", "RUN", "OFFSET"),
                       help="nominal ramp of the course terrain tied to one of its sections: "
                            "the section's name, slope in degrees (0 = none), horizontal "
                            "run of each side in m, the foot's distance from the start of "
                            "that section's slot in m (needs a course with that section; "
                            "a scenario's own ramp takes precedence)")
    args = parser.parse_args(argv)
    if args.duration is None:
        args.duration = RACE_SECONDS if args.race else MIN_EVAL_SECONDS
    try:
        calibration = None if args.calibration is None else load_calibration(args.calibration)
        check_duration(args.duration, tuple(TERRAINS[name] for name in args.terrains))
        # The ramp is checked on the presets here so a bad one fails before
        # any table line; champion_results puts it on each run's own course.
        ramp = None if args.ramp is None else tuple(args.ramp)
        ramp_in = None if args.ramp_in is None else ramp_in_args(args.ramp_in)
        presets = with_ramp(with_ramp_in(
            {name: TERRAINS[name] for name in args.terrains}, ramp_in,
        ), ramp)
        scenarios = None if args.random_course is None else random_courses(
            args.random_course, presets,
        )
        conditions = [] if scenarios is None else conditions_lines(
            f"random course {args.random_course}", presets, scenarios,
            "; plain floors stay nominal",
        )
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    # NEAT runs keep a different record ("algorithm": "neat"); hexapod.neat --race races them.
    run_dirs = args.run_dirs or sorted(
        p.parent for p in Path("runs").glob("*/best.json")
        if json.loads(p.read_text()).get("algorithm", "cma-es") == "cma-es"
    )
    if not run_dirs:
        print("error: no finished runs found", file=sys.stderr)
        return 2

    width = max(len(run_dir.name) for run_dir in run_dirs)
    header = "".join(f"{name:>16s}" for name in args.terrains)
    what = "time to cover 3 m (DNF: not within" if args.race else "forward distance in"
    unit = f"{args.duration:g} s)" if args.race else f"{args.duration:g} s (m)"
    print(f"{what} {unit}; * = body came closer to the floor than the run's required "
          "clearance; ! = neighbouring legs touched or came closer than the run's "
          "required gap" + (f"; calibration: {calibration.source}" if calibration else ""))
    if ramp is not None:
        angle, run, at = ramp
        print(f"ramp: {angle:g} deg, run {run:g} m, foot at {at:g} m (the nominal ramp of "
              "every course)")
    if ramp_in is not None:
        section, angle, run, offset = ramp_in
        print(f"ramp: {angle:g} deg, run {run:g} m, in {section} at +{offset:g} m (the nominal "
              "ramp of every course, tied to that section)")
    for line in conditions:
        print(line)
    print(f"{'run':<{width}s}{header}   setup")
    for run_dir in run_dirs:
        try:
            results = champion_results(
                run_dir, args.terrains, args.duration, calibration, ramp=ramp, ramp_in=ramp_in,
                scenarios=scenarios,
            )
        except ValueError as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
        cells = "".join(_cell(results[name], race=args.race) for name in args.terrains)
        print(f"{run_dir.name:<{width}s}{cells}   {_describe(run_dir, calibration)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

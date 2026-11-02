"""Re-run an evolved gait: test it on other terrains, record a video, watch it.

    uv run python -m hexapod.replay runs/flat-short
    uv run python -m hexapod.replay runs/flat-short --terrains linoleum carpet --video
    uv run python -m hexapod.replay runs/course-fl --terrains course --scenario 3
    uv run python -m hexapod.replay runs/course-fl --terrains course --random-course 7 --race
    uv run python -m hexapod.replay runs/course-fl --terrains lab --ramp-in turf 10 0.5 0.3
    uv run python -m hexapod.replay runs/lab-fl --terrains race --random-course 7 --race
    uv run mjpython -m hexapod.replay runs/flat-short --viewer      # macOS GUI

Rollouts last as long as the run's evaluations did unless ``--duration`` is
given, and never less than 15 simulated seconds. The default table is
``terrain.DEFAULT_TABLE_TERRAINS`` (the four floors, the generic ``course``
and the real course ``lab``; the plain real surfaces by name). ``--scenario
N`` replays validation scenario N of a randomised run (0 = nominal; one that
names sections only on the course it was drawn for),
``--random-course SEED`` a fixed random course (``evolve.random_course``,
drawn from each course's own block: ``evolve.COURSE_BLOCKS``), ``--ramp DEG
RUN AT`` puts a nominal ramp on the course terrain and ``--ramp-in SECTION
DEG RUN OFFSET`` one tied to a section of it.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
from ariel.utils.video_recorder import VideoRecorder

from hexapod.controller import GaitController, encoding_for, make_controller
from hexapod.evolve import (
    COURSE_BLOCKS,
    CourseRandomization,
    EvalSpec,
    on_own_sections,
    percent,
    random_course,
)
from hexapod.simulation import (
    LEG_GAP_RANGE,
    MIN_EVAL_SECONDS,
    NOMINAL,
    RULES_BODY_FROM_SECONDS,
    STAND_UP_SECONDS,
    HexapodSim,
    RolloutResult,
    Scenario,
    check_duration,
)
from hexapod.calibration import Calibration, load_calibration
from hexapod.terrain import DEFAULT_TABLE_TERRAINS, TERRAINS, Terrain, course_layout

VIDEO_SIZE = (960, 720)  # within ARIEL's 1280 x 960 offscreen framebuffer
RACE_SECONDS = 30.0  # long enough for every gait so far to cover the 3 m course
VIDEO_FPS = 25


class _Recorder(VideoRecorder):
    _add_timestamp_to_file_name = False  # keep a predictable file name


def load_champion(run_dir: Path) -> tuple[EvalSpec, np.ndarray]:
    """Read the evaluation spec and champion genome of a finished run.

    Raises
    ------
    ValueError
        If ``best.json`` is missing, unreadable, or describes an invalid
        setup (for example an evaluation shorter than 15 s).
    """
    best_path = run_dir / "best.json"
    if not best_path.exists():
        msg = f"{best_path} not found - is {run_dir} a finished evolution run?"
        raise ValueError(msg)
    try:
        record = json.loads(best_path.read_text())
        spec = EvalSpec.from_dict(record["spec"])
        genome = np.asarray(record["genome"], dtype=float)
        encoding_for(spec.controller, spec.symmetry).decode(genome)
    except (KeyError, TypeError, OSError, json.JSONDecodeError) as error:
        msg = f"{best_path} is not a valid champion record ({error!r})"
        raise ValueError(msg) from error
    except ValueError as error:
        msg = f"{best_path} is not a valid champion record ({error})"
        raise ValueError(msg) from error
    return spec, genome


def validation_scenario(run_dir: Path, index: int) -> Scenario:
    """Validation scenario ``index`` of a randomised run (``best.json``
    ``validation_scenarios``; 0 is the nominal one), as the champion was
    scored on it.

    Raises
    ------
    ValueError
        If the run has no validation set (it was not evolved with
        ``--randomize``) or ``index`` is out of range.
    """
    best_path = run_dir / "best.json"
    scenarios = json.loads(best_path.read_text()).get("validation_scenarios") or []
    if not scenarios:
        msg = (f"--scenario: {run_dir} has no validation scenarios (it was not "
               f"evolved with --randomize)")
        raise ValueError(msg)
    if not 0 <= index < len(scenarios):
        msg = (f"--scenario {index} is out of range: {run_dir} has validation "
               f"scenarios 0-{len(scenarios) - 1}")
        raise ValueError(msg)
    try:
        return Scenario.from_dict(scenarios[index])
    except (TypeError, ValueError) as error:
        msg = f"{best_path} validation scenario {index} is not valid ({error})"
        raise ValueError(msg) from error


def _section_names(terrain: Terrain) -> tuple[str, ...]:
    return tuple(section.name for section in terrain.sections)


def check_scenario_surfaces(
    spec: EvalSpec, scenario: Scenario, index: int, terrains: Mapping[str, Terrain],
) -> None:
    """Refuse a validation scenario on a course it does not index.

    A scenario's section order and per-surface bands are indices into the
    sections of the course it was drawn for, so they only mean the same thing
    on a course with the same sections in the same order. Scenarios naming no
    surface (the nominal one, a run without a course block) fit any course.

    Raises
    ------
    ValueError
        If ``terrains`` holds a course the scenario would put on the wrong
        surfaces, naming both section lists.
    """
    if not (scenario.course_order or scenario.course_friction or scenario.course_torsional
            or scenario.section_heights):
        return
    own = [_section_names(t) for t in spec.terrains if t.is_course]
    for name, terrain in terrains.items():
        if terrain.is_course and _section_names(terrain) not in own:
            drawn = " / ".join(", ".join(names) for names in own) or "no course"
            msg = (f"--scenario {index} indexes the surfaces of the run's own course ({drawn}), "
                   f"but {name!r} has {', '.join(_section_names(terrain))}: its section order "
                   f"and bands would land on the wrong surfaces. Name the run's own course "
                   f"with --terrains, or use --random-course SEED (drawn from each course's "
                   f"own block)")
            raise ValueError(msg)


def terrain_for(spec: EvalSpec, name: str, calibration: Calibration | None = None) -> Terrain:
    """The run's own version of a terrain, or the preset under the run's
    stored calibration; then ``calibration`` on top, if given."""
    terrain = spec.terrain(name)
    return terrain if calibration is None else calibration.apply_to_terrain(terrain)


def with_ramp(
    terrains: dict[str, Terrain], ramp: tuple[float, float, float] | None,
) -> dict[str, Terrain]:
    """``--ramp DEG RUN AT`` as the nominal ramp of every course in
    ``terrains`` (the ranges are checked by ``Terrain``): an absolute foot,
    so a ramp tied to a section (``lab``) is untied, like ``evolve``'s flag;
    ``None`` leaves them alone. It needs a course to put the ramp on.

    Raises
    ------
    ValueError
        Without a course terrain, or with a ramp outside ``Terrain``'s ranges.
    """
    if ramp is None:
        return terrains
    if not any(terrain.is_course for terrain in terrains.values()):
        msg = "--ramp needs --terrains course (a course terrain to put it on)"
        raise ValueError(msg)
    angle, run, at = ramp
    return {
        name: (
            replace(terrain, ramp_angle_deg=angle, ramp_run=run, ramp_at=at, ramp_in="",
                    ramp_offset=0.0)
            if terrain.is_course else terrain
        )
        for name, terrain in terrains.items()
    }


def ramp_in_args(values: tuple[str, str, str, str]) -> tuple[str, float, float, float]:
    """The four words of ``--ramp-in SECTION DEG RUN OFFSET`` as (section,
    angle, run, offset).

    Raises
    ------
    ValueError
        When one of the last three is not a number.
    """
    section, *numbers = values
    parsed = []
    for text in numbers:
        try:
            parsed.append(float(text))
        except ValueError:
            msg = f"--ramp-in expects a number, got {text!r}"
            raise ValueError(msg) from None
    angle, run, offset = parsed
    return str(section), angle, run, offset


def with_ramp_in(
    terrains: dict[str, Terrain], ramp_in: tuple[str, float, float, float] | None,
) -> dict[str, Terrain]:
    """``--ramp-in SECTION DEG RUN OFFSET`` as the nominal ramp of every
    course in ``terrains``, tied to its section SECTION (the foot OFFSET m
    into that section's slot under every section order; ``Terrain`` checks
    the name and the ranges); ``None`` leaves them alone. Like ``evolve``'s
    flag it needs a course to put the ramp on.

    Raises
    ------
    ValueError
        Without a course terrain, with a section a course does not have, or
        with a ramp outside ``Terrain``'s ranges.
    """
    if ramp_in is None:
        return terrains
    if not any(terrain.is_course for terrain in terrains.values()):
        msg = "--ramp-in needs --terrains course (a course terrain to put it on)"
        raise ValueError(msg)
    section, angle, run, offset = ramp_in
    return {
        name: (
            replace(terrain, ramp_in=section, ramp_angle_deg=angle, ramp_run=run,
                    ramp_offset=offset)
            if terrain.is_course else terrain
        )
        for name, terrain in terrains.items()
    }


def random_courses(seed: int, terrains: Mapping[str, Terrain]) -> dict[str, Scenario]:
    """``--random-course SEED`` for every terrain of a replay / report call:
    each course on the random course SEED of its own block
    (``evolve.COURSE_BLOCKS`` by the course's name; the default block for
    the generic course, surface_design.md 5.3), a plain floor on the default
    block's draw, whose course fields it ignores (the other fields are
    nominal in every block, so the floor stays nominal). A run's reordered
    course gets the preset's course SEED, each surface with its own band
    (``evolve.on_own_sections``, which refuses other surfaces).

    Raises
    ------
    ValueError
        A preset's course holds surfaces its block has no band for.
    """
    return {
        name: on_own_sections(
            random_course(seed, COURSE_BLOCKS.get(name, CourseRandomization())), terrain,
        )
        for name, terrain in terrains.items()
    }


def bumped(terrain: Terrain, scenario: Scenario) -> Terrain:
    """The terrain a scenario is rolled out on: the same rugged floor with the
    scenario's other bump layout (what ``Evaluator`` does with ``bump_seed``;
    flat floors and courses are unchanged)."""
    if not scenario.bump_seed or terrain.relief <= 0:
        return terrain
    return replace(terrain, seed=terrain.seed + scenario.bump_seed)


def scenario_label(scenario: Scenario, course: Terrain | None = None) -> str:
    """The non-nominal fields of a scenario in words, for table headers
    (``course`` names its sections; indices into the sections otherwise)."""
    parts = []
    if scenario.friction_scale != 1.0:
        parts.append(f"friction x{scenario.friction_scale:.3f}")
    if scenario.servo_scale != 1.0:
        parts.append(f"servo x{scenario.servo_scale:.3f}")
    if scenario.extra_delay:
        parts.append(f"delay +{scenario.extra_delay * 1000:.1f} ms")
    if scenario.extra_payload:
        parts.append(f"payload +{scenario.extra_payload * 1000:.0f} g")
    if scenario.phase:
        parts.append(f"start phase {scenario.phase:.2f}")
    if scenario.bump_seed:
        parts.append(f"bump layout {scenario.bump_seed}")

    def surface(index: int) -> str:
        if course is not None and 0 <= index < len(course.sections):
            return course.sections[index].name
        return f"surface {index}"

    if scenario.course_order:
        parts.append("sections " + " > ".join(surface(i) for i in scenario.course_order))
    if scenario.course_friction:
        parts.append("friction " + ", ".join(
            f"{surface(i)} {value:.2f}" for i, value in enumerate(scenario.course_friction)
        ))
    if scenario.course_torsional:
        parts.append("torsional " + "/".join(f"{value:.3f}" for value in scenario.course_torsional))
    tied = course is not None and course.is_course and bool(course.ramp_in)
    if scenario.ramp_angle_deg is not None:
        if scenario.ramp_angle_deg == 0:
            parts.append("no ramp")
        else:
            ramp = f"ramp {scenario.ramp_angle_deg:.1f} deg"
            if scenario.ramp_run is not None:
                ramp += f", run {scenario.ramp_run:.2f} m"
            if tied:
                # The effective foot of a tied ramp comes from the layout
                # (the section's slot + offset), never from ramp_at, which
                # is drawn and ignored on such a course (surface_design.md 3.2).
                foot = course_layout(course, scenario).ramp[2]
                ramp += f" in {course.ramp_in}, foot at {foot:.2f} m"
            elif scenario.ramp_at is not None:
                ramp += f", foot at {scenario.ramp_at:.2f} m"
            if scenario.ramp_top:
                ramp += f", top {scenario.ramp_top:.2f} m"
            parts.append(ramp)
    elif tied and scenario.ramp_offset is not None and course.ramp_angle_deg:
        foot = course_layout(course, scenario).ramp[2]
        parts.append(f"ramp foot at {foot:.2f} m in {course.ramp_in}")
    if scenario.bump_shift:
        u, v, flip = scenario.bump_shift
        parts.append(f"mat shift {u:.2f}/{v:.2f}" + (" flipped" if flip else ""))
    if scenario.bump_softness is not None:
        parts.append(f"mat softness {scenario.bump_softness:.2f} mm")
    for i, height in enumerate(scenario.section_heights or ()):
        if height is not None:
            parts.append(f"height {surface(i)} {height * 1000:.1f} mm")
    # The foot switches (surface_design.md 6); a seed alone changes nothing.
    if scenario.switch_delay_steps:
        parts.append(f"switch delay {scenario.switch_delay_steps} step(s)")
    if scenario.switch_threshold:
        parts.append(f"switch threshold {scenario.switch_threshold:.2f} N")
    if scenario.switch_gap:
        parts.append(f"switch gap {scenario.switch_gap * 1000:.1f} mm")
    if scenario.switch_flip:
        parts.append(f"switch flips {scenario.switch_flip * 100:.1f} %")
    if scenario.switch_debounce != 1:
        parts.append(f"switch debounce {scenario.switch_debounce}")
    return ", ".join(parts) or "nominal conditions"


def course_label(course: Terrain) -> str:
    """A course's sections (height, bumps), their length and its nominal
    ramp (an absolute foot, or the section it is tied to), in words."""
    sections = ", ".join(
        section.name + (
            f" ({section.height * 1000:g} mm high"
            + (f", {section.bumps} bumps" if section.bumps else "") + ")"
            if section.height or section.bumps else ""
        )
        for section in course.sections
    )
    if course.ramp_angle_deg == 0:
        ramp = "no ramp"
    else:
        ramp = f"ramp {course.ramp_angle_deg:g} deg, run {course.ramp_run:g} m, "
        if course.ramp_in:
            foot = course_layout(course).ramp[2]
            ramp += (f"in {course.ramp_in} at +{course.ramp_offset:g} m "
                     f"(foot at {foot:g} m in this order)")
        else:
            ramp += f"foot at {course.ramp_at:g} m"
        if course.ramp_top:
            ramp += f", top {course.ramp_top:g} m"
    start = (f"; start {course.start_offset:g} m into {course.sections[0].name}"
             if course.start_offset else "")
    return f"{sections}; {course.section_length:g} m each, repeating; {ramp}{start}"


def _tracking_camera(sim: HexapodSim) -> mujoco.MjvCamera:
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    camera.trackbodyid = sim.core_body
    camera.distance = 1.6
    camera.azimuth = 135
    camera.elevation = -30
    return camera


def record_video(
    sim: HexapodSim,
    controller: GaitController,
    duration: float,
    path: Path,
    scenario: Scenario = NOMINAL,
) -> RolloutResult:
    """Roll out (under ``scenario``) while writing an mp4 that follows the robot."""
    width, height = VIDEO_SIZE
    recorder = _Recorder(
        file_name=path.stem, output_folder=path.parent,
        width=width, height=height, fps=VIDEO_FPS,
    )
    camera = _tracking_camera(sim)

    def on_step(sim: HexapodSim) -> None:
        # Frames follow simulated time, so playback is real-time whatever the
        # control rate is.
        while recorder.frame_count < sim.data.time * VIDEO_FPS:
            renderer.update_scene(sim.data, camera=camera)
            recorder.write(renderer.render())

    with mujoco.Renderer(sim.model, height=height, width=width) as renderer:
        try:
            return sim.rollout(
                controller, duration, on_step=on_step, scenario=scenario,
                measure_legs=True, measure_lane=True,
            )
        finally:
            recorder.release()


def watch(
    sim: HexapodSim, controller: GaitController, duration: float, scenario: Scenario = NOMINAL,
) -> RolloutResult:
    """Roll out (under ``scenario``) in the interactive MuJoCo viewer at real-time speed."""
    import mujoco.viewer  # noqa: PLC0415 - needs a GUI (mjpython on macOS)

    with mujoco.viewer.launch_passive(sim.model, sim.data) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = sim.core_body
        viewer.cam.distance = 1.6
        started = time.perf_counter()

        def on_step(sim: HexapodSim) -> None:
            if not viewer.is_running():  # window closed: finish without waiting
                return
            viewer.sync()
            ahead = sim.data.time - (time.perf_counter() - started)
            if ahead > 0:
                time.sleep(ahead)

        return sim.rollout(
            controller, duration, on_step=on_step, scenario=scenario,
            measure_legs=True, measure_lane=True,
        )


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Replay an evolved hexapod gait on any terrain.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("run_dir", type=Path, help="directory written by hexapod.evolve")
    parser.add_argument("--terrains", nargs="+", choices=sorted(TERRAINS),
                        default=list(DEFAULT_TABLE_TERRAINS))
    parser.add_argument("--friction", type=float,
                        help="override the sliding friction of every terrain "
                             "(every section of a course)")
    parser.add_argument("--duration", type=float,
                        help=f"simulated seconds (minimum {MIN_EVAL_SECONDS:g}; "
                             "default: the duration the run was evolved with)")
    parser.add_argument("--race", action="store_true",
                        help=f"roll out for {RACE_SECONDS:g} s (unless --duration is given) so "
                             "every gait can finish the 3 m course; see the '3 m in' column")
    parser.add_argument("--calibration", type=Path, metavar="FILE",
                        help="replay with these measured servo, mass and friction values "
                             "instead of the ones the run was evolved with")
    conditions = parser.add_mutually_exclusive_group()
    conditions.add_argument("--scenario", type=int, metavar="N",
                            help="replay validation scenario N of the run's best.json "
                                 "(0 = nominal) instead of nominal conditions; needs a run "
                                 "evolved with --randomize; a scenario that names sections "
                                 "only fits a course with the run's own sections in the "
                                 "run's own order")
    conditions.add_argument("--random-course", type=int, metavar="SEED",
                            help="replay on the fixed random course drawn from SEED (section "
                                 "order, frictions, maybe a ramp; each course terrain draws "
                                 "from its own block: lab's has the 8-12 deg ramp, the mat "
                                 "shift and softness); acts on the course terrains only")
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
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--video", action="store_true",
                        help="write <run_dir>/<terrain>.mp4 for each terrain")
    output.add_argument("--viewer", action="store_true",
                        help="watch in the MuJoCo viewer (run with mjpython on macOS)")
    return parser.parse_args(argv)


def _error(message: object) -> int:
    print(f"error: {message}", file=sys.stderr)
    return 2


def conditions_lines(
    what: str, terrains: Mapping[str, Terrain], scenarios: Mapping[str, Scenario], tail: str = "",
) -> list[str]:
    """The ``conditions:`` lines of a table header: ``what`` (which scenario
    was asked for) and its label on each course of the call (named when
    there are several: a random course is drawn per course), or its label
    alone when the call has no course. A tied ramp is resolved on its course
    (``scenario_label``), so a scenario a course cannot hold raises here,
    before any table line.

    Raises
    ------
    ValueError
        When a scenario is invalid on one of the courses.
    """
    courses = [terrain for terrain in terrains.values() if terrain.is_course]
    if not courses:
        scenario = next(iter(scenarios.values()), NOMINAL)
        return [f"conditions: {what} ({scenario_label(scenario)}{tail})"]
    return [
        f"conditions: {what}" + (f" on {course.name}" if len(courses) > 1 else "")
        + f" ({scenario_label(scenarios[course.name], course)}{tail})"
        for course in courses
    ]


def _conditions(
    args: argparse.Namespace, terrains: Mapping[str, Terrain], scenarios: Mapping[str, Scenario],
) -> list[str]:
    """The course lines and the ``conditions:`` lines of the replay header."""
    lines = [
        f"{terrain.name}: {course_label(terrain)}"
        for terrain in terrains.values() if terrain.is_course
    ]
    if args.scenario is not None:
        lines += conditions_lines(
            f"validation scenario {args.scenario} of the run", terrains, scenarios,
        )
    elif args.random_course is not None:
        lines += conditions_lines(
            f"random course {args.random_course}", terrains, scenarios,
            "; plain floors stay nominal",
        )
    return lines


def _legs_cell(gap: float | None) -> str:
    """A leg gap for the tables, in cm."""
    if gap is None:
        return "-"
    return f">{LEG_GAP_RANGE * 100:g}" if gap >= LEG_GAP_RANGE else f"{gap * 100:.1f}"


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.friction is not None and not (math.isfinite(args.friction) and args.friction > 0):
        return _error("--friction must be a positive number")
    try:
        spec, genome = load_champion(args.run_dir)
        calibration = None if args.calibration is None else load_calibration(args.calibration)
        sim_config = spec.sim if calibration is None else calibration.apply_to_sim(spec.sim)
        ramp_in = None if args.ramp_in is None else ramp_in_args(args.ramp_in)
        terrains = with_ramp(with_ramp_in(
            {name: terrain_for(spec, name, calibration) for name in args.terrains}, ramp_in,
        ), args.ramp)
        if args.scenario is not None:
            scenario = validation_scenario(args.run_dir, args.scenario)
            check_scenario_surfaces(spec, scenario, args.scenario, terrains)
            scenarios = dict.fromkeys(terrains, scenario)
        elif args.random_course is not None:
            scenarios = random_courses(args.random_course, terrains)
        else:
            scenarios = dict.fromkeys(terrains, NOMINAL)
        for name, terrain in terrains.items():
            if terrain.is_course:  # a course the scenario cannot be laid on: error, no table
                course_layout(terrain, scenarios[name])
        conditions = _conditions(args, terrains, scenarios)
        sims = {
            name: HexapodSim(spec.morphology, bumped(terrain, scenarios[name]), sim_config)
            for name, terrain in terrains.items()
        }
        if args.friction is not None:
            # Applied here, inside the handler, so a floor that refuses the
            # override fails with ``error:`` before any table line is
            # printed. On a course it sets every section (course_design.md 4.3).
            for sim in sims.values():
                sim.set_friction(args.friction)
    except ValueError as error:
        return _error(error)

    duration = spec.duration if args.duration is None else args.duration
    if args.race and args.duration is None:
        duration = RACE_SECONDS
    try:
        check_duration(duration, tuple(terrains.values()))
    except ValueError as error:
        return _error(error)
    params = encoding_for(spec.controller, spec.symmetry).decode(genome)
    clearance_cm = spec.sim.min_body_clearance * 100
    if sim_config.rules_until_m is None:
        print(f"rollouts of {duration:g} simulated seconds; the body must stay "
              f"{clearance_cm:g} cm above the floor after the first {STAND_UP_SECONDS:g} s")
    else:
        print(f"rollouts of {duration:g} simulated seconds; the body must stay "
              f"{clearance_cm:g} cm above the floor from {RULES_BODY_FROM_SECONDS:g} s up to "
              f"{sim_config.rules_until_m:g} m")
    if calibration is not None:
        print(f"calibration: {calibration.source}")
    elif spec.calibration is not None:
        print(f"calibration (the run's own): {spec.calibration.source}")
    for line in conditions:
        print(line)
    leg_rule = sim_config.min_leg_gap
    print(f"legs cm = smallest gap between two legs of one side (< 0: they overlap; "
          f"measured up to {LEG_GAP_RANGE * 100:g} cm); "
          + ("not checked when this run was evolved" if leg_rule is None
             else f"the run requires {leg_rule * 100:g} cm"
             + (" from the start" if sim_config.leg_gap_from_start else " after the first 1 s")))
    if sim_config.rules_until_m is not None:
        print(f"this run's score judges both rules up to {sim_config.rules_until_m:g} m (the first "
              f"step the core is that far ahead, or the whole rollout if it never is), the body "
              f"from {RULES_BODY_FROM_SECONDS:g} s, at x{sim_config.rules_penalty:g} the old costs: "
              f"clear cm, too low and legs cm cover that window; the line under each row is the "
              f"whole rollout")
    print("lane m = width of the lane, centred on the start line along the start heading, "
          "that held every part of the robot (the real course is 1.5 m wide)")
    print(f"{'terrain':>14s} {'fitness':>8s} {'forward':>8s} {'cm/s':>6s} "
          f"{'lateral':>8s} {'yaw deg':>8s} {'clear cm':>9s} {'too low':>8s} "
          f"{'legs cm':>8s} {'3 m in':>7s} {'lane m':>7s}")
    for name, sim in sims.items():
        controller = make_controller(spec.controller, params, sim.control_dt)
        scenario = scenarios[name]
        if args.viewer:
            result = watch(sim, controller, duration, scenario)
        elif args.video:
            result = record_video(sim, controller, duration, args.run_dir / f"{name}.mp4", scenario)
        else:
            result = sim.rollout(
                controller, duration, scenario=scenario, measure_legs=True, measure_lane=True,
            )
        if result.off_terrain and result.time_to_3m is not None:
            note = "  LEFT THE SIMULATED FLOOR after finishing 3 m"
        elif result.failed:
            note = "  FAILED (fell over, left the terrain or diverged)"
        else:
            notes = []
            if result.judged_body_too_low > 0:
                notes.append("BODY TOO LOW")
            if result.judged_legs_too_close > 0 or (
                result.judged_min_leg_gap is not None and result.judged_min_leg_gap <= 0
            ):
                notes.append(
                    "LEGS TOUCH" if (result.judged_min_leg_gap or 0) <= 0 else "LEGS TOO CLOSE",
                )
            note = "".join(f"  {n}" for n in notes)
        legs = _legs_cell(result.judged_min_leg_gap)
        clear = "-" if result.judged_min_clearance is None else f"{result.judged_min_clearance * 100:.1f}"
        finish = "-" if result.time_to_3m is None else f"{result.time_to_3m:.1f} s"
        lane = "-" if result.lane is None else f"{result.lane:.2f}"
        print(
            f"{name:>14s} {result.fitness:+8.3f} {result.forward:+8.3f} "
            f"{result.speed * 100:6.1f} {result.lateral:+8.3f} "
            f"{np.degrees(result.yaw):+8.1f} {clear:>9s} "
            f"{percent(result.judged_body_too_low):>8s} {legs:>8s} {finish:>7s} {lane:>7s}{note}",
        )
        if result.rules_until_m is not None:
            ended = (f"line reached at {result.window_seconds:.2f} s" if result.window_reached
                     else "line not reached: the window is the whole rollout")
            print(f"{'':>14s} whole rollout: body >= {result.min_clearance * 100:.1f} cm "
                  f"(too low {percent(result.body_too_low)} after the first "
                  f"{STAND_UP_SECONDS:g} s), legs {_legs_cell(result.min_leg_gap)} cm "
                  f"(too close {percent(result.legs_too_close)}); {ended}")
    if args.video:
        print(f"Videos written to {args.run_dir}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

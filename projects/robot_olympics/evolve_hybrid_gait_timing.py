"""Optimize tripod phase timing around a validated hybrid controller.

The robot morphology, gait frequency, joint amplitudes, and NA-CPG residuals
remain fixed. CMA-ES changes only four ordered phase boundaries:

1. start lifting,
2. finish lifting / start swinging,
3. finish swinging / start lowering,
4. finish lowering.

The first half-cycle always ends at 0.50 and the second half remains the
planted push phase. Generation zero exactly reproduces the existing timing
0.05, 0.20, 0.35, 0.45.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

import evolve_hybrid_tripod_cpg as hybrid
import sweep_hybrid_frequency as common


SCRIPT_DIRECTORY = Path(__file__).resolve().parent

DEFAULT_INITIAL_HYBRID = (
    SCRIPT_DIRECTORY
    / "hybrid_middle_stride_safe_best"
    / "best_hybrid_cpg.json"
)
DEFAULT_PHASE_GAIT = (
    SCRIPT_DIRECTORY
    / "tripod_speed_evolution_results"
    / "best_tripod_gait.json"
)
DEFAULT_NA_CPG = (
    SCRIPT_DIRECTORY
    / "na_cpg_stage2_30s_results"
    / "best_na_cpg.json"
)
DEFAULT_OUTPUT_DIRECTORY = SCRIPT_DIRECTORY / "hybrid_timing_smoke_test_v1"

TARGET_DISTANCE = 3.0
MAX_EVALUATION_TIME = 30.0
PROGRESS_WINDOW = 5.0

DEFAULT_GENERATIONS = 3
DEFAULT_POPULATION = 8
DEFAULT_SIGMA = 0.12
DEFAULT_SEED = 2028
MINIMUM_BASELINE_SPEED = 0.040

# Non-overlapping ranges guarantee valid phase ordering for every candidate.
LIFT_START_RANGE = (0.02, 0.08)
LIFT_END_RANGE = (0.16, 0.24)
SWING_END_RANGE = (0.30, 0.40)
LAND_END_RANGE = (0.42, 0.48)

BASELINE_LIFT_START = 0.05
BASELINE_LIFT_END = 0.20
BASELINE_SWING_END = 0.35
BASELINE_LAND_END = 0.45
PUSH_START = 0.50

TIMING_PARAMETER_COUNT = 4

# Ranges needed to encode the fixed evolved hybrid controller.
FREQUENCY_SCALE_RANGE = (0.50, 3.50)
STRIDE_SCALE_RANGE = (0.70, 1.80)
LIFT_SCALE_RANGE = (0.80, 1.20)
RESIDUAL_GAIN_RANGE = (-1.0, 1.0)

# Keep stage-two directional pressure and make every self-collision expensive.
YAW_WEIGHT = 0.60


@dataclass(frozen=True)
class TimingParameters:
    """Ordered gait boundaries within the first half-cycle."""

    lift_start: float
    lift_end: float
    swing_end: float
    land_end: float

    @property
    def phase_durations(self) -> dict[str, float]:
        """Return all cycle-phase durations as fractions of one cycle."""

        return {
            "pre_lift_support": self.lift_start,
            "lift": self.lift_end - self.lift_start,
            "swing": self.swing_end - self.lift_end,
            "lower": self.land_end - self.swing_end,
            "post_land_support": PUSH_START - self.land_end,
            "push": 1.0 - PUSH_START,
        }


def configure_evaluator() -> None:
    """Configure the shared hybrid decoder and collision fitness."""

    hybrid.FREQUENCY_SCALE_RANGE = FREQUENCY_SCALE_RANGE
    hybrid.STRIDE_SCALE_RANGE = STRIDE_SCALE_RANGE
    hybrid.LIFT_SCALE_RANGE = LIFT_SCALE_RANGE
    hybrid.RESIDUAL_GAIN_RANGE = RESIDUAL_GAIN_RANGE
    hybrid.YAW_WEIGHT = YAW_WEIGHT
    hybrid.MAX_ACCEPTABLE_COLLISION_FRACTION = 0.0


def scale(value: float, limits: tuple[float, float]) -> float:
    """Decode one normalized timing value."""

    lower, upper = limits
    clipped = float(np.clip(value, 0.0, 1.0))
    return lower + clipped * (upper - lower)


def normalize(value: float, limits: tuple[float, float]) -> float:
    """Encode one timing value in CMA-ES space."""

    lower, upper = limits
    return (value - lower) / (upper - lower)


def baseline_timing_candidate() -> np.ndarray:
    """Return the exact timing used by the validated controller."""

    return np.array(
        [
            normalize(BASELINE_LIFT_START, LIFT_START_RANGE),
            normalize(BASELINE_LIFT_END, LIFT_END_RANGE),
            normalize(BASELINE_SWING_END, SWING_END_RANGE),
            normalize(BASELINE_LAND_END, LAND_END_RANGE),
        ],
        dtype=float,
    )


def decode_timing(
    candidate: np.ndarray | list[float],
) -> TimingParameters:
    """Decode four normalized phase-boundary parameters."""

    if len(candidate) != TIMING_PARAMETER_COUNT:
        raise ValueError(
            f"Expected {TIMING_PARAMETER_COUNT} timing parameters, "
            f"received {len(candidate)}."
        )

    return TimingParameters(
        lift_start=scale(candidate[0], LIFT_START_RANGE),
        lift_end=scale(candidate[1], LIFT_END_RANGE),
        swing_end=scale(candidate[2], SWING_END_RANGE),
        land_end=scale(candidate[3], LAND_END_RANGE),
    )


def fixed_hybrid_candidate(payload: dict[str, Any]) -> np.ndarray:
    """Encode the controller parameters stored in the safe checkpoint."""

    values = common.fixed_parameter_values(payload)
    candidate = np.array(
        [
            common.normalize_checked(
                values["frequency_scale"],
                FREQUENCY_SCALE_RANGE,
                "frequency_scale",
            ),
            common.normalize_checked(
                values["front_stride_scale"],
                STRIDE_SCALE_RANGE,
                "front_stride_scale",
            ),
            common.normalize_checked(
                values["middle_stride_scale"],
                STRIDE_SCALE_RANGE,
                "middle_stride_scale",
            ),
            common.normalize_checked(
                values["rear_stride_scale"],
                STRIDE_SCALE_RANGE,
                "rear_stride_scale",
            ),
            common.normalize_checked(
                values["front_lift_scale"],
                LIFT_SCALE_RANGE,
                "front_lift_scale",
            ),
            common.normalize_checked(
                values["middle_lift_scale"],
                LIFT_SCALE_RANGE,
                "middle_lift_scale",
            ),
            common.normalize_checked(
                values["rear_lift_scale"],
                LIFT_SCALE_RANGE,
                "rear_lift_scale",
            ),
            *(
                common.normalize_checked(
                    gain,
                    RESIDUAL_GAIN_RANGE,
                    f"residual_gains[{index}]",
                )
                for index, gain in enumerate(values["residual_gains"])
            ),
        ],
        dtype=float,
    )

    if candidate.shape != (hybrid.PARAMETER_COUNT,):
        raise SystemExit(
            f"Expected {hybrid.PARAMETER_COUNT} fixed hybrid parameters."
        )
    return candidate


def make_timed_phase_controller(
    parameters: hybrid.gait.GaitParameters,
    timing: TimingParameters,
) -> Callable[[mujoco.MjModel, mujoco.MjData], None]:
    """Create the ordinary tripod controller with configurable timing."""

    base_angles = parameters.base_swing_angles
    stride_angles = parameters.stride_angles
    raised_angles = parameters.raised_angles

    def controller(model: mujoco.MjModel, data: mujoco.MjData) -> None:
        controls = [0.0] * model.nu

        if data.time < hybrid.gait.SETTLE_DURATION:
            for leg_index in range(6):
                swing_actuator = 2 * leg_index
                lift_actuator = swing_actuator + 1
                controls[swing_actuator] = base_angles[leg_index]
                controls[lift_actuator] = hybrid.gait.GROUND_ANGLE

            data.ctrl[:] = controls
            return

        if data.time < hybrid.gait.WALK_START_TIME:
            progress = (
                (data.time - hybrid.gait.SETTLE_DURATION)
                / hybrid.gait.GAIT_PREPARATION_DURATION
            )

            for leg_index in range(6):
                swing_actuator = 2 * leg_index
                lift_actuator = swing_actuator + 1
                controls[swing_actuator] = hybrid.gait.interpolate(
                    base_angles[leg_index],
                    hybrid.gait.initial_swing_target(
                        leg_index,
                        parameters,
                    ),
                    progress,
                )
                controls[lift_actuator] = hybrid.gait.GROUND_ANGLE

            data.ctrl[:] = controls
            return

        walking_time = data.time - hybrid.gait.WALK_START_TIME

        for leg_index in range(6):
            cycle = (
                parameters.frequency * walking_time
                + hybrid.gait.TRIPOD_OFFSETS[leg_index]
            ) % 1.0

            base_angle = base_angles[leg_index]
            swing_direction = hybrid.gait.SWING_DIRECTIONS[leg_index]
            stride_angle = stride_angles[leg_index]
            raised_angle = raised_angles[leg_index]

            backward = base_angle - swing_direction * stride_angle
            forward = base_angle + swing_direction * stride_angle

            if cycle < timing.lift_start:
                swing_target = backward
                lift_target = hybrid.gait.GROUND_ANGLE

            elif cycle < timing.lift_end:
                progress = (
                    (cycle - timing.lift_start)
                    / (timing.lift_end - timing.lift_start)
                )
                swing_target = backward
                lift_target = hybrid.gait.interpolate(
                    hybrid.gait.GROUND_ANGLE,
                    raised_angle,
                    progress,
                )

            elif cycle < timing.swing_end:
                progress = (
                    (cycle - timing.lift_end)
                    / (timing.swing_end - timing.lift_end)
                )
                swing_target = hybrid.gait.interpolate(
                    backward,
                    forward,
                    progress,
                )
                lift_target = raised_angle

            elif cycle < timing.land_end:
                progress = (
                    (cycle - timing.swing_end)
                    / (timing.land_end - timing.swing_end)
                )
                swing_target = forward
                lift_target = hybrid.gait.interpolate(
                    raised_angle,
                    hybrid.gait.GROUND_ANGLE,
                    progress,
                )

            elif cycle < PUSH_START:
                swing_target = forward
                lift_target = hybrid.gait.GROUND_ANGLE

            else:
                progress = (cycle - PUSH_START) / (1.0 - PUSH_START)
                swing_target = hybrid.gait.interpolate(
                    forward,
                    backward,
                    progress,
                )
                lift_target = hybrid.gait.GROUND_ANGLE

            swing_actuator = 2 * leg_index
            lift_actuator = swing_actuator + 1
            controls[swing_actuator] = swing_target
            controls[lift_actuator] = lift_target

        data.ctrl[:] = controls

    return controller


def evaluate_timing(
    model: mujoco.MjModel,
    timing_candidate: np.ndarray | list[float],
    controller_candidate: np.ndarray,
    baseline: hybrid.gait.GaitParameters,
    cpg_parameters: np.ndarray,
    cpg_seed: int,
    target_distance: float,
    max_evaluation_time: float,
    progress_window: float,
) -> hybrid.HybridEvaluation:
    """Evaluate timing while reusing the tested hybrid evaluation loop."""

    timing = decode_timing(timing_candidate)
    original_hybrid_factory = hybrid.make_hybrid_controller

    def timed_hybrid_factory(
        cpg: hybrid.na_cpg.NaCPG,
        phase_parameters: hybrid.gait.GaitParameters,
        hybrid_parameters: hybrid.HybridParameters,
    ):
        original_phase_factory = hybrid.gait.make_controller

        def timed_phase_factory(
            _: hybrid.gait.GaitParameters,
        ) -> Callable[[mujoco.MjModel, mujoco.MjData], None]:
            return make_timed_phase_controller(phase_parameters, timing)

        hybrid.gait.make_controller = timed_phase_factory
        try:
            return original_hybrid_factory(
                cpg,
                phase_parameters,
                hybrid_parameters,
            )
        finally:
            hybrid.gait.make_controller = original_phase_factory

    hybrid.make_hybrid_controller = timed_hybrid_factory
    try:
        return hybrid.evaluate_candidate(
            model,
            controller_candidate,
            baseline,
            cpg_parameters,
            cpg_seed,
            target_distance,
            max_evaluation_time,
            progress_window,
        )
    finally:
        hybrid.make_hybrid_controller = original_hybrid_factory


def average_speed(evaluation: hybrid.HybridEvaluation) -> float:
    """Return forward speed in metres per second."""

    return hybrid.average_speed(evaluation)


def checkpoint_payload(
    generation: int,
    timing_candidate: np.ndarray,
    evaluation: hybrid.HybridEvaluation,
    source_hybrid: Path,
    phase_path: Path,
    cpg_path: Path,
    hybrid_payload: dict[str, Any],
    baseline: hybrid.gait.GaitParameters,
    cpg_seed: int,
    cpg_parameters: np.ndarray,
    target_distance: float,
    max_evaluation_time: float,
    progress_window: float,
) -> dict[str, Any]:
    """Build a reproducible timed-controller checkpoint."""

    timing = decode_timing(timing_candidate)
    cycle_seconds = 1.0 / hybrid_payload["scaled_phase_parameters"][
        "frequency"
    ]
    phase_seconds = {
        name: duration * cycle_seconds
        for name, duration in timing.phase_durations.items()
    }

    return {
        "controller_type": "TimedHybridTripodNaCPG",
        "generation": generation,
        "source_hybrid": str(source_hybrid),
        "source_phase_gait": str(phase_path),
        "source_na_cpg": str(cpg_path),
        "target_distance": target_distance,
        "max_evaluation_time": max_evaluation_time,
        "progress_window": progress_window,
        "normalized_timing_candidate": [
            float(value) for value in timing_candidate
        ],
        "timing_parameters": asdict(timing),
        "phase_durations_fraction": timing.phase_durations,
        "phase_durations_seconds": phase_seconds,
        "fixed_hybrid_parameters": hybrid_payload["hybrid_parameters"],
        "scaled_phase_parameters": hybrid_payload[
            "scaled_phase_parameters"
        ],
        "baseline_phase_parameters": asdict(baseline),
        "cpg_seed": cpg_seed,
        "fixed_na_cpg_parameters": [
            float(value) for value in cpg_parameters
        ],
        "fitness_weights": {
            "sideways": hybrid.SIDEWAYS_WEIGHT,
            "yaw": hybrid.YAW_WEIGHT,
            "tilt": hybrid.TILT_WEIGHT,
            "self_collision": hybrid.SELF_COLLISION_WEIGHT,
            "stall_fraction": hybrid.STALL_FRACTION_WEIGHT,
            "backward_progress": hybrid.BACKWARD_PROGRESS_WEIGHT,
            "hard_collision_limit": (
                hybrid.MAX_ACCEPTABLE_COLLISION_FRACTION
            ),
        },
        "evaluation": asdict(evaluation),
        "average_forward_speed": average_speed(evaluation),
        "heading_change_degrees": math.degrees(
            evaluation.heading_change_radians
        ),
        "maximum_tilt_degrees": math.degrees(
            evaluation.maximum_tilt_radians
        ),
    }


def save_checkpoint(
    output_directory: Path,
    generation: int,
    timing_candidate: np.ndarray,
    evaluation: hybrid.HybridEvaluation,
    source_hybrid: Path,
    phase_path: Path,
    cpg_path: Path,
    hybrid_payload: dict[str, Any],
    baseline: hybrid.gait.GaitParameters,
    cpg_seed: int,
    cpg_parameters: np.ndarray,
    target_distance: float,
    max_evaluation_time: float,
    progress_window: float,
) -> None:
    """Save the best timed hybrid controller."""

    payload = checkpoint_payload(
        generation,
        timing_candidate,
        evaluation,
        source_hybrid,
        phase_path,
        cpg_path,
        hybrid_payload,
        baseline,
        cpg_seed,
        cpg_parameters,
        target_distance,
        max_evaluation_time,
        progress_window,
    )
    (output_directory / "best_timed_hybrid_cpg.json").write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )


def ensure_new_output_directory(path: Path) -> None:
    """Refuse to overwrite an earlier timing experiment."""

    protected = (
        path / "best_timed_hybrid_cpg.json",
        path / "timing_evolution_history.json",
    )
    if any(item.exists() for item in protected):
        raise SystemExit(
            "The output directory already contains timing results:\n"
            f"  {path}\nChoose a new --output-directory."
        )
    path.mkdir(parents=True, exist_ok=True)


def print_evaluation(
    label: str,
    timing: TimingParameters,
    evaluation: hybrid.HybridEvaluation,
) -> None:
    """Print one timing evaluation."""

    print(f"\n{label}")
    print(f"Score: {evaluation.score:.6f}")
    print(f"Forward: {evaluation.forward_displacement:.3f} m")
    print(f"Speed: {average_speed(evaluation):.3f} m/s")
    print(f"Sideways: {evaluation.sideways_displacement:.3f} m")
    print(
        "Heading change: "
        f"{math.degrees(evaluation.heading_change_radians):.2f} degrees"
    )
    print(
        "Self-collision fraction: "
        f"{evaluation.self_collision_fraction:.3f}"
    )
    print(f"Stalled-window fraction: {evaluation.stalled_window_fraction:.3f}")
    print(f"Fell: {evaluation.fell}")
    print(f"Timing boundaries: {asdict(timing)}")
    print(f"Phase durations: {timing.phase_durations}")


def run_evolution(
    model: mujoco.MjModel,
    controller_candidate: np.ndarray,
    initial_timing: np.ndarray,
    initial_evaluation: hybrid.HybridEvaluation,
    baseline: hybrid.gait.GaitParameters,
    cpg_parameters: np.ndarray,
    cpg_seed: int,
    source_hybrid: Path,
    phase_path: Path,
    cpg_path: Path,
    hybrid_payload: dict[str, Any],
    generations: int,
    population: int,
    sigma: float,
    seed: int,
    target_distance: float,
    max_evaluation_time: float,
    progress_window: float,
    output_directory: Path,
) -> None:
    """Evolve four timing boundaries while retaining generation zero."""

    strategy = hybrid.gait.cma.CMAEvolutionStrategy(
        initial_timing,
        sigma,
        {
            "bounds": [0.0, 1.0],
            "popsize": population,
            "seed": seed,
            "verb_disp": 0,
        },
    )

    best_candidate = initial_timing.copy()
    best_evaluation = initial_evaluation
    save_checkpoint(
        output_directory,
        0,
        best_candidate,
        best_evaluation,
        source_hybrid,
        phase_path,
        cpg_path,
        hybrid_payload,
        baseline,
        cpg_seed,
        cpg_parameters,
        target_distance,
        max_evaluation_time,
        progress_window,
    )

    history: list[dict[str, Any]] = [
        {
            "generation": 0,
            "best_score": best_evaluation.score,
            "best_speed": average_speed(best_evaluation),
            "best_forward": best_evaluation.forward_displacement,
            "best_sideways": best_evaluation.sideways_displacement,
            "best_heading_degrees": math.degrees(
                best_evaluation.heading_change_radians
            ),
            "best_collision_fraction": (
                best_evaluation.self_collision_fraction
            ),
            "best_timing": asdict(decode_timing(best_candidate)),
        }
    ]

    for generation in range(1, generations + 1):
        candidates = strategy.ask()
        losses: list[float] = []
        generation_best_candidate: np.ndarray | None = None
        generation_best_evaluation: hybrid.HybridEvaluation | None = None

        for candidate_index, candidate in enumerate(candidates, start=1):
            candidate_array = np.asarray(candidate, dtype=float)
            evaluation = evaluate_timing(
                model,
                candidate_array,
                controller_candidate,
                baseline,
                cpg_parameters,
                cpg_seed,
                target_distance,
                max_evaluation_time,
                progress_window,
            )
            loss = -evaluation.score
            losses.append(
                loss if math.isfinite(loss) else hybrid.gait.FALL_PENALTY * 10
            )
            timing = decode_timing(candidate_array)

            print(
                f"Generation {generation:03d} | "
                f"candidate {candidate_index:02d}/{len(candidates):02d} | "
                f"score {evaluation.score:+.6f} | "
                f"forward {evaluation.forward_displacement:+.3f} m | "
                f"speed {average_speed(evaluation):+.3f} m/s | "
                f"sideways {evaluation.sideways_displacement:+.3f} m | "
                "heading "
                f"{math.degrees(evaluation.heading_change_radians):+.1f} deg | "
                f"collision {evaluation.self_collision_fraction:.3f} | "
                f"fell {evaluation.fell} | "
                "timing "
                f"[{timing.lift_start:.3f}, {timing.lift_end:.3f}, "
                f"{timing.swing_end:.3f}, {timing.land_end:.3f}]"
            )

            if (
                generation_best_evaluation is None
                or evaluation.score > generation_best_evaluation.score
            ):
                generation_best_candidate = candidate_array.copy()
                generation_best_evaluation = evaluation

        strategy.tell(candidates, losses)

        if (
            generation_best_candidate is not None
            and generation_best_evaluation is not None
            and generation_best_evaluation.score > best_evaluation.score
        ):
            best_candidate = generation_best_candidate
            best_evaluation = generation_best_evaluation
            save_checkpoint(
                output_directory,
                generation,
                best_candidate,
                best_evaluation,
                source_hybrid,
                phase_path,
                cpg_path,
                hybrid_payload,
                baseline,
                cpg_seed,
                cpg_parameters,
                target_distance,
                max_evaluation_time,
                progress_window,
            )

        history.append(
            {
                "generation": generation,
                "best_score": best_evaluation.score,
                "best_speed": average_speed(best_evaluation),
                "best_forward": best_evaluation.forward_displacement,
                "best_sideways": best_evaluation.sideways_displacement,
                "best_heading_degrees": math.degrees(
                    best_evaluation.heading_change_radians
                ),
                "best_collision_fraction": (
                    best_evaluation.self_collision_fraction
                ),
                "best_timing": asdict(decode_timing(best_candidate)),
            }
        )
        (output_directory / "timing_evolution_history.json").write_text(
            json.dumps(history, indent=2),
            encoding="utf-8",
        )

        print(
            f"Generation {generation:03d} complete | "
            f"overall best score {best_evaluation.score:+.6f} | "
            f"best speed {average_speed(best_evaluation):.3f} m/s | "
            f"collision {best_evaluation.self_collision_fraction:.3f}"
        )

    print_evaluation(
        "Timing evolution finished: best controller",
        decode_timing(best_candidate),
        best_evaluation,
    )
    print(
        "\nSaved best timed controller to: "
        f"{output_directory / 'best_timed_hybrid_cpg.json'}"
    )


def parse_arguments() -> argparse.Namespace:
    """Parse timing-evolution options."""

    parser = argparse.ArgumentParser(
        description=(
            "Headlessly optimize phase timing for the hybrid tripod gait."
        )
    )
    parser.add_argument(
        "--initial-hybrid",
        type=Path,
        default=DEFAULT_INITIAL_HYBRID,
        help="Collision-free best_hybrid_cpg.json.",
    )
    parser.add_argument(
        "--phase-gait",
        type=Path,
        default=DEFAULT_PHASE_GAIT,
    )
    parser.add_argument(
        "--na-cpg",
        type=Path,
        default=DEFAULT_NA_CPG,
    )
    parser.add_argument(
        "--generations",
        type=int,
        default=DEFAULT_GENERATIONS,
    )
    parser.add_argument(
        "--population",
        type=int,
        default=DEFAULT_POPULATION,
    )
    parser.add_argument("--sigma", type=float, default=DEFAULT_SIGMA)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--target-distance",
        type=float,
        default=TARGET_DISTANCE,
    )
    parser.add_argument(
        "--max-evaluation-time",
        type=float,
        default=MAX_EVALUATION_TIME,
    )
    parser.add_argument(
        "--progress-window",
        type=float,
        default=PROGRESS_WINDOW,
    )
    parser.add_argument(
        "--minimum-baseline-speed",
        type=float,
        default=MINIMUM_BASELINE_SPEED,
    )
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=DEFAULT_OUTPUT_DIRECTORY,
    )

    arguments = parser.parse_args()
    if arguments.generations < 1:
        parser.error("--generations must be at least 1.")
    if arguments.population < 2:
        parser.error("--population must be at least 2.")
    if arguments.sigma <= 0.0:
        parser.error("--sigma must be positive.")
    if arguments.target_distance <= 0.0:
        parser.error("--target-distance must be positive.")
    if arguments.max_evaluation_time <= 0.0:
        parser.error("--max-evaluation-time must be positive.")
    if not 0.0 < arguments.progress_window <= arguments.max_evaluation_time:
        parser.error("--progress-window must be within the evaluation time.")
    if arguments.minimum_baseline_speed <= 0.0:
        parser.error("--minimum-baseline-speed must be positive.")
    return arguments


def main() -> None:
    """Validate generation zero, then run the small timing search."""

    arguments = parse_arguments()
    configure_evaluator()

    initial_path = arguments.initial_hybrid.resolve()
    phase_path = arguments.phase_gait.resolve()
    cpg_path = arguments.na_cpg.resolve()
    output_directory = arguments.output_directory.resolve()
    ensure_new_output_directory(output_directory)

    initial_payload = common.load_json(
        initial_path,
        "collision-free hybrid checkpoint",
    )
    controller_candidate = fixed_hybrid_candidate(initial_payload)
    baseline, phase_payload = hybrid.load_phase_gait(phase_path)
    cpg_parameters, cpg_seed, cpg_payload = hybrid.load_fixed_na_cpg(cpg_path)
    common.verify_sources(
        initial_payload,
        baseline,
        cpg_parameters,
        cpg_seed,
    )

    saved_dt = cpg_payload.get("cpg_dt")
    if saved_dt is not None:
        hybrid.na_cpg.CPG_DT = float(saved_dt)

    hybrid.mujoco.set_mjcb_control(None)
    model = hybrid.gait.create_model()
    initial_timing = baseline_timing_candidate()

    print(f"Loaded collision-free hybrid from: {initial_path}")
    print(f"Hybrid checkpoint generation: {initial_payload.get('generation', 'unknown')}")
    print(f"Phase gait generation: {phase_payload.get('generation', 'unknown')}")
    print(f"NA-CPG generation: {cpg_payload.get('generation', 'unknown')}")
    print(f"Timing parameters: {TIMING_PARAMETER_COUNT}")
    print(
        f"Race objective: {arguments.target_distance:.1f} m within "
        f"{arguments.max_evaluation_time:.1f} s"
    )
    print("This experiment is headless; no replay window will be opened.")

    print("\nEvaluating generation-zero timing baseline...")
    initial_evaluation = evaluate_timing(
        model,
        initial_timing,
        controller_candidate,
        baseline,
        cpg_parameters,
        cpg_seed,
        arguments.target_distance,
        arguments.max_evaluation_time,
        arguments.progress_window,
    )
    print_evaluation(
        "Generation-zero timing baseline",
        decode_timing(initial_timing),
        initial_evaluation,
    )

    baseline_speed = average_speed(initial_evaluation)
    if (
        initial_evaluation.fell
        or initial_evaluation.self_collision_fraction > 0.0
        or baseline_speed < arguments.minimum_baseline_speed
    ):
        raise SystemExit(
            "\nABORTED: generation zero did not reproduce the safe gait.\n"
            f"Required speed: {arguments.minimum_baseline_speed:.3f} m/s; "
            f"received: {baseline_speed:.3f} m/s.\n"
            "Do not continue until the input checkpoint paths are fixed."
        )

    print(
        "\nBaseline gate passed. Starting timing CMA-ES with "
        f"{arguments.population} candidates for "
        f"{arguments.generations} generations."
    )
    print(f"Results will be saved in: {output_directory}")

    run_evolution(
        model=model,
        controller_candidate=controller_candidate,
        initial_timing=initial_timing,
        initial_evaluation=initial_evaluation,
        baseline=baseline,
        cpg_parameters=cpg_parameters,
        cpg_seed=cpg_seed,
        source_hybrid=initial_path,
        phase_path=phase_path,
        cpg_path=cpg_path,
        hybrid_payload=initial_payload,
        generations=arguments.generations,
        population=arguments.population,
        sigma=arguments.sigma,
        seed=arguments.seed,
        target_distance=arguments.target_distance,
        max_evaluation_time=arguments.max_evaluation_time,
        progress_window=arguments.progress_window,
        output_directory=output_directory,
    )


if __name__ == "__main__":
    main()

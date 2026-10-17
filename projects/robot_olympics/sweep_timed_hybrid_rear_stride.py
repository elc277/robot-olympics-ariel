"""Headlessly sweep rear-leg stride around the final timed hybrid gait.

Frequency, front/middle strides, lift angles, timing, and NA-CPG residuals
remain fixed. Only rear-leg stride changes. The fastest strictly
collision-free candidate satisfying all direction and stall limits is saved.

Place this file beside the other Robot Olympics controller scripts.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

import evolve_hybrid_gait_timing as timed
import evolve_hybrid_tripod_cpg as hybrid
import sweep_hybrid_frequency as common
import sweep_timed_hybrid_front_stride as front_common


SCRIPT_DIRECTORY = Path(__file__).resolve().parent

DEFAULT_TIMED_CHECKPOINT = (
    SCRIPT_DIRECTORY
    / "timed_frequency_sweep_v1"
    / "best_timed_hybrid_cpg.json"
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
DEFAULT_OUTPUT_DIRECTORY = (
    SCRIPT_DIRECTORY / "timed_rear_stride_sweep_v1"
)

TARGET_DISTANCE = 3.0
MAX_EVALUATION_TIME = 30.0
PROGRESS_WINDOW = 5.0

# The current rear stride is already close to its geometric upper limit, so
# this sweep mostly investigates whether a shorter, easier-to-track stride is
# faster. Eleven samples include the exact multiplier 1.0.
DEFAULT_MINIMUM_MULTIPLIER = 0.60
DEFAULT_MAXIMUM_MULTIPLIER = 1.10
DEFAULT_SAMPLES = 11

FREQUENCY_SCALE_RANGE = (0.50, 3.50)
STRIDE_SCALE_RANGE = (0.50, 3.50)
LIFT_SCALE_RANGE = (0.80, 1.20)
RESIDUAL_GAIN_RANGE = (-1.0, 1.0)

DEFAULT_MAXIMUM_HEADING_DEGREES = 10.0
DEFAULT_MAXIMUM_SIDEWAYS_DISPLACEMENT = 0.15
DEFAULT_MAXIMUM_STALLED_FRACTION = 0.25
MAXIMUM_COLLISION_FRACTION = 0.0

MAXIMUM_ABSOLUTE_SWING_TARGET = math.pi / 2 - 1e-3


def configure_evaluator() -> None:
    """Configure the shared decoder exactly as for the parent checkpoint."""

    hybrid.FREQUENCY_SCALE_RANGE = FREQUENCY_SCALE_RANGE
    hybrid.STRIDE_SCALE_RANGE = STRIDE_SCALE_RANGE
    hybrid.LIFT_SCALE_RANGE = LIFT_SCALE_RANGE
    hybrid.RESIDUAL_GAIN_RANGE = RESIDUAL_GAIN_RANGE
    hybrid.YAW_WEIGHT = 0.60
    hybrid.MAX_ACCEPTABLE_COLLISION_FRACTION = 0.0


def candidate_for_multiplier(
    multiplier: float,
    fixed: dict[str, Any],
) -> np.ndarray:
    """Encode a candidate with only its rear stride changed."""

    rear_scale = fixed["rear_stride_scale"] * multiplier
    candidate = np.array(
        [
            common.normalize_checked(
                fixed["frequency_scale"],
                FREQUENCY_SCALE_RANGE,
                "frequency_scale",
            ),
            common.normalize_checked(
                fixed["front_stride_scale"],
                STRIDE_SCALE_RANGE,
                "front_stride_scale",
            ),
            common.normalize_checked(
                fixed["middle_stride_scale"],
                STRIDE_SCALE_RANGE,
                "middle_stride_scale",
            ),
            common.normalize_checked(
                rear_scale,
                STRIDE_SCALE_RANGE,
                "rear_stride_scale",
            ),
            common.normalize_checked(
                fixed["front_lift_scale"],
                LIFT_SCALE_RANGE,
                "front_lift_scale",
            ),
            common.normalize_checked(
                fixed["middle_lift_scale"],
                LIFT_SCALE_RANGE,
                "middle_lift_scale",
            ),
            common.normalize_checked(
                fixed["rear_lift_scale"],
                LIFT_SCALE_RANGE,
                "rear_lift_scale",
            ),
            *(
                common.normalize_checked(
                    gain,
                    RESIDUAL_GAIN_RANGE,
                    f"residual_gains[{index}]",
                )
                for index, gain in enumerate(fixed["residual_gains"])
            ),
        ],
        dtype=float,
    )

    if candidate.shape != (hybrid.PARAMETER_COUNT,):
        raise SystemExit(
            f"Expected {hybrid.PARAMETER_COUNT} controller parameters."
        )
    return candidate


def ensure_new_output_directory(path: Path) -> None:
    """Refuse to overwrite an earlier rear-stride experiment."""

    protected = (
        path / "rear_stride_sweep_results.json",
        path / "best_timed_hybrid_cpg.json",
    )
    if any(item.exists() for item in protected):
        raise SystemExit(
            "The output directory already contains rear-stride results:\n"
            f"  {path}\nChoose a new --output-directory."
        )
    path.mkdir(parents=True, exist_ok=True)


def parse_arguments() -> argparse.Namespace:
    """Parse rear-stride sweep options."""

    parser = argparse.ArgumentParser(
        description=(
            "Headlessly sweep only rear-leg stride around the final gait."
        )
    )
    parser.add_argument(
        "--timed-checkpoint",
        type=Path,
        default=DEFAULT_TIMED_CHECKPOINT,
        help="Final best_timed_hybrid_cpg.json checkpoint.",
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
        "--minimum-multiplier",
        type=float,
        default=DEFAULT_MINIMUM_MULTIPLIER,
    )
    parser.add_argument(
        "--maximum-multiplier",
        type=float,
        default=DEFAULT_MAXIMUM_MULTIPLIER,
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=DEFAULT_SAMPLES,
    )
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
        "--maximum-heading-degrees",
        type=float,
        default=DEFAULT_MAXIMUM_HEADING_DEGREES,
    )
    parser.add_argument(
        "--maximum-sideways-displacement",
        type=float,
        default=DEFAULT_MAXIMUM_SIDEWAYS_DISPLACEMENT,
    )
    parser.add_argument(
        "--maximum-stalled-fraction",
        type=float,
        default=DEFAULT_MAXIMUM_STALLED_FRACTION,
    )
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=DEFAULT_OUTPUT_DIRECTORY,
    )

    arguments = parser.parse_args()
    if arguments.samples < 2:
        parser.error("--samples must be at least 2.")
    if arguments.minimum_multiplier <= 0.0:
        parser.error("--minimum-multiplier must be positive.")
    if arguments.maximum_multiplier <= arguments.minimum_multiplier:
        parser.error(
            "--maximum-multiplier must exceed --minimum-multiplier."
        )
    if arguments.target_distance <= 0.0:
        parser.error("--target-distance must be positive.")
    if arguments.max_evaluation_time <= 0.0:
        parser.error("--max-evaluation-time must be positive.")
    if not 0.0 < arguments.progress_window <= arguments.max_evaluation_time:
        parser.error("--progress-window must be within the evaluation time.")
    if arguments.maximum_heading_degrees <= 0.0:
        parser.error("--maximum-heading-degrees must be positive.")
    if arguments.maximum_sideways_displacement <= 0.0:
        parser.error("--maximum-sideways-displacement must be positive.")
    if not 0.0 <= arguments.maximum_stalled_fraction <= 1.0:
        parser.error("--maximum-stalled-fraction must be between 0 and 1.")
    return arguments


def make_checkpoint_payload(
    parent_payload: dict[str, Any],
    parent_path: Path,
    phase_path: Path,
    cpg_path: Path,
    baseline: hybrid.gait.GaitParameters,
    cpg_parameters: np.ndarray,
    cpg_seed: int,
    timing_candidate: np.ndarray,
    controller_candidate: np.ndarray,
    evaluation: hybrid.HybridEvaluation,
    multiplier: float,
    original_rear_stride: float,
    results_path: Path,
    target_distance: float,
    max_evaluation_time: float,
    progress_window: float,
) -> dict[str, Any]:
    """Build a reproducible timed checkpoint for the sweep winner."""

    timing_parameters = timed.decode_timing(timing_candidate)
    hybrid_parameters = hybrid.decode_candidate(controller_candidate)
    phase_parameters = hybrid.scaled_phase_parameters(
        baseline,
        hybrid_parameters,
    )
    hybrid_values = asdict(hybrid_parameters)
    cycle_seconds = 1.0 / phase_parameters.frequency
    phase_seconds = {
        name: duration * cycle_seconds
        for name, duration in timing_parameters.phase_durations.items()
    }

    payload = dict(parent_payload)
    payload.update(
        {
            "controller_type": (
                "TimedHybridTripodNaCPGRearStrideSweepWinner"
            ),
            "generation": 0,
            "parent_timed_checkpoint": str(parent_path),
            "source_phase_gait": str(phase_path),
            "source_na_cpg": str(cpg_path),
            "target_distance": target_distance,
            "max_evaluation_time": max_evaluation_time,
            "progress_window": progress_window,
            "original_rear_stride_radians": original_rear_stride,
            "selected_rear_stride_multiplier": multiplier,
            "selected_rear_stride_radians": (
                original_rear_stride * multiplier
            ),
            "selection_rule": (
                "highest average forward speed among strictly "
                "collision-free safe candidates"
            ),
            "rear_stride_sweep_results": str(results_path),
            "normalized_timing_candidate": [
                float(value) for value in timing_candidate
            ],
            "timing_parameters": asdict(timing_parameters),
            "phase_durations_fraction": (
                timing_parameters.phase_durations
            ),
            "phase_durations_seconds": phase_seconds,
            "fixed_hybrid_parameters": hybrid_values,
            "hybrid_parameters": hybrid_values,
            "scaled_phase_parameters": asdict(phase_parameters),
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
                "hard_collision_limit": 0.0,
            },
            "evaluation": asdict(evaluation),
            "average_forward_speed": hybrid.average_speed(evaluation),
            "heading_change_degrees": math.degrees(
                evaluation.heading_change_radians
            ),
            "maximum_tilt_degrees": math.degrees(
                evaluation.maximum_tilt_radians
            ),
            "optimization_stage": "timed_rear_stride_sweep",
        }
    )
    return payload


def main() -> None:
    """Evaluate the rear-stride grid and save the fastest safe result."""

    arguments = parse_arguments()
    configure_evaluator()

    timed_path = arguments.timed_checkpoint.resolve()
    phase_path = arguments.phase_gait.resolve()
    cpg_path = arguments.na_cpg.resolve()
    output_directory = arguments.output_directory.resolve()
    ensure_new_output_directory(output_directory)

    parent_payload = front_common.load_json(
        timed_path,
        "timed hybrid checkpoint",
    )
    fixed = front_common.fixed_hybrid_values(parent_payload)
    timing_candidate = front_common.timing_candidate_from_checkpoint(
        parent_payload
    )
    timing_parameters = timed.decode_timing(timing_candidate)

    baseline, phase_payload = hybrid.load_phase_gait(phase_path)
    cpg_parameters, cpg_seed, cpg_payload = hybrid.load_fixed_na_cpg(
        cpg_path
    )
    front_common.verify_checkpoint_sources(
        parent_payload,
        baseline,
        cpg_parameters,
        cpg_seed,
    )

    saved_dt = cpg_payload.get("cpg_dt")
    if saved_dt is not None:
        hybrid.na_cpg.CPG_DT = float(saved_dt)

    current_rear_stride = (
        baseline.rear_stride * fixed["rear_stride_scale"]
    )
    maximum_safe_stride = (
        MAXIMUM_ABSOLUTE_SWING_TARGET
        - abs(baseline.rear_base_angle)
    )
    maximum_hinge_multiplier = (
        maximum_safe_stride / current_rear_stride
    )
    maximum_encoding_multiplier = (
        STRIDE_SCALE_RANGE[1] / fixed["rear_stride_scale"]
    )
    minimum_encoding_multiplier = (
        STRIDE_SCALE_RANGE[0] / fixed["rear_stride_scale"]
    )
    allowed_maximum = min(
        maximum_hinge_multiplier,
        maximum_encoding_multiplier,
    )

    if arguments.minimum_multiplier < minimum_encoding_multiplier - 1e-12:
        raise SystemExit(
            f"The requested minimum multiplier "
            f"{arguments.minimum_multiplier:.3f} is below the encoding "
            f"limit of {minimum_encoding_multiplier:.3f}."
        )
    if arguments.maximum_multiplier > allowed_maximum + 1e-12:
        raise SystemExit(
            f"The requested maximum multiplier "
            f"{arguments.maximum_multiplier:.3f} would exceed the rear "
            "swing-hinge or encoding limit.\n"
            f"Maximum permitted value: {allowed_maximum:.3f}."
        )

    multipliers = np.linspace(
        arguments.minimum_multiplier,
        arguments.maximum_multiplier,
        arguments.samples,
    )
    maximum_heading_radians = math.radians(
        arguments.maximum_heading_degrees
    )

    hybrid.mujoco.set_mjcb_control(None)
    model = hybrid.gait.create_model()

    print(f"Loaded timed checkpoint from: {timed_path}")
    print(
        "Timed checkpoint generation: "
        f"{parent_payload.get('generation', 'unknown')}"
    )
    print(
        "Phase gait generation: "
        f"{phase_payload.get('generation', 'unknown')}"
    )
    print(
        "NA-CPG generation: "
        f"{cpg_payload.get('generation', 'unknown')}"
    )
    print(
        "Fixed gait frequency: "
        f"{baseline.frequency * fixed['frequency_scale']:.6f} Hz"
    )
    print(f"Current rear stride: {current_rear_stride:.6f} rad")
    print(f"Fixed timing boundaries: {asdict(timing_parameters)}")
    print(
        f"Testing {len(multipliers)} rear-stride multipliers from "
        f"{multipliers[0]:.3f} to {multipliers[-1]:.3f}."
    )
    print("Winner must have zero measured self-collision.")
    print("This test is headless; no replay window will be opened.\n")

    records: list[dict[str, Any]] = []
    best_candidate: np.ndarray | None = None
    best_evaluation: hybrid.HybridEvaluation | None = None
    best_multiplier: float | None = None

    for index, multiplier in enumerate(multipliers, start=1):
        multiplier = float(multiplier)
        controller_candidate = candidate_for_multiplier(
            multiplier,
            fixed,
        )
        evaluation = timed.evaluate_timing(
            model,
            timing_candidate,
            controller_candidate,
            baseline,
            cpg_parameters,
            cpg_seed,
            arguments.target_distance,
            arguments.max_evaluation_time,
            arguments.progress_window,
        )
        speed = hybrid.average_speed(evaluation)
        safe = front_common.is_safe(
            evaluation,
            maximum_heading_radians,
            arguments.maximum_sideways_displacement,
            arguments.maximum_stalled_fraction,
        )
        actual_rear_stride = current_rear_stride * multiplier

        print(
            f"Stride {index:02d}/{len(multipliers):02d} | "
            f"multiplier {multiplier:.3f} | "
            f"rear {actual_rear_stride:.3f} rad | "
            f"forward {evaluation.forward_displacement:+.3f} m | "
            f"speed {speed:+.3f} m/s | "
            f"sideways {evaluation.sideways_displacement:+.3f} m | "
            "heading "
            f"{math.degrees(evaluation.heading_change_radians):+.1f} deg | "
            f"collision {evaluation.self_collision_fraction:.3f} | "
            f"stall {evaluation.stalled_window_fraction:.2f} | "
            f"target {evaluation.reached_target} | "
            f"fell {evaluation.fell} | "
            f"safe {safe}"
        )

        records.append(
            {
                "index": index,
                "rear_stride_multiplier": multiplier,
                "actual_rear_stride_radians": actual_rear_stride,
                "safe": safe,
                "average_forward_speed": speed,
                "heading_change_degrees": math.degrees(
                    evaluation.heading_change_radians
                ),
                "maximum_tilt_degrees": math.degrees(
                    evaluation.maximum_tilt_radians
                ),
                "evaluation": asdict(evaluation),
            }
        )

        if safe and (
            best_evaluation is None
            or speed > hybrid.average_speed(best_evaluation)
        ):
            best_candidate = controller_candidate.copy()
            best_evaluation = evaluation
            best_multiplier = multiplier

    results_payload = {
        "controller_type": "TimedHybridRearStrideSweep",
        "source_timed_checkpoint": str(timed_path),
        "source_phase_gait": str(phase_path),
        "source_na_cpg": str(cpg_path),
        "target_distance": arguments.target_distance,
        "max_evaluation_time": arguments.max_evaluation_time,
        "multiplier_range": [
            arguments.minimum_multiplier,
            arguments.maximum_multiplier,
        ],
        "samples": len(multipliers),
        "fixed_frequency_hz": (
            baseline.frequency * fixed["frequency_scale"]
        ),
        "fixed_timing_parameters": asdict(timing_parameters),
        "original_rear_stride_radians": current_rear_stride,
        "maximum_permitted_multiplier": allowed_maximum,
        "safety_limits": {
            "maximum_heading_degrees": (
                arguments.maximum_heading_degrees
            ),
            "maximum_sideways_displacement": (
                arguments.maximum_sideways_displacement
            ),
            "maximum_collision_fraction": MAXIMUM_COLLISION_FRACTION,
            "maximum_stalled_fraction": (
                arguments.maximum_stalled_fraction
            ),
        },
        "best_safe_multiplier": best_multiplier,
        "records": records,
    }
    results_path = output_directory / "rear_stride_sweep_results.json"
    results_path.write_text(
        json.dumps(results_payload, indent=2),
        encoding="utf-8",
    )

    if (
        best_candidate is None
        or best_evaluation is None
        or best_multiplier is None
    ):
        raise SystemExit(
            "\nNo rear stride passed every safety limit. Full results were "
            f"saved to:\n  {results_path}"
        )

    winner_payload = make_checkpoint_payload(
        parent_payload,
        timed_path,
        phase_path,
        cpg_path,
        baseline,
        cpg_parameters,
        cpg_seed,
        timing_candidate,
        best_candidate,
        best_evaluation,
        best_multiplier,
        current_rear_stride,
        results_path,
        arguments.target_distance,
        arguments.max_evaluation_time,
        arguments.progress_window,
    )
    checkpoint_path = output_directory / "best_timed_hybrid_cpg.json"
    checkpoint_path.write_text(
        json.dumps(winner_payload, indent=2),
        encoding="utf-8",
    )

    print("\nRear-stride sweep finished.")
    print(f"Fastest safe multiplier: {best_multiplier:.3f}")
    print(
        "Fastest safe rear stride: "
        f"{current_rear_stride * best_multiplier:.3f} rad"
    )
    print(
        "Fastest safe speed: "
        f"{hybrid.average_speed(best_evaluation):.3f} m/s"
    )
    if best_evaluation.reached_target:
        print(
            "Target completion time: "
            f"{best_evaluation.completion_time:.3f} s"
        )
    elif hybrid.average_speed(best_evaluation) > 0.0:
        print(
            "Estimated target time: "
            f"{arguments.target_distance / hybrid.average_speed(best_evaluation):.1f} s"
        )
    print(f"Saved all sweep results to: {results_path}")
    print(f"Saved fastest safe checkpoint to: {checkpoint_path}")


if __name__ == "__main__":
    main()

"""Headlessly sweep the middle-leg stride of a hybrid tripod controller.

The evolved frequency, front/rear strides, lift angles, and NA-CPG residuals
remain fixed. Only the middle-leg stride is multiplied. The script records
every evaluation and saves the fastest candidate that passes safety limits.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

import evolve_hybrid_tripod_cpg as hybrid
import sweep_hybrid_frequency as common


SCRIPT_DIRECTORY = Path(__file__).resolve().parent

DEFAULT_INITIAL_HYBRID = (
    SCRIPT_DIRECTORY
    / "hybrid_cpg_speed_stage2_results"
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
DEFAULT_OUTPUT_DIRECTORY = SCRIPT_DIRECTORY / "hybrid_middle_stride_sweep"

TARGET_DISTANCE = 3.0
MAX_EVALUATION_TIME = 30.0
PROGRESS_WINDOW = 5.0

DEFAULT_MINIMUM_MULTIPLIER = 1.0
DEFAULT_MAXIMUM_MULTIPLIER = 1.5
DEFAULT_SAMPLES = 11

# These bounds encode the physical values for the shared evaluator.
FREQUENCY_SCALE_RANGE = (0.50, 3.50)
STRIDE_SCALE_RANGE = (0.70, 1.80)
LIFT_SCALE_RANGE = (0.80, 1.20)
RESIDUAL_GAIN_RANGE = (-1.0, 1.0)

YAW_WEIGHT = 0.60

DEFAULT_MAXIMUM_HEADING_DEGREES = 10.0
DEFAULT_MAXIMUM_SIDEWAYS_DISPLACEMENT = 0.15
DEFAULT_MAXIMUM_COLLISION_FRACTION = 0.10
DEFAULT_MAXIMUM_STALLED_FRACTION = 0.25

# Leave a tiny margin below the hinge command limit.
MAXIMUM_ABSOLUTE_SWING_TARGET = math.pi / 2 - 1e-3


def configure_evaluator() -> None:
    """Configure the shared evaluator for the wider stride range."""

    hybrid.FREQUENCY_SCALE_RANGE = FREQUENCY_SCALE_RANGE
    hybrid.STRIDE_SCALE_RANGE = STRIDE_SCALE_RANGE
    hybrid.LIFT_SCALE_RANGE = LIFT_SCALE_RANGE
    hybrid.RESIDUAL_GAIN_RANGE = RESIDUAL_GAIN_RANGE
    hybrid.YAW_WEIGHT = YAW_WEIGHT


def candidate_for_multiplier(
    multiplier: float,
    fixed: dict[str, Any],
) -> np.ndarray:
    """Create a candidate with only its middle stride multiplied."""

    middle_scale = fixed["middle_stride_scale"] * multiplier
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
                middle_scale,
                STRIDE_SCALE_RANGE,
                "middle_stride_scale",
            ),
            common.normalize_checked(
                fixed["rear_stride_scale"],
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
    """Refuse to overwrite a previous stride sweep."""

    protected = (
        path / "middle_stride_sweep_results.json",
        path / "best_hybrid_cpg.json",
    )
    if any(item.exists() for item in protected):
        raise SystemExit(
            "The output directory already contains stride-sweep results:\n"
            f"  {path}\nChoose a new --output-directory."
        )
    path.mkdir(parents=True, exist_ok=True)


def parse_arguments() -> argparse.Namespace:
    """Parse middle-stride sweep options."""

    parser = argparse.ArgumentParser(
        description=(
            "Headlessly sweep only the middle-leg stride of a hybrid gait."
        )
    )
    parser.add_argument(
        "--initial-hybrid",
        type=Path,
        default=DEFAULT_INITIAL_HYBRID,
        help="Stage-two best_hybrid_cpg.json.",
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
        "--maximum-collision-fraction",
        type=float,
        default=DEFAULT_MAXIMUM_COLLISION_FRACTION,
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
    if not 0.0 <= arguments.maximum_collision_fraction <= 1.0:
        parser.error("--maximum-collision-fraction must be between 0 and 1.")
    if not 0.0 <= arguments.maximum_stalled_fraction <= 1.0:
        parser.error("--maximum-stalled-fraction must be between 0 and 1.")
    return arguments


def main() -> None:
    """Evaluate the stride grid and save the fastest safe candidate."""

    arguments = parse_arguments()
    configure_evaluator()

    initial_path = arguments.initial_hybrid.resolve()
    phase_path = arguments.phase_gait.resolve()
    cpg_path = arguments.na_cpg.resolve()
    output_directory = arguments.output_directory.resolve()
    ensure_new_output_directory(output_directory)

    initial_payload = common.load_json(
        initial_path,
        "initial hybrid checkpoint",
    )
    fixed = common.fixed_parameter_values(initial_payload)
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

    current_middle_stride = (
        baseline.middle_stride * fixed["middle_stride_scale"]
    )
    maximum_safe_multiplier = (
        MAXIMUM_ABSOLUTE_SWING_TARGET / current_middle_stride
    )
    maximum_encodable_multiplier = (
        STRIDE_SCALE_RANGE[1] / fixed["middle_stride_scale"]
    )
    allowed_maximum = min(
        maximum_safe_multiplier,
        maximum_encodable_multiplier,
    )

    if arguments.maximum_multiplier > allowed_maximum + 1e-12:
        raise SystemExit(
            f"The requested maximum multiplier "
            f"{arguments.maximum_multiplier:.3f} would exceed the middle "
            "hinge or encoding limit.\n"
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

    print(f"Loaded hybrid checkpoint from: {initial_path}")
    print(f"Checkpoint generation: {initial_payload.get('generation', 'unknown')}")
    print(f"Phase gait generation: {phase_payload.get('generation', 'unknown')}")
    print(f"NA-CPG generation: {cpg_payload.get('generation', 'unknown')}")
    print(f"Fixed gait frequency: {baseline.frequency * fixed['frequency_scale']:.6f} Hz")
    print(f"Current middle stride: {current_middle_stride:.6f} rad")
    print(
        f"Testing {arguments.samples} middle-stride multipliers from "
        f"{arguments.minimum_multiplier:.3f} to "
        f"{arguments.maximum_multiplier:.3f}."
    )
    print("This test is headless; no replay window will be opened.\n")

    records: list[dict[str, Any]] = []
    best_candidate: np.ndarray | None = None
    best_evaluation: hybrid.HybridEvaluation | None = None
    best_multiplier: float | None = None

    for index, multiplier in enumerate(multipliers, start=1):
        candidate = candidate_for_multiplier(float(multiplier), fixed)
        evaluation = hybrid.evaluate_candidate(
            model,
            candidate,
            baseline,
            cpg_parameters,
            cpg_seed,
            arguments.target_distance,
            arguments.max_evaluation_time,
            arguments.progress_window,
        )
        speed = hybrid.average_speed(evaluation)
        safe = common.is_safe(
            evaluation,
            maximum_heading_radians,
            arguments.maximum_sideways_displacement,
            arguments.maximum_collision_fraction,
            arguments.maximum_stalled_fraction,
        )
        actual_middle_stride = current_middle_stride * multiplier

        print(
            f"Stride {index:02d}/{len(multipliers):02d} | "
            f"multiplier {multiplier:.3f} | "
            f"middle {actual_middle_stride:.3f} rad | "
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
                "middle_stride_multiplier": float(multiplier),
                "actual_middle_stride_radians": float(actual_middle_stride),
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
            best_candidate = candidate.copy()
            best_evaluation = evaluation
            best_multiplier = float(multiplier)

    results_payload = {
        "controller_type": "HybridTripodNaCPGMiddleStrideSweep",
        "source_hybrid": str(initial_path),
        "source_phase_gait": str(phase_path),
        "source_na_cpg": str(cpg_path),
        "target_distance": arguments.target_distance,
        "max_evaluation_time": arguments.max_evaluation_time,
        "multiplier_range": [
            float(arguments.minimum_multiplier),
            float(arguments.maximum_multiplier),
        ],
        "samples": arguments.samples,
        "fixed_frequency_hz": (
            baseline.frequency * fixed["frequency_scale"]
        ),
        "original_middle_stride_radians": current_middle_stride,
        "safety_limits": {
            "maximum_heading_degrees": arguments.maximum_heading_degrees,
            "maximum_sideways_displacement": (
                arguments.maximum_sideways_displacement
            ),
            "maximum_collision_fraction": (
                arguments.maximum_collision_fraction
            ),
            "maximum_stalled_fraction": arguments.maximum_stalled_fraction,
        },
        "best_safe_multiplier": best_multiplier,
        "records": records,
    }
    results_path = output_directory / "middle_stride_sweep_results.json"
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
            "\nNo middle stride passed the safety limits. Full results were "
            f"saved to:\n  {results_path}"
        )

    hybrid.save_best(
        output_directory=output_directory,
        generation=0,
        candidate=best_candidate,
        evaluation=best_evaluation,
        baseline=baseline,
        phase_path=phase_path,
        cpg_path=cpg_path,
        cpg_seed=cpg_seed,
        cpg_parameters=cpg_parameters,
        target_distance=arguments.target_distance,
        max_evaluation_time=arguments.max_evaluation_time,
        progress_window=arguments.progress_window,
    )

    checkpoint_path = output_directory / "best_hybrid_cpg.json"
    checkpoint = common.load_json(
        checkpoint_path,
        "saved stride-sweep checkpoint",
    )
    checkpoint.update(
        {
            "controller_type": (
                "HybridTripodNaCPGMiddleStrideSweepWinner"
            ),
            "source_hybrid": str(initial_path),
            "selected_middle_stride_multiplier": best_multiplier,
            "selection_rule": "highest safe average forward speed",
            "stride_sweep_results": str(results_path),
        }
    )
    checkpoint_path.write_text(
        json.dumps(checkpoint, indent=2),
        encoding="utf-8",
    )

    print("\nMiddle-stride sweep finished.")
    print(f"Fastest safe multiplier: {best_multiplier:.3f}")
    print(
        "Fastest safe middle stride: "
        f"{current_middle_stride * best_multiplier:.3f} rad"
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

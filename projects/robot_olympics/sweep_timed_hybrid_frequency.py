"""Headlessly sweep frequency around the final timed hybrid controller.

The front/middle/rear strides, lift angles, phase timing, and fixed NA-CPG
residual controller remain unchanged. Only gait frequency changes. The exact
checkpoint frequency is always evaluated, and the fastest strictly
collision-free candidate satisfying the directional and stall limits is saved.

Place this file beside the other Robot Olympics scripts, including:

* evolve_hybrid_gait_timing.py
* evolve_hybrid_tripod_cpg.py
* sweep_hybrid_frequency.py
* sweep_timed_hybrid_front_stride.py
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
    / "timed_front_stride_sweep_v1"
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
    SCRIPT_DIRECTORY / "timed_frequency_sweep_v1"
)

TARGET_DISTANCE = 3.0
MAX_EVALUATION_TIME = 30.0
PROGRESS_WINDOW = 5.0

# When explicit endpoints are omitted, search locally around the checkpoint.
DEFAULT_FREQUENCY_FRACTION = 0.20
DEFAULT_SAMPLES = 9

# These must match the ranges used by the timed front-stride checkpoint.
FREQUENCY_SCALE_RANGE = (0.50, 3.50)
STRIDE_SCALE_RANGE = (0.50, 3.50)
LIFT_SCALE_RANGE = (0.80, 1.20)
RESIDUAL_GAIN_RANGE = (-1.0, 1.0)

DEFAULT_MAXIMUM_HEADING_DEGREES = 10.0
DEFAULT_MAXIMUM_SIDEWAYS_DISPLACEMENT = 0.15
DEFAULT_MAXIMUM_STALLED_FRACTION = 0.25
MAXIMUM_COLLISION_FRACTION = 0.0


def configure_evaluator() -> None:
    """Configure the shared decoder exactly as in the parent checkpoint."""

    hybrid.FREQUENCY_SCALE_RANGE = FREQUENCY_SCALE_RANGE
    hybrid.STRIDE_SCALE_RANGE = STRIDE_SCALE_RANGE
    hybrid.LIFT_SCALE_RANGE = LIFT_SCALE_RANGE
    hybrid.RESIDUAL_GAIN_RANGE = RESIDUAL_GAIN_RANGE
    hybrid.YAW_WEIGHT = 0.60
    hybrid.MAX_ACCEPTABLE_COLLISION_FRACTION = 0.0


def candidate_for_frequency(
    actual_frequency: float,
    baseline_frequency: float,
    fixed: dict[str, Any],
) -> np.ndarray:
    """Encode a controller with only its actual frequency changed."""

    frequency_scale = actual_frequency / baseline_frequency
    candidate = np.array(
        [
            common.normalize_checked(
                frequency_scale,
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


def frequency_grid(
    minimum: float,
    maximum: float,
    samples: int,
    checkpoint_frequency: float,
) -> np.ndarray:
    """Build a sorted grid that includes the exact checkpoint frequency."""

    frequencies = np.linspace(minimum, maximum, samples)
    if minimum <= checkpoint_frequency <= maximum:
        nearest = int(np.argmin(np.abs(frequencies - checkpoint_frequency)))
        frequencies[nearest] = checkpoint_frequency
        frequencies.sort()
    return frequencies


def ensure_new_output_directory(path: Path) -> None:
    """Refuse to overwrite an earlier timed-frequency experiment."""

    protected = (
        path / "timed_frequency_sweep_results.json",
        path / "best_timed_hybrid_cpg.json",
    )
    if any(item.exists() for item in protected):
        raise SystemExit(
            "The output directory already contains frequency-sweep results:\n"
            f"  {path}\nChoose a new --output-directory."
        )
    path.mkdir(parents=True, exist_ok=True)


def parse_arguments() -> argparse.Namespace:
    """Parse timed-frequency sweep options."""

    parser = argparse.ArgumentParser(
        description=(
            "Headlessly sweep frequency around the final timed hybrid gait."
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
        "--minimum-frequency",
        type=float,
        default=None,
        help=(
            "Lowest frequency in Hz. Default: 20%% below the checkpoint."
        ),
    )
    parser.add_argument(
        "--maximum-frequency",
        type=float,
        default=None,
        help=(
            "Highest frequency in Hz. Default: 20%% above the checkpoint."
        ),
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
    if arguments.samples < 3:
        parser.error("--samples must be at least 3.")
    if (
        arguments.minimum_frequency is not None
        and arguments.minimum_frequency <= 0.0
    ):
        parser.error("--minimum-frequency must be positive.")
    if (
        arguments.maximum_frequency is not None
        and arguments.maximum_frequency <= 0.0
    ):
        parser.error("--maximum-frequency must be positive.")
    if (
        arguments.minimum_frequency is not None
        and arguments.maximum_frequency is not None
        and arguments.maximum_frequency <= arguments.minimum_frequency
    ):
        parser.error(
            "--maximum-frequency must exceed --minimum-frequency."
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


def checkpoint_payload(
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
    selected_frequency: float,
    original_frequency: float,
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

    # Preserve the complete provenance of the parent checkpoint, then replace
    # every field affected by the frequency choice and new evaluation.
    payload = dict(parent_payload)
    payload.update(
        {
            "controller_type": (
                "TimedHybridTripodNaCPGFrequencySweepWinner"
            ),
            "generation": 0,
            "parent_timed_checkpoint": str(parent_path),
            "source_phase_gait": str(phase_path),
            "source_na_cpg": str(cpg_path),
            "target_distance": target_distance,
            "max_evaluation_time": max_evaluation_time,
            "progress_window": progress_window,
            "original_frequency_hz": original_frequency,
            "selected_frequency_hz": selected_frequency,
            "selected_frequency_multiplier": (
                selected_frequency / original_frequency
            ),
            "selection_rule": (
                "highest average forward speed among strictly "
                "collision-free safe candidates"
            ),
            "timed_frequency_sweep_results": str(results_path),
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
            "optimization_stage": "timed_frequency_sweep",
        }
    )
    return payload


def main() -> None:
    """Evaluate the local frequency grid and save the fastest safe result."""

    arguments = parse_arguments()
    configure_evaluator()

    timed_path = arguments.timed_checkpoint.resolve()
    phase_path = arguments.phase_gait.resolve()
    cpg_path = arguments.na_cpg.resolve()
    output_directory = arguments.output_directory.resolve()
    ensure_new_output_directory(output_directory)

    timed_payload = front_common.load_json(
        timed_path,
        "timed hybrid checkpoint",
    )
    fixed = front_common.fixed_hybrid_values(timed_payload)
    timing_candidate = front_common.timing_candidate_from_checkpoint(
        timed_payload
    )
    timing_parameters = timed.decode_timing(timing_candidate)

    baseline, phase_payload = hybrid.load_phase_gait(phase_path)
    cpg_parameters, cpg_seed, cpg_payload = hybrid.load_fixed_na_cpg(
        cpg_path
    )
    front_common.verify_checkpoint_sources(
        timed_payload,
        baseline,
        cpg_parameters,
        cpg_seed,
    )

    saved_dt = cpg_payload.get("cpg_dt")
    if saved_dt is not None:
        hybrid.na_cpg.CPG_DT = float(saved_dt)

    checkpoint_frequency = (
        baseline.frequency * fixed["frequency_scale"]
    )
    minimum_frequency = arguments.minimum_frequency
    maximum_frequency = arguments.maximum_frequency
    if minimum_frequency is None:
        minimum_frequency = checkpoint_frequency * (
            1.0 - DEFAULT_FREQUENCY_FRACTION
        )
    if maximum_frequency is None:
        maximum_frequency = checkpoint_frequency * (
            1.0 + DEFAULT_FREQUENCY_FRACTION
        )
    if maximum_frequency <= minimum_frequency:
        raise SystemExit(
            "The resolved maximum frequency must exceed the minimum."
        )

    minimum_encodable = baseline.frequency * FREQUENCY_SCALE_RANGE[0]
    maximum_encodable = baseline.frequency * FREQUENCY_SCALE_RANGE[1]
    if (
        minimum_frequency < minimum_encodable - 1e-12
        or maximum_frequency > maximum_encodable + 1e-12
    ):
        raise SystemExit(
            "The requested frequency range exceeds the controller encoding "
            "range.\n"
            f"Allowed actual range: {minimum_encodable:.6f} to "
            f"{maximum_encodable:.6f} Hz."
        )

    frequencies = frequency_grid(
        minimum_frequency,
        maximum_frequency,
        arguments.samples,
        checkpoint_frequency,
    )
    maximum_heading_radians = math.radians(
        arguments.maximum_heading_degrees
    )

    hybrid.mujoco.set_mjcb_control(None)
    model = hybrid.gait.create_model()

    print(f"Loaded timed checkpoint from: {timed_path}")
    print(
        "Timed checkpoint generation: "
        f"{timed_payload.get('generation', 'unknown')}"
    )
    print(
        "Phase gait generation: "
        f"{phase_payload.get('generation', 'unknown')}"
    )
    print(
        "NA-CPG generation: "
        f"{cpg_payload.get('generation', 'unknown')}"
    )
    print(f"Current gait frequency: {checkpoint_frequency:.6f} Hz")
    print(f"Fixed timing boundaries: {asdict(timing_parameters)}")
    print(
        f"Testing {len(frequencies)} frequencies from "
        f"{frequencies[0]:.6f} to {frequencies[-1]:.6f} Hz."
    )
    print("The exact checkpoint frequency is included.")
    print("Winner must have zero measured self-collision.")
    print("This test is headless; no replay window will be opened.\n")

    records: list[dict[str, Any]] = []
    best_candidate: np.ndarray | None = None
    best_evaluation: hybrid.HybridEvaluation | None = None
    best_frequency: float | None = None

    for index, frequency in enumerate(frequencies, start=1):
        frequency = float(frequency)
        controller_candidate = candidate_for_frequency(
            frequency,
            baseline.frequency,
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

        print(
            f"Frequency {index:02d}/{len(frequencies):02d} | "
            f"{frequency:.6f} Hz | "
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
                "frequency_hz": frequency,
                "frequency_multiplier": (
                    frequency / checkpoint_frequency
                ),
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
            best_frequency = frequency

    results_payload = {
        "controller_type": "TimedHybridFrequencySweep",
        "source_timed_checkpoint": str(timed_path),
        "source_phase_gait": str(phase_path),
        "source_na_cpg": str(cpg_path),
        "target_distance": arguments.target_distance,
        "max_evaluation_time": arguments.max_evaluation_time,
        "checkpoint_frequency_hz": checkpoint_frequency,
        "frequency_range_hz": [
            float(frequencies[0]),
            float(frequencies[-1]),
        ],
        "samples": len(frequencies),
        "fixed_timing_parameters": asdict(timing_parameters),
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
        "best_safe_frequency_hz": best_frequency,
        "records": records,
    }
    results_path = (
        output_directory / "timed_frequency_sweep_results.json"
    )
    results_path.write_text(
        json.dumps(results_payload, indent=2),
        encoding="utf-8",
    )

    if (
        best_candidate is None
        or best_evaluation is None
        or best_frequency is None
    ):
        raise SystemExit(
            "\nNo frequency passed every safety limit. Full results were "
            f"saved to:\n  {results_path}"
        )

    winner_payload = checkpoint_payload(
        timed_payload,
        timed_path,
        phase_path,
        cpg_path,
        baseline,
        cpg_parameters,
        cpg_seed,
        timing_candidate,
        best_candidate,
        best_evaluation,
        best_frequency,
        checkpoint_frequency,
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

    print("\nTimed-frequency sweep finished.")
    print(f"Fastest safe frequency: {best_frequency:.6f} Hz")
    print(
        "Frequency multiplier: "
        f"{best_frequency / checkpoint_frequency:.3f}"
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

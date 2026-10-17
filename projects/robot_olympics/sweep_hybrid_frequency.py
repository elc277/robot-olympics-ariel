"""Headlessly sweep the gait frequency of a validated hybrid controller.

All stride, lift, and NA-CPG residual parameters remain fixed.  Only the
phase-gait frequency changes.  The script records every evaluation and saves
the fastest candidate that passes the configured safety limits.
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
DEFAULT_OUTPUT_DIRECTORY = SCRIPT_DIRECTORY / "hybrid_frequency_sweep"

TARGET_DISTANCE = 3.0
MAX_EVALUATION_TIME = 30.0
PROGRESS_WINDOW = 5.0

DEFAULT_MAXIMUM_FREQUENCY = 0.90
DEFAULT_SAMPLES = 11

# These ranges only encode physical parameters for the shared evaluator.
# The command-line frequency endpoints determine the actual values tested.
FREQUENCY_SCALE_RANGE = (0.50, 3.50)
STRIDE_SCALE_RANGE = (0.80, 1.20)
LIFT_SCALE_RANGE = (0.80, 1.20)
RESIDUAL_GAIN_RANGE = (-1.0, 1.0)

# Match the stage-two fitness function.
YAW_WEIGHT = 0.60

# A result must satisfy all three conditions before it can be selected.
DEFAULT_MAXIMUM_HEADING_DEGREES = 10.0
DEFAULT_MAXIMUM_SIDEWAYS_DISPLACEMENT = 0.15
DEFAULT_MAXIMUM_COLLISION_FRACTION = 0.10
DEFAULT_MAXIMUM_STALLED_FRACTION = 0.25


def load_json(path: Path, description: str) -> dict[str, Any]:
    """Load a required JSON object."""

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise SystemExit(f"Could not find {description}:\n  {path}") from error
    except json.JSONDecodeError as error:
        raise SystemExit(
            f"The {description} contains invalid JSON: {error}"
        ) from error

    if not isinstance(payload, dict):
        raise SystemExit(f"The {description} must contain a JSON object.")
    return payload


def configure_evaluator() -> None:
    """Configure the shared hybrid evaluator for the wider sweep."""

    hybrid.FREQUENCY_SCALE_RANGE = FREQUENCY_SCALE_RANGE
    hybrid.STRIDE_SCALE_RANGE = STRIDE_SCALE_RANGE
    hybrid.LIFT_SCALE_RANGE = LIFT_SCALE_RANGE
    hybrid.RESIDUAL_GAIN_RANGE = RESIDUAL_GAIN_RANGE
    hybrid.YAW_WEIGHT = YAW_WEIGHT


def normalize_checked(
    value: float,
    limits: tuple[float, float],
    name: str,
) -> float:
    """Normalize a finite physical value and reject incompatible files."""

    lower, upper = limits
    if not math.isfinite(value) or not lower <= value <= upper:
        raise SystemExit(
            f"Parameter {name}={value!r} is outside [{lower}, {upper}]."
        )
    return hybrid.normalize(value, limits)


def fixed_parameter_values(payload: dict[str, Any]) -> dict[str, Any]:
    """Read the non-frequency values from the evolved hybrid checkpoint."""

    values = payload.get("hybrid_parameters")
    if not isinstance(values, dict):
        raise SystemExit(
            "The initial checkpoint has no hybrid_parameters object."
        )

    try:
        result = {
            "frequency_scale": float(values["frequency_scale"]),
            "front_stride_scale": float(values["front_stride_scale"]),
            "middle_stride_scale": float(values["middle_stride_scale"]),
            "rear_stride_scale": float(values["rear_stride_scale"]),
            "front_lift_scale": float(values["front_lift_scale"]),
            "middle_lift_scale": float(values["middle_lift_scale"]),
            "rear_lift_scale": float(values["rear_lift_scale"]),
            "residual_gains": tuple(
                float(value) for value in values["residual_gains"]
            ),
        }
    except (KeyError, TypeError, ValueError) as error:
        raise SystemExit(
            f"Invalid hybrid_parameters in the initial checkpoint: {error}"
        ) from error

    if len(result["residual_gains"]) != 12:
        raise SystemExit("The initial checkpoint must contain 12 residual gains.")
    return result


def candidate_for_frequency(
    actual_frequency: float,
    baseline_frequency: float,
    fixed: dict[str, Any],
) -> np.ndarray:
    """Create one normalized candidate with only its frequency changed."""

    frequency_scale = actual_frequency / baseline_frequency
    candidate = np.array(
        [
            normalize_checked(
                frequency_scale,
                FREQUENCY_SCALE_RANGE,
                "frequency_scale",
            ),
            normalize_checked(
                fixed["front_stride_scale"],
                STRIDE_SCALE_RANGE,
                "front_stride_scale",
            ),
            normalize_checked(
                fixed["middle_stride_scale"],
                STRIDE_SCALE_RANGE,
                "middle_stride_scale",
            ),
            normalize_checked(
                fixed["rear_stride_scale"],
                STRIDE_SCALE_RANGE,
                "rear_stride_scale",
            ),
            normalize_checked(
                fixed["front_lift_scale"],
                LIFT_SCALE_RANGE,
                "front_lift_scale",
            ),
            normalize_checked(
                fixed["middle_lift_scale"],
                LIFT_SCALE_RANGE,
                "middle_lift_scale",
            ),
            normalize_checked(
                fixed["rear_lift_scale"],
                LIFT_SCALE_RANGE,
                "rear_lift_scale",
            ),
            *(
                normalize_checked(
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


def verify_sources(
    initial_payload: dict[str, Any],
    baseline: hybrid.gait.GaitParameters,
    cpg_parameters: np.ndarray,
    cpg_seed: int,
) -> None:
    """Verify that the phase gait and NA-CPG match the hybrid checkpoint."""

    saved_baseline = initial_payload.get("baseline_phase_parameters")
    loaded_baseline = asdict(baseline)
    if not isinstance(saved_baseline, dict):
        raise SystemExit(
            "The hybrid checkpoint has no baseline_phase_parameters object."
        )
    if saved_baseline.keys() != loaded_baseline.keys() or any(
        not math.isclose(
            float(saved_baseline[name]),
            float(loaded_baseline[name]),
            rel_tol=1e-10,
            abs_tol=1e-12,
        )
        for name in loaded_baseline
    ):
        raise SystemExit(
            "The phase-gait file does not match the hybrid checkpoint."
        )

    saved_cpg = np.asarray(
        initial_payload.get("fixed_na_cpg_parameters", []),
        dtype=float,
    )
    saved_seed = int(initial_payload.get("cpg_seed", -1))
    if (
        saved_cpg.shape != cpg_parameters.shape
        or not np.allclose(saved_cpg, cpg_parameters, rtol=1e-10, atol=1e-12)
        or saved_seed != cpg_seed
    ):
        raise SystemExit(
            "The NA-CPG file does not match the hybrid checkpoint."
        )


def is_safe(
    evaluation: hybrid.HybridEvaluation,
    maximum_heading_radians: float,
    maximum_sideways_displacement: float,
    maximum_collision_fraction: float,
    maximum_stalled_fraction: float,
) -> bool:
    """Return whether an evaluation can be considered for selection."""

    return (
        not evaluation.fell
        and evaluation.forward_displacement > 0.0
        and abs(evaluation.heading_change_radians)
        <= maximum_heading_radians
        and abs(evaluation.sideways_displacement)
        <= maximum_sideways_displacement
        and evaluation.self_collision_fraction
        <= maximum_collision_fraction
        and evaluation.stalled_window_fraction <= maximum_stalled_fraction
    )


def ensure_new_output_directory(path: Path) -> None:
    """Refuse to overwrite a previous frequency sweep."""

    protected = (
        path / "frequency_sweep_results.json",
        path / "best_hybrid_cpg.json",
    )
    if any(item.exists() for item in protected):
        raise SystemExit(
            "The output directory already contains sweep results:\n"
            f"  {path}\nChoose a new --output-directory."
        )
    path.mkdir(parents=True, exist_ok=True)


def parse_arguments() -> argparse.Namespace:
    """Parse frequency-sweep options."""

    parser = argparse.ArgumentParser(
        description=(
            "Headlessly sweep only the gait frequency of a hybrid controller."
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
        "--minimum-frequency",
        type=float,
        default=None,
        help="Lowest actual gait frequency in Hz (default: checkpoint value).",
    )
    parser.add_argument(
        "--maximum-frequency",
        type=float,
        default=DEFAULT_MAXIMUM_FREQUENCY,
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
        "--maximum-collision-fraction",
        type=float,
        default=DEFAULT_MAXIMUM_COLLISION_FRACTION,
    )
    parser.add_argument(
        "--maximum-sideways-displacement",
        type=float,
        default=DEFAULT_MAXIMUM_SIDEWAYS_DISPLACEMENT,
        help="Maximum absolute sideways displacement in metres.",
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
    if arguments.maximum_frequency <= 0.0:
        parser.error("--maximum-frequency must be positive.")
    if (
        arguments.minimum_frequency is not None
        and arguments.minimum_frequency <= 0.0
    ):
        parser.error("--minimum-frequency must be positive.")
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
    """Evaluate the deterministic frequency grid and save the fastest safe one."""

    arguments = parse_arguments()
    configure_evaluator()

    initial_path = arguments.initial_hybrid.resolve()
    phase_path = arguments.phase_gait.resolve()
    cpg_path = arguments.na_cpg.resolve()
    output_directory = arguments.output_directory.resolve()
    ensure_new_output_directory(output_directory)

    initial_payload = load_json(initial_path, "initial hybrid checkpoint")
    fixed = fixed_parameter_values(initial_payload)
    baseline, phase_payload = hybrid.load_phase_gait(phase_path)
    cpg_parameters, cpg_seed, cpg_payload = hybrid.load_fixed_na_cpg(cpg_path)
    verify_sources(initial_payload, baseline, cpg_parameters, cpg_seed)

    saved_dt = cpg_payload.get("cpg_dt")
    if saved_dt is not None:
        hybrid.na_cpg.CPG_DT = float(saved_dt)

    current_frequency = baseline.frequency * fixed["frequency_scale"]
    minimum_frequency = (
        current_frequency
        if arguments.minimum_frequency is None
        else arguments.minimum_frequency
    )
    if arguments.maximum_frequency <= minimum_frequency:
        raise SystemExit(
            "--maximum-frequency must be greater than the starting frequency "
            f"({minimum_frequency:.6f} Hz)."
        )

    maximum_encodable_frequency = (
        baseline.frequency * FREQUENCY_SCALE_RANGE[1]
    )
    if arguments.maximum_frequency > maximum_encodable_frequency:
        raise SystemExit(
            f"The maximum encodable frequency is "
            f"{maximum_encodable_frequency:.6f} Hz."
        )

    frequencies = np.linspace(
        minimum_frequency,
        arguments.maximum_frequency,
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
    print(f"Current frequency: {current_frequency:.6f} Hz")
    print(
        f"Testing {arguments.samples} frequencies from "
        f"{minimum_frequency:.3f} to {arguments.maximum_frequency:.3f} Hz."
    )
    print("This test is headless; no replay window will be opened.\n")

    records: list[dict[str, Any]] = []
    best_candidate: np.ndarray | None = None
    best_evaluation: hybrid.HybridEvaluation | None = None
    best_frequency: float | None = None

    for index, frequency in enumerate(frequencies, start=1):
        candidate = candidate_for_frequency(
            float(frequency),
            baseline.frequency,
            fixed,
        )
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
        safe = is_safe(
            evaluation,
            maximum_heading_radians,
            arguments.maximum_sideways_displacement,
            arguments.maximum_collision_fraction,
            arguments.maximum_stalled_fraction,
        )

        print(
            f"Frequency {index:02d}/{len(frequencies):02d} | "
            f"{frequency:.3f} Hz | "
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
                "actual_frequency_hz": float(frequency),
                "frequency_scale": float(frequency / baseline.frequency),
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
            best_frequency = float(frequency)

    results_payload = {
        "controller_type": "HybridTripodNaCPGFrequencySweep",
        "source_hybrid": str(initial_path),
        "source_phase_gait": str(phase_path),
        "source_na_cpg": str(cpg_path),
        "target_distance": arguments.target_distance,
        "max_evaluation_time": arguments.max_evaluation_time,
        "frequency_range_hz": [
            float(minimum_frequency),
            float(arguments.maximum_frequency),
        ],
        "samples": arguments.samples,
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
        "best_safe_frequency_hz": best_frequency,
        "records": records,
    }
    results_path = output_directory / "frequency_sweep_results.json"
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
            "\nNo frequency passed the safety limits. Full results were "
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
    checkpoint = load_json(checkpoint_path, "saved sweep checkpoint")
    checkpoint.update(
        {
            "controller_type": "HybridTripodNaCPGFrequencySweepWinner",
            "source_hybrid": str(initial_path),
            "selected_actual_frequency_hz": best_frequency,
            "selection_rule": "highest safe average forward speed",
            "sweep_results": str(results_path),
        }
    )
    checkpoint_path.write_text(
        json.dumps(checkpoint, indent=2),
        encoding="utf-8",
    )

    print("\nFrequency sweep finished.")
    print(f"Fastest safe frequency: {best_frequency:.3f} Hz")
    print(
        "Fastest safe speed: "
        f"{hybrid.average_speed(best_evaluation):.3f} m/s"
    )
    if best_evaluation.reached_target:
        print(
            "Three-metre completion time: "
            f"{best_evaluation.completion_time:.3f} s"
        )
    elif hybrid.average_speed(best_evaluation) > 0.0:
        print(
            "Estimated time for 3 metres: "
            f"{arguments.target_distance / hybrid.average_speed(best_evaluation):.1f} s"
        )
    print(f"Saved all sweep results to: {results_path}")
    print(f"Saved fastest safe checkpoint to: {checkpoint_path}")


if __name__ == "__main__":
    main()

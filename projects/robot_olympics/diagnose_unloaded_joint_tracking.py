"""Measure the spider's intrinsic joint tracking without ground loading.

The robot is suspended above the floor with gravity and contacts disabled.
Its free body is re-pinned before every simulation step, leaving the twelve
hinges free to follow the exact timed-hybrid controller.  Results can be
compared with diagnose_joint_tracking.py to separate actuator/controller
dynamics from resistance caused by supporting and pushing the robot.

Place this file beside diagnose_joint_tracking.py and the other Robot
Olympics scripts.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

import diagnose_joint_tracking as loaded_diagnostic
import evolve_hybrid_tripod_cpg as hybrid


SCRIPT_DIRECTORY = Path(__file__).resolve().parent

DEFAULT_CHECKPOINT = (
    SCRIPT_DIRECTORY
    / "collision_repair_results"
    / "best_timed_hybrid_cpg.json"
)
DEFAULT_LOADED_RESULTS = (
    SCRIPT_DIRECTORY
    / "joint_tracking_diagnostic_results"
    / "joint_tracking_results.json"
)
DEFAULT_OUTPUT_DIRECTORY = (
    SCRIPT_DIRECTORY / "unloaded_joint_tracking_results"
)

DEFAULT_FREQUENCY_MULTIPLIERS = "1.0,1.25,1.5,2.0,2.5,3.0"
DEFAULT_TEST_DURATION = 15.0
DEFAULT_SAMPLE_RATE = 100.0
SUSPENDED_BODY_HEIGHT = 1.0

ACTUATOR_COUNT = 12
ABSOLUTE_RMSE_WARNING_RADIANS = 0.20
RELATIVE_RMSE_WARNING_FACTOR = 1.50
MINIMUM_MOTION_RANGE_RATIO = 0.75
FORCE_SATURATION_WARNING_FRACTION = 0.25


def model_actuator_configuration(
    model: mujoco.MjModel,
) -> list[dict[str, Any]]:
    """Record the MuJoCo actuator settings relevant to tracking."""

    records: list[dict[str, Any]] = []
    for actuator_index in range(model.nu):
        records.append(
            {
                "index": actuator_index,
                "name": loaded_diagnostic.actuator_name(
                    model,
                    actuator_index,
                ),
                "control_limited": bool(
                    model.actuator_ctrllimited[actuator_index]
                ),
                "control_range": [
                    float(value)
                    for value in model.actuator_ctrlrange[actuator_index]
                ],
                "force_limited": bool(
                    model.actuator_forcelimited[actuator_index]
                ),
                "force_range": [
                    float(value)
                    for value in model.actuator_forcerange[actuator_index]
                ],
                "gain_parameters": [
                    float(value)
                    for value in model.actuator_gainprm[actuator_index]
                ],
                "bias_parameters": [
                    float(value)
                    for value in model.actuator_biasprm[actuator_index]
                ],
                "dynamic_parameters": [
                    float(value)
                    for value in model.actuator_dynprm[actuator_index]
                ],
            }
        )
    return records


def configure_unloaded_model(model: mujoco.MjModel) -> None:
    """Remove gravity and every contact from the diagnostic model."""

    model.opt.gravity[:] = 0.0
    model.opt.disableflags = (
        int(model.opt.disableflags)
        | int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    )


def run_unloaded_test(
    model: mujoco.MjModel,
    multiplier: float,
    saved_phase_parameters: hybrid.gait.GaitParameters,
    saved_hybrid_parameters: hybrid.HybridParameters,
    timing_parameters: loaded_diagnostic.timed.TimingParameters,
    cpg_parameters: np.ndarray,
    cpg_seed: int,
    test_duration: float,
    sample_rate: float,
) -> dict[str, Any]:
    """Track the controller while the robot is suspended and unloaded."""

    frequency = saved_phase_parameters.frequency * multiplier
    phase_parameters = replace(
        saved_phase_parameters,
        frequency=frequency,
    )
    hybrid_parameters = replace(
        saved_hybrid_parameters,
        frequency_scale=(
            saved_hybrid_parameters.frequency_scale * multiplier
        ),
    )

    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    hybrid.gait.set_initial_standing_pose(model, data, phase_parameters)
    data.qpos[2] = SUSPENDED_BODY_HEIGHT
    data.qvel[:6] = 0.0
    mujoco.mj_forward(model, data)

    pinned_root_pose = data.qpos[:7].copy()
    controller, controller_state = loaded_diagnostic.make_controller(
        model,
        phase_parameters,
        hybrid_parameters,
        timing_parameters,
        cpg_parameters,
        cpg_seed,
    )

    qpos_addresses: list[int] = []
    dof_addresses: list[int] = []
    names: list[str] = []
    for actuator_index in range(model.nu):
        joint_index = int(model.actuator_trnid[actuator_index, 0])
        qpos_addresses.append(int(model.jnt_qposadr[joint_index]))
        dof_addresses.append(int(model.jnt_dofadr[joint_index]))
        names.append(
            loaded_diagnostic.actuator_name(model, actuator_index)
        )

    sampled_commands = [[] for _ in range(model.nu)]
    sampled_actual = [[] for _ in range(model.nu)]
    sampled_velocities = [[] for _ in range(model.nu)]
    saturation_steps = np.zeros(model.nu, dtype=int)

    measured_steps = 0
    next_sample_time = 0.0
    sample_interval = 1.0 / sample_rate
    invalid = False
    end_time = hybrid.gait.WALK_START_TIME + test_duration

    mujoco.set_mjcb_control(controller)
    try:
        while data.time < end_time:
            # Re-pin only the free body. Joint positions and velocities are
            # never reset, so their dynamics remain fully simulated.
            data.qpos[:7] = pinned_root_pose
            data.qvel[:6] = 0.0

            mujoco.mj_step(model, data)

            if data.time < hybrid.gait.WALK_START_TIME:
                continue

            test_time = data.time - hybrid.gait.WALK_START_TIME
            measured_steps += 1

            for actuator_index in range(model.nu):
                if loaded_diagnostic.force_is_saturated(
                    model,
                    actuator_index,
                    float(data.actuator_force[actuator_index]),
                ):
                    saturation_steps[actuator_index] += 1

            if test_time + 1e-12 >= next_sample_time:
                for actuator_index in range(model.nu):
                    sampled_commands[actuator_index].append(
                        float(data.ctrl[actuator_index])
                    )
                    sampled_actual[actuator_index].append(
                        float(data.qpos[qpos_addresses[actuator_index]])
                    )
                    sampled_velocities[actuator_index].append(
                        float(data.qvel[dof_addresses[actuator_index]])
                    )
                while next_sample_time <= test_time:
                    next_sample_time += sample_interval

            if (
                bool(controller_state["invalid"])
                or not np.all(np.isfinite(data.qpos))
                or not np.all(np.isfinite(data.qvel))
            ):
                invalid = True
                break
    finally:
        mujoco.set_mjcb_control(None)

    actuator_results = [
        loaded_diagnostic.summarize_actuator(
            actuator_index,
            names[actuator_index],
            sampled_commands[actuator_index],
            sampled_actual[actuator_index],
            sampled_velocities[actuator_index],
            int(saturation_steps[actuator_index]),
            measured_steps,
            sample_interval,
            frequency,
        )
        for actuator_index in range(model.nu)
    ]

    return {
        "frequency_multiplier": multiplier,
        "frequency_hz": frequency,
        "completed_test_time": max(
            float(data.time - hybrid.gait.WALK_START_TIME),
            0.0,
        ),
        "invalid": invalid,
        "tracking": {
            "all": loaded_diagnostic.group_metrics(
                actuator_results,
                "all",
            ),
            "swing": loaded_diagnostic.group_metrics(
                actuator_results,
                "swing",
            ),
            "lift": loaded_diagnostic.group_metrics(
                actuator_results,
                "lift",
            ),
        },
        "actuators": actuator_results,
    }


def classify_unloaded_tracking(records: list[dict[str, Any]]) -> None:
    """Mark frequencies whose unloaded tracking has degraded."""

    baseline_record = min(
        records,
        key=lambda record: abs(record["frequency_multiplier"] - 1.0),
    )
    baseline_rmse = float(
        baseline_record["tracking"]["all"]["mean_rmse_radians"]
    )
    warning_rmse = max(
        ABSOLUTE_RMSE_WARNING_RADIANS,
        baseline_rmse * RELATIVE_RMSE_WARNING_FACTOR,
    )

    for record in records:
        tracking = record["tracking"]["all"]
        reasons: list[str] = []
        if tracking["mean_rmse_radians"] > warning_rmse:
            reasons.append("large_joint_angle_error")
        if (
            tracking["median_motion_range_ratio"]
            < MINIMUM_MOTION_RANGE_RATIO
        ):
            reasons.append("joint_motion_range_loss")
        if (
            tracking["maximum_force_saturation_fraction"]
            > FORCE_SATURATION_WARNING_FRACTION
        ):
            reasons.append("frequent_actuator_force_saturation")
        if record["invalid"]:
            reasons.append("invalid_controller_or_state")

        record["tracking_degraded"] = bool(reasons)
        record["tracking_degradation_reasons"] = reasons
        record["tracking_rmse_warning_threshold_radians"] = warning_rmse


def loaded_record_for_multiplier(
    loaded_records: list[dict[str, Any]],
    multiplier: float,
) -> dict[str, Any] | None:
    """Find a loaded diagnostic record with the same multiplier."""

    matches = [
        record
        for record in loaded_records
        if math.isclose(
            float(record.get("frequency_multiplier", math.nan)),
            multiplier,
            rel_tol=0.0,
            abs_tol=1e-9,
        )
    ]
    return matches[0] if matches else None


def compare_with_loaded(
    records: list[dict[str, Any]],
    loaded_payload: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Compare each unloaded test with its ground-loaded counterpart."""

    if loaded_payload is None:
        return []

    loaded_records = loaded_payload.get("records")
    if not isinstance(loaded_records, list):
        raise SystemExit("The loaded diagnostic JSON has no records list.")

    comparisons: list[dict[str, Any]] = []
    for unloaded_record in records:
        multiplier = float(unloaded_record["frequency_multiplier"])
        loaded_record = loaded_record_for_multiplier(
            loaded_records,
            multiplier,
        )
        if loaded_record is None:
            continue

        loaded_tracking = loaded_record["tracking"]["all"]
        unloaded_tracking = unloaded_record["tracking"]["all"]
        loaded_rmse = float(loaded_tracking["mean_rmse_radians"])
        unloaded_rmse = float(unloaded_tracking["mean_rmse_radians"])
        loaded_range = float(
            loaded_tracking["median_motion_range_ratio"]
        )
        unloaded_range = float(
            unloaded_tracking["median_motion_range_ratio"]
        )

        comparisons.append(
            {
                "frequency_multiplier": multiplier,
                "frequency_hz": unloaded_record["frequency_hz"],
                "loaded_rmse_degrees": math.degrees(loaded_rmse),
                "unloaded_rmse_degrees": math.degrees(unloaded_rmse),
                "rmse_reduction_fraction": (
                    (loaded_rmse - unloaded_rmse) / loaded_rmse
                    if loaded_rmse > 1e-12
                    else 0.0
                ),
                "loaded_motion_range_ratio": loaded_range,
                "unloaded_motion_range_ratio": unloaded_range,
                "motion_range_improvement_factor": (
                    unloaded_range / loaded_range
                    if loaded_range > 1e-12
                    else None
                ),
            }
        )
    return comparisons


def infer_primary_limit(
    records: list[dict[str, Any]],
    comparisons: list[dict[str, Any]],
) -> str:
    """Provide a conservative loaded-versus-unloaded interpretation."""

    baseline = min(
        records,
        key=lambda record: abs(record["frequency_multiplier"] - 1.0),
    )
    unloaded_tracking = baseline["tracking"]["all"]

    comparison = next(
        (
            item
            for item in comparisons
            if math.isclose(
                item["frequency_multiplier"],
                baseline["frequency_multiplier"],
                rel_tol=0.0,
                abs_tol=1e-9,
            )
        ),
        None,
    )

    if comparison is None:
        if (
            unloaded_tracking["median_motion_range_ratio"]
            < MINIMUM_MOTION_RANGE_RATIO
        ):
            return "intrinsic_tracking_or_command_speed_limit"
        return "unloaded_tracking_is_adequate_loaded_comparison_missing"

    strongly_improved = (
        comparison["rmse_reduction_fraction"] >= 0.35
        and comparison["motion_range_improvement_factor"] is not None
        and comparison["motion_range_improvement_factor"] >= 1.50
    )
    unloaded_still_poor = (
        unloaded_tracking["mean_rmse_radians"]
        > ABSOLUTE_RMSE_WARNING_RADIANS
        or unloaded_tracking["median_motion_range_ratio"]
        < MINIMUM_MOTION_RANGE_RATIO
    )

    if strongly_improved and not unloaded_still_poor:
        return "ground_contact_and_body_loading_are_primary"
    if strongly_improved and unloaded_still_poor:
        return "mixed_contact_and_intrinsic_tracking_limit"
    if unloaded_still_poor:
        return "intrinsic_tracking_or_command_speed_limit"
    return "loaded_contact_effect_is_present_but_not_dominant"


def parse_arguments() -> argparse.Namespace:
    """Parse command-line options."""

    parser = argparse.ArgumentParser(
        description=(
            "Test timed-hybrid joint tracking with gravity and contact "
            "removed."
        )
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
    )
    parser.add_argument(
        "--loaded-results",
        type=Path,
        default=DEFAULT_LOADED_RESULTS,
        help=(
            "Results produced by diagnose_joint_tracking.py. Pass an empty "
            "string to skip comparison."
        ),
    )
    parser.add_argument(
        "--frequency-multipliers",
        type=loaded_diagnostic.parse_multipliers,
        default=loaded_diagnostic.parse_multipliers(
            DEFAULT_FREQUENCY_MULTIPLIERS
        ),
    )
    parser.add_argument(
        "--test-duration",
        type=float,
        default=DEFAULT_TEST_DURATION,
    )
    parser.add_argument(
        "--sample-rate",
        type=float,
        default=DEFAULT_SAMPLE_RATE,
    )
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=DEFAULT_OUTPUT_DIRECTORY,
    )
    arguments = parser.parse_args()

    if arguments.test_duration <= 0.0:
        parser.error("--test-duration must be positive.")
    if arguments.sample_rate <= 0.0:
        parser.error("--sample-rate must be positive.")
    return arguments


def main() -> None:
    """Run the suspended joint-tracking diagnostic."""

    arguments = parse_arguments()
    checkpoint_path = arguments.checkpoint.resolve()
    loaded_results_path = arguments.loaded_results.resolve()
    output_directory = arguments.output_directory.resolve()
    output_path = output_directory / "unloaded_joint_tracking_results.json"

    if output_path.exists():
        raise SystemExit(
            "The output file already exists. Choose a new "
            f"--output-directory:\n  {output_directory}"
        )
    output_directory.mkdir(parents=True, exist_ok=True)

    checkpoint_payload = loaded_diagnostic.load_json(
        checkpoint_path,
        "timed-hybrid checkpoint",
    )
    (
        phase_parameters,
        hybrid_parameters,
        timing_parameters,
        cpg_parameters,
        cpg_seed,
    ) = loaded_diagnostic.checkpoint_controller(checkpoint_payload)

    loaded_payload: dict[str, Any] | None
    if loaded_results_path.exists():
        loaded_payload = loaded_diagnostic.load_json(
            loaded_results_path,
            "loaded joint-tracking results",
        )
    else:
        loaded_payload = None
        print(
            "Warning: loaded diagnostic results were not found; "
            "the unloaded tests will still run."
        )

    mujoco.set_mjcb_control(None)
    model = hybrid.gait.create_model()
    if model.nu != ACTUATOR_COUNT:
        raise SystemExit(
            f"Expected {ACTUATOR_COUNT} actuators, found {model.nu}."
        )
    actuator_configuration = model_actuator_configuration(model)
    configure_unloaded_model(model)

    print(f"Loaded controller from: {checkpoint_path}")
    if loaded_payload is not None:
        print(f"Loaded ground-contact results from: {loaded_results_path}")
    print(f"Checkpoint frequency: {phase_parameters.frequency:.6f} Hz")
    print(
        f"Testing {len(arguments.frequency_multipliers)} unloaded "
        f"frequencies for {arguments.test_duration:.1f} seconds each."
    )
    print("Gravity: disabled | contacts: disabled | body: pinned")
    print("This diagnostic is headless; no replay window will be opened.\n")

    records: list[dict[str, Any]] = []
    for test_index, multiplier in enumerate(
        arguments.frequency_multipliers,
        start=1,
    ):
        record = run_unloaded_test(
            model,
            multiplier,
            phase_parameters,
            hybrid_parameters,
            timing_parameters,
            cpg_parameters,
            cpg_seed,
            arguments.test_duration,
            arguments.sample_rate,
        )
        records.append(record)

        tracking = record["tracking"]["all"]
        print(
            f"Test {test_index:02d}/{len(arguments.frequency_multipliers):02d} "
            f"| {record['frequency_hz']:.3f} Hz "
            f"({multiplier:.2f}x) "
            f"| RMSE {tracking['mean_rmse_degrees']:.2f} deg "
            f"| range {tracking['median_motion_range_ratio']:.2f} "
            f"| lag {tracking['mean_estimated_lag_seconds']:.3f} s "
            f"| saturation "
            f"{tracking['maximum_force_saturation_fraction']:.2f} "
            f"| invalid {record['invalid']}"
        )

    classify_unloaded_tracking(records)
    comparisons = compare_with_loaded(records, loaded_payload)
    primary_limit = infer_primary_limit(records, comparisons)

    non_degraded = [
        record for record in records if not record["tracking_degraded"]
    ]
    highest_trackable = (
        max(non_degraded, key=lambda record: record["frequency_hz"])
        if non_degraded
        else None
    )

    result = {
        "experiment": "unloaded_joint_tracking_frequency_diagnostic",
        "source_checkpoint": str(checkpoint_path),
        "source_loaded_results": (
            str(loaded_results_path) if loaded_payload is not None else None
        ),
        "environment": {
            "gravity_disabled": True,
            "contacts_disabled": True,
            "free_body_pinned": True,
            "suspended_body_height": SUSPENDED_BODY_HEIGHT,
        },
        "saved_controller": {
            "phase_parameters": asdict(phase_parameters),
            "hybrid_parameters": asdict(hybrid_parameters),
            "timing_parameters": asdict(timing_parameters),
            "cpg_seed": cpg_seed,
            "cpg_dt": hybrid.na_cpg.CPG_DT,
        },
        "actuator_configuration": actuator_configuration,
        "test_duration_per_frequency": arguments.test_duration,
        "sample_rate_hz": arguments.sample_rate,
        "highest_non_degraded_frequency_hz": (
            highest_trackable["frequency_hz"]
            if highest_trackable is not None
            else None
        ),
        "highest_non_degraded_multiplier": (
            highest_trackable["frequency_multiplier"]
            if highest_trackable is not None
            else None
        ),
        "inferred_primary_limit": primary_limit,
        "loaded_unloaded_comparison": comparisons,
        "records": records,
    }
    loaded_diagnostic.write_json(output_path, result)

    print("\nUnloaded joint-tracking diagnostic finished.")
    print(f"Inferred primary limit: {primary_limit}")
    if highest_trackable is None:
        print("Every unloaded frequency showed degraded tracking.")
    else:
        print(
            "Highest non-degraded unloaded frequency: "
            f"{highest_trackable['frequency_hz']:.3f} Hz "
            f"({highest_trackable['frequency_multiplier']:.2f}x)"
        )
    print(f"Saved detailed results to: {output_path}")


if __name__ == "__main__":
    main()

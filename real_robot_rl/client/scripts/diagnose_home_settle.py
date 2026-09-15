#!/usr/bin/env python3
"""Run one ARX go-home command and report the settle-gate feedback.

This diagnostic never connects to a training process and never executes policy
actions. Constructing SingleArm and calling go_home() can move the real robot.
"""

from __future__ import annotations

import gc
import json
import time

import numpy as np

from bimanual import SingleArm
from vlac_arx_singlearm_robot_service import PortableARXRobotController


def _feedback(arm: SingleArm, method_name: str) -> np.ndarray:
    values = np.asarray(getattr(arm, method_name)(), dtype=np.float32).reshape(-1)
    if values.shape != (7,):
        raise RuntimeError(f"{method_name} returned shape {values.shape}, expected (7,)")
    if not np.all(np.isfinite(values)):
        raise RuntimeError(f"{method_name} returned non-finite values")
    return values


def _per_joint_stats(values: np.ndarray) -> dict[str, list[float]]:
    if values.size == 0:
        return {"p50": [], "p95": [], "max": [], "last": []}
    return {
        "p50": np.percentile(values, 50, axis=0).tolist(),
        "p95": np.percentile(values, 95, axis=0).tolist(),
        "max": np.max(values, axis=0).tolist(),
        "last": values[-1].tolist(),
    }


def main() -> None:
    arm = SingleArm({"can_port": "can1", "type": 0})
    controller = PortableARXRobotController.__new__(PortableARXRobotController)
    controller.arm = arm
    samples: list[tuple[float, np.ndarray, np.ndarray]] = []
    latest_positions: np.ndarray | None = None

    def read_positions() -> np.ndarray:
        nonlocal latest_positions
        latest_positions = _feedback(arm, "get_joint_positions")
        return latest_positions

    def read_velocities() -> np.ndarray:
        velocities = _feedback(arm, "get_joint_velocities")
        if latest_positions is None:
            raise RuntimeError("velocity feedback arrived before position feedback")
        samples.append((time.monotonic(), latest_positions.copy(), velocities.copy()))
        return velocities

    controller.get_joint_positions = read_positions
    controller.get_joint_velocities = read_velocities

    outcome = "unknown"
    error = None
    print("GO_HOME_BEGIN", flush=True)
    arm.go_home()
    print("GO_HOME_RETURNED", flush=True)
    try:
        controller._wait_for_home_settled()
        outcome = "settled"
    except TimeoutError as exc:
        outcome = "timeout"
        error = str(exc)

    if not samples:
        raise RuntimeError("No feedback samples were collected")

    timestamps = np.asarray([sample[0] for sample in samples], dtype=np.float64)
    positions = np.stack([sample[1] for sample in samples])
    abs_velocities = np.abs(np.stack([sample[2] for sample in samples]))
    position_deltas = np.abs(np.diff(positions, axis=0))
    recent_mask = timestamps >= timestamps[-1] - 2.0
    recent_abs_velocities = abs_velocities[recent_mask]
    recent_positions = positions[recent_mask]
    recent_position_deltas = np.abs(np.diff(recent_positions, axis=0))

    report = {
        "outcome": outcome,
        "error": error,
        "sample_count": len(samples),
        "duration_sec": float(timestamps[-1] - timestamps[0]),
        "thresholds": {
            "position_delta": controller.HOME_POSITION_TOLERANCE,
            "velocity": controller.HOME_VELOCITY_TOLERANCE,
            "stable_seconds": controller.HOME_STABLE_SECONDS,
            "timeout_sec": controller.HOME_WAIT_TIMEOUT,
        },
        "abs_velocity_all": _per_joint_stats(abs_velocities),
        "abs_velocity_last_2s": _per_joint_stats(recent_abs_velocities),
        "position_delta_all": _per_joint_stats(position_deltas),
        "position_delta_last_2s": _per_joint_stats(recent_position_deltas),
        "final_positions": positions[-1].tolist(),
    }
    print("HOME_DIAGNOSTIC_JSON=" + json.dumps(report, separators=(",", ":")), flush=True)

    del controller
    del arm
    gc.collect()


if __name__ == "__main__":
    main()

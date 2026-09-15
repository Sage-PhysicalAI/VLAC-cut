"""ARX hardware and dry-run robot controllers.

The controller layer owns hardware, camera capture, smoothing and action
execution. It has no dependency on the RPC service or recording modules.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np


LOGGER = logging.getLogger("vlac_arx_singlearm_service")
DEFAULT_INSTRUCTION = "Move the test tube from the transparent rack to the yellow wooden rack"
CHUNK_ACTION_MODES = ("delta_chunk", "delta_accumulation", "delta_step")
DEFAULT_CHUNK_ACTION_MODE = "delta_chunk"

def validate_chunk_action_mode(value: Any) -> str:
    mode = str(value)
    if mode not in CHUNK_ACTION_MODES:
        raise ValueError(
            f"chunk_action_mode must be one of {CHUNK_ACTION_MODES}, got {mode!r}"
        )
    return mode

class MotionSmoother:
    """EMA smoother for the first six motion dimensions."""

    def __init__(self, alpha: float):
        alpha = float(alpha)
        if not 0.0 < alpha <= 1.0:
            raise ValueError(f"smoothing_alpha must be in (0, 1], got {alpha}")
        self.alpha = alpha
        self._last_motion_6d: np.ndarray | None = None

    def reset(self) -> None:
        self._last_motion_6d = None

    def smooth_target(self, target_7d: Sequence[float]) -> np.ndarray:
        target = np.asarray(target_7d, dtype=np.float32).reshape(-1).copy()
        if target.shape[0] != 7:
            raise ValueError(f"MotionSmoother expects 7D target, got shape {target.shape}")

        motion = target[:6].copy()
        if self._last_motion_6d is None or self.alpha >= 1.0:
            smoothed = motion
        else:
            smoothed = self.alpha * motion + (1.0 - self.alpha) * self._last_motion_6d
        target[:6] = smoothed
        self._last_motion_6d = smoothed.astype(np.float32).copy()
        return target

@dataclass(frozen=True)
class CapturedCameraFrame:
    """One immutable frame published by a camera's sole reader thread."""

    image_bgr: np.ndarray
    sequence: int
    generation: int
    received_monotonic: float
    received_unix_sec: float


class _CameraCaptureWorker:
    """Own one VideoCapture and publish its latest validated frame.

    No code outside this worker reads or grabs from the capture after the
    worker starts.  Consumers (policy observations and rollout recording)
    share snapshots instead of competing for frames from the device.
    """

    def __init__(self, controller: "PortableARXRobotController", camera_name: str, capture: Any):
        self.controller = controller
        self.camera_name = camera_name
        self._capture = capture
        self._condition = threading.Condition()
        self._stop_event = threading.Event()
        self._thread = threading.Thread(
            target=self._run,
            name=f"arx-camera-{camera_name}",
            daemon=True,
        )
        self._started = False
        self._latest: CapturedCameraFrame | None = None
        self._sequence = 0
        self._generation = 0
        self._reconnecting = False
        self._fatal_error: str | None = None

    def start(self) -> None:
        with self._condition:
            if self._started:
                return
            self._started = True
            self._thread.start()

    def snapshot(
        self,
        *,
        after_sequence: int | None = None,
        timeout_sec: float = 5.0,
    ) -> CapturedCameraFrame:
        deadline = time.monotonic() + max(0.0, float(timeout_sec))
        with self._condition:
            while True:
                latest = self._latest
                if self._fatal_error is not None:
                    raise RuntimeError(self._fatal_error)
                if self._stop_event.is_set():
                    raise RuntimeError(
                        f"Camera '{self.camera_name}' capture worker is stopped"
                    )
                if not self._reconnecting and latest is not None and (
                    after_sequence is None or latest.sequence > int(after_sequence)
                ):
                    return latest
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    expectation = (
                        "an initial frame"
                        if after_sequence is None
                        else f"a frame after sequence {after_sequence}"
                    )
                    raise TimeoutError(
                        f"Timed out waiting for {expectation} from camera "
                        f"'{self.camera_name}'"
                    )
                self._condition.wait(timeout=remaining)

    def latest_snapshot(self) -> CapturedCameraFrame:
        """Return the current cache immediately or fail; never await a device."""
        with self._condition:
            if self._fatal_error is not None:
                raise RuntimeError(self._fatal_error)
            if self._reconnecting:
                raise RuntimeError(
                    f"Camera '{self.camera_name}' is reconnecting"
                )
            if self._stop_event.is_set():
                raise RuntimeError(
                    f"Camera '{self.camera_name}' capture worker is stopped"
                )
            if self._latest is None:
                raise RuntimeError(
                    f"Camera '{self.camera_name}' has no cached frame"
                )
            return self._latest

    def check_healthy(self) -> None:
        with self._condition:
            if self._fatal_error is not None:
                raise RuntimeError(self._fatal_error)
            if self._reconnecting:
                raise RuntimeError(
                    f"Camera '{self.camera_name}' is reconnecting; action was not executed"
                )
            if self._stop_event.is_set():
                raise RuntimeError(
                    f"Camera '{self.camera_name}' capture worker is stopped"
                )

    def latest_sequence(self) -> int:
        with self._condition:
            return 0 if self._latest is None else int(self._latest.sequence)

    def stop(self) -> None:
        self._stop_event.set()
        with self._condition:
            self._condition.notify_all()

    def join(self, timeout_sec: float = 5.0) -> None:
        if self._started:
            self._thread.join(timeout=max(0.0, float(timeout_sec)))
            if self._thread.is_alive():
                LOGGER.error(
                    "Camera '%s' capture worker did not stop within %.1fs",
                    self.camera_name,
                    timeout_sec,
                )

    def _run(self) -> None:
        capture = self._capture
        try:
            while not self._stop_event.is_set():
                frame, read_error = self.controller._try_read_camera_capture(
                    self.camera_name,
                    capture,
                )
                if read_error is not None:
                    # _reconnect takes ownership of and releases the failed
                    # capture. Clear our local ownership first so an exception
                    # cannot release the same native VideoCapture twice.
                    failed_capture = capture
                    capture = None
                    capture = self._reconnect(failed_capture, reason=read_error)
                    if capture is None:
                        return
                    continue

                self._publish(frame)
        except BaseException as exc:  # noqa: BLE001 - surface native camera failures.
            if not self._stop_event.is_set():
                self._set_fatal_error(
                    f"Camera '{self.camera_name}' capture worker failed: "
                    f"{type(exc).__name__}: {exc}"
                )
                LOGGER.exception("Camera '%s' capture worker failed", self.camera_name)
        finally:
            self.controller._release_camera_capture(capture)
            with self.controller._camera_lock:
                if self.controller.cameras.get(self.camera_name) is capture:
                    self.controller.cameras.pop(self.camera_name, None)

    def _publish(self, frame: Any) -> None:
        now_monotonic = time.monotonic()
        now_unix = time.time()
        # OpenCV backends may reuse their decode buffer on the next read.
        immutable_frame = np.ascontiguousarray(frame).copy()
        immutable_frame.setflags(write=False)
        with self._condition:
            self._sequence += 1
            self._latest = CapturedCameraFrame(
                image_bgr=immutable_frame,
                sequence=self._sequence,
                generation=self._generation,
                received_monotonic=now_monotonic,
                received_unix_sec=now_unix,
            )
            self._condition.notify_all()

    def _reconnect(self, old_capture: Any, *, reason: str) -> Any | None:
        controller = self.controller
        index_or_path = controller._camera_source(self.camera_name)
        with self._condition:
            self._reconnecting = True
            self._condition.notify_all()
        # Ownership of old_capture is transferred by the caller. Release and
        # unregister it exactly once on every exit path, including disabled
        # reconnect and BaseException failures.
        controller._release_camera_capture(old_capture)
        with controller._camera_lock:
            if controller.cameras.get(self.camera_name) is old_capture:
                controller.cameras.pop(self.camera_name, None)
        if not controller.camera_auto_reconnect or controller.camera_reconnect_attempts == 0:
            self._set_fatal_error(
                f"Failed to read camera '{self.camera_name}' at {index_or_path!r}: "
                f"{reason}; automatic reconnect is disabled"
            )
            return None
        started_at = time.monotonic()
        last_error = reason
        LOGGER.warning(
            "Camera '%s' at %r failed (%s); starting up to %d reconnect attempts",
            self.camera_name,
            index_or_path,
            reason,
            controller.camera_reconnect_attempts,
        )

        for attempt in range(1, controller.camera_reconnect_attempts + 1):
            if self._stop_event.is_set():
                return None
            if attempt > 1 and controller.camera_reconnect_delay_sec > 0.0:
                if self._stop_event.wait(controller.camera_reconnect_delay_sec):
                    return None
            candidate = None
            try:
                candidate = controller._open_configured_camera(self.camera_name)
                frame, read_error = controller._try_read_camera_capture(
                    self.camera_name,
                    candidate,
                )
                if read_error is not None:
                    raise RuntimeError(read_error)
            except Exception as exc:  # noqa: BLE001 - retry backend failures.
                controller._release_camera_capture(candidate)
                last_error = f"{type(exc).__name__}: {exc}"
                LOGGER.warning(
                    "Camera '%s' reconnect attempt %d/%d failed: %s",
                    self.camera_name,
                    attempt,
                    controller.camera_reconnect_attempts,
                    last_error,
                )
                continue
            except BaseException:
                controller._release_camera_capture(candidate)
                raise

            with controller._camera_lock:
                controller.cameras[self.camera_name] = candidate
                controller._camera_reconnect_generations[self.camera_name] += 1
                controller._camera_fresh_observation_required = True
                self._generation = controller._camera_reconnect_generations[
                    self.camera_name
                ]
            downtime_sec = time.monotonic() - started_at
            LOGGER.info(
                "Camera '%s' reconnected at %r on attempt %d/%d after %.3fs "
                "(generation=%d)",
                self.camera_name,
                index_or_path,
                attempt,
                controller.camera_reconnect_attempts,
                downtime_sec,
                self._generation,
            )
            self._publish(frame)
            with self._condition:
                self._reconnecting = False
                self._condition.notify_all()
            return candidate

        downtime_sec = time.monotonic() - started_at
        self._set_fatal_error(
            f"Failed to reconnect camera '{self.camera_name}' at {index_or_path!r} "
            f"after {controller.camera_reconnect_attempts} attempts over "
            f"{downtime_sec:.3f}s: {last_error}"
        )
        return None

    def _set_fatal_error(self, message: str) -> None:
        with self._condition:
            self._reconnecting = False
            self._fatal_error = str(message)
            self._condition.notify_all()

class PortableARXRobotController:
    """Project-local ARX robot controller using ./bimanual and OpenCV cameras.

    This controller is intended for deployments where the low-level ARX bimanual
    Python extension is available in this repository, avoiding runtime imports
    from third_party.
    """

    HOME_WAIT_TIMEOUT = 8.0
    HOME_STABLE_SECONDS = 0.75
    HOME_POSITION_TOLERANCE = 0.002
    # Stationary X5 feedback is quantized and measured up to about 0.033 rad/s.
    # Keep this above that noise floor while retaining the stricter position-
    # delta gate and the fail-closed timeout below.
    HOME_VELOCITY_TOLERANCE = 0.04

    def __init__(
        self,
        *,
        can_name: str = "can1",
        camera_mapping: Mapping[str, Any],
        model_type: int = 0,
        control_freq: int = 30,
        interpolation_steps: int = 3,
        smoothing_alpha: float = 0.2,
        chunk_action_mode: str = DEFAULT_CHUNK_ACTION_MODE,
        camera_warmup_frames: int = 30,
        camera_warmup_delay: float = 0.03,
        camera_reset_flush_frames: int = 8,
        camera_auto_reconnect: bool = True,
        camera_read_retries: int = 2,
        camera_reconnect_attempts: int = 20,
        camera_reconnect_delay_sec: float = 0.5,
    ):
        if not camera_mapping:
            raise ValueError("camera_mapping is required")
        if int(camera_read_retries) < 0:
            raise ValueError("camera_read_retries must be >= 0")
        if int(camera_reconnect_attempts) < 0:
            raise ValueError("camera_reconnect_attempts must be >= 0")
        if (
            not np.isfinite(camera_reconnect_delay_sec)
            or float(camera_reconnect_delay_sec) < 0.0
        ):
            raise ValueError("camera_reconnect_delay_sec must be finite and >= 0")

        try:
            import cv2  # type: ignore
            from bimanual import SingleArm  # type: ignore
        except Exception as exc:
            raise ImportError(
                "Failed to import project-local bimanual robot controller. Run with the pyarx conda environment and set "
                "LD_LIBRARY_PATH to include ./bimanual/api/arx_x5_src and /opt/ros/humble/lib."
            ) from exc

        self.cv2 = cv2
        self.arm = SingleArm({"can_port": can_name, "type": model_type})
        # SingleArm's native CAN API is not documented as thread-safe.  The
        # rollout sampler reads feedback in the background, so all command and
        # feedback calls share this lock.
        self._arm_lock = threading.RLock()
        self.control_freq = int(control_freq)
        self.interpolation_steps = max(1, int(interpolation_steps))
        self.smoother = MotionSmoother(smoothing_alpha)
        self.chunk_action_mode = validate_chunk_action_mode(chunk_action_mode)
        self.camera_warmup_frames = max(0, int(camera_warmup_frames))
        self.camera_warmup_delay = max(0.0, float(camera_warmup_delay))
        self._camera_reset_flush_frames = max(0, int(camera_reset_flush_frames))
        self.camera_auto_reconnect = bool(camera_auto_reconnect)
        self.camera_read_retries = int(camera_read_retries)
        self.camera_reconnect_attempts = int(camera_reconnect_attempts)
        self.camera_reconnect_delay_sec = float(camera_reconnect_delay_sec)
        self._camera_lock = threading.RLock()
        self._camera_configs: dict[str, dict[str, Any]] = {}
        self._camera_reconnect_generations: dict[str, int] = {}
        self._camera_fresh_observation_required = False
        self._camera_workers_started = False
        self._camera_workers: dict[str, _CameraCaptureWorker] = {}
        self._closed = False
        self.cameras: dict[str, Any] = {}

        for camera_name, camera_config in camera_mapping.items():
            if not isinstance(camera_config, Mapping):
                raise ValueError(f"Camera '{camera_name}' config must be a mapping")
            camera_type = str(camera_config.get("type", "opencv")).lower()
            if camera_type != "opencv":
                raise ValueError(
                    f"PortableARXRobotController currently supports OpenCV cameras only; "
                    f"camera '{camera_name}' has type '{camera_type}'"
                )
            normalized_config = dict(camera_config)
            fourcc = str(normalized_config.get("fourcc", "")).strip()
            if fourcc and len(fourcc) != 4:
                raise ValueError(
                    f"Camera '{camera_name}' fourcc must contain exactly 4 characters"
                )
            self._camera_configs[camera_name] = normalized_config
            self._camera_reconnect_generations[camera_name] = 0

        try:
            for camera_name in self._camera_configs:
                self.cameras[camera_name] = self._open_configured_camera(camera_name)
            self._camera_workers = {
                camera_name: _CameraCaptureWorker(self, camera_name, capture)
                for camera_name, capture in self.cameras.items()
            }
        except BaseException:
            for cap in self.cameras.values():
                self._release_camera_capture(cap)
            self.cameras.clear()
            raise

    def configure_runtime(
        self,
        *,
        smoothing_alpha: float | None = None,
        control_freq: int | None = None,
        interpolation_steps: int | None = None,
        chunk_action_mode: str | None = None,
    ) -> None:
        if smoothing_alpha is not None:
            self.smoother.alpha = float(smoothing_alpha)
        if control_freq is not None:
            self.control_freq = int(control_freq)
        if interpolation_steps is not None:
            self.interpolation_steps = int(interpolation_steps)
        if chunk_action_mode is not None:
            self.chunk_action_mode = validate_chunk_action_mode(chunk_action_mode)

    def runtime_config(self) -> dict[str, Any]:
        return {
            "smoothing_alpha": float(self.smoother.alpha),
            "control_freq": int(self.control_freq),
            "interpolation_steps": int(self.interpolation_steps),
            "chunk_action_mode": self.chunk_action_mode,
        }

    def reset(self, *, seed: int | None = None, options: Mapping[str, Any] | None = None) -> None:
        _ = seed
        self.smoother.reset()
        options = dict(options or {})
        reset_joint = options.get("reset_joint")
        if reset_joint is not None:
            current_joint = self.get_joint_positions()
            for pose in self._interpolate(current_joint, reset_joint, steps=max(self.control_freq, 1)):
                self._set_joint_gripper(pose)
                time.sleep(1.0 / max(self.control_freq, 1))
        else:
            with self._arm_lock:
                self.arm.go_home()
            self._wait_for_home_settled()

    def get_observation(self) -> Mapping[str, Any]:
        self._ensure_camera_workers_started()
        observation: dict[str, Any] = {}
        observed_generations: dict[str, int] = {}
        for camera_name in self._camera_configs:
            packet = self._camera_workers[camera_name].snapshot()
            observation[camera_name] = self.cv2.cvtColor(
                packet.image_bgr,
                self.cv2.COLOR_BGR2RGB,
            )
            observed_generations[camera_name] = packet.generation
        observation["states"] = np.asarray([self.get_ee_pose_gripper()], dtype=np.float32)
        with self._camera_lock:
            self._camera_fresh_observation_required = any(
                observed_generations.get(camera_name, -1)
                < self._camera_reconnect_generations.get(camera_name, 0)
                for camera_name in self._camera_configs
            )
        return observation

    def get_rollout_snapshot(
        self,
        *,
        after_camera_sequences: Mapping[str, int] | None = None,
    ) -> Mapping[str, Any]:
        """Return cached RGB frames and one locked robot feedback snapshot."""
        self._ensure_camera_workers_started()
        required_sequences = dict(after_camera_sequences or {})
        observation: dict[str, Any] = {}
        camera_sequences: dict[str, int] = {}
        camera_received_monotonic: dict[str, float] = {}
        for camera_name, worker in self._camera_workers.items():
            after_sequence = required_sequences.get(camera_name)
            packet = (
                worker.latest_snapshot()
                if after_sequence is None
                else worker.snapshot(after_sequence=after_sequence, timeout_sec=5.0)
            )
            observation[camera_name] = self.cv2.cvtColor(
                packet.image_bgr,
                self.cv2.COLOR_BGR2RGB,
            )
            camera_sequences[camera_name] = packet.sequence
            camera_received_monotonic[camera_name] = packet.received_monotonic
        with self._arm_lock:
            xyzrpy = np.asarray(
                self.arm.get_ee_pose_xyzrpy(),
                dtype=np.float32,
            ).reshape(-1)
            joints = np.asarray(
                self.arm.get_joint_positions(),
                dtype=np.float32,
            ).reshape(-1)
        state = np.concatenate([xyzrpy, [joints[-1]]]).astype(np.float32)
        observation["states"] = state.reshape(1, -1)
        return {
            "observation": observation,
            "cartesian_state": state,
            "joint_position": joints[:-1].astype(np.float32),
            "camera_sequences": camera_sequences,
            "camera_received_monotonic": camera_received_monotonic,
        }

    def camera_sequence_state(self) -> dict[str, int]:
        self._ensure_camera_workers_started()
        return {
            camera_name: worker.latest_sequence()
            for camera_name, worker in self._camera_workers.items()
        }

    def flush_camera_buffers(self) -> None:
        self._ensure_camera_workers_started()
        for camera_name in self._camera_configs:
            worker = self._camera_workers[camera_name]
            current = worker.snapshot()
            if self._camera_reset_flush_frames > 0:
                current = worker.snapshot(
                    after_sequence=current.sequence
                    + self._camera_reset_flush_frames
                    - 1,
                    timeout_sec=max(
                        5.0,
                        (self._camera_reset_flush_frames + 2)
                        / max(float(self.control_freq), 1.0),
                    ),
                )
            LOGGER.info(
                "Advanced %d fresh frames to sequence %d for camera '%s' after reset",
                self._camera_reset_flush_frames,
                current.sequence,
                camera_name,
            )

    def ensure_cameras_ready_for_action(self) -> None:
        self._ensure_camera_workers_started()
        with self._camera_lock:
            if self._camera_fresh_observation_required:
                raise RuntimeError(
                    "A camera reconnected; action was not executed. "
                    "Fetch a fresh observation before retrying."
                )

        for worker in self._camera_workers.values():
            worker.check_healthy()

    def camera_reconnect_state(self) -> dict[str, int]:
        with self._camera_lock:
            return dict(self._camera_reconnect_generations)

    def get_ee_pose_gripper(self) -> list[float]:
        with self._arm_lock:
            xyzrpy = np.asarray(self.arm.get_ee_pose_xyzrpy(), dtype=np.float32).reshape(-1)
            joints = np.asarray(self.arm.get_joint_positions(), dtype=np.float32).reshape(-1)
        return np.concatenate([xyzrpy, [joints[-1]]]).astype(np.float32).tolist()

    def get_joint_positions(self) -> list[float]:
        with self._arm_lock:
            return np.asarray(self.arm.get_joint_positions(), dtype=np.float32).reshape(-1).tolist()

    def get_joint_velocities(self) -> list[float]:
        with self._arm_lock:
            return np.asarray(self.arm.get_joint_velocities(), dtype=np.float32).reshape(-1).tolist()

    def execute_action(self, action_7d: Sequence[float], *, control_mode: str) -> dict[str, Any]:
        action = np.asarray(action_7d, dtype=np.float32).reshape(-1)
        if action.shape[0] != 7:
            raise ValueError(f"PortableARXRobotController expects 7D action, got shape {action.shape}")

        if control_mode == "absolute_joint":
            current = np.asarray(self.get_joint_positions(), dtype=np.float32)
            target_before_smoothing = action.copy()
            target = self.smoother.smooth_target(target_before_smoothing)
            for pose in self._interpolate(current, target, steps=self.interpolation_steps):
                self._set_joint_gripper(pose)
                time.sleep(1.0 / max(self.control_freq, 1) / self.interpolation_steps)
            return self._execution_info(
                control_mode=control_mode,
                action_7d=action,
                target_before_smoothing=target_before_smoothing,
                target_after_smoothing=target,
            )

        current = np.asarray(self.get_ee_pose_gripper(), dtype=np.float32)
        target_before_smoothing = current.copy()
        target_before_smoothing[:6] = current[:6] + action[:6]
        target_before_smoothing[6] = np.clip(action[6], 0.0, 5.0)
        target = self.smoother.smooth_target(target_before_smoothing)
        for pose in self._interpolate(current, target, steps=self.interpolation_steps):
            self._set_ee_pose_gripper(pose)
            time.sleep(1.0 / max(self.control_freq, 1) / self.interpolation_steps)
        return self._execution_info(
            control_mode=control_mode,
            action_7d=action,
            target_before_smoothing=target_before_smoothing,
            target_after_smoothing=target,
        )

    def execute_action_chunk(
        self,
        action_chunk_7d: Sequence[Sequence[float]],
        *,
        control_mode: str,
        after_action: Any | None = None,
    ) -> dict[str, Any]:
        actions = np.asarray(action_chunk_7d, dtype=np.float32)
        if actions.ndim != 2 or actions.shape[1] != 7:
            raise ValueError(f"PortableARXRobotController expects [chunk, 7] actions, got shape {actions.shape}")

        execution_infos = []
        if control_mode != "pose" or self.chunk_action_mode == "delta_step":
            for chunk_index, action in enumerate(actions):
                info = self.execute_action(action, control_mode=control_mode)
                info.update(
                    {
                        "chunk_index": chunk_index,
                        "chunk_action_mode": self.chunk_action_mode,
                    }
                )
                execution_infos.append(info)
                if after_action is not None and after_action(chunk_index, info):
                    break
            return {
                "executed_count": len(execution_infos),
                "execution_infos": execution_infos,
            }

        chunk_start = np.asarray(self.get_ee_pose_gripper(), dtype=np.float32)
        target_cursor = chunk_start.copy()
        command_cursor = chunk_start.copy()
        for chunk_index, action in enumerate(actions):
            if self.chunk_action_mode == "delta_accumulation":
                target_cursor[:6] = target_cursor[:6] + action[:6]
                target_cursor[6] = np.clip(action[6], 0.0, 5.0)
                target_before_smoothing = target_cursor.copy()
            else:
                target_before_smoothing = chunk_start.copy()
                target_before_smoothing[:6] = chunk_start[:6] + action[:6]
                target_before_smoothing[6] = np.clip(action[6], 0.0, 5.0)
            target = self.smoother.smooth_target(target_before_smoothing)
            for pose in self._interpolate(command_cursor, target, steps=self.interpolation_steps):
                self._set_ee_pose_gripper(pose)
                time.sleep(1.0 / max(self.control_freq, 1) / self.interpolation_steps)
            info = self._execution_info(
                control_mode=control_mode,
                action_7d=action,
                target_before_smoothing=target_before_smoothing,
                target_after_smoothing=target,
            )
            info.update(
                {
                    "chunk_index": chunk_index,
                    "chunk_start_state": chunk_start.astype(np.float32).tolist(),
                    "chunk_action_mode": self.chunk_action_mode,
                }
            )
            execution_infos.append(info)
            command_cursor = target.copy()
            if after_action is not None and after_action(chunk_index, info):
                break
        return {
            "executed_count": len(execution_infos),
            "execution_infos": execution_infos,
        }

    def close(self) -> None:
        with self._camera_lock:
            if self._closed:
                return
            self._closed = True
            workers = list(self._camera_workers.values())
            workers_started = self._camera_workers_started
            captures = [] if workers_started else list(self.cameras.values())
        if workers_started:
            for worker in workers:
                worker.stop()
            for worker in workers:
                worker.join()
        else:
            for cap in captures:
                self._release_camera_capture(cap)
            with self._camera_lock:
                self.cameras.clear()

    def _ensure_camera_workers_started(self) -> None:
        with self._camera_lock:
            if self._closed:
                raise RuntimeError("Cannot read cameras: controller is closed")
            if self._camera_workers_started:
                return
            self._camera_workers_started = True
            workers = list(self._camera_workers.values())
        for worker in workers:
            worker.start()
        # Fail startup/preview if either configured camera cannot produce a
        # validated frame.  This also makes the first observation a cache read.
        for worker in workers:
            worker.snapshot(timeout_sec=max(5.0, self.camera_reconnect_delay_sec + 1.0))

    def _camera_source(self, camera_name: str) -> Any:
        camera_config = self._camera_configs[camera_name]
        return camera_config.get(
            "index_or_path",
            camera_config.get("index", camera_name),
        )

    def _open_configured_camera(self, camera_name: str) -> Any:
        camera_config = self._camera_configs[camera_name]
        index_or_path = self._camera_source(camera_name)
        try:
            cap = self.cv2.VideoCapture(index_or_path)
        except Exception as exc:  # noqa: BLE001 - OpenCV backends may raise native errors.
            raise RuntimeError(
                f"Failed to create camera '{camera_name}' at {index_or_path!r}: {exc}"
            ) from exc

        try:
            fourcc = str(camera_config.get("fourcc", "")).strip()
            if fourcc:
                if not hasattr(self.cv2, "CAP_PROP_FOURCC") or not hasattr(
                    self.cv2, "VideoWriter_fourcc"
                ):
                    raise RuntimeError("OpenCV does not expose FOURCC configuration")
                self._set_camera_property(
                    camera_name,
                    cap,
                    self.cv2.CAP_PROP_FOURCC,
                    self.cv2.VideoWriter_fourcc(*fourcc),
                    "fourcc",
                )
            if hasattr(self.cv2, "CAP_PROP_BUFFERSIZE"):
                self._set_camera_property(
                    camera_name,
                    cap,
                    self.cv2.CAP_PROP_BUFFERSIZE,
                    1,
                    "buffer size",
                )
            if camera_config.get("width"):
                self._set_camera_property(
                    camera_name,
                    cap,
                    self.cv2.CAP_PROP_FRAME_WIDTH,
                    int(camera_config["width"]),
                    "width",
                )
            if camera_config.get("height"):
                self._set_camera_property(
                    camera_name,
                    cap,
                    self.cv2.CAP_PROP_FRAME_HEIGHT,
                    int(camera_config["height"]),
                    "height",
                )
            if camera_config.get("fps"):
                self._set_camera_property(
                    camera_name,
                    cap,
                    self.cv2.CAP_PROP_FPS,
                    float(camera_config["fps"]),
                    "fps",
                )
            if not cap.isOpened():
                raise RuntimeError(
                    f"Failed to open camera '{camera_name}' at {index_or_path!r}"
                )
            self._warmup_camera(camera_name, cap)
            return cap
        except BaseException:
            self._release_camera_capture(cap)
            raise

    @staticmethod
    def _set_camera_property(
        camera_name: str,
        cap: Any,
        prop: Any,
        value: Any,
        label: str,
    ) -> None:
        if not cap.set(prop, value):
            LOGGER.warning(
                "Camera '%s' did not confirm requested %s=%s; "
                "the captured frame will still be validated",
                camera_name,
                label,
                value,
            )

    @staticmethod
    def _release_camera_capture(cap: Any) -> None:
        if cap is None:
            return
        try:
            cap.release()
        except Exception:  # noqa: BLE001 - release is best effort during recovery.
            LOGGER.exception("Failed to release an OpenCV camera capture")

    def _try_read_camera_capture(
        self,
        camera_name: str,
        cap: Any,
    ) -> tuple[Any | None, str | None]:
        last_error = "read returned no frame"
        for _ in range(self.camera_read_retries + 1):
            try:
                ok, frame = cap.read()
            except Exception as exc:  # noqa: BLE001 - backend failures trigger reconnect.
                last_error = f"{type(exc).__name__}: {exc}"
                continue
            if ok and frame is not None:
                validation_error = self._camera_frame_validation_error(
                    camera_name,
                    frame,
                )
                if validation_error is None:
                    return frame, None
                last_error = validation_error
                continue
            last_error = "read returned ok=False or frame=None"
        return None, f"camera '{camera_name}' {last_error}"

    def _camera_frame_validation_error(
        self,
        camera_name: str,
        frame: Any,
    ) -> str | None:
        shape = getattr(frame, "shape", None)
        if shape is None or len(shape) != 3 or int(shape[2]) != 3:
            return f"returned invalid frame shape {shape!r}, expected HxWx3"

        camera_config = self._camera_configs[camera_name]
        expected_width = camera_config.get("width")
        expected_height = camera_config.get("height")
        if expected_width and int(shape[1]) != int(expected_width):
            return (
                f"returned width {shape[1]}, expected {int(expected_width)}"
            )
        if expected_height and int(shape[0]) != int(expected_height):
            return (
                f"returned height {shape[0]}, expected {int(expected_height)}"
            )
        return None

    def _read_camera_frame(self, camera_name: str) -> tuple[Any, bool]:
        self._ensure_camera_workers_started()
        packet = self._camera_workers[camera_name].snapshot()
        with self._camera_lock:
            reconnected = packet.generation > 0
        return packet.image_bgr, reconnected

    def _reconnect_camera(
        self,
        camera_name: str,
        *,
        reason: str,
    ) -> tuple[Any, bool]:
        if self._closed:
            raise RuntimeError(
                f"Cannot reconnect camera '{camera_name}': controller is closed"
            )
        index_or_path = self._camera_source(camera_name)
        if not self.camera_auto_reconnect or self.camera_reconnect_attempts == 0:
            raise RuntimeError(
                f"Failed to read camera '{camera_name}' at {index_or_path!r}: "
                f"{reason}; automatic reconnect is disabled"
            )

        old_cap = self.cameras.pop(camera_name, None)
        self._release_camera_capture(old_cap)
        started_at = time.monotonic()
        last_error = reason
        LOGGER.warning(
            "Camera '%s' at %r failed (%s); starting up to %d reconnect attempts",
            camera_name,
            index_or_path,
            reason,
            self.camera_reconnect_attempts,
        )

        for attempt in range(1, self.camera_reconnect_attempts + 1):
            if attempt > 1 and self.camera_reconnect_delay_sec > 0.0:
                time.sleep(self.camera_reconnect_delay_sec)

            candidate = None
            try:
                candidate = self._open_configured_camera(camera_name)
                frame, read_error = self._try_read_camera_capture(
                    camera_name,
                    candidate,
                )
                if read_error is not None:
                    raise RuntimeError(read_error)
            except Exception as exc:  # noqa: BLE001 - retry all camera backend failures.
                self._release_camera_capture(candidate)
                last_error = f"{type(exc).__name__}: {exc}"
                LOGGER.warning(
                    "Camera '%s' reconnect attempt %d/%d failed: %s",
                    camera_name,
                    attempt,
                    self.camera_reconnect_attempts,
                    last_error,
                )
                continue
            except BaseException:
                self._release_camera_capture(candidate)
                raise

            self.cameras[camera_name] = candidate
            self._camera_reconnect_generations[camera_name] += 1
            self._camera_fresh_observation_required = True
            downtime_sec = time.monotonic() - started_at
            LOGGER.info(
                "Camera '%s' reconnected at %r on attempt %d/%d after %.3fs "
                "(generation=%d)",
                camera_name,
                index_or_path,
                attempt,
                self.camera_reconnect_attempts,
                downtime_sec,
                self._camera_reconnect_generations[camera_name],
            )
            return frame, True

        downtime_sec = time.monotonic() - started_at
        raise RuntimeError(
            f"Failed to reconnect camera '{camera_name}' at {index_or_path!r} "
            f"after {self.camera_reconnect_attempts} attempts over "
            f"{downtime_sec:.3f}s: {last_error}"
        )

    def _warmup_camera(self, camera_name: str, cap: Any) -> None:
        if self.camera_warmup_frames == 0:
            return
        last_shape = None
        successful_reads = 0
        for _ in range(self.camera_warmup_frames):
            ok, frame = cap.read()
            if ok and frame is not None:
                successful_reads += 1
                last_shape = frame.shape
            if self.camera_warmup_delay > 0.0:
                time.sleep(self.camera_warmup_delay)
        LOGGER.info(
            "Warmed camera %s with %d/%d successful reads, last_shape=%s",
            camera_name,
            successful_reads,
            self.camera_warmup_frames,
            last_shape,
        )

    def _set_joint_gripper(self, joint_positions: Sequence[float]) -> None:
        arr = np.asarray(joint_positions, dtype=np.float32).reshape(-1)
        with self._arm_lock:
            self.arm.set_joint_positions(arr[:-1].tolist())
            self.arm.set_catch_pos(float(arr[-1]))

    def _set_ee_pose_gripper(self, ee_pose: Sequence[float]) -> None:
        arr = np.asarray(ee_pose, dtype=np.float32).reshape(-1)
        with self._arm_lock:
            self.arm.set_ee_pose_xyzrpy(arr[:-1].tolist())
            self.arm.set_catch_pos(float(arr[-1]))

    def _wait_for_home_settled(self) -> None:
        deadline = time.monotonic() + self.HOME_WAIT_TIMEOUT
        stable_since: float | None = None
        last_positions: np.ndarray | None = None
        last_position_delta = float("inf")
        last_position_delta_joint = -1
        last_max_velocity = float("inf")
        last_max_velocity_joint = -1
        poll_interval = 0.1

        while time.monotonic() < deadline:
            positions = np.asarray(self.get_joint_positions(), dtype=np.float32)
            velocities = np.asarray(self.get_joint_velocities(), dtype=np.float32)
            if positions.shape != (7,) or velocities.shape != (7,):
                raise RuntimeError(
                    "Invalid home/reset feedback shapes: "
                    f"positions={positions.shape}, velocities={velocities.shape}; "
                    "expected (7,) for both"
                )
            if not np.all(np.isfinite(positions)) or not np.all(np.isfinite(velocities)):
                raise RuntimeError("Non-finite joint feedback while waiting for home/reset")
            position_delta = np.inf
            if last_positions is not None and last_positions.shape == positions.shape:
                position_deltas = np.abs(positions - last_positions)
                last_position_delta_joint = int(np.argmax(position_deltas))
                position_delta = float(position_deltas[last_position_delta_joint])
                last_position_delta = position_delta
            velocity_magnitudes = np.abs(velocities)
            last_max_velocity_joint = int(np.argmax(velocity_magnitudes))
            max_velocity = float(velocity_magnitudes[last_max_velocity_joint])
            last_max_velocity = max_velocity

            is_stable = (
                last_positions is not None
                and position_delta <= self.HOME_POSITION_TOLERANCE
                and max_velocity <= self.HOME_VELOCITY_TOLERANCE
            )
            now = time.monotonic()
            if is_stable:
                if stable_since is None:
                    stable_since = now
                if now - stable_since >= self.HOME_STABLE_SECONDS:
                    LOGGER.info(
                        "Home/reset settled: max_position_delta=%.6f max_velocity=%.6f",
                        position_delta,
                        max_velocity,
                    )
                    return
            else:
                stable_since = None

            last_positions = positions
            time.sleep(poll_interval)

        message = (
            "Timed out waiting for home/reset to settle after "
            f"{self.HOME_WAIT_TIMEOUT:.2f}s; refusing to continue: "
            f"last_position_delta={last_position_delta:.6f} "
            f"(joint_index={last_position_delta_joint}, "
            f"tolerance={self.HOME_POSITION_TOLERANCE:.6f}), "
            f"last_max_velocity={last_max_velocity:.6f} "
            f"(joint_index={last_max_velocity_joint}, "
            f"tolerance={self.HOME_VELOCITY_TOLERANCE:.6f})"
        )
        LOGGER.error(message)
        raise TimeoutError(message)

    def _execution_info(
        self,
        *,
        control_mode: str,
        action_7d: np.ndarray,
        target_before_smoothing: np.ndarray,
        target_after_smoothing: np.ndarray,
    ) -> dict[str, Any]:
        return {
            "action_7d": action_7d.astype(np.float32).tolist(),
            "target_before_smoothing": target_before_smoothing.astype(np.float32).tolist(),
            "target_after_smoothing": target_after_smoothing.astype(np.float32).tolist(),
            "smoothing_alpha": self.smoother.alpha,
            "interpolation_steps": self.interpolation_steps,
            "control_freq": self.control_freq,
            "control_mode": control_mode,
        }

    @staticmethod
    def _interpolate(start: Sequence[float], target: Sequence[float], *, steps: int) -> np.ndarray:
        start_arr = np.asarray(start, dtype=np.float32).reshape(-1)
        target_arr = np.asarray(target, dtype=np.float32).reshape(-1)
        if start_arr.shape != target_arr.shape:
            raise ValueError(f"Cannot interpolate shapes {start_arr.shape} and {target_arr.shape}")
        steps = max(1, int(steps))
        return np.stack([start_arr + (target_arr - start_arr) * ((idx + 1.0) / steps) for idx in range(steps)])


class DryRunRobotController:
    """Hardware-free robot controller for protocol and deployment smoke tests."""

    def __init__(
        self,
        *,
        image_shape: Sequence[int] = (480, 640),
        instruction: str = DEFAULT_INSTRUCTION,
        control_freq: int = 30,
        interpolation_steps: int = 3,
        smoothing_alpha: float = 0.2,
        chunk_action_mode: str = DEFAULT_CHUNK_ACTION_MODE,
    ):
        self.height = int(image_shape[0])
        self.width = int(image_shape[1])
        self.instruction = instruction
        self.state = np.zeros(7, dtype=np.float32)
        self.smoothing_alpha = float(smoothing_alpha)
        self.control_freq = int(control_freq)
        self.interpolation_steps = max(1, int(interpolation_steps))
        self.chunk_action_mode = validate_chunk_action_mode(chunk_action_mode)
        self.reset_count = 0
        self.close_count = 0

    def configure_runtime(
        self,
        *,
        smoothing_alpha: float | None = None,
        control_freq: int | None = None,
        interpolation_steps: int | None = None,
        chunk_action_mode: str | None = None,
    ) -> None:
        if smoothing_alpha is not None:
            self.smoothing_alpha = float(smoothing_alpha)
        if control_freq is not None:
            self.control_freq = int(control_freq)
        if interpolation_steps is not None:
            self.interpolation_steps = int(interpolation_steps)
        if chunk_action_mode is not None:
            self.chunk_action_mode = validate_chunk_action_mode(chunk_action_mode)

    def runtime_config(self) -> dict[str, Any]:
        return {
            "smoothing_alpha": float(self.smoothing_alpha),
            "control_freq": int(self.control_freq),
            "interpolation_steps": int(self.interpolation_steps),
            "chunk_action_mode": self.chunk_action_mode,
        }

    def reset(self, *, seed: int | None = None, options: Mapping[str, Any] | None = None) -> None:
        self.reset_count += 1
        if seed is not None:
            np.random.default_rng(seed)
        if options and options.get("instruction"):
            self.instruction = str(options["instruction"])
        self.state[:] = 0.0

    def get_observation(self) -> Mapping[str, Any]:
        main = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        wrist = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        main[..., 1] = 64
        wrist[..., 2] = 64
        return {
            "front": main,
            "wrist": wrist,
            "states": self.state.reshape(1, -1),
            "task_descriptions": [self.instruction],
        }

    def get_rollout_snapshot(
        self,
        *,
        after_camera_sequences: Mapping[str, int] | None = None,
    ) -> Mapping[str, Any]:
        _ = after_camera_sequences
        return {
            "observation": self.get_observation(),
            "cartesian_state": self.state.astype(np.float32).copy(),
            "joint_position": self.state[:6].astype(np.float32).copy(),
            "camera_sequences": {},
            "camera_received_monotonic": {},
        }

    def camera_sequence_state(self) -> dict[str, int]:
        return {}

    def get_joint_positions(self) -> list[float]:
        return self.state.astype(np.float32).tolist()

    def get_joint_velocities(self) -> list[float]:
        return [0.0] * 7

    def execute_action(self, action_7d: Sequence[float], *, control_mode: str) -> dict[str, Any]:
        action = np.asarray(action_7d, dtype=np.float32).reshape(-1)
        target_before_smoothing = self.state.copy()
        if control_mode == "absolute_joint":
            target_before_smoothing = action.copy()
            self.state = target_before_smoothing.copy()
        else:
            target_before_smoothing[:6] += action[:6]
            target_before_smoothing[6] = action[6]
            self.state[:6] += action[:6]
            self.state[6] = action[6]
        return {
            "action_7d": action.astype(np.float32).tolist(),
            "target_before_smoothing": target_before_smoothing.astype(np.float32).tolist(),
            "target_after_smoothing": self.state.astype(np.float32).tolist(),
            "smoothing_alpha": self.smoothing_alpha,
            "interpolation_steps": self.interpolation_steps,
            "control_freq": self.control_freq,
            "control_mode": control_mode,
        }

    def execute_action_chunk(
        self,
        action_chunk_7d: Sequence[Sequence[float]],
        *,
        control_mode: str,
        after_action: Any | None = None,
    ) -> dict[str, Any]:
        actions = np.asarray(action_chunk_7d, dtype=np.float32)
        if actions.ndim != 2 or actions.shape[1] != 7:
            raise ValueError(f"DryRunRobotController expects [chunk, 7] actions, got shape {actions.shape}")

        execution_infos = []
        if control_mode != "pose" or self.chunk_action_mode == "delta_step":
            for chunk_index, action in enumerate(actions):
                info = self.execute_action(action, control_mode=control_mode)
                info.update(
                    {
                        "chunk_index": chunk_index,
                        "chunk_action_mode": self.chunk_action_mode,
                    }
                )
                execution_infos.append(info)
                if after_action is not None and after_action(chunk_index, info):
                    break
            return {
                "executed_count": len(execution_infos),
                "execution_infos": execution_infos,
            }

        chunk_start = self.state.copy()
        target_cursor = chunk_start.copy()
        for chunk_index, action in enumerate(actions):
            if self.chunk_action_mode == "delta_accumulation":
                target_cursor[:6] = target_cursor[:6] + action[:6]
                target_cursor[6] = action[6]
                target_before_smoothing = target_cursor.copy()
            else:
                target_before_smoothing = chunk_start.copy()
                target_before_smoothing[:6] = chunk_start[:6] + action[:6]
                target_before_smoothing[6] = action[6]
            self.state = target_before_smoothing.copy()
            info = {
                "action_7d": action.astype(np.float32).tolist(),
                "target_before_smoothing": target_before_smoothing.astype(np.float32).tolist(),
                "target_after_smoothing": self.state.astype(np.float32).tolist(),
                "smoothing_alpha": self.smoothing_alpha,
                "interpolation_steps": self.interpolation_steps,
                "control_freq": self.control_freq,
                "control_mode": control_mode,
                "chunk_index": chunk_index,
                "chunk_start_state": chunk_start.astype(np.float32).tolist(),
                "chunk_action_mode": self.chunk_action_mode,
            }
            execution_infos.append(info)
            if after_action is not None and after_action(chunk_index, info):
                break
        return {
            "executed_count": len(execution_infos),
            "execution_infos": execution_infos,
        }

    def close(self) -> None:
        self.close_count += 1
        return
